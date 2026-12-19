///| L42 Phase 2: unified Host Runner.
///|
///| DecoderRoot performs the common layer traversal from the declarative
///| ModelSpec (Uniform / Hybrid / Looped schedule, embedding, per-loop or final
///| output norm, LM head). Feature-node adapters call the existing host ops
///| (`attention_step`, `ssm_step`, `nb_layer_step`) so Phase 2 is a dual-run
///| compatibility layer, not a rewrite of the numerical kernels.

struct DenseHostState {
  w : NbLayerWeights
  kv : Array[Array[Float]]
}

struct GdnHybridHostState {
  stack : StackState
}

enum HostBackbone {
  Dense(DenseHostState)
  GdnHybrid(GdnHybridHostState)
}

pub struct DecoderRunner {
  spec : @engine.ModelSpec
  store : WeightStore
  backbone : HostBackbone
  output_norm : FixedArray[Float]
  seq_cap : Int
  mut pos : Int
}

pub fn runner_new(store : WeightStore, spec : @engine.ModelSpec,
                  seq_cap : Int) -> DecoderRunner? {
  if seq_cap <= 0 || @engine.validate_model_spec(spec).length() > 0 {
    return None
  }
  let snap = store.snapshot()
  guard store.read_tensor("output_norm.weight") is Some(output_norm) else {
    return None
  }
  let backbone = match spec.schedule {
    @engine.ScheduleSpec::Hybrid(h) =>
      match spec.state.kind {
        @engine.StateKind::Gdn => {
          if h.layer_kinds.length() != spec.common.layers { return None }
          HostBackbone::GdnHybrid({ stack: StackState::new(snap) })
        }
        _ => return None
      }
    @engine.ScheduleSpec::Looped(l) => {
      if l.physical_layers != spec.common.layers { return None }
      match spec.state.kind {
        @engine.StateKind::KvOnly => {
          let kv : Array[Array[Float]] = []
          for _ in 0..<(l.physical_layers * l.loops) { kv.push([]) }
          HostBackbone::Dense({
            w: nb_alloc_layer(snap),
            kv,
          })
        }
        _ => return None
      }
    }
    @engine.ScheduleSpec::Uniform =>
      match spec.state.kind {
        @engine.StateKind::KvOnly => {
          let kv : Array[Array[Float]] = []
          for _ in 0..<spec.common.layers { kv.push([]) }
          HostBackbone::Dense({
            w: nb_alloc_layer(snap),
            kv,
          })
        }
        _ => return None
      }
  }
  Some({
    spec,
    store,
    backbone,
    output_norm,
    seq_cap,
    pos: 0,
  })
}

fn runner_schedule_loops(spec : @engine.ModelSpec) -> Int {
  match spec.schedule {
    @engine.ScheduleSpec::Looped(l) => l.loops
    _ => 1
  }
}

fn runner_norm_per_loop(spec : @engine.ModelSpec) -> Bool {
  match spec.schedule {
    @engine.ScheduleSpec::Looped(l) => l.norm_per_loop
    _ => false
  }
}

fn runner_kv_alloc(kv : Array[Array[Float]], slot : Int, seq_cap : Int,
                   kvdim : Int) -> Array[Float] {
  if kv[slot].length() == 0 {
    kv[slot] = Array::make(2 * seq_cap * kvdim, (0.0 : Float))
  }
  kv[slot]
}

///| Load/prepare one layer's weights before applying it to prompt tokens.
fn DecoderRunner::prepare_layer(self : DecoderRunner, layer : Int) -> Bool {
  match self.backbone {
    HostBackbone::Dense(st) =>
      nb_load_layer(self.store.snapshot(), layer, st.w)
    HostBackbone::GdnHybrid(_) => true
  }
}

///| Apply one layer to a single token hidden state at position `pos`.
///| `loop_idx` indexes the loop for Looped schedules (0 otherwise).
fn DecoderRunner::apply_layer(self : DecoderRunner, layer : Int, loop_idx : Int,
                              hidden : Array[Float], pos : Int) -> Array[Float]? {
  let spec = self.spec
  let snap = self.store.snapshot()
  let loops = runner_schedule_loops(spec)
  match self.backbone {
    HostBackbone::Dense(st) => {
      let slot = if loops > 1 {
        loop_idx * spec.common.layers + layer
      } else {
        layer
      }
      if slot < 0 || slot >= st.kv.length() { return None }
      let kvdim = spec.attention.n_kv * spec.attention.head_dim
      let kv = runner_kv_alloc(st.kv, slot, self.seq_cap, kvdim)
      Some(nb_layer_step(snap, st.w, hidden, pos, kv, self.seq_cap,
                         spec.attention.rope.theta))
    }
    HostBackbone::GdnHybrid(st) => {
      let kind = match spec.schedule {
        @engine.ScheduleSpec::Hybrid(h) => {
          if layer < 0 || layer >= h.layer_kinds.length() { return None }
          h.layer_kinds[layer]
        }
        _ => return None
      }
      match kind {
        @engine.LayerKind::Recurrent =>
          Some(ssm_step(snap, layer, hidden, st.stack.ssm_states[layer]))
        @engine.LayerKind::FullAttention => {
          if layer < 0 || layer >= st.stack.kv_cache.length() { return None }
          if st.stack.kv_cache[layer].length() == 0 {
            let kvdim = self.spec.attention.n_kv * self.spec.attention.head_dim
            st.stack.kv_cache[layer] = Array::make(2 * self.seq_cap * kvdim,
              (0.0 : Float))
          }
          Some(attention_step(snap, layer, hidden, pos, st.stack.kv_cache[layer],
                              self.seq_cap))
        }
      }
    }
  }
}

fn DecoderRunner::norm_hidden(self : DecoderRunner, h : Array[Float]) -> Array[Float] {
  nb_rmsnorm_vec(h, self.output_norm, self.spec.common.eps)
}

///| Prefill tokens with layer-outer traversal: each layer's weights are loaded
///| once per loop and applied to all prompt positions in causal order.
pub fn DecoderRunner::prefill(self : DecoderRunner, tokens : Array[Int]) -> Array[Float]? {
  let tlen = tokens.length()
  if tlen == 0 || self.pos != 0 || tlen > self.seq_cap { return None }
  let hs : Array[Array[Float]] = []
  for tok in tokens {
    guard self.store.read_embedding_row(tok, self.spec.common.dim,
      self.spec.common.vocab) is Some(e) else { return None }
    hs.push(e)
  }
  let loops = runner_schedule_loops(self.spec)
  let layers = self.spec.common.layers
  let norm_per_loop = runner_norm_per_loop(self.spec)
  for loop_idx in 0..<loops {
    for layer in 0..<layers {
      if !self.prepare_layer(layer) { return None }
      for p in 0..<tlen {
        guard self.apply_layer(layer, loop_idx, hs[p], p) is Some(h) else {
          return None
        }
        hs[p] = h
      }
    }
    if norm_per_loop {
      for p in 0..<tlen { hs[p] = self.norm_hidden(hs[p]) }
    }
  }
  if !norm_per_loop {
    for p in 0..<tlen { hs[p] = self.norm_hidden(hs[p]) }
  }
  self.pos = tlen
  Some(hs[tlen - 1])
}

///| Decode one token at the next position; returns normalized hidden state.
pub fn DecoderRunner::step(self : DecoderRunner, token : Int) -> Array[Float]? {
  let pos = self.pos
  if pos >= self.seq_cap { return None }
  guard self.store.read_embedding_row(token, self.spec.common.dim,
    self.spec.common.vocab) is Some(e) else { return None }
  let mut h = e
  let loops = runner_schedule_loops(self.spec)
  let layers = self.spec.common.layers
  let norm_per_loop = runner_norm_per_loop(self.spec)
  for loop_idx in 0..<loops {
    for layer in 0..<layers {
      if !self.prepare_layer(layer) { return None }
      guard self.apply_layer(layer, loop_idx, h, pos) is Some(hh) else {
        return None
      }
      h = hh
    }
    if norm_per_loop { h = self.norm_hidden(h) }
  }
  if !norm_per_loop { h = self.norm_hidden(h) }
  self.pos = pos + 1
  Some(h)
}

///| LM-head logits using the tied/untied convention from the ModelSpec.
pub fn DecoderRunner::logits(self : DecoderRunner, hidden : Array[Float]) -> Array[Float] {
  let name = if self.spec.embedding.tied_lm_head {
    "token_embd.weight"
  } else if self.store.has_tensor("lm_head.weight") {
    "lm_head.weight"
  } else {
    "output.weight"
  }
  self.store.logits_for(name, hidden, self.spec.common.dim,
    self.spec.common.vocab)
}

fn runner_topk_ids(v : Array[Float], k : Int) -> Array[Int] {
  let n = if v.length() < k { v.length() } else { k }
  let ids = Array::make(n, 0)
  let vals = Array::make(n, (-1000000000.0 : Float))
  for i in 0..<v.length() {
    let x = v[i]
    if x > vals[n - 1] {
      let mut p = n - 1
      while p > 0 && x > vals[p - 1] {
        vals[p] = vals[p - 1]
        ids[p] = ids[p - 1]
        p -= 1
      }
      vals[p] = x
      ids[p] = i
    }
  }
  ids
}

///| CLI harness for the unified Host Runner (read-only model path).
pub fn run_unified_forward(snap_path : String, tok : Int, steps : Int) -> Bool {
  println("=== MoonKUDA unified Host Runner (L42 Phase 2) ===")
  let store_opt = weight_store_new(snap_path)
  guard store_opt is Some(store) else {
    println("UNIFIED FORWARD: FAIL (cannot load snapshot)")
    return false
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      println("UNIFIED FORWARD: FAIL (spec)")
      return false
    }
  }
  println("TREE: " + @engine.spec_tree_path(spec))
  let need = steps + 2
  let seq_cap = if need < 8 { 8 } else { need }
  let runner_opt = runner_new(store, spec, seq_cap)
  guard runner_opt is Some(runner) else {
    println("UNIFIED FORWARD: FAIL (runner_new unsupported)")
    return false
  }
  let t0 = @ffi.moonku_time_ms()
  guard runner.prefill([tok]) is Some(h0) else {
    println("UNIFIED FORWARD: FAIL (prefill)")
    return false
  }
  let mut h = h0
  let generated : Array[Int] = []
  for i in 0..<steps {
    let logits = runner.logits(h)
    if logits.length() == 0 {
      println("UNIFIED FORWARD: FAIL (logits)")
      return false
    }
    let ids = runner_topk_ids(logits, 10)
    let mut ss : Float = 0.0
    for v in logits { ss = ss + v * v }
    let lrms = @math.powf(ss / Float::from_int(logits.length()), (0.5 : Float))
    let mut hs : Float = 0.0
    for v in h { hs = hs + v * v }
    let hrms = @math.powf(hs / Float::from_int(h.length()), (0.5 : Float))
    let mut finite = true
    for v in logits {
      if !v.is_finite() { finite = false }
    }
    println("STEP: pos=\{runner.pos - 1} hidden_rms=\{hrms} logits_rms=\{lrms} finite=\{finite} top10_ids=\{@debug.to_string(ids)}")
    if !finite { return false }
    let best = ids[0]
    generated.push(best)
    if i + 1 < steps {
      guard runner.step(best) is Some(hh) else {
        println("UNIFIED FORWARD: FAIL (step)")
        return false
      }
      h = hh
    }
  }
  println("UNIFIED FORWARD: tokens=\{@debug.to_string(generated)} ms=\{@ffi.moonku_time_ms() - t0}")
  true
}

fn runner_logits_maxdiff(a : Array[Float], b : Array[Float]) -> Float {
  if a.length() != b.length() || a.length() == 0 { return 1000000000.0 }
  let mut md : Float = 0.0
  for i in 0..<a.length() {
    let d = (a[i] - b[i]).abs()
    if d > md { md = d }
  }
  md
}

///| Dual-run check: new unified DecoderRunner vs the legacy host path on the
///| same snapshot/token. Prints top1 alignment and logits max diff.
pub fn run_runner_check(snap_path : String, tok : Int) -> Bool {
  println("=== MoonKUDA unified runner dual-run check ===")
  let store_opt = weight_store_new(snap_path)
  guard store_opt is Some(store) else {
    println("RUNNER CHECK: FAIL (cannot load snapshot)")
    return false
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      println("RUNNER CHECK: FAIL (spec)")
      return false
    }
  }
  let runner_opt = runner_new(store, spec, 8)
  guard runner_opt is Some(runner) else {
    println("RUNNER CHECK: FAIL (runner_new unsupported)")
    return false
  }
  let new_h = match runner.prefill([tok]) {
    Some(h) => h
    None => {
      println("RUNNER CHECK: FAIL (new prefill)")
      return false
    }
  }
  let new_logits = runner.logits(new_h)
  if new_logits.length() == 0 {
    println("RUNNER CHECK: FAIL (new logits)")
    return false
  }
  let snap = store.snapshot()
  let mut old_logits : Array[Float] = []
  let looped_dense = match spec.schedule {
    @engine.ScheduleSpec::Looped(_) =>
      match spec.ffn {
        @engine.FfnSpec::Dense(_) => true
        _ => false
      }
    _ => false
  }
  let hybrid_gdn = match spec.schedule {
    @engine.ScheduleSpec::Hybrid(_) =>
      match spec.state.kind {
        @engine.StateKind::Gdn => true
        _ => false
      }
    _ => false
  }
  if looped_dense {
    let old_runner = match nb_runner_new(snap_path, 8) {
      Some(r) => r
      None => {
        println("RUNNER CHECK: FAIL (old looped dense runner)")
        return false
      }
    }
    let old_h = match old_runner.prefill([tok]) {
      Some(h) => h
      None => {
        println("RUNNER CHECK: FAIL (old looped dense prefill)")
        return false
      }
    }
    old_logits = nb_lm_head(snap, old_h)
  } else if hybrid_gdn {
    let e = match emb_token(snap, tok) {
      Some(v) => v
      None => {
        println("RUNNER CHECK: FAIL (old hybrid GDN embedding)")
        return false
      }
    }
    let old_state = StackState::new(snap)
    let old_h = forward_token(snap, old_state, e, 0, 8)
    old_logits = full_lm_head(snap, old_h)
  } else {
    println("RUNNER CHECK: SKIP (no legacy adapter for tree=" +
            @engine.spec_tree_path(spec) + ")")
    return false
  }
  let new_top = runner_topk_ids(new_logits, 10)
  let old_top = runner_topk_ids(old_logits, 10)
  let mut top_match = new_top.length() == old_top.length()
  if top_match {
    for i in 0..<new_top.length() {
      if new_top[i] != old_top[i] { top_match = false }
    }
  }
  let md = runner_logits_maxdiff(new_logits, old_logits)
  println("ARCH: " + spec.arch_id + " new_top10=" + @debug.to_string(new_top) +
    " old_top10=" + @debug.to_string(old_top))
  println("LOGITS: n=" + new_logits.length().to_string() +
    " maxdiff=" + md.to_string() + " top10_match=" + top_match.to_string())
  let ok = top_match && md < 0.001
  println("RUNNER CHECK: " + (if ok { "PASS" } else { "FAIL" }))
  ok
}

///| Whitebox test: unified Looped schedule runner matches the legacy NbRunner
///| on the deterministic tiny fixture (prefill + token step).
test "L42 unified runner: nanbeige tiny matches legacy NbRunner" {
  let path = "tests/fixtures/nanbeige_tiny.bin"
  guard weight_store_new(path) is Some(store) else {
    assert_eq("open store", "failed")
    return
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      assert_eq("spec", "failed")
      return
    }
  }
  let new_runner = match runner_new(store, spec, 16) {
    Some(r) => r
    None => {
      assert_eq("runner_new", "failed")
      return
    }
  }
  let old_runner = match nb_runner_new(path, 16) {
    Some(r) => r
    None => {
      assert_eq("old runner", "failed")
      return
    }
  }
  let new_h = match new_runner.prefill([1, 2, 3]) {
    Some(h) => h
    None => {
      assert_eq("new prefill", "failed")
      return
    }
  }
  let old_h = match old_runner.prefill([1, 2, 3]) {
    Some(h) => h
    None => {
      assert_eq("old prefill", "failed")
      return
    }
  }
  let new_logits = new_runner.logits(new_h)
  let old_logits = nb_lm_head(store.snapshot(), old_h)
  let md = runner_logits_maxdiff(new_logits, old_logits)
  println("L42 UNIFIED TINY: maxdiff=" + md.to_string())
  assert_true(md < (0.000001 : Float))
  let new_top = runner_topk_ids(new_logits, 5)
  let old_top = runner_topk_ids(old_logits, 5)
  for i in 0..<5 { assert_eq(new_top[i], old_top[i]) }
  // Step parity at pos=3.
  let new_h2 = match new_runner.step(old_top[0]) {
    Some(h) => h
    None => {
      assert_eq("new step", "failed")
      return
    }
  }
  let old_h2 = match old_runner.step(old_top[0]) {
    Some(h) => h
    None => {
      assert_eq("old step", "failed")
      return
    }
  }
  let l2_new = new_runner.logits(new_h2)
  let l2_old = nb_lm_head(store.snapshot(), old_h2)
  assert_true(runner_logits_maxdiff(l2_new, l2_old) < (0.000001 : Float))
}
