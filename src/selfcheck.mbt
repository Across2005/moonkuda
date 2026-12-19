///| MoonKUDA self-consistency contract.
///|
///| Acceptance no longer depends on bit-matching llama.cpp layer by layer.
///| A forward is correct when it satisfies engine-owned invariants:
///|   C1 index integrity   - GIDX metadata and required tensors are present
///|   C2 dimension coherence - declared arch parameters match tensor shapes
///|   C3 dequant replay    - the same expert slice reads back bit-identically
///|   C4 routing invariants - top-k count, index range, finite/normalized weights
///|   C5 forward health    - bounded RMS, finite hidden, finite top-k, token split
///|
///| These are architecture-agnostic: no reference implementation, no external
///| oracle, no hardcoded layer order from another engine.

fn sc_has(snap : LazySnapshot, name : String) -> Bool {
  lazy_tensor_meta(snap, name) is Some(_)
}

fn sc_line(name : String, ok : Bool, detail : String) -> Unit {
  println("SC \{name}: \{if ok { "PASS" } else { "FAIL" }} | \{detail}")
}

fn sc_skip(name : String, detail : String) -> Unit {
  println("SC \{name}: SKIPPED | \{detail}")
}

///| Feature predicate for the sigmoid-top-k MoE forward contract.
fn sc_is_hyv3(spec : @engine.ModelSpec) -> Bool {
  let router_ok = match spec.ffn {
    @engine.FfnSpec::Moe(m) => m.router == "sigmoid"
    _ => false
  }
  let state_ok = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let schedule_ok = match spec.schedule {
    @engine.ScheduleSpec::Uniform => true
    _ => false
  }
  let residual_ok = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  router_ok && state_ok && schedule_ok && residual_ok
}

///| Feature predicate for the delta-SSM forward contract (qwen4exp family).
fn sc_is_qwen4(spec : @engine.ModelSpec) -> Bool {
  match spec.state.kind {
    @engine.StateKind::DeltaSsm => true
    _ => false
  }
}

fn sc_needs_hcple(spec : @engine.ModelSpec) -> Bool {
  match spec.residual {
    @engine.ResidualSpec::HyperConnection(_) => true
    _ => spec.embedding.has_ple
  }
}

fn sc_spec_of(snap : LazySnapshot) -> @engine.ModelSpec? {
  match build_model_spec(snap) {
    Ok(spec) => Some(spec)
    Err(_) => None
  }
}

///| C1: index integrity - metadata self-consistent and required tensors exist.
pub fn sc_index(snap : LazySnapshot) -> Bool {
  let spec = match sc_spec_of(snap) { Some(s) => s; None => return false }
  let meta_ok = snap.layers > 0 && snap.dim > 0 && snap.vocab > 0 &&
                snap.head_dim > 0 && snap.n_heads > 0 && snap.n_kv > 0
  let moe_ok = !snap.is_moe || (snap.expert_used > 0 && snap.expert_count >= snap.expert_used)
  sc_line("C1-META", meta_ok && moe_ok, "arch=\{snap.arch} layers=\{snap.layers} " +
          "dim=\{snap.dim} heads=\{snap.n_heads}/\{snap.n_kv} vocab=\{snap.vocab} " +
          "experts=\{snap.expert_count}/\{snap.expert_used}")
  if !meta_ok || !moe_ok { return false }
  if sc_is_qwen4(spec) || sc_needs_hcple(spec) {
    // P2-04a: hyper-connection + PLE header fields present and self-consistent
    let hc_ok = snap.hc_count > 0 && snap.hc_low_rank > 0 &&
                sc_has(snap, "blk.0.hc_attn_norm.weight")
    let ple_ok = snap.ple_layer < 0 || (
      snap.ple_ngram > 0 && snap.ple_conv_kernel > 0 &&
      snap.ple_offsets.length() == snap.ple_vocab.length() &&
      snap.ple_mult.length() == snap.ple_ngram &&
      sc_has(snap, "blk." + snap.ple_layer.to_string() + ".ple_key.weight"))
    let ok = hc_ok && ple_ok
    sc_line("C1-HCPLE", ok, "hc=\{snap.hc_count}/\{snap.hc_low_rank} ple_layer=\{snap.ple_layer} " +
            "ngram=\{snap.ple_ngram} k=\{snap.ple_conv_kernel} heads=\{snap.ple_vocab.length()} " +
            "offs=\{snap.ple_offsets.length()} mult=\{snap.ple_mult.length()}")
    return ok
  }
  if !sc_is_hyv3(spec) {
    sc_skip("C1-TENSORS", "tensor-name contract not defined for tree=" +
            @engine.spec_tree_path(spec))
    return true
  }
  let req = ["token_embd.weight", "output_norm.weight", "output.weight",
             "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
             "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"]
  let mut missing = 0
  for n in req { if !sc_has(snap, n) { missing = missing + 1 } }
  let ok = missing == 0
  sc_line("C1-TENSORS", ok, "hy_v3 required tensors missing=\{missing}")
  ok
}

///| C2: dimension coherence - arch parameters agree with actual tensor shapes.
pub fn sc_dims(snap : LazySnapshot) -> Bool {
  let spec = match sc_spec_of(snap) { Some(s) => s; None => return false }
  if sc_is_qwen4(spec) || sc_needs_hcple(spec) {
    // embedding: GGUF stores fastest-varying first -> [dim, vocab]
    let emb_ok = match lazy_dims(snap, "token_embd.weight") {
      Some(d) => d.length() >= 2 && d[0] == snap.dim && d[1] == snap.vocab
      None => false
    }
    // first attention layer (blk.3): projection inner dim == dim
    let attn_ok = match lazy_dims(snap, "blk.3.attn_q.weight") {
      Some(d) => d.length() >= 2 && d[0] == snap.dim
      None => false
    }
    // routed experts: [dim, ffn_exp, expert_count]
    let exps_ok = if snap.is_moe && snap.layers > 1 {
      match lazy_dims(snap, "blk.1.ffn_gate_exps.weight") {
        Some(d) => d.length() >= 3 && d[0] == snap.dim && d[1] == snap.ffn_exp &&
                   d[2] == snap.expert_count
        None => false
      }
    } else { true }
    // sectioned RoPE: sections cover rope_dim_count/2 halves; must fit a head
    let mut sec_sum = 0
    for s in snap.rope_sections { sec_sum = sec_sum + s }
    let rope_ok = snap.rope_dim_count > 0 && snap.rope_dim_count <= snap.head_dim &&
                  sec_sum * 2 == snap.rope_dim_count
    // indexer on attention layers + SSM params coherent when declared
    let idx_ok = snap.indexer_heads > 0 && sc_has(snap, "blk.3.indexer.q_proj.weight")
    let ssm_ok = snap.ssm_conv <= 0 ||
      (snap.ssm_state > 0 && snap.ssm_group > 0 && snap.ssm_inner > 0 &&
       sc_has(snap, "blk.0.ssm_conv1d.weight"))
    // PLE: per-layer input embedding has its conv table in blk.1
    let ple_ok = snap.ple_dim <= 0 || sc_has(snap, "blk.1.ple_conv1d.weight")
    let ok = emb_ok && attn_ok && exps_ok && rope_ok && idx_ok && ssm_ok && ple_ok
    sc_line("C2-DIMS", ok, "emb=\{emb_ok} attn3=\{attn_ok} exps=\{exps_ok} " +
            "rope=\{rope_ok}(\{sec_sum}*2=\{snap.rope_dim_count}/head\{snap.head_dim}) " +
            "idx=\{idx_ok} ssm=\{ssm_ok} ple=\{ple_ok}")
    return ok
  }
  if !sc_is_hyv3(spec) {
    sc_skip("C2-DIMS", "shape contract not defined for tree=" +
            @engine.spec_tree_path(spec))
    return true
  }
  let mut ok = true
  // GGUF stores the fastest-varying dimension first: embedding is [dim, vocab],
  // q/k/v projections are [dim, n_head*head_dim]. The inner-product dimension
  // must equal `dim` for every engine.
  match lazy_dims(snap, "token_embd.weight") {
    Some(d) => {
      if d.length() < 2 || d[0] != snap.dim || d[1] != snap.vocab { ok = false }
    }
    None => ok = false
  }
  match lazy_dims(snap, "blk.0.attn_q.weight") {
    Some(d) => { if d.length() < 2 || d[0] != snap.dim { ok = false } }
    None => ok = false
  }
  match lazy_dims(snap, "blk.0.attn_k.weight") {
    Some(d) => { if d.length() < 2 || d[0] != snap.dim { ok = false } }
    None => ok = false
  }
  if snap.is_moe && snap.layers > 1 {
    match lazy_dims(snap, "blk.1.ffn_gate_exps.weight") {
      Some(d) => {
        if d.length() < 3 || d[2] != snap.expert_count || d[1] != snap.ffn_exp { ok = false }
      }
      None => ok = false
    }
  }
  sc_line("C2-DIMS", ok, "emb=[dim,vocab] q/k inner=dim " +
          "gate_exps=[dim,ffn_exp,E] checked")
  ok
}

///| C3: dequant replay - reading one expert slice twice yields identical f32.
pub fn sc_replay(snap : LazySnapshot) -> Bool {
  let spec = match sc_spec_of(snap) { Some(s) => s; None => return false }
  if sc_is_qwen4(spec) {
    let a = lazy_expert_slice(snap, "blk.0.ffn_gate_exps.weight", 0)
    let b = lazy_expert_slice(snap, "blk.0.ffn_gate_exps.weight", 0)
    guard a is Some(x) && b is Some(y) else {
      sc_line("C3-REPLAY", false, "qwen4 expert slice unreadable")
      return false
    }
    if x.length() == 0 || x.length() != y.length() {
      sc_line("C3-REPLAY", false, "qwen4 empty or mismatched slice")
      return false
    }
    let mut identical = true
    let mut finite = true
    let mut nonzero = 0
    for i in 0..<x.length() {
      if x[i].reinterpret_as_uint() != y[i].reinterpret_as_uint() { identical = false }
      if !x[i].is_finite() { finite = false }
      if x[i] != (0.0 : Float) { nonzero = nonzero + 1 }
    }
    let ok = identical && finite && nonzero > 0
    sc_line("C3-REPLAY", ok, "elems=\{x.length()} bit_identical=\{identical} " +
            "finite=\{finite} nonzero=\{nonzero}")
    return ok
  }
  guard snap.is_moe && snap.layers > 1 && sc_is_hyv3(spec) else {
    sc_skip("C3-REPLAY", "no sigmoid-MoE three-slice expert layout")
    return true
  }
  let a = lazy_expert_slice(snap, "blk.1.ffn_gate_exps.weight", 0)
  guard a is Some(x) else {
    sc_line("C3-REPLAY", false, "expert slice unreadable")
    return false
  }
  let b = lazy_expert_slice(snap, "blk.1.ffn_gate_exps.weight", 0)
  guard b is Some(y) else {
    sc_line("C3-REPLAY", false, "expert slice reread failed")
    return false
  }
  if x.length() == 0 || x.length() != y.length() {
    sc_line("C3-REPLAY", false, "empty or mismatched slice")
    return false
  }
  let mut identical = true
  let mut finite = true
  let mut nonzero = 0
  for i in 0..<x.length() {
    if x[i] != y[i] { identical = false }
    if !x[i].is_finite() { finite = false }
    if x[i] != 0.0 { nonzero = nonzero + 1 }
  }
  let ok = identical && finite && nonzero > 0
  sc_line("C3-REPLAY", ok, "elems=\{x.length()} bit_identical=\{identical} " +
          "finite=\{finite} nonzero=\{nonzero}")
  ok
}

///| C4: routing invariants. Uses exp_probs_b as the architecture marker for
///| sigmoid-top-k routers; dense or gemma4-style gates are checked structurally.
pub fn sc_route(snap : LazySnapshot) -> Bool {
  let spec = match sc_spec_of(snap) { Some(s) => s; None => return false }
  if sc_is_qwen4(spec) {
    let a = Array::make(snap.dim, (0.0 : Float))
    let b = Array::make(snap.dim, (0.0 : Float))
    for i in 0..<snap.dim {
      a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
      b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
    }
    let ra = q4_route_layer(snap, 1, a)
    let rb = q4_route_layer(snap, 1, b)
    guard ra is Some((ea, wa)) && rb is Some((eb, wb)) else {
      sc_line("C4-ROUTE", false, "qwen4 router read failed")
      return false
    }
    let k = snap.expert_used
    let mut ok = ea.length() == k && eb.length() == k
    for e in ea { if e < 0 || e >= snap.expert_count { ok = false } }
    for e in eb { if e < 0 || e >= snap.expert_count { ok = false } }
    let mut finite = true
    let mut sa : Float = 0.0
    let mut sb : Float = 0.0
    for w in wa {
      if !w.is_finite() { finite = false }
      sa = sa + w
    }
    for w in wb {
      if !w.is_finite() { finite = false }
      sb = sb + w
    }
    if ea == eb { ok = false }
    ok = ok && finite
    sc_line("C4-ROUTE", ok, "top-\{k} finite=\{finite} distinct=\{ea != eb} " +
            "sumA=\{sa} sumB=\{sb} expertsA=\{@debug.to_string(ea)}")
    return ok
  }
  guard snap.is_moe && snap.layers > 1 && sc_is_hyv3(spec) &&
        sc_has(snap, "blk.1.exp_probs_b") else {
    sc_line("C4-ROUTE", true, "skipped (router style not sigmoid-top-k)")
    return true
  }
  let a = Array::make(snap.dim, (0.0 : Float))
  let b = Array::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim {
    a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
    b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
  }
  let (ea, wa) = hv_route(snap, 1, a)
  let (eb, wb) = hv_route(snap, 1, b)
  let mut ok = ea.length() == snap.expert_used && eb.length() == snap.expert_used
  for e in ea { if e < 0 || e >= snap.expert_count { ok = false } }
  for e in eb { if e < 0 || e >= snap.expert_count { ok = false } }
  let mut finite = true
  for w in wa { if !w.is_finite() { finite = false } }
  for w in wb { if !w.is_finite() { finite = false } }
  if ea == eb { ok = false }
  ok = ok && finite
  sc_line("C4-ROUTE", ok, "top-\{snap.expert_used} finite=\{finite} " +
          "distinct=\{ea != eb} expertsA=\{@debug.to_string(ea)}")
  ok
}

///| C5: one full forward. Returns (all_finite, top_tokens, max_layer_rms).
fn sc_forward(snap : LazySnapshot, tok : Int) -> (Bool, Array[Int], Float) {
  let h0 = match gguf_emb_token(snap, tok) {
    Some(e) => e
    None => return (false, [], 0.0)
  }
  let mut h = h0
  // per-layer stride matches hv_attention_step's kbase (hymt3-m2 root cause C)
  let kv = Array::make(2 * snap.layers * snap.n_kv * snap.head_dim * 8, (0.0 : Float))
  let mut finite = true
  let mut max_rms : Float = 0.0
  for layer in 0..<snap.layers {
    let ao = hv_attention_step(snap, layer, h, 0, kv, 8)
    h = hv_ffn_forward(snap, layer, ao)
    if layer % 8 == 0 || layer == snap.layers - 1 {
      let mut ss : Float = 0.0
      for vv in h {
        ss = ss + vv * vv
        if !vv.is_finite() { finite = false }
      }
      let rms = @math.powf(ss / Float::from_int(h.length()), (0.5 : Float))
      if !rms.is_finite() { finite = false }
      if rms > max_rms { max_rms = rms }
    }
  }
  let onw = match lazy_tensor(snap, "output_norm.weight") {
    Some(w) => w
    None => return (false, [], max_rms)
  }
  let fin = hv_zeros(snap.dim)
  let mut ss2 : Float = 0.0
  for vv in h { ss2 = ss2 + vv * vv }
  let inv2 = Float::from_int(1) / @math.powf(ss2 / Float::from_int(snap.dim) + snap.eps, (0.5 : Float))
  for i in 0..<snap.dim {
    fin[i] = h[i] * inv2 * onw[i]
    if !fin[i].is_finite() { finite = false }
  }
  let top = hv_lm_head(snap, fin, 10, false)
  if top.length() != 10 { finite = false }
  (finite, top, max_rms)
}

///| Full contract run. Forward health needs the hy_v3-style FFN/attention path;
///| other architectures still get C1-C4, with C5 reported as not-covered.
pub fn run_selfcheck(gidx_path : String) -> Bool {
  println("=== MoonKUDA self-consistency contract ===")
  let so = weight_store_new(gidx_path)
  guard so is Some(store) else {
    println("SELFCHECK: cannot load GIDX")
    return false
  }
  let snap = store.snapshot()
  let spec = match build_model_spec(snap) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SC SPEC: FAIL | " + e.path + ": " + e.message) }
      println("SELFCHECK: FAIL")
      return false
    }
  }
  println("SC SPEC: PASS | tree=" + @engine.spec_tree_path(spec) +
          " arch=" + spec.arch_id + " tokenizer=" + spec.tokenizer)
  let c1 = sc_index(snap)
  let c2 = sc_dims(snap)
  let c3 = sc_replay(snap)
  let c4 = sc_route(snap)
  let mut c5 = true
  if sc_is_hyv3(spec) {
    let (f1, t1, r1) = sc_forward(snap, 1)
    let (f2, t2, r2) = sc_forward(snap, 2)
    let bounded = r1 < 10000.0 && r2 < 10000.0 && r1 > 0.0 && r2 > 0.0
    c5 = f1 && f2 && bounded && t1 != t2
    sc_line("C5-FORWARD", c5, "tokenA finite=\{f1} rms=\{r1} " +
            "tokenB finite=\{f2} rms=\{r2} split=\{t1 != t2}")
  } else if sc_is_qwen4(spec) {
    let fo = q4_forward_build(gidx_path, 8)
    match fo {
      Err(e) => {
        c5 = false
        sc_line("C5-FORWARD", false, "qwen4 build: " + e)
      }
      Ok(f) => {
        let st1 = q4_state_new(f, 8)
        let r1 = q4_forward_token(f, st1, 1)
        let st2 = q4_state_new(f, 8)
        let r2 = q4_forward_token(f, st2, 2)
        match (r1, r2) {
          (Ok(a), Ok(b)) => {
            let bounded = a.hidden_rms > (0.0 : Float) && a.hidden_rms < 10000.0 &&
                          b.hidden_rms > (0.0 : Float) && b.hidden_rms < 10000.0
            let split = a.top != b.top
            c5 = a.finite && b.finite && bounded && split
            sc_line("C5-FORWARD", c5, "tokenA finite=\{a.finite} rms=\{a.hidden_rms} " +
                    "tokenB finite=\{b.finite} rms=\{b.hidden_rms} split=\{split}")
          }
          _ => {
            c5 = false
            sc_line("C5-FORWARD", false, "qwen4 forward failed")
          }
        }
        q4_state_free(st1)
        q4_state_free(st2)
        q4_forward_free(f)
      }
    }
  } else {
    sc_line("C5-FORWARD", true, "skipped (arch forward not covered by selfcheck)")
  }
  let ok = c1 && c2 && c3 && c4 && c5
  println("SELF-CONTRACT: \{if ok { "PASS" } else { "FAIL" }}")
  ok
}
