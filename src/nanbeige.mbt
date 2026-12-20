///| Nanbeige (Looped Transformer) full forward on MKW1 v2 snapshots.
///| Architecture: pre-norm dense causal GQA attention + SwiGLU MLP, physical
///| layers reused for `num_loops` passes with an independent KV cache per
///| (loop, physical layer), and the shared output RMSNorm applied after every
///| loop (skip_loop_final_norm=false).
///| Reference: models/candidates/Nanbeige4.3-3B/modeling_nanbeige.py.

///| Looped-Transformer config resolved from the snapshot model key.
pub struct NbConfig {
  num_loops : Int
  rope_theta : Float
  skip_final_norm : Bool
}

///| Resolve Nanbeige looped-forward config from the declarative ModelSpec
///| (sidecar metadata when present, legacy resolver otherwise). No model-key
///| prefix checks remain in the runtime path.
pub fn nb_config_for(snap : LazySnapshot) -> NbConfig? {
  guard build_model_spec(snap) is Ok(spec) else { return None }
  let dense_ffn = match spec.ffn {
    @engine.FfnSpec::Dense(_) => true
    _ => false
  }
  if !dense_ffn { return None }
  match spec.schedule {
    @engine.ScheduleSpec::Looped(l) =>
      Some({
        num_loops: l.loops,
        rope_theta: spec.attention.rope.theta,
        skip_final_norm: !l.norm_per_loop,
      })
    _ => None
  }
}

///| Reusable F32 buffers for one physical layer (about 573 MB at 3B dims).
///| Reusing them across layers and loops keeps heap use flat and avoids
///| reallocating 16+ GB of weight buffers per token.
struct NbLayerWeights {
  attn_norm : FixedArray[Float]
  q : FixedArray[Float]
  k : FixedArray[Float]
  v : FixedArray[Float]
  o : FixedArray[Float]
  post_norm : FixedArray[Float]
  gate : FixedArray[Float]
  up : FixedArray[Float]
  down : FixedArray[Float]
}

fn nb_alloc_layer(snap : LazySnapshot) -> NbLayerWeights {
  let dim = snap.dim
  let ffn = snap.ffn
  let qdim = snap.n_heads * snap.head_dim
  let kvdim = snap.n_kv * snap.head_dim
  {
    attn_norm: FixedArray::make(dim, (0.0 : Float)),
    q: FixedArray::make(dim * qdim, (0.0 : Float)),
    k: FixedArray::make(dim * kvdim, (0.0 : Float)),
    v: FixedArray::make(dim * kvdim, (0.0 : Float)),
    o: FixedArray::make(qdim * dim, (0.0 : Float)),
    post_norm: FixedArray::make(dim, (0.0 : Float)),
    gate: FixedArray::make(dim * ffn, (0.0 : Float)),
    up: FixedArray::make(dim * ffn, (0.0 : Float)),
    down: FixedArray::make(ffn * dim, (0.0 : Float)),
  }
}

///| Read an MKW1 f32 tensor payload into an existing buffer.
fn nb_read_into(snap : LazySnapshot, name : String, buf : FixedArray[Float]) -> Bool {
  match lazy_tensor_meta(snap, name) {
    Some(t) => {
      if t.n_elems != buf.length() { return false }
      let p = lw_path_bytes(snap.path)
      let got = if snap.is_direct {
        @ffi.moonku_gguf_dequant(p, snap.path.length(), t.data_off, t.gg_type,
                                 buf, t.n_elems)
      } else {
        @ffi.moonku_read_f32_at(p, snap.path.length(), t.data_off, buf, t.n_elems)
      }
      got == t.n_elems
    }
    None => false
  }
}

fn nb_load_layer(snap : LazySnapshot, layer : Int, w : NbLayerWeights) -> Bool {
  let pre = "blk." + layer.to_string() + "."
  if !nb_read_into(snap, pre + "attn_norm.weight", w.attn_norm) { return false }
  if !nb_read_into(snap, pre + "attn_q.weight", w.q) { return false }
  if !nb_read_into(snap, pre + "attn_k.weight", w.k) { return false }
  if !nb_read_into(snap, pre + "attn_v.weight", w.v) { return false }
  if !nb_read_into(snap, pre + "attn_output.weight", w.o) { return false }
  if !nb_read_into(snap, pre + "post_attention_norm.weight", w.post_norm) {
    return false
  }
  if !nb_read_into(snap, pre + "ffn_gate.weight", w.gate) { return false }
  if !nb_read_into(snap, pre + "ffn_up.weight", w.up) { return false }
  if !nb_read_into(snap, pre + "ffn_down.weight", w.down) { return false }
  true
}

///| Full-head NeoX RoPE: inv_freq[p] = theta^(-2p/head_dim), p in 0..<half.
fn nb_rope(v : Array[Float], pos : Int, head_dim : Int, n_heads : Int,
           theta : Float) -> Unit {
  let half = head_dim / 2
  let theta_scale = @math.powf(theta, -2.0 / Float::from_int(head_dim))
  for hi in 0..<n_heads {
    let mut theta_p = Float::from_int(pos)
    for p in 0..<half {
      let c = @math.cosf(theta_p)
      let s = @math.sinf(theta_p)
      let i0 = hi * head_dim + p
      let i1 = i0 + half
      let x0 = v[i0]
      let x1 = v[i1]
      v[i0] = x0 * c - x1 * s
      v[i1] = x0 * s + x1 * c
      theta_p = theta_p * theta_scale
    }
  }
}

fn nb_rmsnorm_vec(x : Array[Float], w : FixedArray[Float], eps : Float) -> Array[Float] {
  let out = Array::make(x.length(), (0.0 : Float))
  rmsnorm2(x, w, out, eps)
  out
}

///| One physical Nanbeige decoder layer for one token at `pos`.
fn nb_layer_step(
  snap : LazySnapshot,
  w : NbLayerWeights,
  hidden : Array[Float],
  pos : Int,
  kv : Array[Float], // [2, seq_cap, n_kv, head_dim]
  seq_cap : Int,
  rope_theta : Float,
) -> Array[Float] {
  let dim = snap.dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let qdim = nh * hd
  let kvdim = nkv * hd

  // input_layernorm -> attention
  let x = Array::make(dim, (0.0 : Float))
  rmsnorm2(hidden, w.attn_norm, x, snap.eps)
  let q = Array::make(qdim, (0.0 : Float))
  let k = Array::make(kvdim, (0.0 : Float))
  let v = Array::make(kvdim, (0.0 : Float))
  gemv_io2(w.q, x, q, dim, qdim)
  gemv_io2(w.k, x, k, dim, kvdim)
  gemv_io2(w.v, x, v, dim, kvdim)

  // RoPE on full head_dim for Q and K (before caching).
  nb_rope(q, pos, hd, nh, rope_theta)
  nb_rope(k, pos, hd, nkv, rope_theta)

  // Append current K,V at `pos`.
  let kbase = 0
  let vbase = seq_cap * kvdim
  for d in 0..<kvdim { kv[kbase + pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kv[vbase + pos * kvdim + d] = v[d] }

  // Causal causal-attention over positions 0..=pos with GQA repeat.
  let scale = Float::from_int(1) /
    @math.powf(Float::from_int(hd), (0.5 : Float))
  let attn = Array::make(qdim, (0.0 : Float))
  let group = nh / nkv
  for hi in 0..<nh {
    let kh = hi / group
    let qb = hi * hd
    let scores = Array::make(pos + 1, (0.0 : Float))
    let mut mx : Float = -1000000000.0
    for t in 0..<=pos {
      let kb = kbase + t * kvdim + kh * hd
      let mut sc : Float = 0.0
      for d in 0..<hd { sc = sc + q[qb + d] * kv[kb + d] }
      sc = sc * scale
      scores[t] = sc
      if sc > mx { mx = sc }
    }
    let mut den : Float = 0.0
    for t in 0..<=pos {
      let e = @math.expf(scores[t] - mx)
      scores[t] = e
      den = den + e
    }
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..<=pos {
        acc = acc + scores[t] * kv[vbase + t * kvdim + kh * hd + d]
      }
      attn[qb + d] = acc / den
    }
  }

  // o_proj then residual add.
  let proj = Array::make(dim, (0.0 : Float))
  gemv_io2(w.o, attn, proj, qdim, dim)
  let res = Array::make(dim, (0.0 : Float))
  for i in 0..<dim { res[i] = hidden[i] + proj[i] }

  // post_attention_layernorm -> SwiGLU MLP -> residual add.
  let hn = Array::make(dim, (0.0 : Float))
  rmsnorm2(res, w.post_norm, hn, snap.eps)
  let g = Array::make(snap.ffn, (0.0 : Float))
  let u = Array::make(snap.ffn, (0.0 : Float))
  gemv_io2(w.gate, hn, g, dim, snap.ffn)
  gemv_io2(w.up, hn, u, dim, snap.ffn)
  for i in 0..<snap.ffn {
    let gv = g[i]
    g[i] = gv * sigmoidf(gv) * u[i]
  }
  let fo = Array::make(dim, (0.0 : Float))
  gemv_io2(w.down, g, fo, snap.ffn, dim)
  let out = Array::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = res[i] + fo[i] }
  out
}

fn nb_tensor_vocab(snap : LazySnapshot, name : String) -> Int {
  match lazy_dims(snap, name) {
    Some(d) => if d.length() >= 2 { d[1] } else { 0 }
    None => 0
  }
}

///| Read one token row from token_embd ([vocab, dim] row-major f32 payload).
pub fn nb_emb_token(snap : LazySnapshot, tok : Int) -> Array[Float]? {
  if snap.is_direct { return gguf_emb_token(snap, tok) }
  match lazy_tensor_meta(snap, "token_embd.weight") {
    Some(t) => {
      let vocab = nb_tensor_vocab(snap, "token_embd.weight")
      if tok < 0 || tok >= vocab { return None }
      let out = Array::make(snap.dim, (0.0 : Float))
      let buf = FixedArray::make(snap.dim, (0.0 : Float))
      let p = lw_path_bytes(snap.path)
      let off = t.data_off + tok.to_int64() * snap.dim.to_int64() * 4L
      if @ffi.moonku_read_f32_at(p, snap.path.length(), off, buf, snap.dim) !=
        snap.dim {
        return None
      }
      for i in 0..<snap.dim { out[i] = buf[i] }
      Some(out)
    }
    None => None
  }
}

///| LM head logits over the separate lm_head.weight tensor (tie_word_embeddings=False).
pub fn nb_lm_head(snap : LazySnapshot, hidden : Array[Float]) -> Array[Float] {
  let t = match lazy_tensor_meta(snap, "lm_head.weight") {
    Some(t) => t
    None => return []
  }
  let vocab = if t.dims.length() >= 2 { t.dims[1] } else { 0 }
  if vocab <= 0 { return [] }
  let logits = Array::make(vocab, (0.0 : Float))
  let hbuf = FixedArray::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim { hbuf[i] = hidden[i] }
  let p = lw_path_bytes(snap.path)
  let chunk = 8192
  let mut start = 0
  while start < vocab {
    let end = if chunk < vocab - start { start + chunk } else { vocab }
    let obuf = FixedArray::make(end - start, (0.0 : Float))
    let got = if snap.is_direct {
      @ffi.moonku_gguf_lm_head(p, snap.path.length(), t.data_off, t.gg_type,
                               vocab, hbuf, snap.dim, start, end, obuf)
    } else {
      @ffi.moonku_emb_dot(p, snap.path.length(), t.data_off, vocab,
                          hbuf, snap.dim, start, end, obuf)
    }
    if got != end - start { return [] }
    for v in start..<end { logits[v] = obuf[v - start] }
    start = end
  }
  logits
}

///| Looped forward runner owning the reusable layer buffers and per-(loop, layer)
///| KV caches. `kv_len` is the number of positions already cached.
pub struct NbRunner {
  snap : LazySnapshot
  cfg : NbConfig
  output_norm : FixedArray[Float]
  w : NbLayerWeights
  kv : Array[Array[Float]]
  seq_cap : Int
  mut kv_len : Int
}

///| Build a Nanbeige runner from an MKW1 v2 snapshot. Returns None when the
///| snapshot is not a Nanbeige model or is missing required tensors.
pub fn nb_runner_new(snap_path : String, seq_cap : Int) -> NbRunner? {
  if seq_cap <= 0 { return None }
  guard load_full_snapshot(snap_path) is Some(snap) else { return None }
  guard nb_config_for(snap) is Some(cfg) else { return None }
  if snap.dim <= 0 || snap.layers <= 0 || snap.n_heads <= 0 || snap.n_kv <= 0 ||
    snap.head_dim <= 0 {
    return None
  }
  let output_norm = FixedArray::make(snap.dim, (0.0 : Float))
  if !nb_read_into(snap, "output_norm.weight", output_norm) { return None }
  let w = nb_alloc_layer(snap)
  let total = cfg.num_loops * snap.layers
  let kv : Array[Array[Float]] = []
  for _ in 0..<total { kv.push([]) }
  Some({ snap, cfg, output_norm, w, kv, seq_cap, kv_len: 0 })
}

fn NbRunner::kv_for(self : NbRunner, idx : Int) -> Array[Float] {
  if self.kv[idx].length() == 0 {
    let kvdim = self.snap.n_kv * self.snap.head_dim
    self.kv[idx] = Array::make(2 * self.seq_cap * kvdim, (0.0 : Float))
  }
  self.kv[idx]
}

///| Prefill a prompt. Each layer's weights are loaded once and applied to all
///| prompt positions in causal order, so weights are read once per (loop, layer)
///| for the whole prompt. Returns the final normalized hidden of the last token.
pub fn NbRunner::prefill(self : NbRunner, tokens : Array[Int]) -> Array[Float]? {
  if tokens.length() == 0 || tokens.length() > self.seq_cap { return None }
  let hs : Array[Array[Float]] = []
  for tok in tokens {
    guard nb_emb_token(self.snap, tok) is Some(e) else { return None }
    hs.push(e)
  }
  let tlen = tokens.length()
  for loop_idx in 0..<self.cfg.num_loops {
    for layer in 0..<self.snap.layers {
      if !nb_load_layer(self.snap, layer, self.w) { return None }
      let idx = loop_idx * self.snap.layers + layer
      let kv = self.kv_for(idx)
      for p in 0..<tlen {
        hs[p] = nb_layer_step(self.snap, self.w, hs[p], p, kv,
                              self.seq_cap, self.cfg.rope_theta)
      }
    }
    if !self.cfg.skip_final_norm {
      for p in 0..<tlen {
        hs[p] = nb_rmsnorm_vec(hs[p], self.output_norm, self.snap.eps)
      }
    }
  }
  self.kv_len = tlen
  Some(hs[tlen - 1])
}

///| Decode one token at the next position; returns its final hidden state.
pub fn NbRunner::step(self : NbRunner, token : Int) -> Array[Float]? {
  let pos = self.kv_len
  if pos >= self.seq_cap { return None }
  guard nb_emb_token(self.snap, token) is Some(e) else { return None }
  let mut h = e
  for loop_idx in 0..<self.cfg.num_loops {
    for layer in 0..<self.snap.layers {
      if !nb_load_layer(self.snap, layer, self.w) { return None }
      let idx = loop_idx * self.snap.layers + layer
      let kv = self.kv_for(idx)
      h = nb_layer_step(self.snap, self.w, h, pos, kv,
                        self.seq_cap, self.cfg.rope_theta)
    }
    if !self.cfg.skip_final_norm {
      h = nb_rmsnorm_vec(h, self.output_norm, self.snap.eps)
    }
  }
  self.kv_len = pos + 1
  Some(h)
}

fn nb_top_k(v : Array[Float], k : Int) -> (Array[Int], Array[Float]) {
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
  (ids, vals)
}

fn nb_rms(v : Array[Float]) -> Float {
  let mut ss : Float = 0.0
  for x in v { ss = ss + x * x }
  if v.length() == 0 { return 0.0 }
  @math.powf(ss / Float::from_int(v.length()), (0.5 : Float))
}

pub fn nanbeige_snapshot_supported(path : String) -> Bool {
  match load_full_snapshot(path) {
    Some(snap) => match nb_config_for(snap) {
      Some(_) => true
      None => false
    }
    None => false
  }
}

///| CLI harness: prefill `tok`, then greedily generate `steps` tokens, printing
///| top-10 logits diagnostics per step.
pub fn run_nanbeige_forward(snap_path : String, prompt : Array[Int], steps : Int) -> Bool {
  println("=== MoonKUDA Nanbeige looped forward (real weights) ===")
  let need = prompt.length() + steps + 2
  let seq_cap = if need < 8 { 8 } else { need }
  let runner_opt = nb_runner_new(snap_path, seq_cap)
  guard runner_opt is Some(runner) else {
    println("NANBEIGE FORWARD: FAIL (cannot load snapshot)")
    return false
  }
  let snap = runner.snap
  println("SNAPSHOT: key=\{snap.model_key} tensors=\{snap.tensors.length()} layers=\{snap.layers} loops=\{runner.cfg.num_loops} dim=\{snap.dim} ffn=\{snap.ffn} heads=\{snap.n_heads}/\{snap.n_kv} hd=\{snap.head_dim} eps=\{snap.eps} rope_theta=\{runner.cfg.rope_theta}")
  let t0 = @ffi.moonku_time_ms()
  println("PROMPT: tokens=\{@debug.to_string(prompt)}")
  guard runner.prefill(prompt) is Some(h0) else {
    println("NANBEIGE FORWARD: FAIL (prefill)")
    return false
  }
  let mut h = h0
  let generated : Array[Int] = []
  for step in 0..<steps {
    let t_step = @ffi.moonku_time_ms()
    let logits = nb_lm_head(snap, h)
    if logits.length() == 0 {
      println("NANBEIGE FORWARD: FAIL (lm_head)")
      return false
    }
    let mut finite = true
    for v in logits {
      if !v.is_finite() { finite = false }
    }
    let (ids, vals) = nb_top_k(logits, 10)
    println("STEP: pos=\{runner.kv_len - 1} hidden_rms=\{nb_rms(h)} logits_rms=\{nb_rms(logits)} finite=\{finite} top10_ids=\{@debug.to_string(ids)} top10_vals=\{@debug.to_string(vals)} ms=\{@ffi.moonku_time_ms() - t_step}")
    if !finite { return false }
    let best = ids[0]
    generated.push(best)
    if step + 1 < steps {
      guard runner.step(best) is Some(hh) else {
        println("NANBEIGE FORWARD: FAIL (step)")
        return false
      }
      h = hh
    }
  }
  println("NANBEIGE FORWARD: tokens=\{@debug.to_string(generated)} ms=\{@ffi.moonku_time_ms() - t0}")
  true
}

///| Text-prompt harness: encode with an MKT1 tokenizer, prefill, then greedily
///| generate 4 tokens using the separate lm_head.
pub fn run_nanbeige_text(snap_path : String, tk_path : String, text : String) -> Bool {
  println("=== MoonKUDA Nanbeige full layer stack (text prompt) ===")
  let tk = load_tokenizer(tk_path, 400000000)
  println("TOKENIZER: kind=\{tokenizer_kind_name(tk.kind)} \{tk.note} ok=\{tk.ok}")
  if !tk.ok { return false }
  let prompt = encode(tk, text)
  println("PROMPT: text=\{text} tokens=\{@debug.to_string(prompt)}")
  if prompt.length() == 0 { return false }
  let seq_cap = prompt.length() + 8
  let runner_opt = nb_runner_new(snap_path, seq_cap)
  guard runner_opt is Some(runner) else {
    println("FULL: cannot load snapshot")
    return false
  }
  let snap = runner.snap
  println("SNAPSHOT: key=\{snap.model_key} tensors=\{snap.tensors.length()} layers=\{snap.layers} loops=\{runner.cfg.num_loops} dim=\{snap.dim} ffn=\{snap.ffn} heads=\{snap.n_heads}/\{snap.n_kv} hd=\{snap.head_dim} rope_theta=\{runner.cfg.rope_theta}")
  match nb_emb_token(snap, prompt[0]) {
    Some(e) => println("EMB RMS: \{nb_rms(e)}")
    None => ()
  }
  let t0 = @ffi.moonku_time_ms()
  guard runner.prefill(prompt) is Some(h0) else {
    println("FULL: prefill failed")
    return false
  }
  let mut h = h0
  let toks : Array[Int] = []
  for i in 0..<4 {
    let logits = nb_lm_head(snap, h)
    if logits.length() == 0 { return false }
    if i == 0 {
      let (ids, vals) = nb_top_k(logits, 5)
      println("TOP5: ids=\{@debug.to_string(ids)} vals=\{@debug.to_string(vals)}")
    }
    let tok = full_argmax(logits)
    toks.push(tok)
    if i + 1 < 4 {
      guard runner.step(tok) is Some(hh) else {
        println("FULL: step failed")
        return false
      }
      h = hh
    }
  }
  let out_text = decode(tk, toks)
  println("FULL TEXT: tokens=\{@debug.to_string(toks)} text=\{out_text}")
  println("NANBEIGE TEXT: ms=\{@ffi.moonku_time_ms() - t0}")
  true
}

///| Whitebox checks against the official PyTorch reference on the tiny fixture.
test "nanbeige tiny snapshot: prefill matches torch reference" {
  let runner_opt = nb_runner_new("tests/fixtures/nanbeige_tiny.bin", 16)
  let runner = match runner_opt {
    Some(r) => r
    None => {
      assert_eq("load nanbeige tiny snapshot", "failed")
      return
    }
  }
  let hidden = match runner.prefill([1, 2, 3]) {
    Some(h) => h
    None => {
      assert_eq("prefill", "failed")
      return
    }
  }
  let logits = nb_lm_head(runner.snap, hidden)
  assert_eq(logits.length(), 64)
  let (ids, vals) = nb_top_k(logits, 8)
  println("NB TINY: hidden_rms=\{nb_rms(hidden)} logits_rms=\{nb_rms(logits)} top_ids=\{@debug.to_string(ids)} top_vals=\{@debug.to_string(vals)}")
  // Reference values from tools/gen_nanbeige_tiny_fixture.py (torch seed 0,
  // BF16 weights stored as F32, F32 forward).
  assert_eq(ids[0], 20)
  assert_eq(ids[1], 36)
  assert_eq(ids[2], 31)
  assert_eq(ids[3], 61)
  assert_true((nb_rms(hidden) - 0.9999949).abs() < 0.001)
  assert_true((nb_rms(logits) - 0.12647168).abs() < 0.0005)
}

test "nanbeige tiny snapshot: token stepping matches prefill" {
  let r1 = match nb_runner_new("tests/fixtures/nanbeige_tiny.bin", 16) {
    Some(r) => r
    None => {
      assert_eq("load runner 1", "failed")
      return
    }
  }
  let r2 = match nb_runner_new("tests/fixtures/nanbeige_tiny.bin", 16) {
    Some(r) => r
    None => {
      assert_eq("load runner 2", "failed")
      return
    }
  }
  let h_prefill = match r1.prefill([1, 2, 3]) {
    Some(h) => h
    None => {
      assert_eq("prefill", "failed")
      return
    }
  }
  let e1 = match r2.step(1) {
    Some(h) => h
    None => { assert_eq("step 1", "failed"); return }
  }
  ignore(e1)
  let e2 = match r2.step(2) {
    Some(h) => h
    None => { assert_eq("step 2", "failed"); return }
  }
  ignore(e2)
  let h_step = match r2.step(3) {
    Some(h) => h
    None => { assert_eq("step 3", "failed"); return }
  }
  let l1 = nb_lm_head(r1.snap, h_prefill)
  let l2 = nb_lm_head(r2.snap, h_step)
  assert_eq(l1.length(), l2.length())
  let mut maxd : Float = 0.0
  for i in 0..<l1.length() {
    let d = (l1[i] - l2[i]).abs()
    if d > maxd { maxd = d }
  }
  println("NB TINY: prefill-vs-step maxdiff=\{maxd}")
  assert_true(maxd < (0.0001 : Float))
}

test "L44 nanbeige GIDX Q8_0: host forward matches F32 tiny anchor" {
  let path = "tests/fixtures/nanbeige_tiny_q8_0.gidx"
  assert_true(nanbeige_snapshot_supported(path))
  guard weight_store_new(path) is Some(store) else {
    assert_eq("open q8 gidx store", "failed")
    return
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      assert_eq("build spec", "failed")
      return
    }
  }
  let runner = model_runner_new(store, spec, exec_policy_host(), 16)
  assert_eq(runner.backend_name(), "host_decoder")
  match runner.generate_greedy([1], 2) {
    Ok(toks) => {
      println("L44 NB Q8 GIDX TOKENS: " + @debug.to_string(toks))
      assert_eq(toks, [17, 31])
    }
    Err(e) => {
      println("L44 NB Q8 GIDX ERR: " + e)
      assert_eq("generate", "failed")
    }
  }
  let nb = match nb_runner_new(path, 16) {
    Some(r) => r
    None => {
      assert_eq("nb_runner_new", "failed")
      return
    }
  }
  let h1 = match nb.prefill([1]) {
    Some(h) => h
    None => {
      assert_eq("prefill", "failed")
      return
    }
  }
  let l1 = nb_lm_head(nb.snap, h1)
  assert_eq(l1.length(), 64)
  let (ids, _) = nb_top_k(l1, 1)
  assert_eq(ids[0], 17)
}
