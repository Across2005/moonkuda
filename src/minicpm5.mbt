///| MiniCPM5-15B-A2.5B (minicpm5_moe) host forward path.
///|
///| Architecture (from GGUF metadata):
///|   28 layers, layer 0 dense SwiGLU (ff=8192), layers 1..27 MoE
///|   (160 routed experts, top-16, expert_ffn=512, 1 shared expert,
///|    sigmoid router + exp_probs_b bias, weights_norm, scale=3.66);
///|   GQA 32/2 heads x 128 dim, full-head RoPE theta=5e6, no QK norm;
///|   attention gate: sigmoid(attn_gate @ attn_norm(h)) * attn_out before wo.
///|
///| Weights are streamed directly from GIDX/GGUF via resource-friendly C
///| GEMV helpers (no FP32 tensor materialization).

///| Streaming GGUF 2D GEMV: y = W x, W dims [in_dim, rows_total].
fn m5_gemv(snap : LazySnapshot, name : String, x : Array[Float])
  -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return None
  }
  if t.dims.length() < 2 { return None }
  let in_dim = t.dims[0]
  let rows = t.dims[1]
  if rows <= 0 || x.length() != in_dim { return None }
  let xf = q4_to_fa(x)
  let yf = FixedArray::make(rows, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_gemv_rows(
    p, snap.path.length(), t.data_off, t.gg_type,
    in_dim, rows, 0, rows, xf, yf,
  )
  if got != rows { return None }
  Some(q4_to_arr(yf))
}

///| Streaming GGUF 3D expert-slice GEMV on [ne0, ne1, E].
fn m5_gemv_expert(snap : LazySnapshot, name : String, expert : Int,
                  x : Array[Float]) -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return None
  }
  if t.dims.length() < 3 { return None }
  let ne0 = t.dims[0]
  let ne1 = t.dims[1]
  let count = t.dims[2]
  if expert < 0 || expert >= count || ne1 <= 0 || x.length() != ne0 {
    return None
  }
  let xf = q4_to_fa(x)
  let yf = FixedArray::make(ne1, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_gemv_expert(
    p, snap.path.length(), t.data_off, t.gg_type,
    ne0, ne1, expert, xf, yf,
  )
  if got != ne1 { return None }
  Some(q4_to_arr(yf))
}

///| Fill a vector of length n with 0.0f.
fn m5_zeros(n : Int) -> Array[Float] {
  Array::make(n, (0.0 : Float))
}

///| RoPE inverse frequencies for full-head NeoX rotation.
///| (Uses the shared hv_rope_freqs / hv_rope_apply helpers in hy_v3.mbt.)

///| One MiniCPM5 attention step (GQA, no QK norm, FullNeoX RoPE, sigmoid gate).
fn m5_attention_step(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  pos : Int,
  kv : Array[Float],
  seq_cap : Int,
) -> Array[Float] {
  let dim = snap.dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let pre = "blk." + layer.to_string() + "."
  let qdim = nh * hd
  let kvdim = nkv * hd

  let norm_w = match lazy_tensor(snap, pre + "attn_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  let x = m5_zeros(dim)
  hv_rmsnorm(hidden, norm_w, x, snap.eps)

  let q = match m5_gemv(snap, pre + "attn_q.weight", x) {
    Some(v) => v
    None => return hidden
  }
  let k = match m5_gemv(snap, pre + "attn_k.weight", x) {
    Some(v) => v
    None => return hidden
  }
  let v = match m5_gemv(snap, pre + "attn_v.weight", x) {
    Some(v) => v
    None => return hidden
  }

  let theta = if snap.rope_freq_base > (0.0 : Float) {
    snap.rope_freq_base
  } else {
    (5000000.0 : Float)
  }
  let freqs = hv_rope_freqs(hd, theta)
  for h in 0..<nh {
    let seg = m5_zeros(hd)
    for d in 0..<hd { seg[d] = q[h * hd + d] }
    hv_rope_apply(seg, freqs, pos)
    for d in 0..<hd { q[h * hd + d] = seg[d] }
  }
  for h in 0..<nkv {
    let seg = m5_zeros(hd)
    for d in 0..<hd { seg[d] = k[h * hd + d] }
    hv_rope_apply(seg, freqs, pos)
    for d in 0..<hd { k[h * hd + d] = seg[d] }
  }

  // Store K/V at pos with per-layer stride (same layout as hy_v3).
  let kbase = layer * 2 * seq_cap * kvdim
  let vbase = kbase + seq_cap * kvdim
  for d in 0..<kvdim { kv[kbase + pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kv[vbase + pos * kvdim + d] = v[d] }

  // GQA attention over 0..=pos.
  let scale = Float::from_int(1) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let group = nh / nkv
  let attn = m5_zeros(qdim)
  for h in 0..<nh {
    let kh = h / group
    let scores = m5_zeros(pos + 1)
    let probs = m5_zeros(pos + 1)
    for t in 0..<=pos {
      let mut sc : Float = 0.0
      for d in 0..<hd {
        sc = sc + q[h * hd + d] * kv[kbase + t * kvdim + kh * hd + d]
      }
      scores[t] = sc * scale
    }
    hv_softmax(scores, probs, pos + 1)
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..<=pos {
        acc = acc + probs[t] * kv[vbase + t * kvdim + kh * hd + d]
      }
      attn[h * hd + d] = acc
    }
  }

  // Attention gating: sigmoid(attn_gate @ normed_input) applied elementwise
  // on the 4096-wide attention output BEFORE output projection.
  let gate = match m5_gemv(snap, pre + "attn_gate.weight", x) {
    Some(g) => g
    None => return hidden
  }
  for i in 0..<qdim { attn[i] = attn[i] * hv_sigmoid(gate[i]) }

  let proj = match m5_gemv(snap, pre + "attn_output.weight", attn) {
    Some(p) => p
    None => return hidden
  }
  let out = m5_zeros(dim)
  for i in 0..<dim { out[i] = hidden[i] + proj[i] }
  out
}

///| One routed expert (layers 1..27): SiLU(gate) * up -> down.
fn m5_expert_ffn(snap : LazySnapshot, layer : Int, expert : Int,
                 x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let fe = snap.ffn_exp
  let gate = match m5_gemv_expert(snap, pre + "ffn_gate_exps.weight", expert, x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let up = match m5_gemv_expert(snap, pre + "ffn_up_exps.weight", expert, x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let act = m5_zeros(fe)
  for i in 0..<fe { act[i] = hv_silu(gate[i]) * up[i] }
  match m5_gemv_expert(snap, pre + "ffn_down_exps.weight", expert, act) {
    Some(v) => v
    None => m5_zeros(dim)
  }
}

///| Shared expert (always active on MoE layers): SiLU(gate) * up -> down.
fn m5_shared_ffn(snap : LazySnapshot, layer : Int,
                 x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let fs = if snap.moe_ext.length() >= 1 && snap.moe_ext[0] > 0 {
    snap.moe_ext[0]
  } else {
    snap.ffn_exp
  }
  let gate = match m5_gemv(snap, pre + "ffn_gate_shexp.weight", x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let up = match m5_gemv(snap, pre + "ffn_up_shexp.weight", x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let act = m5_zeros(fs)
  for i in 0..<fs { act[i] = hv_silu(gate[i]) * up[i] }
  match m5_gemv(snap, pre + "ffn_down_shexp.weight", act) {
    Some(v) => v
    None => m5_zeros(dim)
  }
}

///| Dense FFN (layer 0): SiLU(gate) * up -> down.
fn m5_dense_ffn(snap : LazySnapshot, layer : Int,
                x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let ff = snap.ffn
  let gate = match m5_gemv(snap, pre + "ffn_gate.weight", x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let up = match m5_gemv(snap, pre + "ffn_up.weight", x) {
    Some(v) => v
    None => return m5_zeros(dim)
  }
  let act = m5_zeros(ff)
  for i in 0..<ff { act[i] = hv_silu(gate[i]) * up[i] }
  match m5_gemv(snap, pre + "ffn_down.weight", act) {
    Some(v) => v
    None => m5_zeros(dim)
  }
}

///| MoE FFN: shared expert + 16 routed experts (sigmoid router with bias).
fn m5_moe_ffn(snap : LazySnapshot, layer : Int,
              x : Array[Float]) -> Array[Float] {
  let dim = snap.dim
  let (experts, weights) = hv_route(snap, layer, x)
  let acc = m5_zeros(dim)
  for j in 0..<experts.length() {
    let eo = m5_expert_ffn(snap, layer, experts[j], x)
    let wj = weights[j]
    for i in 0..<dim { acc[i] = acc[i] + wj * eo[i] }
  }
  let shared = m5_shared_ffn(snap, layer, x)
  for i in 0..<dim { acc[i] = acc[i] + shared[i] }
  acc
}

///| FFN half of one decoder layer: ffn_norm -> dense/MoE -> residual add.
fn m5_ffn_forward(snap : LazySnapshot, layer : Int,
                  attn_out : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let nw = match lazy_tensor(snap, pre + "ffn_norm.weight") {
    Some(w) => w
    None => return attn_out
  }
  let x = m5_zeros(dim)
  hv_rmsnorm(attn_out, nw, x, snap.eps)
  let is_moe = lazy_tensor_meta(snap, pre + "ffn_gate_inp.weight") is Some(_)
  let ffn_out = if is_moe {
    m5_moe_ffn(snap, layer, x)
  } else {
    m5_dense_ffn(snap, layer, x)
  }
  let out = m5_zeros(dim)
  for i in 0..<dim { out[i] = attn_out[i] + ffn_out[i] }
  out
}

///| Final output_norm on the last hidden state.
fn m5_output_norm(snap : LazySnapshot, h : Array[Float]) -> Array[Float]? {
  let onw = match lazy_tensor(snap, "output_norm.weight") {
    Some(w) => w
    None => return None
  }
  let dim = snap.dim
  let out = m5_zeros(dim)
  let mut ss : Float = 0.0
  for i in 0..<dim { ss = ss + h[i] * h[i] }
  let inv = Float::from_int(1) /
    @math.powf(ss / Float::from_int(dim) + snap.eps, (0.5 : Float))
  for i in 0..<dim { out[i] = h[i] * inv * onw[i] }
  Some(out)
}

///| One token through all 28 layers at position `pos`.
///| Returns (final normed hidden, sampled per-layer RMS before final norm).
fn m5_forward_step(snap : LazySnapshot, tok : Int, kv : Array[Float],
                   pos : Int, seq_cap : Int) -> (Array[Float], Array[Float])? {
  let h0 = match gguf_emb_token(snap, tok) {
    Some(e) => e
    None => return None
  }
  let mut h = h0
  let norms : Array[Float] = []
  for layer in 0..<snap.layers {
    let ao = m5_attention_step(snap, layer, h, pos, kv, seq_cap)
    h = m5_ffn_forward(snap, layer, ao)
    if layer % 6 == 0 || layer == snap.layers - 1 {
      let mut ss : Float = 0.0
      for vv in h { ss = ss + vv * vv }
      norms.push(@math.powf(ss / Float::from_int(h.length()), (0.5 : Float)))
    }
  }
  match m5_output_norm(snap, h) {
    Some(fin) => Some((fin, norms))
    None => None
  }
}

///| Greedy generation over MiniCPM5-MoE direct GGUF/GIDX weights.
pub fn minicpm5_generate(gidx_path : String, prompt : Array[Int],
                         max_tokens : Int) -> Array[Int] {
  let out : Array[Int] = []
  if prompt.length() == 0 || max_tokens <= 0 { return out }
  let so = load_gguf_direct(gidx_path)
  guard so is Some(snap) else { return out }
  let seq_cap = prompt.length() + max_tokens + 1
  if seq_cap > 128 { return out }
  let kv = Array::make(
    2 * snap.layers * snap.n_kv * snap.head_dim * seq_cap,
    (0.0 : Float),
  )
  let mut pos = 0
  let mut last = m5_zeros(snap.dim)
  while pos < prompt.length() {
    let fo = m5_forward_step(snap, prompt[pos], kv, pos, seq_cap)
    guard fo is Some((fin, _)) else { return out }
    last = fin
    pos = pos + 1
  }
  let mut generated = 0
  while generated < max_tokens {
    let tops = hv_lm_head(snap, last, 10, false)
    if tops.length() == 0 { break }
    let tok = tops[0]
    out.push(tok)
    let fo = m5_forward_step(snap, tok, kv, pos, seq_cap)
    guard fo is Some((fin, _)) else { break }
    last = fin
    pos = pos + 1
    generated = generated + 1
  }
  out
}

///| C5-style forward health for selfcheck: one token, bounded RMS, top-10.
pub fn minicpm5_forward_health(snap : LazySnapshot, tok : Int)
  -> (Bool, Array[Int], Float) {
  let kv = Array::make(
    2 * snap.layers * snap.n_kv * snap.head_dim * 8,
    (0.0 : Float),
  )
  let fo = m5_forward_step(snap, tok, kv, 0, 8)
  guard fo is Some((fin, norms)) else { return (false, [], 0.0) }
  let mut finite = true
  for vv in fin {
    if !vv.is_finite() { finite = false }
  }
  let mut max_rms : Float = 0.0
  for r in norms {
    if !r.is_finite() { finite = false }
    if r > max_rms { max_rms = r }
  }
  let top = hv_lm_head(snap, fin, 10, false)
  if top.length() != 10 { finite = false }
  (finite, top, max_rms)
}

///| One token through all 28 layers, also returning the concatenated hidden
///| states after the requested 0-based layer indices (DSpark target features).
fn m5_forward_step_capture(snap : LazySnapshot, tok : Int, kv : Array[Float],
                           pos : Int, seq_cap : Int,
                           capture_layers : Array[Int])
  -> (Array[Float], Array[Float])? {
  let h0 = match gguf_emb_token(snap, tok) {
    Some(e) => e
    None => return None
  }
  let mut h = h0
  let feats : Array[Float] = []
  for layer in 0..<snap.layers {
    let ao = m5_attention_step(snap, layer, h, pos, kv, seq_cap)
    h = m5_ffn_forward(snap, layer, ao)
    let mut cap = false
    for c in capture_layers {
      if c == layer { cap = true }
    }
    if cap {
      for i in 0..<snap.dim { feats.push(h[i]) }
    }
  }
  match m5_output_norm(snap, h) {
    Some(fin) => Some((fin, feats))
    None => None
  }
}

///| Parse comma/space separated token ids for CLI smoke tests.
pub fn m5_parse_ids(s : String) -> Array[Int] {
  let out : Array[Int] = []
  let mut cur = 0
  let mut any = false
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c >= 48 && c <= 57 {
      cur = cur * 10 + (c - 48)
      any = true
    } else if any {
      out.push(cur)
      cur = 0
      any = false
    }
  }
  if any { out.push(cur) }
  out
}

///| CLI smoke: one-token full forward on raw MiniCPM5 GGUF/GIDX weights.
pub fn run_minicpm5_full_forward(gidx_path : String, tok : Int) -> Bool {
  println("=== MoonKUDA MiniCPM5-MoE full forward (direct GGUF, 28 layers) ===")
  let store_opt = weight_store_new(gidx_path)
  guard store_opt is Some(store) else {
    println("M5FULL: cannot load GIDX")
    return false
  }
  let snap = store.snapshot()
  println(
    "MODEL: arch=\{snap.arch} layers=\{snap.layers} dim=\{snap.dim} " +
    "heads=\{snap.n_heads}/\{snap.n_kv} hd=\{snap.head_dim} " +
    "ffn=\{snap.ffn} experts=\{snap.expert_count}/\{snap.expert_used} " +
    "ffn_exp=\{snap.ffn_exp} vocab=\{snap.vocab}",
  )
  if !exec_plan_print_for_snapshot(snap, exec_policy_host()) {
    println("M5FULL: FAIL (exec plan)")
    return false
  }
  let t0 = @ffi.moonku_time_ms()
  let fo = m5_forward_step(
    snap, tok,
    Array::make(2 * snap.layers * snap.n_kv * snap.head_dim * 8, (0.0 : Float)),
    0, 8,
  )
  guard fo is Some((fin, norms)) else {
    println("M5FULL: forward failed")
    return false
  }
  let t1 = @ffi.moonku_time_ms()
  println("LAYER RMS (every 6): \{@debug.to_string(norms)}")
  println("LAYERS: \{snap.layers} done in \{t1 - t0} ms")
  let mut mn = fin[0]
  let mut mx = fin[0]
  let mut finite = true
  for vv in fin {
    if vv < mn { mn = vv }
    if vv > mx { mx = vv }
    if !vv.is_finite() { finite = false }
  }
  println(
    "FINAL HIDDEN: dim=\{fin.length()} min=\{mn} max=\{mx} finite=\{finite}",
  )
  let top = hv_lm_head(snap, fin, 10, true)
  println("TOP-10 TOKENS: \{@debug.to_string(top)}")
  let t2 = @ffi.moonku_time_ms()
  println("LM HEAD: \{t2 - t1} ms")
  finite && top.length() == 10
}
