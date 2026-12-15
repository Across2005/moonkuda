///| P2-5 A-1: full-dimension NeoX rope (hd=128, half=64) matches the host
///| hv_rope_apply port on random heads/positions.

///| Host port of hv_rope_freqs + hv_rope_apply (NeoX pairs (i, i+half)).
fn hy_host_rope(vec : FixedArray[Float], off : Int, hd : Int, pos : Int,
                 base : Float) -> Unit {
  let half = hd / 2
  for i in 0..<half {
    let freq = (1.0 : Float) / @math.powf(base, Float::from_int(2 * i) / Float::from_int(hd))
    let ang = Float::from_int(pos) * freq
    let c = @math.cosf(ang)
    let s = @math.sinf(ang)
    let a = vec[off + i]
    let b = vec[off + i + half]
    vec[off + i] = a * c - b * s
    vec[off + i + half] = a * s + b * c
  }
}

test "P2-5 A-1: rope_neox_full hd=128 matches host hv_rope_apply" {
  match @engine.transport_init() {
    Err(e) => { println("P2-5 A-1 skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let hd = 128
  let half = 64
  let nh = 4
  let tab_pos = 8
  let base : Float = 11158840.0
  let kn = match @engine.load_kernel(@engine.PTX_ROPE_NEOX_FULL, "rope_neox_full") {
    Ok(h) => h; Err(e) => { println("P2-5 A-1 load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let cos_dev = match t_upload(t_f32_bytes(FixedArray::make(tab_pos * half, (0.0 : Float)))) {
    Some(d) => d; None => { assert_eq("ok", "cos"); return }
  }
  let sin_dev = match t_upload(t_f32_bytes(FixedArray::make(tab_pos * half, (0.0 : Float)))) {
    Some(d) => d; None => { assert_eq("ok", "sin"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.hy_upload_rope_tables(cos_dev, sin_dev, base, half, tab_pos, stream) {
    Ok(_) => ()
    Err(e) => { println("P2-5 A-1 tab: " + @engine.transport_error_string(e)); assert_eq("ok", "tab"); return }
  }
  let mut maxrel : Float = 0.0
  for pos in [0, 1, 3, 7] {
    let x = FixedArray::make(nh * hd, (0.0 : Float))
    for i in 0..<(nh * hd) { x[i] = @math.sinf(Float::from_int(i) * (0.21 : Float) + Float::from_int(pos)) * (0.9 : Float) }
    let d_x = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok", "x"); return } }
    let d_y = match t_upload(t_f32_bytes(FixedArray::make(nh * hd, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "y"); return } }
    let r = @engine.launch(kn, [d_x, d_y, cos_dev, sin_dev, pos.to_uint64(), hd.to_uint64(), half.to_uint64()],
                           nh.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
    guard r is Ok(_) else { assert_eq("ok", "launch"); return }
    assert_eq(@engine.stream_sync(stream), 0)
    let dev = t_readback(d_y, nh * hd)
    let host = FixedArray::make(nh * hd, (0.0 : Float))
    for i in 0..<(nh * hd) { host[i] = x[i] }
    for h in 0..<nh { hy_host_rope(host, h * hd, hd, pos, base) }
    for i in 0..<(nh * hd) {
      let d = (dev[i] - host[i]).abs()
      let sc = if host[i].abs() > (1.0 : Float) { host[i].abs() } else { (1.0 : Float) }
      if d / sc > maxrel { maxrel = d / sc }
    }
    ignore(@engine.dev_free(d_x)); ignore(@engine.dev_free(d_y))
  }
  println("P2-5 A-1 ROPE: maxrel=" + maxrel.to_string() + " (hd=128 half=64)")
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.dev_free(cos_dev)); ignore(@engine.dev_free(sin_dev))
  ignore(@engine.stream_destroy(stream))
}


///| Whether the hy-mt3 GGUF is present (local path-bytes helper).
fn hy_gguf_present() -> Bool {
  let path = HY_MT3_GGUF
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  @ffi.moonku_file_size(pb, path.length()) > 0L
}

///| Host port of hv_rmsnorm_seg (per-head RMSNorm with learned weight).
fn hy_host_rmsnorm_seg(vec : FixedArray[Float], start : Int, w : FixedArray[Float],
                        hd : Int, eps : Float) -> Unit {
  let mut ss : Float = 0.0
  for d in 0..<hd { let v = vec[start + d]; ss = ss + v * v }
  let inv = (1.0 : Float) / @math.powf(ss / Float::from_int(hd) + eps, (0.5 : Float))
  for d in 0..<hd { vec[start + d] = vec[start + d] * inv * w[d] }
}

///| Host port of hv_attention_step (GQA, per-head Q/K norm, NeoX rope,
///| single-token KV). kvK/kvV are [seq_cap][kvdim] row-major. Returns ao.
fn hy_host_attn(hidden : FixedArray[Float], pos : Int,
                 kvK : FixedArray[Float], kvV : FixedArray[Float],
                 an : FixedArray[Float], wq : FixedArray[Byte], wk : FixedArray[Byte],
                 wv : FixedArray[Byte], wo : FixedArray[Byte],
                 qn : FixedArray[Float], kn : FixedArray[Float],
                 dim : Int, nh : Int, nkv : Int, hd : Int,
                 eps : Float, base : Float,
                 q_t : Int, k_t : Int, v_t : Int, o_t : Int) -> FixedArray[Float] {
  let qdim = nh * hd
  let kvdim = nkv * hd
  let x = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(hidden, an, x, dim, 0, eps)
  let q = FixedArray::make(qdim, (0.0 : Float))
  let k = FixedArray::make(kvdim, (0.0 : Float))
  let v = FixedArray::make(kvdim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(wq, x, q, qdim, dim, q_t))
  ignore(@engine.oracle_gemv_quantized(wk, x, k, kvdim, dim, k_t))
  ignore(@engine.oracle_gemv_quantized(wv, x, v, kvdim, dim, v_t))
  for h in 0..<nh { hy_host_rmsnorm_seg(q, h * hd, qn, hd, eps) }
  for h in 0..<nkv { hy_host_rmsnorm_seg(k, h * hd, kn, hd, eps) }
  for h in 0..<nh { hy_host_rope(q, h * hd, hd, pos, base) }
  for h in 0..<nkv { hy_host_rope(k, h * hd, hd, pos, base) }
  for d in 0..<kvdim { kvK[pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kvV[pos * kvdim + d] = v[d] }
  let scale = (1.0 : Float) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let group = nh / nkv
  let attn = FixedArray::make(qdim, (0.0 : Float))
  for h in 0..<nh {
    let kh = h / group
    let scores = FixedArray::make(pos + 1, (0.0 : Float))
    let mut mx : Float = -1000000000.0
    for t in 0..=(pos) {
      let mut sc : Float = 0.0
      for d in 0..<hd { sc = sc + q[h * hd + d] * kvK[t * kvdim + kh * hd + d] }
      sc = sc * scale
      scores[t] = sc
      if sc > mx { mx = sc }
    }
    let probs = FixedArray::make(pos + 1, (0.0 : Float))
    let mut den : Float = 0.0
    for t in 0..=(pos) { probs[t] = @math.expf(scores[t] - mx); den = den + probs[t] }
    for t in 0..=(pos) { probs[t] = probs[t] / den }
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..=(pos) { acc = acc + probs[t] * kvV[t * kvdim + kh * hd + d] }
      attn[h * hd + d] = acc
    }
  }
  let proj = FixedArray::make(dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(wo, attn, proj, dim, qdim, o_t))
  let ao = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { ao[i] = hidden[i] + proj[i] }
  ao
}

test "P2-5 A-2: hy attention half matches host on real blk.1 (pos 0..3)" {
  if !hy_gguf_present() {
    println("P2-5 A-2 SKIP"); assert_eq(true, true); return
  }
  let m = match @engine.read_gguf_meta(HY_MT3_GGUF, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let half = 64
  let qdim = nh * hd
  let kvdim = nkv * hd
  let seq_cap = 8
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let base : Float = 11158840.0
  let pre = "blk.1."
  let kn = match @engine.load_hy_attn_kernels() {
    Ok(x) => x; Err(e) => { println("P2-5 A-2 load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let an_b = match t_read(m, pre + "attn_norm.weight") { Some((b, _)) => b; None => { assert_eq("ok", "an"); return } }
  let wq = match t_read(m, pre + "attn_q.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wq"); return } }
  let wk = match t_read(m, pre + "attn_k.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wk"); return } }
  let wv = match t_read(m, pre + "attn_v.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wv"); return } }
  let wo = match t_read(m, pre + "attn_output.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wo"); return } }
  let qn = match t_read_f32(m, pre + "attn_q_norm.weight") { Some(v) => v; None => { assert_eq("ok", "qn"); return } }
  let knm = match t_read_f32(m, pre + "attn_k_norm.weight") { Some(v) => v; None => { assert_eq("ok", "kn"); return } }
  let d_an = match t_upload(an_b) { Some(d) => d; None => { assert_eq("ok", "up an"); return } }
  let d_q = match t_upload(wq) { Some(d) => d; None => { assert_eq("ok", "up q"); return } }
  let d_k = match t_upload(wk) { Some(d) => d; None => { assert_eq("ok", "up k"); return } }
  let d_v = match t_upload(wv) { Some(d) => d; None => { assert_eq("ok", "up v"); return } }
  let d_o = match t_upload(wo) { Some(d) => d; None => { assert_eq("ok", "up o"); return } }
  let d_qn = match t_upload(t_f32_bytes(qn)) { Some(d) => d; None => { assert_eq("ok", "up qn"); return } }
  let d_kn = match t_upload(t_f32_bytes(knm)) { Some(d) => d; None => { assert_eq("ok", "up kn"); return } }
  let w = @engine.hy_attn_weights_new(d_an, d_q, d_k, d_v, d_o, d_qn, d_kn, 14, 8, 8, 14)
  let sc = match @engine.hy_attn_scratch_alloc(dim, qdim, kvdim, nh, seq_cap, half, seq_cap) {
    Ok(x) => x; Err(e) => { println("P2-5 A-2 scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.hy_upload_rope_tables(sc.cos_tab, sc.sin_tab, base, half, seq_cap, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope tab"); return }
  }
  let kvz = FixedArray::make(nkv * seq_cap * hd, (0.0 : Float))
  let d_kk = match t_upload(t_f32_bytes(kvz)) { Some(d) => d; None => { assert_eq("ok", "kk"); return } }
  let d_vv = match t_upload(t_f32_bytes(kvz)) { Some(d) => d; None => { assert_eq("ok", "vv"); return } }
  let an_w = t2_f32_vec(an_b, dim)
  let kvK = FixedArray::make(seq_cap * kvdim, (0.0 : Float))
  let kvV = FixedArray::make(seq_cap * kvdim, (0.0 : Float))
  let mut h = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { h[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  let mut maxrel : Float = 0.0
  for pos in 0..<4 {
    let d_h = match t_upload(t_f32_bytes(h)) { Some(d) => d; None => { assert_eq("ok", "h"); return } }
    let r = @engine.hy_attn_dev(kn, w, sc, d_h, d_kk, d_vv, dim, nh, nkv, hd, pos, seq_cap, eps, stream)
    guard r is Ok(_) else { assert_eq("ok", "attn"); return }
    assert_eq(@engine.stream_sync(stream), 0)
    let dev_ao = t_readback(sc.y, dim)
    let host_ao = hy_host_attn(h, pos, kvK, kvV, an_w, wq, wk, wv, wo, qn, knm, dim, nh, nkv, hd, eps, base, 14, 8, 8, 14)
    for i in 0..<dim {
      let d = (dev_ao[i] - host_ao[i]).abs()
      let s = if host_ao[i].abs() > (1.0 : Float) { host_ao[i].abs() } else { (1.0 : Float) }
      if d / s > maxrel { maxrel = d / s }
    }
    h = host_ao
    ignore(@engine.dev_free(d_h))
  }
  println("P2-5 A-2 ATTN: maxrel=" + maxrel.to_string() + " (blk.1 pos 0..3)")
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.hy_attn_scratch_free(sc))
  for d in [d_an, d_q, d_k, d_v, d_o, d_qn, d_kn, d_kk, d_vv] { ignore(@engine.dev_free(d)) }
  ignore(@engine.stream_destroy(stream))
}

///| L22 T: discriminative regression for the stale-probs contamination.
///| Round A: fresh context, step at pos 0 (probs tail never written since
///| allocation). Round B: advance to pos 3 (softmax writes probs[0..3]),
///| hy_kv_reset, repeat the exact step at pos 0. ws runs k=kv_capacity, so
///| before the L22 softmax_z fix the tail probs from round A leak into
///| round B and the hidden differs bit-wise (token anchors missed it).
test "L22 T: kv session reuse keeps the first-step hidden deterministic" {
  if !hy_gguf_present() { println("L22 T SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let f = match @engine.hy_forward_build(m, path, 48, 8, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("L22 T build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  let dim = 2048
  match @engine.hy_forward_step_dev(f, 9419, 0, stream) {
    Ok(_) => ()
    Err(e) => { println("L22 T stepA: " + @engine.transport_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "stepA"); return }
  }
  let h1 = @engine.hy_read_hidden(f, stream)
  for s in 1..<4 {
    match @engine.hy_forward_step_dev(f, 2000, s, stream) {
      Ok(_) => ()
      Err(e) => { println("L22 T stepA2: " + @engine.transport_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "stepA2"); return }
    }
  }
  @engine.hy_kv_reset(f, stream)
  match @engine.hy_forward_step_dev(f, 9419, 0, stream) {
    Ok(_) => ()
    Err(e) => { println("L22 T stepB: " + @engine.transport_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "stepB"); return }
  }
  let h2 = @engine.hy_read_hidden(f, stream)
  let mut same = true
  for i in 0..<dim { if h1[i] != h2[i] { same = false } }
  println("L22 T: bitwise_equal=" + same.to_string() + " h1_0=" + h1[0].to_string() + " h2_0=" + h2[0].to_string() + " h1_7=" + h1[7].to_string() + " h2_7=" + h2[7].to_string())
  assert_eq(same, true)
  @engine.hy_forward_free(f)
  ignore(@engine.stream_destroy(stream))
}
