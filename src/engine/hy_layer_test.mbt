///| P2-5 B: full hy-mt3 decoder layer (attention + MoE FFN + both residuals)
///| and a MoE layer chain blk.1 -> 2 -> 3, anchored to the host composition
///| hv_attention_step + hv_ffn_forward.

///| Host MoE FFN (port of hv_ffn_forward MoE branch): ffn_norm -> route ->
///| weighted experts + shared. Returns ffn_out (no residual).
fn hy_host_moe_ffn(m : @engine.GgufMeta, layer : Int, ao : FixedArray[Float],
                    dim : Int, fe : Int, n_exp : Int, topk : Int,
                    scale : Float, eps : Float, path : String) -> FixedArray[Float] {
  let pre = "blk." + layer.to_string() + "."
  let nw = match t_read_f32(m, pre + "ffn_norm.weight") { Some(v) => v; None => return ao }
  let x = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(ao, nw, x, dim, 0, eps)
  let router_b = match t_read(m, pre + "ffn_gate_inp.weight") { Some((b, _)) => b; None => return x }
  let router_w = t2_f32_vec(router_b, n_exp * dim)
  let bias_w = match t_read_f32(m, pre + "exp_probs_b") { Some(v) => v; None => return x }
  let logits = FixedArray::make(n_exp, (0.0 : Float))
  moe_host_gemv_f32(router_w, x, logits, n_exp, dim)
  let probs = FixedArray::make(n_exp, (0.0 : Float))
  let sel = FixedArray::make(n_exp, (0.0 : Float))
  for i in 0..<n_exp { probs[i] = t_sigmoid(logits[i]); sel[i] = probs[i] + bias_w[i] }
  let picked = moe_host_topk(sel, topk)
  let mut sum : Float = 0.0
  for e in picked { sum = sum + probs[e] }
  let experts : Array[Int] = []
  let weights : Array[Float] = []
  for e in picked { experts.push(e); weights.push(probs[e] / sum * scale) }
  for i in 1..<experts.length() {
    let ce = experts[i]; let cw = weights[i]; let mut j = i - 1
    while j >= 0 && experts[j] > ce {
      experts[j + 1] = experts[j]; weights[j + 1] = weights[j]; j = j - 1
    }
    experts[j + 1] = ce; weights[j + 1] = cw
  }
  let tg = match @engine.gguf_tensor(m, pre + "ffn_gate_exps.weight") { Some(t) => t; None => return x }
  let tu = match @engine.gguf_tensor(m, pre + "ffn_up_exps.weight") { Some(t) => t; None => return x }
  let td = match @engine.gguf_tensor(m, pre + "ffn_down_exps.weight") { Some(t) => t; None => return x }
  let gs = @engine.tensor_bytes(tg) / tg.dims[2]
  let us = @engine.tensor_bytes(tu) / tu.dims[2]
  let ds = @engine.tensor_bytes(td) / td.dims[2]
  let goff = @engine.tensor_file_offset(m, tg)
  let uoff = @engine.tensor_file_offset(m, tu)
  let doff = @engine.tensor_file_offset(m, td)
  let acc = FixedArray::make(dim, (0.0 : Float))
  for j in 0..<topk {
    let e = experts[j]
    let wg = match moe_read_slice(path, goff + (e * gs).to_int64(), gs) { Some(b) => b; None => return x }
    let wu = match moe_read_slice(path, uoff + (e * us).to_int64(), us) { Some(b) => b; None => return x }
    let wd = match moe_read_slice(path, doff + (e * ds).to_int64(), ds) { Some(b) => b; None => return x }
    let eo = moe_host_expert(wg, wu, wd, tg.ggml_type, td.ggml_type, x, dim, fe)
    for i in 0..<dim { acc[i] = acc[i] + weights[j] * eo[i] }
  }
  let shg = match t_read(m, pre + "ffn_gate_shexp.weight") { Some((b, _)) => b; None => return acc }
  let shu = match t_read(m, pre + "ffn_up_shexp.weight") { Some((b, _)) => b; None => return acc }
  let shd = match t_read(m, pre + "ffn_down_shexp.weight") { Some((b, _)) => b; None => return acc }
  let sh = moe_host_expert(shg, shu, shd, 30, 30, x, dim, fe)
  let out = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = acc[i] + sh[i] }
  out
}

///| Host full layer: ao = attention(h); h_next = ao + moe_ffn(ao).
fn hy_host_layer(m : @engine.GgufMeta, layer : Int, h : FixedArray[Float], pos : Int,
                  kvK : FixedArray[Float], kvV : FixedArray[Float],
                  dim : Int, nh : Int, nkv : Int, hd : Int, fe : Int,
                  n_exp : Int, topk : Int, scale : Float,
                  eps : Float, base : Float, path : String) -> FixedArray[Float] {
  let pre = "blk." + layer.to_string() + "."
  let an = match t_read_f32(m, pre + "attn_norm.weight") { Some(v) => v; None => return h }
  let wq = match t_read(m, pre + "attn_q.weight") { Some((b, _)) => b; None => return h }
  let wk = match t_read(m, pre + "attn_k.weight") { Some((b, _)) => b; None => return h }
  let wv = match t_read(m, pre + "attn_v.weight") { Some((b, _)) => b; None => return h }
  let wo = match t_read(m, pre + "attn_output.weight") { Some((b, _)) => b; None => return h }
  let qn = match t_read_f32(m, pre + "attn_q_norm.weight") { Some(v) => v; None => return h }
  let kn = match t_read_f32(m, pre + "attn_k_norm.weight") { Some(v) => v; None => return h }
  let ty = fn(name : String) -> Int { match @engine.gguf_tensor(m, pre + name) { Some(t) => t.ggml_type; None => 14 } }
  let ao = hy_host_attn(h, pos, kvK, kvV, an, wq, wk, wv, wo, qn, kn, dim, nh, nkv, hd, eps, base, ty("attn_q.weight"), ty("attn_k.weight"), ty("attn_v.weight"), ty("attn_output.weight"))
  let ffn = hy_host_moe_ffn(m, layer, ao, dim, fe, n_exp, topk, scale, eps, path)
  let out = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = ao[i] + ffn[i] }
  out
}

test "P2-5 B: full layer + chain blk.1->2->3 matches host" {
  if !hy_gguf_present() { println("P2-5 B SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let half = 64
  let fe = 768
  let ff = 6912
  let n_exp = 128
  let topk = 8
  let qdim = nh * hd
  let kvdim = nkv * hd
  let seq_cap = 8
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let scale = @engine.gguf_float(m, "hy_v3.expert_weights_scale")
  let base : Float = 11158840.0
  let ka = match @engine.load_hy_attn_kernels() { Ok(x) => x; Err(_) => { assert_eq("ok", "ka"); return } }
  let km = match @engine.load_moe_kernels() { Ok(x) => x; Err(_) => { assert_eq("ok", "km"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let staging = match @engine.pinned_alloc((32 * 1024 * 1024).to_int64(), 0U, FixedArray::make(1, 0UL)) {
    Ok(h) => h; Err(_) => { assert_eq("ok", "staging"); return }
  }
  let plane = @engine.plane_new(256 * 1024 * 1024, 64 * 1024 * 1024)
  let ring = match @engine.slot_ring_new(128, 2 * 1024 * 1024) { Ok(r) => r; Err(_) => { assert_eq("ok", "ring"); return } }
  @engine.plane_attach_ring(plane, ring)
  let asc = match @engine.hy_attn_scratch_alloc(dim, qdim, kvdim, nh, seq_cap, half, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "asc"); return }
  }
  match @engine.hy_upload_rope_tables(asc.cos_tab, asc.sin_tab, base, half, seq_cap, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope"); return }
  }
  let msc = match @engine.moe_scratch_alloc(dim, fe, n_exp) { Ok(x) => x; Err(_) => { assert_eq("ok", "msc"); return } }
  let dsc = match @engine.hy_dense_scratch_alloc(dim, ff) { Ok(x) => x; Err(_) => { assert_eq("ok", "dsc"); return } }
  let layers : Array[Int] = [1, 2, 3]
  let lws : Array[@engine.HyLayerWeights] = []
  let kvks : Array[UInt64] = []
  let kvvs : Array[UInt64] = []
  for li in 0..<layers.length() {
    let lw = match @engine.hy_layer_weights_build(m, layers[li], stream, staging, 32 * 1024 * 1024, path, plane) {
      Ok(x) => x; Err(e) => { println("P2-5 B build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
    }
    lws.push(lw)
    let kz = FixedArray::make(nkv * seq_cap * hd, (0.0 : Float))
    let kk = match t_upload(t_f32_bytes(kz)) { Some(d) => d; None => { assert_eq("ok", "kk"); return } }
    let vv = match t_upload(t_f32_bytes(kz)) { Some(d) => d; None => { assert_eq("ok", "vv"); return } }
    kvks.push(kk); kvvs.push(vv)
  }
  let hA = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "hA"); return } }
  let hB = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "hB"); return } }
  let ffn_buf = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "ffn"); return } }
  let mut h_host = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { h_host[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  // upload initial hidden into hA
  let h0 = match t_upload(t_f32_bytes(h_host)) { Some(d) => d; None => { assert_eq("ok", "h0"); return } }
  ignore(@engine.dev_free(hA))
  let mut cur = h0
  let mut other = hB
  let kvKs : Array[FixedArray[Float]] = []
  let kvVs : Array[FixedArray[Float]] = []
  for _ in 0..<layers.length() {
    kvKs.push(FixedArray::make(seq_cap * kvdim, (0.0 : Float)))
    kvVs.push(FixedArray::make(seq_cap * kvdim, (0.0 : Float)))
  }
  let mut maxrel : Float = 0.0
  for li in 0..<layers.length() {
    let r = @engine.hy_layer_dev(ka, km, lws[li], asc, msc, dsc, plane, cur,
                                  kvks[li], kvvs[li], ffn_buf, other, dim, nh, nkv,
                                  hd, fe, ff, n_exp, topk, 0, seq_cap, scale, eps, stream)
    guard r is Ok(_) else { assert_eq("ok", "layer"); return }
    assert_eq(@engine.stream_sync(stream), 0)
    let dev_h = t_readback(other, dim)
    let host_h = hy_host_layer(m, layers[li], h_host, 0, kvKs[li], kvVs[li], dim, nh, nkv, hd, fe, n_exp, topk, scale, eps, base, path)
    let mut lmax : Float = 0.0
    for i in 0..<dim {
      let d = (dev_h[i] - host_h[i]).abs()
      let s = if host_h[i].abs() > (1.0 : Float) { host_h[i].abs() } else { (1.0 : Float) }
      if d / s > lmax { lmax = d / s }
    }
    println("P2-5 B LAYER" + layers[li].to_string() + ": maxrel=" + lmax.to_string())
    if lmax > maxrel { maxrel = lmax }
    h_host = host_h
    let tmp = cur; cur = other; other = tmp
  }
  println("P2-5 B CHAIN: overall maxrel=" + maxrel.to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.hy_attn_scratch_free(asc))
  ignore(@engine.moe_scratch_free(msc))
  ignore(@engine.hy_dense_scratch_free(dsc))
  @engine.plane_free(plane)
  ignore(@engine.pinned_release(staging))
  for d in kvks { ignore(@engine.dev_free(d)) }
  for d in kvvs { ignore(@engine.dev_free(d)) }
  ignore(@engine.dev_free(cur)); ignore(@engine.dev_free(other)); ignore(@engine.dev_free(ffn_buf))
  ignore(@engine.stream_destroy(stream))
}


///| Host BF16 row decode (bf16 = top 16 bits of f32).
fn hy_host_bf16_row(bytes : FixedArray[Byte], row : Int, dim : Int) -> FixedArray[Float] {
  let out = FixedArray::make(dim, (0.0 : Float))
  let base = row * dim * 2
  for i in 0..<dim {
    let lo = bytes[base + i * 2].to_int() & 0xFF
    let hi = bytes[base + i * 2 + 1].to_int() & 0xFF
    let bits = (hi << 8) | lo
    out[i] = Float::reinterpret_from_uint((bits << 16).reinterpret_as_uint())
  }
  out
}

///| Host dense BF16 SiLU-FFN (layer 0): ffn_norm -> gate/up -> silu -> down.
fn hy_host_dense_ffn(m : @engine.GgufMeta, ao : FixedArray[Float], dim : Int,
                      ff : Int, eps : Float) -> FixedArray[Float] {
  let nw = match t_read_f32(m, "blk.0.ffn_norm.weight") { Some(v) => v; None => return ao }
  let x = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(ao, nw, x, dim, 0, eps)
  let wg = match t_read(m, "blk.0.ffn_gate.weight") { Some((b, _)) => b; None => return x }
  let wu = match t_read(m, "blk.0.ffn_up.weight") { Some((b, _)) => b; None => return x }
  let wd = match t_read(m, "blk.0.ffn_down.weight") { Some((b, _)) => b; None => return x }
  moe_host_expert(wg, wu, wd, 30, 30, x, dim, ff)
}

test "P2-5 D-1: bf16_embed_row matches host BF16 decode" {
  if !hy_gguf_present() { println("P2-5 D-1 SKIP"); assert_eq(true, true); return }
  let m = match @engine.read_gguf_meta(HY_MT3_GGUF, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let emb = match t_read(m, "token_embd.weight") { Some((b, _)) => b; None => { assert_eq("ok", "emb"); return } }
  let d_emb = match t_upload(emb) { Some(d) => d; None => { assert_eq("ok", "up emb"); return } }
  let akn = match @engine.load_hy_attn_kernels() { Ok(x) => x; Err(_) => { assert_eq("ok", "akn"); return } }
  let d_out = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "out"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let mut maxdiff : Float = 0.0
  for tok in [0, 1, 9419, 120831] {
    let r = @engine.hy_embed_dev(akn.embed, d_emb, d_out, tok, dim, stream)
    guard r is Ok(_) else { assert_eq("ok", "embed"); return }
    assert_eq(@engine.stream_sync(stream), 0)
    let dev = t_readback(d_out, dim)
    let host = hy_host_bf16_row(emb, tok, dim)
    for i in 0..<dim { let d = (dev[i] - host[i]).abs(); if d > maxdiff { maxdiff = d } }
  }
  println("P2-5 D-1 EMBED: maxdiff=" + maxdiff.to_string())
  assert_eq(maxdiff < (0.000001 : Float), true)
  ignore(@engine.dev_free(d_emb)); ignore(@engine.dev_free(d_out))
  ignore(@engine.stream_destroy(stream))
}

test "P2-5 D-2: dense layer blk.0 full layer matches host" {
  if !hy_gguf_present() { println("P2-5 D-2 SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let half = 64
  let fe = 768
  let ff = 6912
  let qdim = nh * hd
  let kvdim = nkv * hd
  let seq_cap = 8
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let base : Float = 11158840.0
  let ka = match @engine.load_hy_attn_kernels() { Ok(x) => x; Err(_) => { assert_eq("ok", "ka"); return } }
  let km = match @engine.load_moe_kernels() { Ok(x) => x; Err(_) => { assert_eq("ok", "km"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let staging = match @engine.pinned_alloc((32 * 1024 * 1024).to_int64(), 0U, FixedArray::make(1, 0UL)) {
    Ok(h) => h; Err(_) => { assert_eq("ok", "staging"); return }
  }
  let plane = @engine.plane_new(256 * 1024 * 1024, 64 * 1024 * 1024)
  let ring = match @engine.slot_ring_new(128, 2 * 1024 * 1024) { Ok(r) => r; Err(_) => { assert_eq("ok", "ring"); return } }
  @engine.plane_attach_ring(plane, ring)
  let asc = match @engine.hy_attn_scratch_alloc(dim, qdim, kvdim, nh, seq_cap, half, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "asc"); return }
  }
  match @engine.hy_upload_rope_tables(asc.cos_tab, asc.sin_tab, base, half, seq_cap, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope"); return }
  }
  let msc = match @engine.moe_scratch_alloc(dim, fe, 128) { Ok(x) => x; Err(_) => { assert_eq("ok", "msc"); return } }
  let dsc = match @engine.hy_dense_scratch_alloc(dim, ff) { Ok(x) => x; Err(_) => { assert_eq("ok", "dsc"); return } }
  let lw = match @engine.hy_layer_weights_build(m, 0, stream, staging, 32 * 1024 * 1024, path, plane) {
    Ok(x) => x; Err(e) => { println("P2-5 D-2 build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  let kz = FixedArray::make(nkv * seq_cap * hd, (0.0 : Float))
  let kk = match t_upload(t_f32_bytes(kz)) { Some(d) => d; None => { assert_eq("ok", "kk"); return } }
  let vv = match t_upload(t_f32_bytes(kz)) { Some(d) => d; None => { assert_eq("ok", "vv"); return } }
  let ffn_buf = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "ffn"); return } }
  let out_buf = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) { Some(d) => d; None => { assert_eq("ok", "out"); return } }
  let h_host = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { h_host[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  let d_h = match t_upload(t_f32_bytes(h_host)) { Some(d) => d; None => { assert_eq("ok", "h"); return } }
  let r = @engine.hy_layer_dev(ka, km, lw, asc, msc, dsc, plane, d_h, kk, vv, ffn_buf, out_buf,
                                dim, nh, nkv, hd, fe, ff, 128, 8, 0, seq_cap, 2.826, eps, stream)
  guard r is Ok(_) else { assert_eq("ok", "layer"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  let dev_h = t_readback(out_buf, dim)
  // host: attention + dense ffn + residual2
  let an = match t_read_f32(m, "blk.0.attn_norm.weight") { Some(v) => v; None => { assert_eq("ok", "an"); return } }
  let wq = match t_read(m, "blk.0.attn_q.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wq"); return } }
  let wk = match t_read(m, "blk.0.attn_k.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wk"); return } }
  let wv = match t_read(m, "blk.0.attn_v.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wv"); return } }
  let wo = match t_read(m, "blk.0.attn_output.weight") { Some((b, _)) => b; None => { assert_eq("ok", "wo"); return } }
  let qn = match t_read_f32(m, "blk.0.attn_q_norm.weight") { Some(v) => v; None => { assert_eq("ok", "qn"); return } }
  let kn = match t_read_f32(m, "blk.0.attn_k_norm.weight") { Some(v) => v; None => { assert_eq("ok", "kn"); return } }
  let kvK = FixedArray::make(seq_cap * kvdim, (0.0 : Float))
  let kvV = FixedArray::make(seq_cap * kvdim, (0.0 : Float))
  let ao = hy_host_attn(h_host, 0, kvK, kvV, an, wq, wk, wv, wo, qn, kn, dim, nh, nkv, hd, eps, base, 14, 8, 8, 14)
  let ffn = hy_host_dense_ffn(m, ao, dim, ff, eps)
  let host_h = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { host_h[i] = ao[i] + ffn[i] }
  let mut maxrel : Float = 0.0
  for i in 0..<dim {
    let d = (dev_h[i] - host_h[i]).abs()
    let sc = if host_h[i].abs() > (1.0 : Float) { host_h[i].abs() } else { (1.0 : Float) }
    if d / sc > maxrel { maxrel = d / sc }
  }
  println("P2-5 D-2 DENSE: maxrel=" + maxrel.to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.hy_attn_scratch_free(asc))
  ignore(@engine.moe_scratch_free(msc))
  ignore(@engine.hy_dense_scratch_free(dsc))
  @engine.plane_free(plane)
  ignore(@engine.pinned_release(staging))
  for d in [kk, vv, ffn_buf, out_buf, d_h] { ignore(@engine.dev_free(d)) }
  ignore(@engine.stream_destroy(stream))
}
