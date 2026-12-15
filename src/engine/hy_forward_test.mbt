///| P2-5 E/C: 48-layer end-to-end device forward anchored to the host
///| composition (hyv3_forward semantics, pos=0), plus Tier 0 residency
///| accounting and the VRAM headroom assertion.

///| Host full layer dispatcher (dense layer 0 vs MoE layers).
fn hy_host_layer_any(m : @engine.GgufMeta, layer : Int, h : FixedArray[Float],
                      pos : Int, kvK : FixedArray[Float], kvV : FixedArray[Float],
                      dim : Int, nh : Int, nkv : Int, hd : Int, fe : Int, ff : Int,
                      n_exp : Int, topk : Int, scale : Float, eps : Float,
                      base : Float, path : String) -> FixedArray[Float] {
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
  let is_dense = @engine.gguf_tensor(m, pre + "ffn_gate_inp.weight") is None
  let ffn = if is_dense {
    hy_host_dense_ffn(m, ao, dim, ff, eps)
  } else {
    hy_host_moe_ffn(m, layer, ao, dim, fe, n_exp, topk, scale, eps, path)
  }
  let out = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = ao[i] + ffn[i] }
  out
}

test "P2-5 E/C: 48-layer forward matches host + Tier0 residency + VRAM headroom" {
  if !hy_gguf_present() { println("P2-5 E SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let fe = 768
  let ff = 6912
  let n_exp = 128
  let topk = 8
  let kvdim = nkv * hd
  let n_layers = 48
  let kv_cap = 8
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let scale = @engine.gguf_float(m, "hy_v3.expert_weights_scale")
  let base : Float = 11158840.0
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let f = match @engine.hy_forward_build(m, path, n_layers, kv_cap, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("P2-5 E build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  // C-1: Tier 0 byte accounting (~2.17 GiB incl. dense layer-0 FFN)
  let t0 = @engine.plane_tier0_bytes(f.plane)
  println("P2-5 C-1 TIER0: bytes=" + t0.to_string() + " GiB_x100=" + (t0 * 100L / 1073741824L).to_string())
  assert_eq(t0 >= 2147483648L, true)
  assert_eq(t0 <= 2576980377L, true)
  // C-3: key token-independent tensors resident
  let keys = ["token_embd.weight", "output.weight", "blk.0.ffn_gate.weight",
              "blk.1.attn_q.weight", "blk.1.ffn_gate_shexp.weight",
              "blk.1.ffn_gate_inp.weight", "blk.47.attn_q.weight"]
  let mut all_present = true
  for k in keys { if @engine.plane_tier0(f.plane, k) is None { all_present = false } }
  assert_eq(all_present, true)
  // C-2: VRAM headroom >= 512 MiB after the full residency, proven by a
  // successful 512 MiB probe allocation (then freed)
  let probe = FixedArray::make(1, 0UL)
  let prc = @engine.dev_alloc(536870912L, probe)
  println("P2-5 C-2 VRAM: 512MiB probe rc=" + prc.to_string())
  assert_eq(prc, 0)
  ignore(@engine.dev_free(probe[0]))
  // E: device forward
  let tok = 9419
  let (dev_fin, dev_norms) = match @engine.hy_forward_dev(f, tok, stream) {
    Ok(x) => x
    Err(e) => { println("P2-5 E forward: " + @engine.transport_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "forward"); return }
  }
  // host forward port
  let emb = match t_read(m, "token_embd.weight") { Some((b, _)) => b; None => { assert_eq("ok", "emb"); return } }
  let mut h_host = hy_host_bf16_row(emb, tok, dim)
  let host_norms : Array[Float] = []
  for li in 0..<n_layers {
    let kvK = FixedArray::make(kv_cap * kvdim, (0.0 : Float))
    let kvV = FixedArray::make(kv_cap * kvdim, (0.0 : Float))
    h_host = hy_host_layer_any(m, li, h_host, 0, kvK, kvV, dim, nh, nkv, hd, fe, ff, n_exp, topk, scale, eps, base, path)
    if li % 6 == 0 || li == n_layers - 1 {
      let mut ss : Float = 0.0
      for i in 0..<dim { ss = ss + h_host[i] * h_host[i] }
      host_norms.push(@math.powf(ss / Float::from_int(dim), (0.5 : Float)))
    }
  }
  // E-3: all finite
  let mut finite = true
  for i in 0..<dim { if !dev_fin[i].is_finite() { finite = false } }
  assert_eq(finite, true)
  // E-1: final hidden agreement. Over 48 residual layers the device (parallel
  // F32 reduction) and host (sequential F32) accumulate rounding differently;
  // the scale-aware relative L2 error is the correctness gate, element-wise
  // maxrel (floor 1.0) is a gross-bug guard. See L19 v2.1 amendment.
  let mut maxrel : Float = 0.0
  let mut maxabs : Float = 0.0
  let mut ss_d : Float = 0.0
  let mut ss_h : Float = 0.0
  for i in 0..<dim {
    let d = (dev_fin[i] - h_host[i]).abs()
    let s = if h_host[i].abs() > (1.0 : Float) { h_host[i].abs() } else { (1.0 : Float) }
    if d / s > maxrel { maxrel = d / s }
    if d > maxabs { maxabs = d }
    ss_d = ss_d + (dev_fin[i] - h_host[i]) * (dev_fin[i] - h_host[i])
    ss_h = ss_h + h_host[i] * h_host[i]
  }
  let rel_l2 = @math.powf(ss_d / ss_h, (0.5 : Float))
  // E-2: per-6-layer RMS norms relative error
  let mut nmax : Float = 0.0
  let norms_ok = dev_norms.length() == host_norms.length()
  if norms_ok {
    for j in 0..<dev_norms.length() {
      let d = (dev_norms[j] - host_norms[j]).abs()
      let s = if host_norms[j].abs() > (1.0 : Float) { host_norms[j].abs() } else { (1.0 : Float) }
      if d / s > nmax { nmax = d / s }
    }
  }
  let mut nd = "P2-5 E NORMS dev=["
  for j in 0..<dev_norms.length() { nd = nd + dev_norms[j].to_string() + "," }
  nd = nd + "] host=["
  for j in 0..<host_norms.length() { nd = nd + host_norms[j].to_string() + "," }
  println(nd + "]")
  println("P2-5 E FORWARD: rel_l2=" + rel_l2.to_string() + " maxrel=" + maxrel.to_string() +
    " maxabs=" + maxabs.to_string() + " norms_maxrel=" + nmax.to_string() + " norms_n=" + dev_norms.length().to_string())
  assert_eq(rel_l2 < (0.00001 : Float), true)
  assert_eq(maxrel < (0.001 : Float), true)
  assert_eq(norms_ok, true)
  assert_eq(nmax < (0.001 : Float), true)
  @engine.hy_forward_free(f)
  ignore(@engine.stream_destroy(stream))
}
