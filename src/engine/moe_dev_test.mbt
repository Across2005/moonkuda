///| P2-4: the device MoE FFN block against a host port of src/hy_v3.mbt
///| (hv_route + hv_expert_ffn + hv_shared_ffn) on the REAL hy-mt3 blk.1
///| weights. The host port reads only the selected expert slices (at
///| tensor_file_offset + e * slice_bytes) through the CPU oracle.

const HY_MT3_GGUF : String = "E:/A3.8/release/moonkuda/models/moe/hy-mt3-30b-a3b-q4km.gguf"

///| Top-k by descending value, stable for ties (host port of hv_topk).
fn moe_host_topk(sel : FixedArray[Float], k : Int) -> Array[Int] {
  let idx : Array[Int] = []
  for i in 0..<sel.length() { idx.push(i) }
  for i in 1..<idx.length() {
    let cur = idx[i]
    let mut j = i - 1
    while j >= 0 && sel[idx[j]] < sel[cur] {
      idx[j + 1] = idx[j]
      j = j - 1
    }
    idx[j + 1] = cur
  }
  let out : Array[Int] = []
  for i in 0..<k { out.push(idx[i]) }
  out
}

///| Host F32 GEMV over a row-major [m][k] matrix (the router layout).
fn moe_host_gemv_f32(w : FixedArray[Float], x : FixedArray[Float],
                      y : FixedArray[Float], m : Int, k : Int) -> Unit {
  for r in 0..<m {
    let mut acc : Float = 0.0
    for i in 0..<k { acc = acc + w[r * k + i] * x[i] }
    y[r] = acc
  }
}

///| Read one expert slice straight from the GGUF file.
fn moe_read_slice(path : String, off : Int64, n : Int) -> FixedArray[Byte]? {
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  let buf = FixedArray::make(n, (0 : Byte))
  let got = @ffi.moonku_read_file_at(pb, path.length(), off, buf, n)
  if got != n { return None }
  Some(buf)
}

///| Host SiLU-FFN over raw quantized slices: gate/up (m=fe,k=dim) ->
///| silu(gate)*up -> down (m=dim,k=fe). Returns the dim-vector output.
fn moe_host_expert(wg : FixedArray[Byte], wu : FixedArray[Byte],
                    wd : FixedArray[Byte], tg : Int, td : Int,
                    x : FixedArray[Float], dim : Int, fe : Int) -> FixedArray[Float] {
  let g = FixedArray::make(fe, (0.0 : Float))
  let u = FixedArray::make(fe, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(wg, x, g, fe, dim, tg))
  ignore(@engine.oracle_gemv_quantized(wu, x, u, fe, dim, tg))
  let act = FixedArray::make(fe, (0.0 : Float))
  for i in 0..<fe { act[i] = g[i] * t_sigmoid(g[i]) * u[i] }
  let out = FixedArray::make(dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(wd, act, out, dim, fe, td))
  out
}

test "P2-4: device MoE FFN matches host on real hy-mt3 blk.1" {
  let path = HY_MT3_GGUF
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  if @ffi.moonku_file_size(pb, path.length()) <= 0L {
    println("P2-4 SKIP: hy-mt3 gguf absent"); assert_eq(true, true); return
  }
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { println("P2-4 FAIL: gguf parse"); assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let fe = 768
  let n_exp = 128
  let topk = 8
  let scale = @engine.gguf_float(m, "hy_v3.expert_weights_scale")
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let kn = match @engine.load_moe_kernels() {
    Ok(x) => x; Err(e) => { println("P2-4 load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let pre = "blk.1."
  // Tier 0 uploads (F32 norm/router/bias + BF16 shared expert)
  let norm_b = match t_read(m, pre + "ffn_norm.weight") { Some((b, _)) => b; None => { assert_eq("ok", "norm"); return } }
  let router_b = match t_read(m, pre + "ffn_gate_inp.weight") { Some((b, _)) => b; None => { assert_eq("ok", "router"); return } }
  let bias_b = match t_read(m, pre + "exp_probs_b") { Some((b, _)) => b; None => { assert_eq("ok", "bias"); return } }
  let shg_b = match t_read(m, pre + "ffn_gate_shexp.weight") { Some((b, _)) => b; None => { assert_eq("ok", "shg"); return } }
  let shu_b = match t_read(m, pre + "ffn_up_shexp.weight") { Some((b, _)) => b; None => { assert_eq("ok", "shu"); return } }
  let shd_b = match t_read(m, pre + "ffn_down_shexp.weight") { Some((b, _)) => b; None => { assert_eq("ok", "shd"); return } }
  let d_norm = match t_upload(norm_b) { Some(d) => d; None => { assert_eq("ok", "up norm"); return } }
  let d_router = match t_upload(router_b) { Some(d) => d; None => { assert_eq("ok", "up router"); return } }
  let d_bias = match t_upload(bias_b) { Some(d) => d; None => { assert_eq("ok", "up bias"); return } }
  let d_shg = match t_upload(shg_b) { Some(d) => d; None => { assert_eq("ok", "up shg"); return } }
  let d_shu = match t_upload(shu_b) { Some(d) => d; None => { assert_eq("ok", "up shu"); return } }
  let d_shd = match t_upload(shd_b) { Some(d) => d; None => { assert_eq("ok", "up shd"); return } }
  // expert tensor descriptors (3D: ne2 is the expert axis)
  let tg = match @engine.gguf_tensor(m, pre + "ffn_gate_exps.weight") { Some(t) => t; None => { assert_eq("ok", "tg"); return } }
  let tu = match @engine.gguf_tensor(m, pre + "ffn_up_exps.weight") { Some(t) => t; None => { assert_eq("ok", "tu"); return } }
  let td = match @engine.gguf_tensor(m, pre + "ffn_down_exps.weight") { Some(t) => t; None => { assert_eq("ok", "td"); return } }
  let g_slice = @engine.tensor_bytes(tg) / tg.dims[2]
  let u_slice = @engine.tensor_bytes(tu) / tu.dims[2]
  let d_slice = @engine.tensor_bytes(td) / td.dims[2]
  let gate_exps = @engine.moe_expert_tensor_new(@engine.tensor_file_offset(m, tg), g_slice, tg.ggml_type)
  let up_exps = @engine.moe_expert_tensor_new(@engine.tensor_file_offset(m, tu), u_slice, tu.ggml_type)
  let down_exps = @engine.moe_expert_tensor_new(@engine.tensor_file_offset(m, td), d_slice, td.ggml_type)
  let w = @engine.moe_weights_new(d_norm, d_router, d_bias, d_shg, d_shu, d_shd,
                                   gate_exps, up_exps, down_exps, path, 1)
  // plane + slot ring
  let plane = @engine.plane_new(256 * 1024 * 1024, 64 * 1024 * 1024)
  let ring = match @engine.slot_ring_new(128, 2 * 1024 * 1024) {
    Ok(r) => r; Err(e) => { println("P2-4 ring: " + @engine.transport_error_string(e)); assert_eq("ok", "ring"); return }
  }
  @engine.plane_attach_ring(plane, ring)
  let sc = match @engine.moe_scratch_alloc(dim, fe, n_exp) {
    Ok(x) => x; Err(e) => { println("P2-4 scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  // deterministic input token state
  let x = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { x[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  let d_x = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok", "up x"); return } }
  let d_out = match t_upload(t_f32_bytes(FixedArray::make(dim, (0.0 : Float)))) {
    Some(d) => d; None => { assert_eq("ok", "up out"); return }
  }
  let route = match @engine.moe_ffn_dev(kn, plane, w, sc, d_x, d_out, dim, fe,
                                         n_exp, topk, scale, eps, stream) {
    Ok(r) => r
    Err(e) => { println("P2-4 moe: " + @engine.transport_error_string(e)); assert_eq("ok", "moe"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let dev_out = t_readback(d_out, dim)
  // ---- host reference ----
  let norm_w = t2_f32_vec(norm_b, dim)
  let router_w = t2_f32_vec(router_b, n_exp * dim)
  let bias_w = t2_f32_vec(bias_b, n_exp)
  let xn = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(x, norm_w, xn, dim, 0, eps)
  let logits = FixedArray::make(n_exp, (0.0 : Float))
  moe_host_gemv_f32(router_w, xn, logits, n_exp, dim)
  let probs = FixedArray::make(n_exp, (0.0 : Float))
  let sel = FixedArray::make(n_exp, (0.0 : Float))
  for i in 0..<n_exp {
    probs[i] = t_sigmoid(logits[i])
    sel[i] = probs[i] + bias_w[i]
  }
  let picked = moe_host_topk(sel, topk)
  let mut sum : Float = 0.0
  for e in picked { sum = sum + probs[e] }
  // ascending execution order with aligned weights (same rule as device)
  let h_experts : Array[Int] = []
  let h_weights : Array[Float] = []
  for e in picked {
    h_experts.push(e)
    h_weights.push(probs[e] / sum * scale)
  }
  for i in 1..<h_experts.length() {
    let ce = h_experts[i]
    let cw = h_weights[i]
    let mut j = i - 1
    while j >= 0 && h_experts[j] > ce {
      h_experts[j + 1] = h_experts[j]
      h_weights[j + 1] = h_weights[j]
      j = j - 1
    }
    h_experts[j + 1] = ce
    h_weights[j + 1] = cw
  }
  // shared expert (BF16)
  let sh_out = moe_host_expert(shg_b, shu_b, shd_b, 30, 30, xn, dim, fe)
  // routed experts: read only the selected slices
  let acc = FixedArray::make(dim, (0.0 : Float))
  for j in 0..<topk {
    let e = h_experts[j]
    let wg = match moe_read_slice(path, gate_exps.file_off + (e * g_slice).to_int64(), g_slice) {
      Some(b) => b; None => { assert_eq("ok", "slice g"); return }
    }
    let wu = match moe_read_slice(path, up_exps.file_off + (e * u_slice).to_int64(), u_slice) {
      Some(b) => b; None => { assert_eq("ok", "slice u"); return }
    }
    let wd = match moe_read_slice(path, down_exps.file_off + (e * d_slice).to_int64(), d_slice) {
      Some(b) => b; None => { assert_eq("ok", "slice d"); return }
    }
    let eo = moe_host_expert(wg, wu, wd, tg.ggml_type, td.ggml_type, xn, dim, fe)
    for i in 0..<dim { acc[i] = acc[i] + h_weights[j] * eo[i] }
  }
  let host_out = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { host_out[i] = sh_out[i] + acc[i] }
  // ---- assertions ----
  let mut idx_ok = true
  let mut wmax : Float = 0.0
  let mut got_e = ""
  let mut got_h = ""
  for j in 0..<topk {
    got_e = got_e + route.experts[j].to_string() + ","
    got_h = got_h + h_experts[j].to_string() + ","
    if route.experts[j] != h_experts[j] { idx_ok = false }
    let dw = (route.weights[j] - h_weights[j]).abs()
    let sw = if h_weights[j].abs() > (1.0 : Float) { h_weights[j].abs() } else { (1.0 : Float) }
    if dw / sw > wmax { wmax = dw / sw }
  }
  let mut maxrel : Float = 0.0
  for i in 0..<dim {
    let d = (dev_out[i] - host_out[i]).abs()
    let s = if host_out[i].abs() > (1.0 : Float) { host_out[i].abs() } else { (1.0 : Float) }
    if d / s > maxrel { maxrel = d / s }
  }
  println("P2-4 MOE: experts_dev=" + got_e + " experts_host=" + got_h)
  println("P2-4 MOE: weight_maxrel=" + wmax.to_string() + " out_maxrel=" + maxrel.to_string() +
    " dev0=" + dev_out[0].to_string() + " host0=" + host_out[0].to_string())
  println("P2-4 MOE PLANE: " + @engine.plane_stats(plane))
  assert_eq(idx_ok, true)
  assert_eq(wmax < (0.00001 : Float), true)
  assert_eq(maxrel < (0.00001 : Float), true)
  // cleanup
  ignore(@engine.moe_scratch_free(sc))
  @engine.plane_free(plane)
  for d in [d_norm, d_router, d_bias, d_shg, d_shu, d_shd, d_x, d_out] {
    ignore(@engine.dev_free(d))
  }
  ignore(@engine.stream_destroy(stream))
}

