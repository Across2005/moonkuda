///| Q0-1e (P1-5) assertions: device SSM step vs the validated host
///| reference on the real 0.8B blk.1 recurrent weights.
///| Host gemv uses oracle_gemv_quantized (authoritative dequant);
///| conv ring / l2norm / gate scalars / delta rule are ported 1:1 from
///| src/ssm.mbt semantics (see ssm_ptx.mbt header for the chain).
///| Two consecutive tokens verify ring pos advance and state accumulation.

fn t_l2norm(x : FixedArray[Float], off : Int, n : Int, eps : Float) -> Unit {
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[off + i] * x[off + i] }
  let inv = (1.0 : Float) / @math.powf(ss + eps, (0.5 : Float))
  for i in 0..<n { x[off + i] = x[off + i] * inv }
}

fn t_softplus(x : Float) -> Float {
  if x > (20.0 : Float) { x } else { @math.ln_1pf(@math.expf(x)) }
}

///| Port of DeltaState::step for one value head (row j = value dim j,
///| col i = key dim i). Mutates `state` in place; writes out[h*ss + j].
fn t_delta_step(state : FixedArray[Float], q : FixedArray[Float],
                  k : FixedArray[Float], v : FixedArray[Float],
                  h : Int, kh : Int, ss : Int, beta : Float, gate : Float,
                  scale : Float, out : FixedArray[Float]) -> Unit {
  let base = h * ss * ss
  let decay = @math.expf(gate)
  for i in 0..<(ss * ss) { state[base + i] = state[base + i] * decay }
  for j in 0..<ss {
    let mut acc : Float = 0.0
    for i in 0..<ss { acc = acc + state[base + j * ss + i] * k[kh * ss + i] }
    let d = (v[h * ss + j] - acc) * beta
    for i in 0..<ss {
      state[base + j * ss + i] = state[base + j * ss + i] + k[kh * ss + i] * d
    }
  }
  for j in 0..<ss {
    let mut acc : Float = 0.0
    for i in 0..<ss { acc = acc + state[base + j * ss + i] * q[kh * ss + i] }
    out[h * ss + j] = acc * scale
  }
}

///| Max abs diff over n elements.
fn t_maxdiff(a : FixedArray[Float], b : FixedArray[Float], n : Int) -> Float {
  let mut mx : Float = 0.0
  for i in 0..<n {
    let d = (a[i] - b[i]).abs()
    if d > mx { mx = d }
  }
  mx
}

fn t_ssm_check(seq_tokens : Int) -> Result[String, String] {
  let layer = 1
  let pre = "blk." + layer.to_string() + "."
  let dim = 1024
  let hk = 16
  let hv = 16
  let ss = 128
  let inner = 2048
  let conv_dim = 2 * hk * ss + hv * ss
  let kernel = 4
  let eps : Float = 0.000001
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => return Err("gguf parse")
  }
  let kn = match @engine.load_ssm_kernels() {
    Ok(x) => x; Err(e) => return Err("kernel load: " + @engine.transport_error_string(e))
  }
  // raw quantized tensors
  let qkv_raw = match t_read(m, pre + "attn_qkv_gate.weight") {
    Some((b, _)) => b; None => return Err("missing attn_qkv_gate")
  }
  let ba_raw = match t_read(m, pre + "ssm_beta_alpha.weight") {
    Some((b, _)) => b; None => return Err("missing ssm_beta_alpha")
  }
  let out_raw = match t_read(m, pre + "ssm_out.weight") {
    Some((b, _)) => b; None => return Err("missing ssm_out")
  }
  // f32 tensors
  let attn_norm = match t_read_f32(m, pre + "attn_norm.weight") {
    Some(v) => v; None => return Err("missing attn_norm")
  }
  let convw = match t_read_f32(m, pre + "ssm_conv1d.weight") {
    Some(v) => v; None => return Err("missing ssm_conv1d")
  }
  let ssm_a = match t_read_f32(m, pre + "ssm_a") {
    Some(v) => v; None => return Err("missing ssm_a")
  }
  let dt_bias = match t_read_f32(m, pre + "ssm_dt.bias") {
    Some(v) => v; None => return Err("missing ssm_dt.bias")
  }
  let ssm_norm = match t_read_f32(m, pre + "ssm_norm.weight") {
    Some(v) => v; None => return Err("missing ssm_norm")
  }
  // device uploads
  let d_qkv = match t_upload(qkv_raw) { Some(d) => d; None => return Err("upload qkv") }
  let d_ba = match t_upload(ba_raw) { Some(d) => d; None => return Err("upload ba") }
  let d_out = match t_upload(out_raw) { Some(d) => d; None => return Err("upload out") }
  let d_an = match t_upload(t_f32_bytes(attn_norm)) { Some(d) => d; None => return Err("upload an") }
  let d_cv = match t_upload(t_f32_bytes(convw)) { Some(d) => d; None => return Err("upload conv") }
  let d_sa = match t_upload(t_f32_bytes(ssm_a)) { Some(d) => d; None => return Err("upload sa") }
  let d_dt = match t_upload(t_f32_bytes(dt_bias)) { Some(d) => d; None => return Err("upload dt") }
  let d_sn = match t_upload(t_f32_bytes(ssm_norm)) { Some(d) => d; None => return Err("upload sn") }
  let w = @engine.ssm_weights_new(d_an, d_qkv, d_ba, d_cv, d_sa, d_dt, d_sn, d_out)
  let s = match @engine.ssm_scratch_alloc(dim, conv_dim, inner, hk, hv, ss) {
    Ok(x) => x; Err(e) => return Err("scratch: " + @engine.transport_error_string(e))
  }
  // zero-initialized state (dev_alloc does not zero)
  let ringz = FixedArray::make(conv_dim * kernel, (0.0 : Float))
  let d_ring = match t_upload(t_f32_bytes(ringz)) { Some(d) => d; None => return Err("upload ring") }
  let dstate = FixedArray::make(hv * ss * ss, (0.0 : Float))
  let d_dstate0 = match t_upload(t_f32_bytes(dstate)) { Some(d) => d; None => return Err("upload delta") }
  // host ring / state copies (device values mirrored)
  let ring = FixedArray::make(conv_dim * kernel, (0.0 : Float))
  let hstate = FixedArray::make(hv * ss * ss, (0.0 : Float))
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { return Err("stream") }
  let mut report = ""
  for tok in 0..<seq_tokens {
    let pos = tok
    let hidden = FixedArray::make(dim, (0.0 : Float))
    for i in 0..<dim {
      hidden[i] = @math.sinf(Float::from_int(i) * (0.37 : Float) + Float::from_int(tok) * (0.9 : Float)) * (0.8 : Float)
    }
    let d_hidden = match t_upload(t_f32_bytes(hidden)) {
      Some(d) => d; None => return Err("upload hidden")
    }
    match @engine.ssm_step_dev(kn, w, s, d_hidden, d_ring, d_dstate0,
                                 dim, conv_dim, inner, hk, hv, ss, kernel,
                                 pos, eps, stream) {
      Ok(_) => ()
      Err(e) => return Err("step: " + @engine.transport_error_string(e))
    }
    let ydev = FixedArray::make(dim, (0.0 : Float))
    if @engine.d2h_async(ydev, s.y, (dim * 4).to_int64(), stream) != 0 { return Err("d2h y") }
    if @engine.stream_sync(stream) != 0 { return Err("sync y") }
    // stage readbacks
    let dconv = t_readback(s.conv_out, conv_dim)
    let dq = t_readback(s.q, hk * ss)
    let dk = t_readback(s.k, hk * ss)
    let dst = t_readback(d_dstate0, hv * ss * ss)
    // ---- host reference ----
    let x = FixedArray::make(dim, (0.0 : Float))
    t_rmsnorm(hidden, attn_norm, x, dim, 0, eps)
    let qkvz = FixedArray::make(conv_dim + inner, (0.0 : Float))
    if !(@engine.oracle_gemv_quantized(qkv_raw, x, qkvz, conv_dim + inner, dim, 8)) {
      return Err("oracle qkvz failed")
    }
    // conv: write slot pos, tap oldest-first, silu
    for c in 0..<conv_dim { ring[pos * conv_dim + c] = qkvz[c] }
    let conv_out = FixedArray::make(conv_dim, (0.0 : Float))
    for c in 0..<conv_dim {
      let mut acc : Float = 0.0
      for t in 0..<kernel {
        let slot = (pos + 1 + t) % kernel
        acc = acc + ring[slot * conv_dim + c] * convw[c * kernel + t]
      }
      conv_out[c] = acc * t_sigmoid(acc)
    }
    // q/k l2norm segments (host operates on copies)
    let hq = FixedArray::make(hk * ss, (0.0 : Float))
    let hk_ = FixedArray::make(hk * ss, (0.0 : Float))
    for i in 0..<(hk * ss) { hq[i] = conv_out[i] }
    for i in 0..<(hk * ss) { hk_[i] = conv_out[hk * ss + i] }
    for h in 0..<hk {
      t_l2norm(hq, h * ss, ss, eps)
      t_l2norm(hk_, h * ss, ss, eps)
    }
    let vvec = FixedArray::make(hv * ss, (0.0 : Float))
    for i in 0..<(hv * ss) { vvec[i] = conv_out[2 * hk * ss + i] }
    // beta / gate scalars
    let ba = FixedArray::make(2 * hv, (0.0 : Float))
    if !(@engine.oracle_gemv_quantized(ba_raw, x, ba, 2 * hv, dim, 8)) {
      return Err("oracle beta alpha failed")
    }
    let beta = FixedArray::make(hv, (0.0 : Float))
    let gate = FixedArray::make(hv, (0.0 : Float))
    for h in 0..<hv {
      beta[h] = t_sigmoid(ba[h])
      gate[h] = t_softplus(ba[hv + h] + dt_bias[h]) * ssm_a[h]
    }
    // delta rule per value head (kh = h % hk)
    let hout = FixedArray::make(inner, (0.0 : Float))
    let scale = (1.0 : Float) / @math.powf(Float::from_int(ss), (0.5 : Float))
    for h in 0..<hv {
      t_delta_step(hstate, hq, hk_, vvec, h, h % hk, ss, beta[h], gate[h], scale, hout)
    }
    // per-head gated rms norm with z
    let gated = FixedArray::make(inner, (0.0 : Float))
    for h in 0..<hv {
      let mut ssq : Float = 0.0
      for d in 0..<ss { ssq = ssq + hout[h * ss + d] * hout[h * ss + d] }
      let inv = (1.0 : Float) / @math.powf(ssq / Float::from_int(ss) + eps, (0.5 : Float))
      for d in 0..<ss {
        let zv = qkvz[conv_dim + h * ss + d]
        gated[h * ss + d] = hout[h * ss + d] * inv * ssm_norm[d] * (zv * t_sigmoid(zv))
      }
    }
    let proj = FixedArray::make(dim, (0.0 : Float))
    if !(@engine.oracle_gemv_quantized(out_raw, gated, proj, dim, inner, 8)) {
      return Err("oracle ssm out failed")
    }
    let yhost = FixedArray::make(dim, (0.0 : Float))
    for i in 0..<dim { yhost[i] = hidden[i] + proj[i] }
    // ---- compare ----
    let mut maxrel : Float = 0.0
    for i in 0..<dim {
      let d = (ydev[i] - yhost[i]).abs()
      let sc = if yhost[i].abs() > (1.0 : Float) { yhost[i].abs() } else { (1.0 : Float) }
      if d / sc > maxrel { maxrel = d / sc }
    }
    let cdiff = t_maxdiff(dconv, conv_out, conv_dim)
    let qdiff = t_maxdiff(dq, hq, hk * ss)
    let kdiff = t_maxdiff(dk, hk_, hk * ss)
    let sdiff = t_maxdiff(dst, hstate, hv * ss * ss)
    println("P1-5 TOK" + tok.to_string() + ": maxrel=" + maxrel.to_string() +
      " conv_diff=" + cdiff.to_string() + " q_diff=" + qdiff.to_string() +
      " k_diff=" + kdiff.to_string() + " state_diff=" + sdiff.to_string())
    report = report + "TOK" + tok.to_string() + " maxrel=" + maxrel.to_string()
    if !(maxrel < (0.00001 : Float)) { return Err("token " + tok.to_string() + " maxrel too large") }
    if !((t_maxdiff(dconv, conv_out, conv_dim) < (0.00001 : Float)) &&
         (t_maxdiff(dq, hq, hk * ss) < (0.00001 : Float)) &&
         (t_maxdiff(dk, hk_, hk * ss) < (0.00001 : Float)) &&
         (t_maxdiff(dst, hstate, hv * ss * ss) < (0.00001 : Float))) {
      return Err("token " + tok.to_string() + " stage diff too large")
    }
    ignore(@engine.dev_free(d_hidden))
  }
  ignore(@engine.ssm_scratch_free(s))
  for dp in [d_qkv, d_ba, d_out, d_an, d_cv, d_sa, d_dt, d_sn, d_ring, d_dstate0] {
    ignore(@engine.dev_free(dp))
  }
  ignore(@engine.stream_destroy(stream))
  Ok(report)
}


test "P1-5: device SSM step matches host reference on real blk.1 weights (2 tokens)" {
  if !@engine.qwen08b_gguf_present() { println("P1-5 SKIP"); assert_eq(true, true); return }
  match t_ssm_check(2) {
    Err(msg) => { println("P1-5 FAIL: " + msg); assert_eq("ssm verified", "failed: " + msg) }
    Ok(_) => assert_eq(true, true)
  }
}

test "P1-5 probe: which stage fails for ssm_gate" {
  match @engine.transport_init() {
    Err(e) => { println("PROBE5 init fail: " + @engine.transport_error_string(e)); return }
    Ok(_) => ()
  }
  let m = @engine.load_kernel(@engine.PTX_SSM_GATE, "ssm_gate")
  match m {
    Ok(_) => println("PROBE5: module+entry ok")
    Err(e) => println("PROBE5: " + @engine.transport_error_string(e))
  }
}
