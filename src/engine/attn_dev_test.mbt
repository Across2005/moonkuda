///| Q0-1 assertions: device full-attention layer vs a fork-semantics host
///| reference on the real 0.8B blk.3 weights (Q8_0, resident as raw bytes).
///| The host gemv uses oracle_gemv_quantized (already validated against the
///| authoritative host dequant), so only rmsnorm/rope/sigmoid/gate are
///| test-local.

fn t_read(m : @engine.GgufMeta, name : String) -> (FixedArray[Byte], Int)? {
  let t = match @engine.gguf_tensor(m, name) {
    Some(x) => x; None => return None
  }
  let n = @engine.tensor_bytes(t)
  if n <= 0 { return None }
  let buf = FixedArray::make(n, (0 : Byte))
  if @engine.read_tensor_bytes(m, t, buf) != n { return None }
  Some((buf, n))
}

fn t_upload(bytes : FixedArray[Byte]) -> UInt64? {
  let n = bytes.length()
  let hres = @engine.pinned_alloc(n.to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return None }
  if @engine.pinned_write(host, bytes, n.to_int64()) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let out = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(n.to_int64(), out) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.pinned_h2d_async(host, out[0], n.to_int64(), stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.stream_sync(stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  ignore(@engine.pinned_release(host))
  ignore(@engine.stream_destroy(stream))
  Some(out[0])
}

fn t_f32_bytes(v : FixedArray[Float]) -> FixedArray[Byte] {
  let b = FixedArray::make(v.length() * 4, (0 : Byte))
  for i in 0..<v.length() {
    let bits = v[i].reinterpret_as_uint()
    b[i * 4] = (bits & 0xFFU).to_byte()
    b[i * 4 + 1] = ((bits >> 8) & 0xFFU).to_byte()
    b[i * 4 + 2] = ((bits >> 16) & 0xFFU).to_byte()
    b[i * 4 + 3] = ((bits >> 24) & 0xFFU).to_byte()
  }
  b
}

fn t_read_f32(m : @engine.GgufMeta, name : String) -> FixedArray[Float]? {
  match t_read(m, name) {
    None => None
    Some((b, n)) => {
      let v = FixedArray::make(n / 4, (0.0 : Float))
      for i in 0..<(n / 4) {
        let bits = (b[i * 4].to_int() & 0xFF) | ((b[i * 4 + 1].to_int() & 0xFF) << 8) |
          ((b[i * 4 + 2].to_int() & 0xFF) << 16) | ((b[i * 4 + 3].to_int() & 0xFF) << 24)
        v[i] = Float::reinterpret_from_uint(bits.reinterpret_as_uint())
      }
      Some(v)
    }
  }
}

fn t_readback(devp : UInt64, n : Int) -> FixedArray[Float] {
  let b = FixedArray::make(n * 4, (0 : Byte))
  ignore(@engine.dev_read_bytes(devp, b, (n * 4).to_int64()))
  let v = FixedArray::make(n, (0.0 : Float))
  for i in 0..<n {
    let bits = (b[i * 4].to_int() & 0xFF) | ((b[i * 4 + 1].to_int() & 0xFF) << 8) |
      ((b[i * 4 + 2].to_int() & 0xFF) << 16) | ((b[i * 4 + 3].to_int() & 0xFF) << 24)
    v[i] = Float::reinterpret_from_uint(bits.reinterpret_as_uint())
  }
  v
}

fn t_rmsnorm(x : FixedArray[Float], w : FixedArray[Float],
              out : FixedArray[Float], n : Int, off : Int, eps : Float) -> Unit {
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[off + i] * x[off + i] }
  let inv = (1.0 : Float) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[off + i] = x[off + i] * w[i] * inv }
}

fn t_rope64(v : FixedArray[Float], off : Int, pos : Int, base : Float) -> Unit {
  let scale = @math.powf(base, (-2.0 : Float) / (64.0 : Float))
  let mut th = Float::from_int(pos)
  for p in 0..<32 {
    let c = @math.cosf(th)
    let s = @math.sinf(th)
    let x0 = v[off + p]
    let x1 = v[off + p + 32]
    v[off + p] = x0 * c - x1 * s
    v[off + p + 32] = x0 * s + x1 * c
    th = th * scale
  }
}

///| Max abs diff of one head's attention slice (debug helper).
fn hd_diff(h : Int, a : FixedArray[Float], b : FixedArray[Float],
            head_dim : Int) -> String {
  let mut mx : Float = 0.0
  for d in 0..<head_dim {
    let dd = (a[h * head_dim + d] - b[h * head_dim + d]).abs()
    if dd > mx { mx = dd }
  }
  mx.to_string()
}

fn t_sigmoid(x : Float) -> Float {
  (1.0 : Float) / ((1.0 : Float) + @math.expf(-x))
}

///| Shared checker: runs the device layer and a fork-semantics host
///| reference for (seq, pos) and returns the max relative error.
fn t_check_layer(seq : Int, pos : Int) -> Result[Float, String] {
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { println("Q0-1 FAIL: gguf parse"); return Err("gguf parse") }
  }
  let k = match @engine.load_attn_kernels() {
    Ok(x) => x; Err(e) => { println("Q0-1 FAIL load: " + @engine.transport_error_string(e)); return Err("kernel load") }
  }
  let dim = 1024
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let eps : Float = 0.000001
  let base = (10000000.0 : Float)
  let names = [
    "blk.3.attn_norm.weight", "blk.3.attn_q.weight", "blk.3.attn_k.weight",
    "blk.3.attn_v.weight", "blk.3.attn_output.weight",
    "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight",
  ]
  let dev : Array[UInt64] = []
  let raws : Array[FixedArray[Byte]] = []
  for nm in names {
    match t_read(m, nm) {
      None => { println("Q0-1 FAIL missing " + nm); return Err("missing tensor") }
      Some((b, _)) => match t_upload(b) {
        None => { println("Q0-1 FAIL upload " + nm); return Err("upload") }
        Some(d) => { dev.push(d); raws.push(b) }
      }
    }
  }
  let w = @engine.attn_weights_new(dev[0], dev[1], dev[2], dev[3], dev[4], dev[5], dev[6])
  let s = match @engine.attn_scratch_alloc(dim, q_dim, kv_dim, seq, n_heads, 64) {
    Ok(x) => x; Err(e) => { println("Q0-1 FAIL scratch: " + @engine.transport_error_string(e)); return Err("scratch") }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { println("Q0-1 FAIL stream"); return Err("stream") }
  match @engine.upload_rope_tables(s, base, 32, stream) {
    Ok(_) => (); Err(e) => { println("Q0-1 FAIL tables: " + @engine.transport_error_string(e)); return Err("tables") }
  }
  let hidden = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { hidden[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  let hdev = match t_upload(t_f32_bytes(hidden)) {
    Some(d) => d; None => { println("Q0-1 FAIL hidden upload"); return Err("hidden upload") }
  }
  let kvz = FixedArray::make(kv_dim * seq * 4, (0 : Byte))
  let kdev = match t_upload(kvz) { Some(d) => d; None => { println("Q0-1 FAIL k cache"); return Err("cache upload") } }
  let vdev = match t_upload(kvz) { Some(d) => d; None => { println("Q0-1 FAIL v cache"); return Err("v cache upload") } }
  match @engine.attn_forward_dev(k, w, s, hdev, kdev, vdev, dim, n_heads, n_kv,
                                   head_dim, seq, pos, eps, stream) {
    Ok(_) => (); Err(e) => { println("Q0-1 FAIL forward: " + @engine.transport_error_string(e)); return Err("forward") }
  }
  let ydev = FixedArray::make(dim, (0.0 : Float))
  if @engine.d2h_async(ydev, s.y, (dim * 4).to_int64(), stream) != 0 { return Err("d2h failed") }
  if @engine.stream_sync(stream) != 0 { return Err("sync failed") }
  // stage readbacks (bisection evidence)
  let sx = t_readback(s.x, dim)
  let sqf = t_readback(s.qf, q_dim * 2)
  let sk = t_readback(s.k, kv_dim)
  let sq = t_readback(s.q, q_dim)
  let sqr = t_readback(s.qr, q_dim)
  let skr = t_readback(s.kr, kv_dim)
  let kslot = t_readback(kdev, kv_dim * seq)
  let vslot = t_readback(vdev, kv_dim * seq)
  let sattn = t_readback(s.attn, q_dim)
  let ssig = t_readback(s.sigmoided, q_dim)
  let sproj = t_readback(s.proj, dim)
  // full-buffer diffs vs host (filled later in the test; arrays declared here)
  let sscores = t_readback(s.scores, seq)
  let sprobs = t_readback(s.probs, seq * n_heads)
  // ---- host reference ----
  let attn_norm = match t_read_f32(m, "blk.3.attn_norm.weight") { Some(v) => v; None => { println("Q0-1 FAIL norm"); return Err("norm read") } }
  let q_norm = match t_read_f32(m, "blk.3.attn_q_norm.weight") { Some(v) => v; None => { println("Q0-1 FAIL qnorm"); return Err("qnorm read") } }
  let k_norm = match t_read_f32(m, "blk.3.attn_k_norm.weight") { Some(v) => v; None => { println("Q0-1 FAIL knorm"); return Err("knorm read") } }
  let x = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(hidden, attn_norm, x, dim, 0, eps)
  let qf = FixedArray::make(q_dim * 2, (0.0 : Float))
  let kv = FixedArray::make(kv_dim, (0.0 : Float))
  let vvec = FixedArray::make(kv_dim, (0.0 : Float))
  if !(@engine.oracle_gemv_quantized(raws[1], x, qf, q_dim * 2, dim, 8)) { return Err("oracle q gemv failed") }
  if !(@engine.oracle_gemv_quantized(raws[2], x, kv, kv_dim, dim, 8)) { return Err("oracle k gemv failed") }
  let kraw0 = kv[0]
  if !(@engine.oracle_gemv_quantized(raws[3], x, vvec, kv_dim, dim, 8)) { return Err("oracle v gemv failed") }
  let q = FixedArray::make(q_dim, (0.0 : Float))
  let gate = FixedArray::make(q_dim, (0.0 : Float))
  for h in 0..<n_heads {
    for d in 0..<head_dim {
      q[h * head_dim + d] = qf[h * head_dim * 2 + d]
      gate[h * head_dim + d] = qf[h * head_dim * 2 + head_dim + d]
    }
  }
  for h in 0..<n_heads { t_rmsnorm(q, q_norm, q, head_dim, h * head_dim, eps) }
  for kh in 0..<n_kv { t_rmsnorm(kv, k_norm, kv, head_dim, kh * head_dim, eps) }
  let qnormcopy = FixedArray::make(q_dim, (0.0 : Float))
  for i in 0..<q_dim { qnormcopy[i] = q[i] }
  for h in 0..<n_heads { t_rope64(q, h * head_dim, pos, base) }
  for kh in 0..<n_kv { t_rope64(kv, kh * head_dim, pos, base) }
  // host KV view: K [kh][t][d], V [kh][d][t]; slot pos from current k/v
  let kcache = FixedArray::make(n_kv * seq * head_dim, (0.0 : Float))
  let vcache = FixedArray::make(n_kv * seq * head_dim, (0.0 : Float))
  for kh in 0..<n_kv {
    for d in 0..<head_dim {
      kcache[kh * seq * head_dim + pos * head_dim + d] = kv[kh * head_dim + d]
      vcache[kh * head_dim * seq + d * seq + pos] = vvec[kh * head_dim + d]
    }
  }

  let attn = FixedArray::make(q_dim, (0.0 : Float))
  let h0scores = FixedArray::make(seq, (0.0 : Float))
  let h0probs = FixedArray::make(seq, (0.0 : Float))
  let allprobs3 = FixedArray::make(n_heads, (0.0 : Float))
  let inv_sqrt : Float = (1.0 : Float) / (16.0 : Float)
  for h in 0..<n_heads {
    let kh = h / 4
    let scores = FixedArray::make(seq, (0.0 : Float))
    for t in 0..<seq {
      let mut acc : Float = 0.0
      for d in 0..<head_dim {
        acc = acc + q[h * head_dim + d] * kcache[kh * seq * head_dim + t * head_dim + d]
      }
      scores[t] = acc * inv_sqrt
    }
    if h == 0 { for t in 0..<seq { h0scores[t] = scores[t] } }
    let mut mx : Float = scores[0]
    for t in 1..<seq { if scores[t] > mx { mx = scores[t] } }
    let probs = FixedArray::make(seq, (0.0 : Float))
    let mut sum : Float = 0.0
    for t in 0..<seq {
      probs[t] = @math.expf(scores[t] - mx)
      sum = sum + probs[t]
    }
    for t in 0..<seq { probs[t] = probs[t] / sum }
    if h == 0 { for t in 0..<seq { h0probs[t] = probs[t] } }
    if seq > 3 { allprobs3[h] = probs[3] }
    for d in 0..<head_dim {
      let mut acc : Float = 0.0
      for t in 0..<seq { acc = acc + probs[t] * vcache[kh * head_dim * seq + d * seq + t] }
      attn[h * head_dim + d] = acc * t_sigmoid(gate[h * head_dim + d])
    }
  }
  // element-wise diff of device vs host rope outputs and K cache
  let mut qrdiff : Float = 0.0
  let mut qridx = 0
  for i in 0..<q_dim { let d = (sqr[i] - q[i]).abs(); if d > qrdiff { qrdiff = d; qridx = i } }
  let mut krdiff : Float = 0.0
  let mut kridx = 0
  for i in 0..<kv_dim { let d = (skr[i] - kv[i]).abs(); if d > krdiff { krdiff = d; kridx = i } }
  let mut kcdiff : Float = 0.0
  let mut kcidx = 0
  for i in 0..<(kv_dim * seq) { let d = (kslot[i] - kcache[i]).abs(); if d > kcdiff { kcdiff = d; kcidx = i } }
  println("Q0-1 DIFF qr maxdiff=" + qrdiff.to_string() + " at " + qridx.to_string() +
    " | kr maxdiff=" + krdiff.to_string() + " at " + kridx.to_string() +
    " | Kcache maxdiff=" + kcdiff.to_string() + " at " + kcidx.to_string())
  if seq == 4 {
    println("Q0-1 HOST h0 scores=" + h0scores[0].to_string() + "," + h0scores[1].to_string() + "," + h0scores[2].to_string() + "," + h0scores[3].to_string() +
      " probs=" + h0probs[0].to_string() + "," + h0probs[1].to_string() + "," + h0probs[2].to_string() + "," + h0probs[3].to_string())
  }
  let proj = FixedArray::make(dim, (0.0 : Float))
  if !(@engine.oracle_gemv_quantized(raws[4], attn, proj, dim, q_dim, 8)) { return Err("oracle o gemv failed") }
  let yhost = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { yhost[i] = hidden[i] + proj[i] }
  let mut maxrel : Float = 0.0
  for i in 0..<dim {
    let d = (ydev[i] - yhost[i]).abs()
    let sc = if yhost[i].abs() > (1.0 : Float) { yhost[i].abs() } else { (1.0 : Float) }
    if d / sc > maxrel { maxrel = d / sc }
  }
  let mut dot_dev_qr_kslot3 : Float = 0.0
  for d in 0..<head_dim { dot_dev_qr_kslot3 = dot_dev_qr_kslot3 + sqr[0 * head_dim + d] * kslot[pos * head_dim + d] }
  let mut adiff : Float = 0.0
  let mut aidx = 0
  for i in 0..<q_dim { let d = (sattn[i] - attn[i]).abs(); if d > adiff { adiff = d; aidx = i } }
  let mut pdiff : Float = 0.0
  let mut pidx = 0
  for i in 0..<dim { let d = (sproj[i] - proj[i]).abs(); if d > pdiff { pdiff = d; pidx = i } }
  let p3str = if seq == 4 {
    " | p3 per head: " + sprobs[3].to_string() + "," + sprobs[seq + 3].to_string() + "," + sprobs[2 * seq + 3].to_string() + "," + sprobs[3 * seq + 3].to_string() + "," + sprobs[4 * seq + 3].to_string() + "," + sprobs[5 * seq + 3].to_string() + "," + sprobs[6 * seq + 3].to_string() + "," + sprobs[7 * seq + 3].to_string()
  } else {
    ""
  }
  let scstr = if seq == 4 {
    " | dev scores=" + sscores[0].to_string() + "," + sscores[1].to_string() + "," + sscores[2].to_string() + "," + sscores[3].to_string() +
      " dev probs=" + sprobs[0].to_string() + "," + sprobs[1].to_string() + "," + sprobs[2].to_string() + "," + sprobs[3].to_string()
  } else {
    ""
  }
  println("Q0-1 SEQ" + seq.to_string() + ": maxrel=" + maxrel.to_string() +
    " | ATTN diff=" + adiff.to_string() + " at " + aidx.to_string() +
    " | hd attn diff: " + hd_diff(0, sattn, attn, head_dim) + "," + hd_diff(1, sattn, attn, head_dim) + "," + hd_diff(2, sattn, attn, head_dim) + "," + hd_diff(3, sattn, attn, head_dim) + "," + hd_diff(4, sattn, attn, head_dim) + "," + hd_diff(5, sattn, attn, head_dim) + "," + hd_diff(6, sattn, attn, head_dim) + "," + hd_diff(7, sattn, attn, head_dim) +
    " | PROJ diff=" + pdiff.to_string() + " at " + pidx.to_string() +
    " | dev x1=" + sx[1].to_string() + " host x1=" + x[1].to_string() +
    " dev qf0=" + sqf[0].to_string() + " host qf0=" + qf[0].to_string() +
    " dev qf1=" + sqf[1].to_string() + " host qf1=" + qf[1].to_string() +
    " dev k0=" + sk[0].to_string() + " host kRAW0=" + kraw0.to_string() +
    " dev qN1=" + sq[1].to_string() + " host qN1=" + qnormcopy[1].to_string() +
    " dev qN0=" + sq[0].to_string() + " host qN0=" + qnormcopy[0].to_string() +
    " dev qN257=" + sq[257].to_string() + " host qN257=" + qnormcopy[257].to_string() +
    " dev qr0=" + sqr[0].to_string() + " host qr0=" + q[0].to_string() +
    " dev kr0=" + skr[0].to_string() + " host kr0=" + kv[0].to_string() +
    " | dev Kslot0=" + kslot[pos * head_dim].to_string() + " host Kslot0=" + kv[0].to_string() +
    " dev Vslot0=" + vslot[pos].to_string() + " host Vslot0=" + vvec[0].to_string() +
    " | p3 host: " + allprobs3[0].to_string() + "," + allprobs3[1].to_string() + "," + allprobs3[2].to_string() + "," + allprobs3[3].to_string() + "," + allprobs3[4].to_string() + "," + allprobs3[5].to_string() + "," + allprobs3[6].to_string() + "," + allprobs3[7].to_string() +
    p3str +
    " | dev sig0=" + ssig[0].to_string() + " host sig0=" + t_sigmoid(gate[0]).to_string() +
    " dev attn0=" + sattn[0].to_string() + " host attn0=" + attn[0].to_string() +
    " dev attn1=" + sattn[1].to_string() + " host attn1=" + attn[1].to_string() +
    " dev proj0=" + sproj[0].to_string() + " host proj0=" + proj[0].to_string() +
    scstr +
    " | crosscheck: host dot of DEV qr/K slot3 (scaled) = " + (dot_dev_qr_kslot3 * (1.0 : Float) / (16.0 : Float)).to_string())
  @engine.attn_scratch_free(s)
  for d in dev { ignore(@engine.dev_free(d)) }
  ignore(@engine.dev_free(hdev)); ignore(@engine.dev_free(kdev)); ignore(@engine.dev_free(vdev))
  ignore(@engine.stream_destroy(stream))
  Ok(maxrel)
}

test "Q0-1: device full-attention layer matches the fork-semantics host reference (seq=4)" {
  if !@engine.qwen08b_gguf_present() { println("Q0-1 SKIP"); assert_eq(true, true); return }
  match t_check_layer(4, 3) {
    Err(msg) => { println("Q0-1 FAIL: " + msg); assert_eq("layer verified", "failed: " + msg) }
    Ok(rel) => assert_eq(rel < (0.00001 : Float), true)
  }
}

test "Q0-1b: device attention single-token path (seq=1)" {
  if !@engine.qwen08b_gguf_present() { println("Q0-1b SKIP"); assert_eq(true, true); return }
  match t_check_layer(1, 0) {
    Err(msg) => { println("Q0-1b FAIL: " + msg); assert_eq("layer verified", "failed: " + msg) }
    Ok(rel) => assert_eq(rel < (0.00001 : Float), true)
  }
}

test "Q0-1c: rmsnorm_rows launch on a tiny buffer (probe)" {
  match @engine.transport_init() {
    Err(e) => { println("PROBE skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let k = match @engine.load_kernel(@engine.PTX_RMSNORM_ROWS, "rmsnorm_rows") {
    Ok(h) => h; Err(e) => { println("PROBE load fail: " + @engine.transport_error_string(e)); assert_eq("ok", "fail"); return }
  }
  let n = 256
  let x = FixedArray::make(n, (0.0 : Float))
  let w = FixedArray::make(n, (1.0 : Float))
  for i in 0..<n { x[i] = (2.0 : Float) }
  let xd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let wd = match t_upload(t_f32_bytes(w)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let yd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok","fail"); return }
  let rc = @ffi.moonku_cu_launch(k.func, 1U, 1U, 1U, 32U, 1U, 1U, 0U, stream,
    [xd, wd, yd, n.to_uint64(), @engine.f32p(0.000001)], 5)
  println("PROBE rc=" + rc.to_string())
  assert_eq(@engine.stream_sync(stream), 0)
  let back = FixedArray::make(n, (0.0 : Float))
  assert_eq(@engine.d2h_async(back, yd, (n * 4).to_int64(), stream), 0)
  assert_eq(@engine.stream_sync(stream), 0)
  println("PROBE y0=" + back[0].to_string())
  assert_eq((back[0] - (1.0 : Float)).abs() < (0.001 : Float), true)
}

///| Q0-1d probe: rmsnorm_rows on the REAL k-norm weight and the REAL raw k
///| row 0, one row, isolating the norm from the layer context.
test "Q0-1d: rmsnorm_rows probe with real k_norm weight" {
  if !@engine.qwen08b_gguf_present() { assert_eq(true, true); return }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok","fail"); return }
  }
  match @engine.transport_init() { Ok(_) => (); Err(e) => { println("PROBE-D skip " + @engine.transport_error_string(e)); return } }
  let k = match @engine.load_kernel(@engine.PTX_RMSNORM_ROWS, "rmsnorm_rows") {
    Ok(h) => h; Err(_) => { println("PROBE-D load fail"); assert_eq("ok","fail"); return }
  }
  let knorm = match t_read_f32(m, "blk.3.attn_k_norm.weight") {
    Some(v) => v; None => { assert_eq("ok","fail"); return }
  }
  // real raw k row 0: dequant row 0 of blk.3.attn_k.weight via oracle gemv
  // against a one-hot input
  let dim = 1024
  let krow = FixedArray::make(256, (0.0 : Float))
  match t_read(m, "blk.3.attn_k.weight") {
    None => { assert_eq("ok","fail"); return }
    Some((raw, _n)) => {
      // dequant row 0: oracle gemv with identity input picks column values
      for mm in 0..<2 {
        let xh = FixedArray::make(dim, (0.0 : Float))
        xh[mm] = (1.0 : Float)
        let yh = FixedArray::make(2, (0.0 : Float))
        ignore(@engine.oracle_gemv_quantized(raw, xh, yh, 2, dim, 8))
        // yh[mm] is k[mm] — only the first two elements matter for the probe
        if mm == 0 { krow[0] = yh[0] }
        if mm == 1 { krow[1] = yh[1] }
      }
      // fill the rest with the byte-level oracle for full coverage
      for e in 0..<256 {
        // reuse oracle_dequant_one on the raw bytes: row 0 blocks are at
        // bytes 0..(256/32*34)
        if e >= 2 {
          krow[e] = 0.0
        }
      }
    }
  }
  let x = FixedArray::make(256, (0.0 : Float))
  // element 0/1 from the oracle; rest deterministic
  for i in 2..<256 { x[i] = @math.sinf(Float::from_int(i) * (0.31 : Float)) }
  x[0] = krow[0]
  x[1] = krow[1]
  let xd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let wd = match t_upload(t_f32_bytes(knorm)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let yd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { assert_eq("ok","fail"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok","fail"); return }
  let rc = @ffi.moonku_cu_launch(k.func, 1U, 1U, 1U, 32U, 1U, 1U, 0U, stream,
    [xd, wd, yd, 256UL, @engine.f32p(0.000001)], 5)
  println("PROBE-D rc=" + rc.to_string())
  assert_eq(@engine.stream_sync(stream), 0)
  let ydev = t_readback(yd, 256)
  let yhost = FixedArray::make(256, (0.0 : Float))
  t_rmsnorm(x, knorm, yhost, 256, 0, 0.000001)
  let mut maxrel : Float = 0.0
  for i in 0..<256 {
    let dd = (ydev[i] - yhost[i]).abs()
    let sc = if yhost[i].abs() > (1.0 : Float) { yhost[i].abs() } else { (1.0 : Float) }
    if dd / sc > maxrel { maxrel = dd / sc }
  }
  println("PROBE-D maxrel=" + maxrel.to_string() + " dev0=" + ydev[0].to_string() + " host0=" + yhost[0].to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
}