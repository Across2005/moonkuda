///| Smoke/parity test for the Q3_K fused GEMV kernel.
test "q3k kernel smoke launch" {
  match @engine.transport_init() {
    Err(_) => { println("Q3K SKIP: no driver"); return }
    Ok(_) => ()
  }
  let kh = match @engine.load_kernel(@engine.PTX_GEMV_Q3K, "gemv_q3k") {
    Ok(h) => h
    Err(e) => { println("Q3K load fail: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let m = 4
  let k = 256
  let nb = k / 256
  let wbytes = m * nb * 110
  let w = FixedArray::make(wbytes, (0 : Byte))
  for i in 0..<wbytes { w[i] = ((i * 37 + 11) % 251).to_byte() }
  // d = 2^-6 (0x2400) at block+108 so values are finite
  for bi in 0..<(wbytes / 110) {
    w[bi * 110 + 108] = (0 : Byte)
    w[bi * 110 + 109] = (0x24 : Byte)
  }
  let x = FixedArray::make(k, (0.0 : Float))
  for i in 0..<k { x[i] = Float::from_int((i % 17) - 8) / (8.0 : Float) }
  let dev_w = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(wbytes.to_int64(), dev_w) != 0 { assert_eq("alloc", "w"); return }
  let dev_x = FixedArray::make(1, 0UL)
  if @engine.dev_alloc((k * 4).to_int64(), dev_x) != 0 { assert_eq("alloc", "x"); return }
  let dev_y = FixedArray::make(1, 0UL)
  if @engine.dev_alloc((m * 4).to_int64(), dev_y) != 0 { assert_eq("alloc", "y"); return }
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) { Ok(s) => s; Err(_) => { assert_eq("stream", "fail"); return } }
  let hw = FixedArray::make(1, 0UL)
  let hwr = match @engine.pinned_alloc(wbytes.to_int64(), 0U, hw) { Ok(h) => h; Err(_) => { assert_eq("pin", "w"); return } }
  ignore(@engine.pinned_write(hwr, w, wbytes.to_int64()))
  ignore(@engine.pinned_h2d_async(hwr, dev_w[0], wbytes.to_int64(), stream))
  let hx = FixedArray::make(1, 0UL)
  let hxr = match @engine.pinned_alloc((k * 4).to_int64(), 0U, hx) { Ok(h) => h; Err(_) => { assert_eq("pin", "x"); return } }
  let xb = FixedArray::make(k * 4, (0 : Byte))
  for i in 0..<k {
    let bits = x[i].reinterpret_as_int()
    xb[i * 4] = (bits & 0xFF).to_byte()
    xb[i * 4 + 1] = ((bits >> 8) & 0xFF).to_byte()
    xb[i * 4 + 2] = ((bits >> 16) & 0xFF).to_byte()
    xb[i * 4 + 3] = ((bits >> 24) & 0xFF).to_byte()
  }
  ignore(@engine.pinned_write(hxr, xb, (k * 4).to_int64()))
  ignore(@engine.pinned_h2d_async(hxr, dev_x[0], (k * 4).to_int64(), stream))
  let want = FixedArray::make(m, (0.0 : Float))
  assert_eq(@engine.oracle_gemv_quantized(w, x, want, m, k, 11), true)
  let lr = @engine.launch_fused_gemv(kh, dev_w[0], dev_x[0], dev_y[0], m, k, stream)
  match lr {
    Ok(_) => ()
    Err(e) => { println("Q3K launch error: " + @engine.transport_error_string(e)); assert_eq("launch", "ok"); return }
  }
  let sync = @engine.stream_sync(stream)
  println("Q3K sync rc=" + sync.to_string())
  assert_eq(sync, 0)
  let got = FixedArray::make(m, (0.0 : Float))
  ignore(@engine.d2h_async(got, dev_y[0], (m * 4).to_int64(), stream))
  ignore(@engine.stream_sync(stream))
  let mut maxrel = (0.0 : Float)
  for i in 0..<m {
    let d = (got[i] - want[i]).abs()
    let scale = if want[i].abs() > (1.0 : Float) { want[i].abs() } else { (1.0 : Float) }
    let rel = d / scale
    if rel > maxrel { maxrel = rel }
  }
  println("Q3K y[0]=" + got[0].to_string() + " want[0]=" + want[0].to_string() +
          " maxrel=" + maxrel.to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
}

///| Dual + scaled-add Q3_K kernels match the CPU oracle (gate/up sharing x,
///| and down fused with expert-weight scale+accumulate).
test "q3k dual and scaled-add kernels match the cpu oracle" {
  match @engine.transport_init() {
    Err(_) => { println("Q3K DUAL SKIP: no driver"); return }
    Ok(_) => ()
  }
  let m = 4
  let k = 256
  let wbytes = m * (k / 256) * 110
  let mk_w = fn(seed : Int) -> FixedArray[Byte] {
    let w = FixedArray::make(wbytes, (0 : Byte))
    for i in 0..<wbytes { w[i] = ((i * seed + 11) % 251).to_byte() }
    for bi in 0..<(wbytes / 110) {
      w[bi * 110 + 108] = (0 : Byte)
      w[bi * 110 + 109] = (0x24 : Byte)
    }
    w
  }
  let w0 = mk_w(37)
  let w1 = mk_w(53)
  let x = FixedArray::make(k, (0.0 : Float))
  for i in 0..<k { x[i] = Float::from_int((i % 17) - 8) / (8.0 : Float) }
  let want0 = FixedArray::make(m, (0.0 : Float))
  let want1 = FixedArray::make(m, (0.0 : Float))
  assert_eq(@engine.oracle_gemv_quantized(w0, x, want0, m, k, 11), true)
  assert_eq(@engine.oracle_gemv_quantized(w1, x, want1, m, k, 11), true)
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) { Ok(s) => s; Err(_) => { assert_eq("stream", "fail"); return } }
  let dw0 = FixedArray::make(1, 0UL)
  let dw1 = FixedArray::make(1, 0UL)
  let dx = FixedArray::make(1, 0UL)
  let dy0 = FixedArray::make(1, 0UL)
  let dy1 = FixedArray::make(1, 0UL)
  assert_eq(@engine.dev_alloc(wbytes.to_int64(), dw0), 0)
  assert_eq(@engine.dev_alloc(wbytes.to_int64(), dw1), 0)
  assert_eq(@engine.dev_alloc((k * 4).to_int64(), dx), 0)
  assert_eq(@engine.dev_alloc((m * 4).to_int64(), dy0), 0)
  assert_eq(@engine.dev_alloc((m * 4).to_int64(), dy1), 0)
  let hw0 = FixedArray::make(1, 0UL)
  let hw1 = FixedArray::make(1, 0UL)
  let hx = FixedArray::make(1, 0UL)
  let hp0 = match @engine.pinned_alloc(wbytes.to_int64(), 0U, hw0) { Ok(h) => h; Err(_) => { assert_eq("pin", "w0"); return } }
  let hp1 = match @engine.pinned_alloc(wbytes.to_int64(), 0U, hw1) { Ok(h) => h; Err(_) => { assert_eq("pin", "w1"); return } }
  let hpx = match @engine.pinned_alloc((k * 4).to_int64(), 0U, hx) { Ok(h) => h; Err(_) => { assert_eq("pin", "x"); return } }
  ignore(@engine.pinned_write(hp0, w0, wbytes.to_int64()))
  ignore(@engine.pinned_write(hp1, w1, wbytes.to_int64()))
  ignore(@engine.pinned_h2d_async(hp0, dw0[0], wbytes.to_int64(), stream))
  ignore(@engine.pinned_h2d_async(hp1, dw1[0], wbytes.to_int64(), stream))
  let xb = FixedArray::make(k * 4, (0 : Byte))
  for i in 0..<k {
    let bits = x[i].reinterpret_as_int()
    xb[i * 4] = (bits & 0xFF).to_byte()
    xb[i * 4 + 1] = ((bits >> 8) & 0xFF).to_byte()
    xb[i * 4 + 2] = ((bits >> 16) & 0xFF).to_byte()
    xb[i * 4 + 3] = ((bits >> 24) & 0xFF).to_byte()
  }
  ignore(@engine.pinned_write(hpx, xb, (k * 4).to_int64()))
  ignore(@engine.pinned_h2d_async(hpx, dx[0], (k * 4).to_int64(), stream))
  let kd = match @engine.load_kernel(@engine.PTX_GEMV_Q3K_DUAL, "gemv_q3k_dual") {
    Ok(h) => h; Err(e) => { println("Q3K DUAL load: " + @engine.transport_error_string(e)); assert_eq("load", "ok"); return }
  }
  match @engine.launch_fused_gemv_dual(kd, dw0[0], dw1[0], dx[0], dy0[0], dy1[0], m, k, stream) {
    Ok(_) => ()
    Err(e) => { println("Q3K DUAL launch: " + @engine.transport_error_string(e)); assert_eq("launch", "ok"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let got0 = FixedArray::make(m, (0.0 : Float))
  let got1 = FixedArray::make(m, (0.0 : Float))
  ignore(@engine.d2h_async(got0, dy0[0], (m * 4).to_int64(), stream))
  ignore(@engine.d2h_async(got1, dy1[0], (m * 4).to_int64(), stream))
  ignore(@engine.stream_sync(stream))
  let mut maxrel = (0.0 : Float)
  for i in 0..<m {
    for (got, want) in [(got0[i], want0[i]), (got1[i], want1[i])] {
      let d = (got - want).abs()
      let s = if want.abs() > (1.0 : Float) { want.abs() } else { (1.0 : Float) }
      if d / s > maxrel { maxrel = d / s }
    }
  }
  println("Q3K DUAL maxrel=" + maxrel.to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  // scaled_add: y += 0.25 * (w0 @ x), old y = 0.5
  let old = FixedArray::make(m, (0.5 : Float))
  let hy = FixedArray::make(1, 0UL)
  let hpy = match @engine.pinned_alloc((m * 4).to_int64(), 0U, hy) { Ok(h) => h; Err(_) => { assert_eq("pin", "y"); return } }
  let yb = FixedArray::make(m * 4, (0 : Byte))
  for i in 0..<m {
    let bits = old[i].reinterpret_as_int()
    yb[i * 4] = (bits & 0xFF).to_byte()
    yb[i * 4 + 1] = ((bits >> 8) & 0xFF).to_byte()
    yb[i * 4 + 2] = ((bits >> 16) & 0xFF).to_byte()
    yb[i * 4 + 3] = ((bits >> 24) & 0xFF).to_byte()
  }
  ignore(@engine.pinned_write(hpy, yb, (m * 4).to_int64()))
  ignore(@engine.pinned_h2d_async(hpy, dy0[0], (m * 4).to_int64(), stream))
  let ks = match @engine.load_kernel(@engine.PTX_GEMV_Q3K_SCALED_ADD, "gemv_q3k_scaled_add") {
    Ok(h) => h; Err(e) => { println("Q3K SCALED load: " + @engine.transport_error_string(e)); assert_eq("load", "ok"); return }
  }
  match @engine.launch_fused_gemv_scaled_add(ks, dw0[0], dx[0], dy0[0], m, k, (0.25 : Float), stream) {
    Ok(_) => ()
    Err(e) => { println("Q3K SCALED launch: " + @engine.transport_error_string(e)); assert_eq("launch", "ok"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let goty = FixedArray::make(m, (0.0 : Float))
  ignore(@engine.d2h_async(goty, dy0[0], (m * 4).to_int64(), stream))
  ignore(@engine.stream_sync(stream))
  let mut maxrel2 = (0.0 : Float)
  for i in 0..<m {
    let want = (0.5 : Float) + (0.25 : Float) * want0[i]
    let d = (goty[i] - want).abs()
    let s = if want.abs() > (1.0 : Float) { want.abs() } else { (1.0 : Float) }
    if d / s > maxrel2 { maxrel2 = d / s }
  }
  println("Q3K SCALED maxrel=" + maxrel2.to_string())
  assert_eq(maxrel2 < (0.00001 : Float), true)
}
