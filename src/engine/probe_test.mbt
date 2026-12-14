test "probe: rmsnorm_rows launch on a tiny buffer" {
  match @engine.transport_init() {
    Err(e) => { println("PROBE skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let k = match @engine.load_kernel(@engine.PTX_RMSNORM_ROWS, "rmsnorm_rows") {
    Ok(h) => h
    Err(e) => { println("PROBE load fail: " + @engine.transport_error_string(e)); assert_eq("ok", "fail"); return }
  }
  let n = 256
  let x = FixedArray::make(n, (0.0 : Float))
  let w = FixedArray::make(n, (1.0 : Float))
  for i in 0..<n { x[i] = (2.0 : Float) }
  let xd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { println("PROBE upload x fail"); assert_eq("ok","fail"); return } }
  let wd = match t_upload(t_f32_bytes(w)) { Some(d) => d; None => { println("PROBE upload w fail"); assert_eq("ok","fail"); return } }
  let yd = match t_upload(t_f32_bytes(x)) { Some(d) => d; None => { println("PROBE upload y fail"); assert_eq("ok","fail"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { println("PROBE stream fail"); assert_eq("ok","fail"); return }
  let rc = @ffi.moonku_cu_launch(k.func, 1U, 1U, 1U, 32U, 1U, 1U, 0U, stream,
    [xd, wd, yd, n.to_uint64(), (@engine.f32p(eps_probe()))], 5)
  println("PROBE rc=" + rc.to_string())
  assert_eq(@engine.stream_sync(stream), 0)
  let back = FixedArray::make(n, (0.0 : Float))
  assert_eq(@engine.d2h_async(back, yd, (n * 4).to_int64(), stream), 0)
  assert_eq(@engine.stream_sync(stream), 0)
  println("PROBE y0=" + back[0].to_string() + " y1=" + back[1].to_string())
}

fn eps_probe() -> Float { 0.000001 }