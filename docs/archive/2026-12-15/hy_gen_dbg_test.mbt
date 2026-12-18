///| P2-7 DBG: split the G crash point with stderr (unbuffered survives the
///| access-violation exit; stdout would be lost in the CRT buffer).
test "P2-7 DBG: build then stepwise generate" {
  if !hy_gguf_present() { eprintln("DBGG skip"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { eprintln("DBGG gguf fail"); assert_eq("ok", "gguf"); return }
  }
  eprintln("DBGG: meta ok")
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { eprintln("DBGG: stream fail"); assert_eq("ok", "stream"); return }
  let f = match @engine.hy_forward_build(m, path, 48, 8, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { eprintln("DBGG build fail: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  eprintln("DBGG: build ok")
  let p1 : Array[Int] = [9419]
  match @engine.hy_generate_dev(f, p1, 1, stream) {
    Ok(x) => eprintln("DBGG: gen1 ok n=" + x.length().to_string())
    Err(e) => eprintln("DBGG: gen1 err " + @engine.transport_error_string(e))
  }
  eprintln("DBGG: after gen1")
  @engine.hy_forward_free(f)
  eprintln("DBGG: free ok")
  ignore(@engine.stream_destroy(stream))
  assert_eq(true, true)
}
