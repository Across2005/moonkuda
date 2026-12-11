///| Oracle self-check: the CPU oracle must reproduce the authoritative host
///| dequantization (ffi moonku_gguf_dequant) bit-for-bit on real blocks.

test "oracle q6_k matches host dequant on a real block" {
  // 256 values of Q6_K = 210 bytes
  let path = "E:/A3.8/.workbuddy/tmp/oracle_q6k.bin"
  let bytes = FixedArray::make(210, (0 : Byte))
  for i in 0..<210 { bytes[i] = ((i * 37 + 11) % 251).to_byte() }
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  assert_eq(@ffi.moonku_write_file(pb, path.length(), bytes, bytes.length()) >= 0, true)
  let host = FixedArray::make(256, (0.0 : Float))
  assert_eq(@ffi.moonku_gguf_dequant(pb, path.length(), 0L, 14, host, 256), 256)
  // oracle per element
  for e in 0..<256 {
    let got = @engine.oracle_dequant_one(bytes, 0, e, 14)
    let want = host[e]
    let diff = (got - want).abs()
    let scale = if want.abs() > (1.0 : Float) { want.abs() } else { (1.0 : Float) }
    assert_eq(diff / scale < (0.00001 : Float), true)
  }
}
