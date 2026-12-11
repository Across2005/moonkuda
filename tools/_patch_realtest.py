p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

anchor = b'test "fused gemv q4_k single block (K=256, M=1)" {'
assert d.count(anchor)==1

newtest = b'''test "fused gemv q4_k on a real gguf block matches the authoritative host dequant" {
  // The device kernel and the CPU oracle could share a decoding deviation.
  // This test pins the DEVICE output against the host implementation
  // (ffi moonku_gguf_dequant), which is an independent reference.
  let path = "E:/A3.8/.workbuddy/tmp/oracle_q4k.bin"
  let bytes = FixedArray::make(144, (0 : Byte))
  for i in 0..<144 { bytes[i] = ((i * 53 + 7) % 251).to_byte() }
  // d = 2^-6 at +0, dmin = 2^-6 at +2 (nonzero on purpose)
  bytes[0] = (0 : Byte)
  bytes[1] = (0x24 : Byte)
  bytes[2] = (0 : Byte)
  bytes[3] = (0x24 : Byte)
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  assert_eq(@ffi.moonku_write_file(pb, path.length(), bytes, bytes.length()) >= 0, true)

  // authoritative host dequantization of the SAME block
  let host = FixedArray::make(256, (0.0 : Float))
  assert_eq(@ffi.moonku_gguf_dequant(pb, path.length(), 0L, 12, host, 256), 256)

  // reference y = host_dequant . x
  let x = synth_x(256)
  let mut want = (0.0 : Float)
  for e in 0..<256 { want = want + host[e] * x[e] }

  // device output for the same block and the same x
  match check_fused(@engine.kind_q4k(), 1, 256, Some(bytes)) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      // rel is measured against the CPU oracle; additionally compare the
      // oracle itself against the host so the chain is fully anchored.
      let want_arr = FixedArray::make(1, (0.0 : Float))
      assert_eq(@engine.oracle_gemv_quantized(bytes, x, want_arr, 1, 256, 12), true)
      let oracle_vs_host = (want_arr[0] - want).abs() /
        (if want.abs() > (1.0 : Float) { want.abs() } else { (1.0 : Float) })
      println("Q4KREALBLOCK oracle_vs_host=" + oracle_vs_host.to_string() +
              " device_vs_oracle=" + rel.to_string())
      assert_eq(oracle_vs_host < (0.00001 : Float), true)
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

'''
d = d.replace(anchor, newtest + anchor)
open(p,'wb').write(d)
print("added real-block test", len(d))
