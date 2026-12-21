///| Device-vs-oracle tests for the fused quantized GEMV kernels (R1-02).
///|
///| check_fused returns the max relative error, or None when the GPU path was
///| skipped (no driver). An internal failure returns a large error so the test
///| fails visibly instead of looking like a skip.

///| Deterministic byte payload for a quantized type, with a REALISTIC scale
///| field: random bytes would make the fp16 scale Inf/NaN and blow the dot
///| product up, which tests nothing about the kernel.
fn synth_bytes(kind : @engine.FusedKind, nbytes : Int) -> FixedArray[Byte] {
  let b = FixedArray::make(nbytes, (0 : Byte))
  for i in 0..<nbytes { b[i] = ((i * 37 + 11) % 251).to_byte() }
  // fp16 2^-6 = 0x2400, stored little-endian as 00 24
  match kind {
    @engine.FusedKind::Q6K => {
      for bi in 0..<(nbytes / 210) {
        b[bi * 210 + 208] = (0 : Byte)
        b[bi * 210 + 209] = (0x24 : Byte)
      }
    }
    @engine.FusedKind::Q4K => {
      // d = 2^-6 at +0, dmin = 2^-6 at +2.  dmin MUST be nonzero: with dmin=0
      // the whole -dmin*min branch is multiplied by zero and a wrong (min)
      // decoding would still pass.
      for bi in 0..<(nbytes / 144) {
        b[bi * 144] = (0 : Byte)
        b[bi * 144 + 1] = (0x24 : Byte)
        b[bi * 144 + 2] = (0 : Byte)
        b[bi * 144 + 3] = (0x24 : Byte)
      }
    }
    @engine.FusedKind::Q5_0 => {
      for bi in 0..<(nbytes / 22) {
        b[bi * 22] = (0 : Byte)
        b[bi * 22 + 1] = (0x24 : Byte)
      }
    }
    @engine.FusedKind::Q8_0 => {
      for bi in 0..<(nbytes / 34) {
        b[bi * 34] = (0 : Byte)
        b[bi * 34 + 1] = (0x24 : Byte)
      }
    }
    @engine.FusedKind::BF16 => {
      // Realistic bf16 magnitudes.  The old pattern (0x2400) decodes to ~2^-55,
      // which made the reference output ~0 and the relative-error check
      // vacuous.  0x3F00 -> 0.5 and 0x4000 -> 2.0 in bf16.
      let pairs = nbytes / 2
      for i in 0..<pairs {
        b[i * 2] = (0 : Byte)
        if i % 2 == 0 {
          b[i * 2 + 1] = (0x3F : Byte)
        } else {
          b[i * 2 + 1] = (0x40 : Byte)
        }
      }
    }
  }
  b
}

///| Deterministic F32 input vector.
fn synth_x(k : Int) -> FixedArray[Float] {
  let x = FixedArray::make(k, (0.0 : Float))
  for i in 0..<k { x[i] = Float::from_int((i % 17) - 8) / (8.0 : Float) }
  x
}
///| Human-readable label for a fused kind, used in the printed evidence line.
fn kind_label(kind : @engine.FusedKind) -> String {
  match kind {
    @engine.FusedKind::Q6K => "Q6K"
    @engine.FusedKind::Q4K => "Q4K"
    @engine.FusedKind::Q5_0 => "Q5_0"
    @engine.FusedKind::BF16 => "BF16"
    @engine.FusedKind::Q8_0 => "Q8_0"
  }
}

///| Run one fused GEMV on the device and compare with the CPU oracle.

test "fused gemv q4_k on a real gguf block matches the authoritative host dequant" {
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
      assert_eq(want.abs() > (0.000001 : Float), true)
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

test "fused gemv q4_k single block (K=256, M=1)" {
  match check_fused(@engine.kind_q4k(), 1, 256, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}
// The Q4_K scale table lives at block+4 in the ggml layout (d@0 dmin@2
// scales@4 qs@16); the device kernel read it at block+0, which desynchronised
// every scale/min pair. Fixed by rebasing the scale loads onto %sb = pA+blk+4.
fn check_fused(kind : @engine.FusedKind, m : Int, k : Int,
                   w_override : FixedArray[Byte]?) -> Float? {
  match @engine.transport_init() {
    Err(_) => return None
    Ok(_) => {
      let (be, bs) = @engine.fused_geom(kind)
      if k % be != 0 { return None }
      let nb = k / be
      let wbytes = m * nb * bs
      let w = match w_override {
        Some(b) => b
        None => synth_bytes(kind, wbytes)
      }
      let x = synth_x(k)
      let ggml_type = match kind {
        @engine.FusedKind::Q6K => 14
        @engine.FusedKind::Q4K => 12
        @engine.FusedKind::Q5_0 => 6
        @engine.FusedKind::BF16 => 30
        @engine.FusedKind::Q8_0 => 8
      }
      let want = FixedArray::make(m, (0.0 : Float))
      if !@engine.oracle_gemv_quantized(w, x, want, m, k, ggml_type) { return Some((11.0 : Float)) }
      // Non-vacuity: a zero reference would make maxrel==0 meaningless.
      let mut nonzero = 0
      for i in 0..<m { if want[i].abs() > (0.000001 : Float) { nonzero = nonzero + 1 } }
      if nonzero == 0 { return Some((99.0 : Float)) }
      let dev_w = FixedArray::make(1, 0UL)
      if @engine.dev_alloc(wbytes.to_int64(), dev_w) != 0 { return Some((12.0 : Float)) }
      let dev_x = FixedArray::make(1, 0UL)
      if @engine.dev_alloc((k * 4).to_int64(), dev_x) != 0 { return Some((13.0 : Float)) }
      let dev_y = FixedArray::make(1, 0UL)
      if @engine.dev_alloc((m * 4).to_int64(), dev_y) != 0 { return Some((14.0 : Float)) }
      let st = FixedArray::make(1, 0UL)
      let sres = @engine.stream_create(st)
      guard sres is Ok(stream) else { return Some((15.0 : Float)) }
      let host_w = FixedArray::make(1, 0UL)
      let hres = @engine.pinned_alloc(wbytes.to_int64(), 0U, host_w)
      guard hres is Ok(hw) else { return Some((16.0 : Float)) }
      if @engine.pinned_write(hw, w, wbytes.to_int64()) != 0 { return Some((17.0 : Float)) }
      if @engine.pinned_h2d_async(hw, dev_w[0], wbytes.to_int64(), stream) != 0 { return Some((18.0 : Float)) }
      let host_x = FixedArray::make(1, 0UL)
      let hres2 = @engine.pinned_alloc((k * 4).to_int64(), 0U, host_x)
      guard hres2 is Ok(hx) else { return Some((19.0 : Float)) }
      let xb = FixedArray::make(k * 4, (0 : Byte))
      for i in 0..<k {
        let bits = x[i].reinterpret_as_int()
        xb[i * 4] = (bits & 0xFF).to_byte()
        xb[i * 4 + 1] = ((bits >> 8) & 0xFF).to_byte()
        xb[i * 4 + 2] = ((bits >> 16) & 0xFF).to_byte()
        xb[i * 4 + 3] = ((bits >> 24) & 0xFF).to_byte()
      }
      if @engine.pinned_write(hx, xb, (k * 4).to_int64()) != 0 { return Some((20.0 : Float)) }
      if @engine.pinned_h2d_async(hx, dev_x[0], (k * 4).to_int64(), stream) != 0 { return Some((21.0 : Float)) }
      // K-quants take the sanctioned F32-intermediate route: device dequant
      // into an F32 buffer, then the M-row F32 gemv.
      let use_f32_path = match kind {
        @engine.FusedKind::Q6K => false
        @engine.FusedKind::Q4K => false
        @engine.FusedKind::Q5_0 => false
        @engine.FusedKind::BF16 => false
        @engine.FusedKind::Q8_0 => false
      }
      if use_f32_path {
        let f32buf = FixedArray::make(1, 0UL)
        if @engine.dev_alloc((m * k * 4).to_int64(), f32buf) != 0 { return Some((31.0 : Float)) }
        let dkh = match @engine.load_kernel(@engine.ptx_for_dequant(kind), @engine.name_for_dequant(kind)) {
          Ok(h) => h
          Err(_) => return Some((32.0 : Float))
        }
        let dres = @engine.launch_dequant(dkh, dev_w[0], f32buf[0], m, k, stream)
        guard dres is Ok(_) else { return Some((33.0 : Float)) }
          let gkh = match @engine.load_kernel(@engine.PTX_GEMV_F32, "gemv_f32") {
          Ok(h) => h
          Err(_) => return Some((34.0 : Float))
        }
        let gres = @engine.launch_fused_gemv(gkh, f32buf[0], dev_x[0], dev_y[0], m, k, stream)
        guard gres is Ok(_) else { return Some((35.0 : Float)) }
      }
      if !use_f32_path {
        let kh = match @engine.load_kernel(@engine.ptx_for_fused(kind), @engine.name_for_fused(kind)) {
          Ok(h) => h
          Err(_) => return Some((22.0 : Float))
        }
        let lres = @engine.launch_fused_gemv(kh, dev_w[0], dev_x[0], dev_y[0], m, k, stream)
        guard lres is Ok(_) else { return Some((23.0 : Float)) }
      }
      if @engine.stream_sync(stream) != 0 { return Some((24.0 : Float)) }
      let got = FixedArray::make(m, (0.0 : Float))
      if @engine.d2h_async(got, dev_y[0], (m * 4).to_int64(), stream) != 0 { return Some((25.0 : Float)) }
      if @engine.stream_sync(stream) != 0 { return Some((26.0 : Float)) }
      let mut maxrel = (0.0 : Float)
      for i in 0..<m {
        let d = (got[i] - want[i]).abs()
        let scale = if want[i].abs() > (1.0 : Float) { want[i].abs() } else { (1.0 : Float) }
        let rel = d / scale
        if rel > maxrel { maxrel = rel }
      }
      // The measured error is part of the evidence: a silent pass is not a pass.
      println("FUSEDREL kind=" + kind_label(kind) + " m=" + m.to_string() +
              " k=" + k.to_string() + " maxrel=" + maxrel.to_string())
      ignore(@engine.dev_free(dev_w[0]))
      ignore(@engine.dev_free(dev_x[0]))
      ignore(@engine.dev_free(dev_y[0]))
      ignore(@engine.pinned_release(hw))
      ignore(@engine.pinned_release(hx))
      Some(maxrel)
    }
  }
}

// ---- one test per fused kernel ----

test "fused gemv bf16 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_bf16(), 4, 2048, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv q8_0 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q8_0(), 4, 2048, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv q6_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q6k(), 4, 2048, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv q4_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q4k(), 4, 2048, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv bf16 small case (K=256, M=1)" {
  match check_fused(@engine.kind_bf16(), 1, 256, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv q5_0 matches the cpu oracle (K=704, M=4)" {
  match check_fused(@engine.kind_q5_0(), 4, 704, None) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}

test "fused gemv q5_0 on a real gguf block matches the authoritative host dequant" {
  // Pin the DEVICE output against the host dequant (moonku_gguf_dequant),
  // which is an independent reference. The synthetic byte pattern sets the
  // 5th-bit pattern in qh on both halves of the block.
  let path = "E:/A3.8/.workbuddy/tmp/oracle_q5_0.bin"
  let bytes = FixedArray::make(32, (0 : Byte))
  for i in 0..<32 { bytes[i] = ((i * 61 + 13) % 251).to_byte() }
  // d = 2^-6 at +0
  bytes[0] = (0 : Byte)
  bytes[1] = (0x24 : Byte)
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  assert_eq(@ffi.moonku_write_file(pb, path.length(), bytes, bytes.length()) >= 0, true)
  let host = FixedArray::make(32, (0.0 : Float))
  assert_eq(@ffi.moonku_gguf_dequant(pb, path.length(), 0L, 6, host, 32), 32)
  let x = synth_x(32)
  let mut want = (0.0 : Float)
  for e in 0..<32 { want = want + host[e] * x[e] }
  match check_fused(@engine.kind_q5_0(), 1, 32, Some(bytes)) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(want.abs() > (0.000001 : Float), true)
      let want_arr = FixedArray::make(1, (0.0 : Float))
      assert_eq(@engine.oracle_gemv_quantized(bytes, x, want_arr, 1, 32, 6), true)
      let oracle_vs_host = (want_arr[0] - want).abs() /
        (if want.abs() > (1.0 : Float) { want.abs() } else { (1.0 : Float) })
      println("Q5_0REALBLOCK oracle_vs_host=" + oracle_vs_host.to_string() +
              " device_vs_oracle=" + rel.to_string())
      assert_eq(oracle_vs_host < (0.00001 : Float), true)
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}
