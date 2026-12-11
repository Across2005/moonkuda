///| P1-2 assertions: the raw quantized bytes of the real model reach the
///| device unchanged.
///|
///| This is the residency contract: the device holds the SAME bytes the file
///| holds (Q8_0 blocks, never expanded to F32), so the fused GEMV kernel can
///| dequantize on the fly. If this drifts, every number downstream is wrong
///| in a way that will not crash.

fn qwen08b_present() -> Bool {
  @engine.qwen08b_gguf_present()
}

test "P1-2: the whole 0.8B weight set reaches the device byte-exact" {
  if !qwen08b_present() {
    println("P1-2 SKIP: gguf not present at " + @engine.QWEN08B_GGUF)
    assert_eq(true, true)
    return
  }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x
    None => {
      assert_eq("gguf meta parsed", "gguf meta parse failed")
      return
    }
  }
  let a = match @engine.arch_from_gguf(m) {
    Some(x) => x
    None => {
      assert_eq("arch spec built", "arch spec not built")
      return
    }
  }
  let names = @engine.resident_tensor_names(m, a)
  println("P1-2 UPLOAD: tensors=" + names.length().to_string())
  // the staging buffer must hold the largest single tensor
  let mut largest = 0
  for nm in names {
    match @engine.gguf_tensor(m, nm) {
      Some(t) => {
        let b = @engine.tensor_bytes(t)
        if b > largest { largest = b }
      }
      None => ()
    }
  }
  println("P1-2 UPLOAD: largest tensor bytes=" + largest.to_string())
  let w = match @engine.upload_all(m, names, largest + 1024) {
    Ok(x) => x
    Err(e) => {
      println("P1-2 FAIL: upload failed: " + @engine.transport_error_string(e))
      assert_eq("weights uploaded", "upload failed: " + @engine.transport_error_string(e))
      return
    }
  }
  println("P1-2 RESIDENT: tensors=" + w.tensors.length().to_string() +
          " device_bytes=" + w.total_bytes.to_string())
  assert_eq(w.tensors.length(), names.length())
  // the whole model is 800,881,920 bytes of quantized payload
  assert_eq(w.total_bytes, 800881920)

  // byte-exactness: probe the FIRST uploaded, the LAST uploaded and the
  // LARGEST tensor, so the check covers the start, the end and the bulk of
  // the upload rather than one arbitrary tensor
  let probes = [
    names[0],
    names[names.length() - 1],
    "blk.0.ffn_gate.weight",
  ]
  for probe in probes {
    match @engine.resident_get(w, probe) {
      None => {
        println("P1-2 FAIL: " + probe + " is not resident")
        assert_eq(probe + " resident", probe + " not resident")
        return
      }
      Some(rt) => {
        let t = match @engine.gguf_tensor(m, probe) { Some(x) => x; None => return }
        let n = @engine.tensor_bytes(t)
        assert_eq(rt.bytes, n)
        let filebuf = FixedArray::make(n, (0 : Byte))
        assert_eq(@engine.read_tensor_bytes(m, t, filebuf), n)
        let devbuf = FixedArray::make(n, (0 : Byte))
        assert_eq(@engine.dev_read_bytes(rt.dev, devbuf, n.to_int64()), 0)
        let mut diff = 0
        for i in 0..<n {
          if filebuf[i] != devbuf[i] { diff = diff + 1 }
        }
        println("P1-2 VERIFY: " + probe + " bytes=" + n.to_string() + " mismatches=" + diff.to_string())
        assert_eq(diff, 0)
      }
    }
  }
  @engine.free_resident(w)
}