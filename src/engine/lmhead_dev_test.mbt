///| P1-6 assertions: device LM head + argmax vs host reference on the
///| real tied token_embd.weight (Q8_0, [K=1024, M=248320]) and a
///| synthetic tie test pinning the smallest-index semantics.

fn t_lm_argmax_host(logits : FixedArray[Float], n : Int) -> Int {
  let mut best = 0
  let mut bv = logits[0]
  for i in 1..<n { if logits[i] > bv { bv = logits[i]; best = i } }
  best
}

///| Read one f32 logit at the given index from the device logits buffer.
fn t_logit_at(devp : UInt64, idx : Int) -> Float {
  let b = FixedArray::make(4, (0 : Byte))
  ignore(@engine.dev_read_bytes(@engine.ptr_off(devp, idx), b, 4L))
  let bits = (b[0].to_int() & 0xFF) | ((b[1].to_int() & 0xFF) << 8) |
    ((b[2].to_int() & 0xFF) << 16) | ((b[3].to_int() & 0xFF) << 24)
  Float::reinterpret_from_uint(bits.reinterpret_as_uint())
}

test "P1-6: device LM head argmax matches host on real tied embedding" {
  if !@engine.qwen08b_gguf_present() { println("P1-6 SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let vocab = 248320
  let eps : Float = 0.000001
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { println("P1-6 FAIL: gguf parse"); assert_eq("ok", "gguf"); return }
  }
  let kn = match @engine.load_lmhead_kernels() {
    Ok(x) => x; Err(e) => { println("P1-6 FAIL load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let emb = match t_read(m, "token_embd.weight") {
    Some((b, _)) => b; None => { println("P1-6 FAIL: missing token_embd"); assert_eq("ok", "embd"); return }
  }
  let onorm = match t_read_f32(m, "output_norm.weight") {
    Some(v) => v; None => { println("P1-6 FAIL: missing output_norm"); assert_eq("ok", "norm"); return }
  }
  let d_emb = match t_upload(emb) { Some(d) => d; None => { assert_eq("ok", "up embd"); return } }
  let d_on = match t_upload(t_f32_bytes(onorm)) { Some(d) => d; None => { assert_eq("ok", "up norm"); return } }
  let w = @engine.lmhead_weights_new(d_emb, d_on)
  let sc = match @engine.lmhead_scratch_alloc(vocab) {
    Ok(x) => x; Err(e) => { println("P1-6 FAIL scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let hidden = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { hidden[i] = @math.sinf(Float::from_int(i) * (0.41 : Float)) * (0.9 : Float) }
  let d_hidden = match t_upload(t_f32_bytes(hidden)) { Some(d) => d; None => { assert_eq("ok", "up hidden"); return } }
  // host reference
  let x = FixedArray::make(dim, (0.0 : Float))
  t_rmsnorm(hidden, onorm, x, dim, 0, eps)
  let logits = FixedArray::make(vocab, (0.0 : Float))
  if !(@engine.oracle_gemv_quantized(emb, x, logits, vocab, dim, 8)) {
    println("P1-6 FAIL: oracle gemv"); assert_eq("ok", "oracle"); return
  }
  let host_id = t_lm_argmax_host(logits, vocab)
  let dev_id = match @engine.lmhead_argmax_dev(kn, w, sc, d_hidden, dim, vocab, eps, stream) {
    Ok(id) => id
    Err(e) => { println("P1-6 FAIL dev: " + @engine.transport_error_string(e)); assert_eq("ok", "dev"); return }
  }
  // logits sampling: top-1 and 1024 strided probes (no full d2h);
  // scaled-relative diff (same convention as the Q0-1 layer test).
  let mut maxrel : Float = 0.0
  let mut probe = host_id
  for k in 0..<1025 {
    if k == 1024 { probe = 248319 } else if k > 0 { probe = (k * 242479 + 17) % vocab }
    let hv = logits[probe]
    let scale = if hv.abs() > (1.0 : Float) { hv.abs() } else { (1.0 : Float) }
    let d = (t_logit_at(sc.logits, probe) - hv).abs() / scale
    if d > maxrel { maxrel = d }
  }
  println("P1-6 REAL: dev_id=" + dev_id.to_string() + " host_id=" + host_id.to_string() +
    " logits_sample_maxrel=" + maxrel.to_string() + " top1_dev=" + t_logit_at(sc.logits, host_id).to_string() +
    " top1_host=" + logits[host_id].to_string())
  assert_eq(dev_id, host_id)
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.dev_free(d_hidden))
  ignore(@engine.lmhead_scratch_free(sc))
  for dp in [d_emb, d_on] { ignore(@engine.dev_free(dp)) }
  ignore(@engine.stream_destroy(stream))
}

test "P1-6b: device argmax tie resolves to the smallest index" {
  match @engine.transport_init() {
    Err(e) => { println("P1-6b skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let kn = match @engine.load_lmhead_kernels() {
    Ok(x) => x; Err(e) => { println("P1-6b load fail: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let n = 1024
  let v = FixedArray::make(n, (1.0 : Float))
  v[100] = (5.0 : Float)
  v[500] = (5.0 : Float)
  v[999] = (5.0 : Float)
  v[0] = (4.0 : Float)
  let sc = match @engine.lmhead_scratch_alloc(n) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let hres = @engine.pinned_alloc((n * 4).to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { assert_eq("ok", "pinned"); return }
  assert_eq(@engine.pinned_write_f32(host, v, (n * 4).to_int64()), 0)
  assert_eq(@engine.pinned_h2d_async(host, sc.logits, (n * 4).to_int64(), stream), 0)
  assert_eq(@engine.stream_sync(stream), 0)
  ignore(@engine.pinned_release(host))
  let nb128 = ((n + 255) / 256).reinterpret_as_uint()
  ignore(@engine.launch(kn.a1, [sc.logits, sc.v1, sc.i1, n.to_uint64()], nb128, 256U, stream))
  ignore(@engine.launch(kn.a2, [sc.v1, sc.i1, sc.v2, sc.i2, n.to_uint64()], 1U, 1024U, stream))
  ignore(@engine.launch(kn.a3, [sc.v2, sc.i2, sc.result, 1024UL], 1U, 1U, stream))
  assert_eq(@engine.stream_sync(stream), 0)
  let buf = FixedArray::make(4, (0 : Byte))
  assert_eq(@engine.dev_read_bytes(sc.result, buf, 4L), 0)
  let id = (buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
    ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24)
  println("P1-6b TIE: id=" + id.to_string() + " (expect 100)")
  assert_eq(id, 100)
  ignore(@engine.lmhead_scratch_free(sc))
  ignore(@engine.stream_destroy(stream))
}
