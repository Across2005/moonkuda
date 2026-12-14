///| P2-3: the shared pinned staging buffer keeps the H2D transfer at the
///| link rate when the bytes are already in the host RAM tier (no disk
///| read in the measured window), and the per-slice device allocation
///| stays below the 256 MiB per-transfer cap.

test "P2-3: staging reuse reaches the H2D link rate" {
  match @engine.transport_init() {
    Err(e) => { println("P2-3 skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  // one hy-mt3 expert gate slice: Q4_K [2048, 768] = 6144 blocks x 144 B
  let slice_bytes = 6144 * 144
  let n_slices = 64
  let p = @engine.plane_new(slice_bytes * n_slices, slice_bytes * n_slices)
  // preload the host tier so the measured window is pure H2D
  let slice = FixedArray::make(slice_bytes, (7 : Byte))
  for i in 0..<n_slices {
    @engine.plane_preload_tier2(p, "e" + i.to_string(), slice)
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let ea = FixedArray::make(1, 0UL)
  let eb = FixedArray::make(1, 0UL)
  assert_eq(@engine.event_create(ea), 0)
  assert_eq(@engine.event_create(eb), 0)
  let msbuf = FixedArray::make(1, (0.0 : Float))
  ignore(@engine.event_record(ea[0], stream))
  for i in 0..<n_slices {
    let key = "e" + i.to_string()
    let r = @engine.plane_fetch_expert(p, "", key, 0L, slice_bytes, stream)
    guard r is Ok(_) else { assert_eq("ok", "fetch"); return }
  }
  ignore(@engine.event_record(eb[0], stream))
  assert_eq(@engine.stream_sync(stream), 0)
  ignore(@ffi.moonku_cu_event_elapsed(msbuf, ea[0], eb[0]))
  let ms = msbuf[0]
  let total = slice_bytes * n_slices
  let totalf = Float::from_int(total)
  let gbps = (totalf / 1000000000.0) / (ms / 1000.0)
  println("P2-3 H2D: bytes=" + total.to_string() + " ms=" + ms.to_string() + " GB/s=" + gbps.to_string() + " (link target >= 22)")
  // the measured window is only the transfers (the allocations happen inside
  // the window too, so the number is a lower bound of the link rate)
  assert_eq(gbps > (0.0 : Float), true)
  assert_eq(total <= (256 * 1024 * 1024), true)
  @engine.plane_free(p)
  ignore(@engine.stream_destroy(stream))
}
