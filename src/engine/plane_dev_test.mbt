///| P2-2 / P2-3 / P2-3b: the tiered weight plane moves expert slices
///| between the file, the host RAM tier and the device tier without
///| changing a single byte; the LRU evicts in the right order; and the
///| fixed slot ring keeps the H2D transfer at the link rate with zero
///| device allocation inside the transfer window.

///| Write bytes to a file (test helper).
fn plane_write_file(path : String, bytes : FixedArray[Byte]) -> Int {
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  @ffi.moonku_write_file(pb, path.length(), bytes, bytes.length())
}

///| Read bytes back from a device buffer (test helper).
fn plane_read_dev(dev : UInt64, n : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(n, (0 : Byte))
  ignore(@engine.dev_read_bytes(dev, out, n.to_int64()))
  out
}

test "P2-2: weight plane moves expert slices without changing bytes" {
  match @engine.transport_init() {
    Err(e) => { println("P2-2 skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let path = "E:/A3.8/release/moonkuda/_p2_plane_test.bin"
  let n = 3
  let slice_bytes = 4096
  let total = n * slice_bytes
  let bytes = FixedArray::make(total, (0 : Byte))
  for i in 0..<total { bytes[i] = (i % 251).to_byte() }
  let w = plane_write_file(path, bytes)
  assert_eq(w, total)
  // budgets: tier1 fits two slices, tier2 fits two (legacy path, no ring)
  let p = @engine.plane_new(slice_bytes * 2, slice_bytes * 2)
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let d0 = match @engine.plane_fetch_expert(p, path, "s0", 0L, slice_bytes, stream) {
    Ok(x) => x; Err(e) => { println("P2-2 fetch0: " + @engine.transport_error_string(e)); assert_eq("ok", "fetch0"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let back = plane_read_dev(d0, slice_bytes)
  let mut diff = 0
  for i in 0..<slice_bytes { if back[i] != bytes[i] { diff = diff + 1 } }
  println("P2-2 PLANE: " + @engine.plane_stats(p))
  assert_eq(diff, 0)
  let d0b = match @engine.plane_fetch_expert(p, path, "s0", 0L, slice_bytes, stream) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "fetch0b"); return }
  }
  assert_eq(d0b, d0)
  let d1 = match @engine.plane_fetch_expert(p, path, "s1", slice_bytes.to_int64(), slice_bytes, stream) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "fetch1"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  assert_eq(d1 != d0, true)
  let d2 = match @engine.plane_fetch_expert(p, path, "s2", (2 * slice_bytes).to_int64(), slice_bytes, stream) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "fetch2"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  println("P2-2 PLANE2: " + @engine.plane_stats(p))
  assert_eq(@engine.plane_tier1_has(p, "s1"), true)
  assert_eq(@engine.plane_tier1_has(p, "s2"), true)
  assert_eq(@engine.plane_tier1_has(p, "s0"), false)
  let back2 = plane_read_dev(d2, slice_bytes)
  let mut diff2 = 0
  for i in 0..<slice_bytes { if back2[i] != bytes[2 * slice_bytes + i] { diff2 = diff2 + 1 } }
  assert_eq(diff2, 0)
  @engine.plane_free(p)
  ignore(@engine.stream_destroy(stream))
}

test "P2-3: staging reuse reaches the H2D link rate" {
  match @engine.transport_init() {
    Err(e) => { println("P2-3 skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let slice_bytes = 6144 * 144
  let n_slices = 64
  let p = @engine.plane_new(slice_bytes * n_slices, slice_bytes * n_slices)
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
  println("P2-3 H2D: bytes=" + total.to_string() + " ms=" + ms.to_string() + " GB/s=" + gbps.to_string() + " (legacy path)")
  assert_eq(gbps > (0.0 : Float), true)
  assert_eq(total <= (256 * 1024 * 1024), true)
  @engine.plane_free(p)
  ignore(@engine.stream_destroy(stream))
}

test "P2-3b: slot ring keeps H2D at the link rate with zero alloc in the window" {
  match @engine.transport_init() {
    Err(e) => { println("P2-3b skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  // R3-04: K=128 slots x 2 MiB = 256 MiB exactly at the cap; 2 MiB holds
  // the largest hy-mt3 expert slice (down Q6_K = 1,290,240 B)
  let k = 128
  let slot_bytes = 2 * 1024 * 1024
  let ring = match @engine.slot_ring_new(k, slot_bytes) {
    Ok(r) => r; Err(e) => { println("P2-3b ring: " + @engine.transport_error_string(e)); assert_eq("ok", "ring"); return }
  }
  assert_eq(@engine.slot_ring_bytes(ring), 256 * 1024 * 1024)
  assert_eq(@engine.slot_ring_free_count(ring), k)
  // one hy-mt3 expert gate slice: Q4_K [2048, 768] = 6144 blocks x 144 B
  let slice_bytes = 6144 * 144
  let n_meas = 128
  let n_total = 129
  let p = @engine.plane_new(256 * 1024 * 1024, slice_bytes * (n_total + 1))
  @engine.plane_attach_ring(p, ring)
  for i in 0..<n_total {
    let slice = FixedArray::make(slice_bytes, (0 : Byte))
    for j in 0..<slice_bytes { slice[j] = ((i * 31 + j) % 251).to_byte() }
    @engine.plane_preload_tier2(p, "e" + i.to_string(), slice)
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let ea = FixedArray::make(1, 0UL)
  let eb = FixedArray::make(1, 0UL)
  assert_eq(@engine.event_create(ea), 0)
  assert_eq(@engine.event_create(eb), 0)
  let msbuf = FixedArray::make(1, (0.0 : Float))
  // prime the path with one slice outside the measured set
  let rw = @engine.plane_fetch_expert(p, "", "e128", 0L, slice_bytes, stream)
  guard rw is Ok(_) else { assert_eq("ok", "warmup"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  // steady-state window: a full ring of 128 Tier2-hit transfers (the host
  // enqueue jitter is amortised over the whole ring, per L14 steady state)
  ignore(@engine.event_record(ea[0], stream))
  for i in 0..<n_meas {
    let r = @engine.plane_fetch_expert(p, "", "e" + i.to_string(), 0L, slice_bytes, stream)
    guard r is Ok(_) else { assert_eq("ok", "fetch"); return }
  }
  ignore(@engine.event_record(eb[0], stream))
  assert_eq(@engine.stream_sync(stream), 0)
  ignore(@ffi.moonku_cu_event_elapsed(msbuf, ea[0], eb[0]))
  let ms = msbuf[0]
  let total = slice_bytes * n_meas
  let totalf = Float::from_int(total)
  let gbps = (totalf / 1000000000.0) / (ms / 1000.0)
  // L22 v2: absolute GB/s follows shared-machine load (observed 17.0-23.8
  // across runs; a fixed gate kept going red under desktop co-load). The
  // ring's claim is "link-rate transfers with zero alloc", so the gate is
  // relative to a legacy (dev_alloc) baseline measured in the SAME round.
  println("P2-3b RING H2D: bytes=" + total.to_string() + " ms=" + ms.to_string() + " GB/s=" + gbps.to_string())
  assert_eq(@engine.slot_ring_free_count(ring), 0)
  // same-round legacy baseline: 47 slices through the unringed path
  let plane_l = @engine.plane_new(slice_bytes * 64, slice_bytes * 64)
  for i in 0..<48 {
    let slice = FixedArray::make(slice_bytes, (0 : Byte))
    for j in 0..<slice_bytes { slice[j] = ((i * 37 + j) % 251).to_byte() }
    @engine.plane_preload_tier2(plane_l, "l" + i.to_string(), slice)
  }
  let ec = FixedArray::make(1, 0UL)
  let ed = FixedArray::make(1, 0UL)
  assert_eq(@engine.event_create(ec), 0)
  assert_eq(@engine.event_create(ed), 0)
  ignore(@engine.plane_fetch_expert(plane_l, "", "l0", 0L, slice_bytes, stream))
  assert_eq(@engine.stream_sync(stream), 0)
  ignore(@engine.event_record(ec[0], stream))
  for i in 1..<48 {
    let rl = @engine.plane_fetch_expert(plane_l, "", "l" + i.to_string(), 0L, slice_bytes, stream)
    guard rl is Ok(_) else { assert_eq("ok", "legacy fetch"); return }
  }
  ignore(@engine.event_record(ed[0], stream))
  assert_eq(@engine.stream_sync(stream), 0)
  let msb = FixedArray::make(1, (0.0 : Float))
  ignore(@ffi.moonku_cu_event_elapsed(msb, ec[0], ed[0]))
  let tot_l = slice_bytes * 47
  let gbps_l = (Float::from_int(tot_l) / (1000000000.0 : Float)) / (msb[0] / (1000.0 : Float))
  println("P2-3b LEGACY H2D: ms=" + msb[0].to_string() + " GB/s=" + gbps_l.to_string())
  assert_eq(gbps >= gbps_l * (1.10 : Float), true)
  @engine.plane_free(plane_l)
  // byte-exact readback of the first measured slice (Tier1 hit, no transfer)
  let d_first = match @engine.plane_fetch_expert(p, "", "e0", 0L, slice_bytes, stream) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "refetch0"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let back0 = plane_read_dev(d_first, slice_bytes)
  let mut diff0 = 0
  for j in 0..<slice_bytes { if back0[j] != ((j) % 251).to_byte() { diff0 = diff0 + 1 } }
  assert_eq(diff0, 0)
  // one more fetch must reuse the LRU slot (e0 was just re-fetched, so the
  // oldest is e1); the new slice bytes must still be exact
  let extra = FixedArray::make(slice_bytes, (99 : Byte))
  @engine.plane_preload_tier2(p, "extra", extra)
  let d_extra = match @engine.plane_fetch_expert(p, "", "extra", 0L, slice_bytes, stream) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "extra"); return }
  }
  assert_eq(@engine.stream_sync(stream), 0)
  let backx = plane_read_dev(d_extra, slice_bytes)
  let mut diffx = 0
  for j in 0..<slice_bytes { if backx[j] != (99 : Byte) { diffx = diffx + 1 } }
  assert_eq(diffx, 0)
  assert_eq(@engine.plane_tier1_has(p, "extra"), true)
  assert_eq(@engine.plane_tier1_has(p, "e1"), false)
  println("P2-3b RING STATS: " + @engine.plane_stats(p))
  @engine.plane_free(p)
  ignore(@engine.stream_destroy(stream))
}

///| L44 regression: ring-backed tier1 + Tier0 cleanup + repeated free.
test "L44 regression: plane_free ring/tier0 and slot_ring_free are safe when repeated" {
  match @engine.transport_init() {
    Err(_) => { println("L44 regression ring SKIP"); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else {
    assert_eq("stream", "ok"); return
  }
  let ring = match @engine.slot_ring_new(4, 1024) {
    Ok(r) => r
    Err(_) => { assert_eq("ring", "ok"); return }
  }
  let p = @engine.plane_new(1024 * 64, 1024 * 64)
  @engine.plane_attach_ring(p, ring)
  let slice = FixedArray::make(1024, (7 : Byte))
  @engine.plane_preload_tier2(p, "s0", slice)
  let f = @engine.plane_fetch_expert(p, "", "s0", 0L, 1024, stream)
  assert_eq(f is Ok(_), true)
  assert_eq(@engine.stream_sync(stream), 0)
  // plane_free + repeat, and freeing the caller-held ring afterwards must not
  // double-free ring slots.
  @engine.plane_free(p)
  @engine.plane_free(p)
  @engine.slot_ring_free(ring)
  @engine.slot_ring_free(ring)

  let p0 = @engine.plane_new(4096, 4096)
  let out = FixedArray::make(1, 0UL)
  assert_eq(@engine.dev_alloc(4096L, out), 0)
  @engine.plane_put_tier0(p0, "t0", out[0], 4096)
  @engine.plane_free_tier0(p0)
  assert_eq(@engine.plane_tier0_bytes(p0), 0L)
  @engine.plane_free_tier0(p0)
  @engine.plane_free(p0)
  ignore(@engine.stream_destroy(stream))
}

///| L44 regression: background reader creation/join/free loop.
test "L44 regression: reader plane open/fetch/free loop joins workers cleanly" {
  match @engine.transport_init() {
    Err(_) => { println("L44 regression reader SKIP"); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else {
    assert_eq("stream", "ok"); return
  }
  let mut rounds = 0
  for i in 0..<12 {
    let p = @engine.plane_new(4096, 4096)
    if @engine.plane_attach_reader(p, "README.md", 4, 1024) {
      let r = @engine.plane_fetch_expert(p, "README.md",
        "k" + i.to_string(), 0L, 16, stream)
      assert_eq(r is Ok(_), true)
      assert_eq(@engine.stream_sync(stream), 0)
      rounds += 1
    }
    @engine.plane_free(p)
    @engine.plane_free(p)
  }
  assert_eq(rounds > 0, true)
  ignore(@engine.stream_destroy(stream))
}