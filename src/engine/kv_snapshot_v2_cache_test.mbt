///| L35 cache tests: snapshot v2 payload blocks served from a KvTier VRAM
///| read-through cache (cold miss -> coalesced block load; repeat -> D2D hit).

fn l35_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 17 + seed * 31 + 13) % 251).to_byte()
  }
  out
}

fn l35_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L35 C1: snapshot v2 restore uses VRAM hot-block cache with LRU eviction" {
  match @engine.transport_init() {
    Err(e) => {
      println("L35 C1 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) {
    Ok(s) => s
    Err(_) => { assert_eq(true, true); return }
  }
  let path = "_l35_v2_cache.bin"
  let total = 4 * 1024 * 1024
  let pat = l35_pattern(total, 55)
  let src = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total.to_int64(), src) != 0 { assert_eq("alloc", "failed"); return }
  if @engine.dev_write_bytes(src[0], pat, total.to_int64()) != 0 { assert_eq("write", "failed"); return }
  let segs : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", src[0], total.to_int64()),
  ]
  let fp = @engine.snapshot_fingerprint("l35-cache", "synthetic", 4096, 4, 4)
  match @engine.snapshot_save_v2(path, 1048576, fp, 5, [2], segs, true) {
    Ok(_) => ()
    Err(e) => { println("L35 save: " + @engine.storage_error_string(e)); assert_eq("save", "failed"); return }
  }
  let tier = match @engine.kv_tier_new(path, 4, 1048576, 2, 2, false, stream) {
    Ok(t) => t
    Err(e) => { println("L35 tier: " + @engine.kv_tier_error_string(e)); assert_eq("tier", "failed"); return }
  }
  assert_eq(@engine.kv_tier_page_bytes(tier), 1048576)
  assert_eq(@engine.kv_tier_path(tier), path)
  let dst1 = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total.to_int64(), dst1) != 0 { assert_eq("alloc dst1", "failed"); return }
  let dsegs1 : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", dst1[0], total.to_int64()),
  ]
  let op1 = FixedArray::make(1, 0)
  let or1 = Array::make(1, 0)
  let t0 = @ffi.moonku_time_ms()
  match @engine.snapshot_restore_v2_cached(path, fp, dsegs1, op1, or1, tier, stream) {
    Ok(_) => ()
    Err(e) => { println("L35 restore1: " + @engine.storage_error_string(e)); assert_eq("restore1", "failed"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  assert_eq(op1[0], 5)
  assert_eq(or1[0], 2)
  let got1 = FixedArray::make(total, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst1[0], got1, total.to_int64()))
  assert_eq(l35_diff(got1, pat), 0)
  let (h1, m1, e1, w1, l1) = @engine.kv_tier_counters(tier)
  assert_eq(h1, 0)
  assert_eq(m1, 4)
  assert_eq(e1, 0)
  assert_eq(w1, 0)
  assert_eq(l1, 4)
  // second restore to a different device buffer: all blocks hot, zero cold loads
  let dst2 = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total.to_int64(), dst2) != 0 { assert_eq("alloc dst2", "failed"); return }
  let dsegs2 : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", dst2[0], total.to_int64()),
  ]
  let op2 = FixedArray::make(1, 0)
  let or2 = Array::make(1, 0)
  let t2 = @ffi.moonku_time_ms()
  match @engine.snapshot_restore_v2_cached(path, fp, dsegs2, op2, or2, tier, stream) {
    Ok(_) => ()
    Err(e) => { println("L35 restore2: " + @engine.storage_error_string(e)); assert_eq("restore2", "failed"); return }
  }
  let t3 = @ffi.moonku_time_ms()
  assert_eq(op2[0], 5)
  assert_eq(or2[0], 2)
  let got2 = FixedArray::make(total, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst2[0], got2, total.to_int64()))
  assert_eq(l35_diff(got2, pat), 0)
  let (h2, m2, e2, w2, l2) = @engine.kv_tier_counters(tier)
  assert_eq(h2, 4)
  assert_eq(m2, 4)
  assert_eq(e2, 0)
  assert_eq(w2, 0)
  assert_eq(l2, 4)
  println("L35 CACHE: bytes=" + total.to_string() +
          " first_ms=" + (t1 - t0).to_string() +
          " second_ms=" + (t3 - t2).to_string() +
          " hits=" + h2.to_string() + " misses=" + m2.to_string() +
          " loads=" + l2.to_string() + " evictions=" + e2.to_string())
  // wrong fingerprint is rejected before writing the target
  let bad = @engine.snapshot_restore_v2_cached(path, fp ^ 99L, dsegs2, op2, or2, tier, stream)
  assert_eq(bad is Err(_), true)
  assert_eq(op2[0], 5)
  assert_eq(or2[0], 2)
  // small cache (2 blocks for 4-block scan) exercises LRU clean evictions
  let tier2 = match @engine.kv_tier_new(path, 2, 1048576, 2, 2, false, stream) {
    Ok(t) => t
    Err(e) => { println("L35 tier2: " + @engine.kv_tier_error_string(e)); assert_eq("tier2", "failed"); return }
  }
  let dst3 = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total.to_int64(), dst3) != 0 { assert_eq("alloc dst3", "failed"); return }
  let dsegs3 : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", dst3[0], total.to_int64()),
  ]
  let op3 = FixedArray::make(1, 0)
  let or3 = Array::make(1, 0)
  match @engine.snapshot_restore_v2_cached(path, fp, dsegs3, op3, or3, tier2, stream) {
    Ok(_) => ()
    Err(e) => { println("L35 restore3: " + @engine.storage_error_string(e)); assert_eq("restore3", "failed"); return }
  }
  assert_eq(op3[0], 5)
  let got3 = FixedArray::make(total, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst3[0], got3, total.to_int64()))
  assert_eq(l35_diff(got3, pat), 0)
  let (h3, m3, e3, w3, l3) = @engine.kv_tier_counters(tier2)
  assert_eq(h3, 0)
  assert_eq(m3, 4)
  assert_eq(l3, 4)
  assert_eq(e3, 2)
  assert_eq(w3, 0)
  println("L35 CACHE SMALL: hits=" + h3.to_string() + " misses=" + m3.to_string() +
          " loads=" + l3.to_string() + " evictions=" + e3.to_string() +
          " writebacks=" + w3.to_string())
  @engine.kv_tier_close(tier, false)
  @engine.kv_tier_close(tier2, false)
  ignore(@engine.dev_free(src[0]))
  ignore(@engine.dev_free(dst1[0]))
  ignore(@engine.dev_free(dst2[0]))
  ignore(@engine.dev_free(dst3[0]))
  ignore(@engine.stream_destroy(stream))
  match @engine.snapshot_delete(path) {
    Ok(_) => ()
    Err(e) => { println("L35 delete: " + @engine.storage_error_string(e)); assert_eq("delete", "failed") }
  }
}
