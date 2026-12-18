///| L28 hot-VRAM KV tier tests: hot pages really live in VRAM (dirty pages
///| do not touch the cold file until eviction/checkpoint), LRU eviction
///| writes back byte-exactly, and a fresh tier restores from the cold arena.

fn kvtest_page(seed : Int, page_bytes : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(page_bytes, (0 : Byte))
  for i in 0..<page_bytes {
    out[i] = ((i * 13 + seed * 29 + 3) % 251).to_byte()
  }
  out
}

fn kvtest_page_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L28 H1: VRAM hot KV pool LRU writeback and cold restore are byte-exact" {
  match @engine.transport_init() {
    Err(e) => {
      println("L28 H1 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) {
    Ok(s) => s
    Err(e) => { println("L28 H1 SKIP: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
  }
  let path = "_l28_kv_tier_test.bin"
  let tier = match @engine.kv_tier_new(path, 2, 4096, 4, 2, true, stream) {
    Ok(t) => t
    Err(e) => {
      println("L28 H1 FAIL: " + @engine.kv_tier_error_string(e))
      ignore(@engine.stream_destroy(stream))
      assert_eq("tier open", "failed")
      return
    }
  }
  assert_eq(@engine.kv_tier_capacity(tier), 2)
  assert_eq(@engine.kv_tier_page_bytes(tier), 4096)
  assert_eq(@engine.kv_tier_hot_bytes(tier), 8192L)
  let pa = kvtest_page(11, 4096)
  let pb = kvtest_page(22, 4096)
  let pc = kvtest_page(33, 4096)
  match @engine.kv_tier_put_host(tier, 0L, pa) {
    Ok(_) => ()
    Err(e) => { println("H1 put0: " + @engine.kv_tier_error_string(e)); assert_eq("put0", "failed"); return }
  }
  match @engine.kv_tier_put_host(tier, 1L, pb) {
    Ok(_) => ()
    Err(e) => { println("H1 put1: " + @engine.kv_tier_error_string(e)); assert_eq("put1", "failed"); return }
  }
  assert_eq(@engine.kv_tier_is_hot(tier, 0L), true)
  assert_eq(@engine.kv_tier_is_hot(tier, 1L), true)
  match @engine.kv_tier_hot_dev_ptr(tier, 0L) {
    Some(p) => assert_eq(p != 0UL, true)
    None => assert_eq("hot dev ptr", "missing")
  }
  // hot pages are still dirty in VRAM: cold arena has no blocks yet
  assert_eq(@engine.kv_tier_cold_blocks(tier), 0L)
  match @engine.kv_tier_get_host(tier, 0L) {
    Ok(out) => assert_eq(kvtest_page_diff(out, pa), 0)
    Err(e) => { println("H1 get0: " + @engine.kv_tier_error_string(e)); assert_eq("get0", "failed"); return }
  }
  let (h1, m1, e1, w1, l1) = @engine.kv_tier_counters(tier)
  assert_eq(h1, 1)
  assert_eq(m1, 0)
  assert_eq(e1, 0)
  assert_eq(w1, 0)
  assert_eq(l1, 0)
  // page 2 evicts LRU page 1 (page 0 was just touched) and writes it back
  match @engine.kv_tier_put_host(tier, 2L, pc) {
    Ok(_) => ()
    Err(e) => { println("H1 put2: " + @engine.kv_tier_error_string(e)); assert_eq("put2", "failed"); return }
  }
  assert_eq(@engine.kv_tier_is_hot(tier, 1L), false)
  assert_eq(@engine.kv_tier_is_hot(tier, 0L), true)
  assert_eq(@engine.kv_tier_is_hot(tier, 2L), true)
  assert_eq(@engine.kv_tier_cold_blocks(tier), 2L)
  // page 1 was written back; getting it loads from cold into VRAM
  match @engine.kv_tier_get_host(tier, 1L) {
    Ok(out) => assert_eq(kvtest_page_diff(out, pb), 0)
    Err(e) => { println("H1 get1: " + @engine.kv_tier_error_string(e)); assert_eq("get1", "failed"); return }
  }
  assert_eq(@engine.kv_tier_is_hot(tier, 1L), true)
  let (h2, m2, e2, w2, l2) = @engine.kv_tier_counters(tier)
  assert_eq(h2, 1)
  assert_eq(m2, 1)
  assert_eq(e2, 2)
  assert_eq(w2, 2)
  assert_eq(l2, 1)
  // flush writes all remaining dirty pages (page 2, plus any dirty resident)
  match @engine.kv_tier_flush(tier) {
    Ok(_) => ()
    Err(e) => { println("H1 flush: " + @engine.kv_tier_error_string(e)); assert_eq("flush", "failed"); return }
  }
  assert_eq(@engine.kv_tier_cold_blocks(tier), 3L)
  println("L28 H1 STATS: " + @engine.kv_tier_stats(tier))
  @engine.kv_tier_close(tier, false)

  // fresh tier on the same cold arena restores all pages
  let tier2 = match @engine.kv_tier_new(path, 2, 4096, 4, 2, false, stream) {
    Ok(t) => t
    Err(e) => {
      println("L28 H1 reopen: " + @engine.kv_tier_error_string(e))
      assert_eq("reopen tier", "failed")
      return
    }
  }
  let pages : Array[FixedArray[Byte]] = [pa, pb, pc]
  for i in 0..<3 {
    match @engine.kv_tier_get_host(tier2, i.to_int64()) {
      Ok(out) => assert_eq(kvtest_page_diff(out, pages[i]), 0)
      Err(e) => { println("H1 restore: " + @engine.kv_tier_error_string(e)); assert_eq("restore", "failed") }
    }
  }
  let (h3, m3, e3, w3, l3) = @engine.kv_tier_counters(tier2)
  println("L28 H1 REOPEN: hits=" + h3.to_string() + " misses=" + m3.to_string() +
          " evictions=" + e3.to_string() + " writebacks=" + w3.to_string() +
          " loads=" + l3.to_string())
  // page 0 and page 1 are loaded from cold (capacity 2), page 2 evicts/loads too
  assert_eq(l3 >= 2, true)
  // missing page reports NotFound and does not poison the pool
  let missing = @engine.kv_tier_get_host(tier2, 99L) is Err(_)
  assert_eq(missing, true)
  match @engine.kv_tier_get_host(tier2, 0L) {
    Ok(out) => assert_eq(kvtest_page_diff(out, pa), 0)
    Err(e) => { println("H1 after missing: " + @engine.kv_tier_error_string(e)); assert_eq("after missing", "failed") }
  }
  @engine.kv_tier_close(tier2, true)
  ignore(@engine.stream_destroy(stream))
}

test "L28 H2: hot KV tier supports an 8 KiB aligned page size" {
  match @engine.transport_init() {
    Err(e) => {
      println("L28 H2 SKIP: no GPU driver: " + @engine.transport_error_string(e))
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
  let path = "_l28_kv_tier8k_test.bin"
  let tier = match @engine.kv_tier_new(path, 1, 8192, 2, 1, true, stream) {
    Ok(t) => t
    Err(e) => { println("L28 H2 FAIL: " + @engine.kv_tier_error_string(e)); assert_eq("tier8k", "failed"); return }
  }
  let data = kvtest_page(77, 8192)
  match @engine.kv_tier_put_host(tier, 0L, data) {
    Ok(_) => ()
    Err(e) => { println("L28 H2 put: " + @engine.kv_tier_error_string(e)); assert_eq("put8k", "failed"); return }
  }
  match @engine.kv_tier_flush(tier) {
    Ok(_) => ()
    Err(e) => { println("L28 H2 flush: " + @engine.kv_tier_error_string(e)); assert_eq("flush8k", "failed"); return }
  }
  match @engine.kv_tier_get_host(tier, 0L) {
    Ok(out) => assert_eq(kvtest_page_diff(out, data), 0)
    Err(e) => { println("L28 H2 get: " + @engine.kv_tier_error_string(e)); assert_eq("get8k", "failed") }
  }
  @engine.kv_tier_close(tier, true)
  ignore(@engine.stream_destroy(stream))
}
