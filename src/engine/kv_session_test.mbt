///| L36 session catalog tests: durable multi-session registry over v2
///| snapshots with plain and cached restore, overwrite and delete.

fn l36_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 19 + seed * 37 + 7) % 251).to_byte()
  }
  out
}

fn l36_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L36 S1: session catalog save list restore cached overwrite delete" {
  match @engine.transport_init() {
    Err(e) => {
      println("L36 S1 SKIP: no GPU driver: " + @engine.transport_error_string(e))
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
  let root = "."
  let catalog = "_l36_catalog.bin"
  // clean slate
  ignore(@engine.block_delete_file(catalog))
  // invalid id is rejected before touching disk
  assert_eq(@engine.session_file_path(root, "../escape") is Err(_), true)
  // session A: two device segments
  let sizes_a : Array[Int64] = [70000L, 4096L]
  let src_a : Array[UInt64] = []
  let pat_a : Array[FixedArray[Byte]] = []
  for i in 0..<2 {
    let out = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes_a[i], out) != 0 { assert_eq("alloc a", "failed"); return }
    src_a.push(out[0])
    let p = l36_pattern(sizes_a[i].to_int(), 10 + i)
    pat_a.push(p)
    ignore(@engine.dev_write_bytes(out[0], p, sizes_a[i]))
  }
  let segs_a : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", src_a[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", src_a[1], sizes_a[1]),
  ]
  let fp_a = @engine.snapshot_fingerprint("l36-session-a", "synthetic", 1024, 8, 4)
  let ring_a : Array[Int] = [1, 2]
  let ea = match @engine.session_save(root, catalog, "_l36_a", 65536, fp_a, 3,
                                      ring_a, segs_a) {
    Ok(e) => e
    Err(e) => { println("L36 save a: " + @engine.storage_error_string(e)); assert_eq("save a", "failed"); return }
  }
  assert_eq(ea.id, "_l36_a")
  assert_eq(ea.segment_count, 2)
  assert_eq(ea.phys_bytes, 65536)
  assert_eq(ea.pos, 3)
  // session B: one device segment
  let src_b = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(8192L, src_b) != 0 { assert_eq("alloc b", "failed"); return }
  let pat_b = l36_pattern(8192, 77)
  ignore(@engine.dev_write_bytes(src_b[0], pat_b, 8192L))
  let segs_b : Array[@engine.StateSegment] = [
    @engine.state_segment_new("b.kv", src_b[0], 8192L),
  ]
  let fp_b = @engine.snapshot_fingerprint("l36-session-b", "synthetic", 512, 4, 2)
  let eb = match @engine.session_save(root, catalog, "_l36_b", 65536, fp_b, 7, [],
                                      segs_b) {
    Ok(e) => e
    Err(e) => { println("L36 save b: " + @engine.storage_error_string(e)); assert_eq("save b", "failed"); return }
  }
  assert_eq(eb.pos, 7)
  let list1 = match @engine.session_list(catalog) {
    Ok(l) => l
    Err(e) => { println("L36 list: " + @engine.storage_error_string(e)); assert_eq("list", "failed"); return }
  }
  assert_eq(list1.length(), 2)
  assert_eq(list1[0].id, "_l36_a")
  assert_eq(list1[1].id, "_l36_b")
  // process-restart view: reload catalog from disk
  let list2 = match @engine.session_catalog_load(catalog) {
    Ok(l) => l
    Err(e) => { println("L36 reload: " + @engine.storage_error_string(e)); assert_eq("reload", "failed"); return }
  }
  assert_eq(list2.length(), 2)
  assert_eq(list2[0].fingerprint, fp_a)
  assert_eq(list2[1].payload_bytes, eb.payload_bytes)
  // plain restore of session A into fresh target devices
  let dst_a : Array[UInt64] = []
  for i in 0..<2 {
    let out = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes_a[i], out) != 0 { assert_eq("alloc dst", "failed"); return }
    dst_a.push(out[0])
    let poison = l36_pattern(sizes_a[i].to_int(), 200 + i)
    ignore(@engine.dev_write_bytes(out[0], poison, sizes_a[i]))
  }
  let dst_segs_a : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", dst_a[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", dst_a[1], sizes_a[1]),
  ]
  let op = FixedArray::make(1, 0)
  let oring = Array::make(2, 0)
  match @engine.session_restore(catalog, root, "_l36_a", fp_a, dst_segs_a, op, oring,
                                stream) {
    Ok(_) => ()
    Err(e) => { println("L36 restore a: " + @engine.storage_error_string(e)); assert_eq("restore a", "failed"); return }
  }
  assert_eq(op[0], 3)
  assert_eq(oring[0], 1)
  assert_eq(oring[1], 2)
  for i in 0..<2 {
    let got = FixedArray::make(sizes_a[i].to_int(), (0 : Byte))
    ignore(@engine.dev_read_bytes(dst_a[i], got, sizes_a[i]))
    assert_eq(l36_diff(got, pat_a[i]), 0)
  }
  // wrong fingerprint and unknown id are rejected before writing
  let op_bad = FixedArray::make(1, 0)
  let or_bad = Array::make(2, 0)
  let bad_fp = @engine.session_restore(catalog, root, "_l36_a", fp_a ^ 55L,
                                       dst_segs_a, op_bad, or_bad, stream)
  assert_eq(bad_fp is Err(_), true)
  assert_eq(op_bad[0], 0)
  let unknown = @engine.session_restore(catalog, root, "_l36_nope", fp_a,
                                        dst_segs_a, op_bad, or_bad, stream)
  assert_eq(unknown is Err(_), true)
  // path is recomputed from root_dir/id and must match the catalog entry
  let wrong_root = @engine.session_restore(catalog, root + "/other", "_l36_a", fp_a,
                                           dst_segs_a, op_bad, or_bad, stream)
  assert_eq(wrong_root is Err(_), true)
  assert_eq(op_bad[0], 0)
  // cached restore: KvTier page_bytes=64KiB, hot_pages=2 covers A's 2 payload blocks
  let tier = match @engine.kv_tier_new(ea.file_path, 2, 65536, 2, 2, false,
                                       stream) {
    Ok(t) => t
    Err(e) => { println("L36 tier: " + @engine.kv_tier_error_string(e)); assert_eq("tier", "failed"); return }
  }
  let dst_c1 = FixedArray::make(1, 0UL)
  let dst_c2 = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(sizes_a[0], dst_c1) != 0 { assert_eq("alloc c1", "failed"); return }
  if @engine.dev_alloc(sizes_a[0], dst_c2) != 0 { assert_eq("alloc c2", "failed"); return }
  // For cached restore make a contiguous two-segment target via separate buffers
  let dst_c1b = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(sizes_a[1], dst_c1b) != 0 { assert_eq("alloc c1b", "failed"); return }
  let segs_c1_full : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", dst_c1[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", dst_c1b[0], sizes_a[1]),
  ]
  let opc = FixedArray::make(1, 0)
  let orc = Array::make(2, 0)
  match @engine.session_restore_cached(catalog, root, "_l36_a", fp_a, segs_c1_full,
                                       opc, orc, tier, stream) {
    Ok(_) => ()
    Err(e) => { println("L36 cached1: " + @engine.storage_error_string(e)); assert_eq("cached1", "failed"); return }
  }
  assert_eq(opc[0], 3)
  assert_eq(orc[0], 1)
  assert_eq(orc[1], 2)
  let got_c1 = FixedArray::make(sizes_a[0].to_int(), (0 : Byte))
  ignore(@engine.dev_read_bytes(dst_c1[0], got_c1, sizes_a[0]))
  assert_eq(l36_diff(got_c1, pat_a[0]), 0)
  let got_c1b = FixedArray::make(sizes_a[1].to_int(), (0 : Byte))
  ignore(@engine.dev_read_bytes(dst_c1b[0], got_c1b, sizes_a[1]))
  assert_eq(l36_diff(got_c1b, pat_a[1]), 0)
  let (h1, m1, e1, _, l1) = @engine.kv_tier_counters(tier)
  assert_eq(h1, 0)
  assert_eq(m1, 2)
  assert_eq(l1, 2)
  assert_eq(e1, 0)
  let dst_c2b = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(sizes_a[1], dst_c2b) != 0 { assert_eq("alloc c2b", "failed"); return }
  let segs_c2_full : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", dst_c2[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", dst_c2b[0], sizes_a[1]),
  ]
  let opc2 = FixedArray::make(1, 0)
  let orc2 = Array::make(2, 0)
  match @engine.session_restore_cached(catalog, root, "_l36_a", fp_a, segs_c2_full,
                                       opc2, orc2, tier, stream) {
    Ok(_) => ()
    Err(e) => { println("L36 cached2: " + @engine.storage_error_string(e)); assert_eq("cached2", "failed"); return }
  }
  let (h2, m2, e2, w2, l2) = @engine.kv_tier_counters(tier)
  assert_eq(h2, 2)
  assert_eq(m2, 2)
  assert_eq(l2, 2)
  assert_eq(e2, 0)
  assert_eq(w2, 0)
  assert_eq(opc2[0], 3)
  assert_eq(orc2[0], 1)
  assert_eq(orc2[1], 2)
  let got_c2 = FixedArray::make(sizes_a[0].to_int(), (0 : Byte))
  ignore(@engine.dev_read_bytes(dst_c2[0], got_c2, sizes_a[0]))
  assert_eq(l36_diff(got_c2, pat_a[0]), 0)
  let got_c2b = FixedArray::make(sizes_a[1].to_int(), (0 : Byte))
  ignore(@engine.dev_read_bytes(dst_c2b[0], got_c2b, sizes_a[1]))
  assert_eq(l36_diff(got_c2b, pat_a[1]), 0)
  println("L36 CACHE: hits=" + h2.to_string() + " misses=" + m2.to_string() +
          " loads=" + l2.to_string() + " evictions=" + e2.to_string())
  ignore(@engine.kv_tier_close(tier, false))
  ignore(@engine.dev_free(dst_c1[0]))
  ignore(@engine.dev_free(dst_c1b[0]))
  ignore(@engine.dev_free(dst_c2[0]))
  ignore(@engine.dev_free(dst_c2b[0]))
  // overwrite session A with new content/pos; catalog stays unique by id
  let src_a2 = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(sizes_a[0], src_a2) != 0 { assert_eq("alloc a2", "failed"); return }
  let pat_a2 = l36_pattern(sizes_a[0].to_int(), 321)
  ignore(@engine.dev_write_bytes(src_a2[0], pat_a2, sizes_a[0]))
  let src_a2b = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(sizes_a[1], src_a2b) != 0 { assert_eq("alloc a2b", "failed"); return }
  let pat_a2b = l36_pattern(sizes_a[1].to_int(), 322)
  ignore(@engine.dev_write_bytes(src_a2b[0], pat_a2b, sizes_a[1]))
  let segs_a2 : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", src_a2[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", src_a2b[0], sizes_a[1]),
  ]
  let ring_a2 : Array[Int] = [3]
  match @engine.session_save(root, catalog, "_l36_a", 65536, fp_a, 4, ring_a2,
                             segs_a2) {
    Ok(_) => ()
    Err(e) => { println("L36 resave: " + @engine.storage_error_string(e)); assert_eq("resave", "failed"); return }
  }
  let list3 = match @engine.session_list(catalog) {
    Ok(l) => l
    Err(_) => { assert_eq("list3", "failed"); return }
  }
  assert_eq(list3.length(), 2)
  let ea2 = match @engine.session_find(catalog, "_l36_a") {
    Ok(e) => e
    Err(_) => { assert_eq("find", "failed"); return }
  }
  assert_eq(ea2.pos, 4)
  let dst_a2: Array[UInt64] = []
  for i in 0..<2 {
    let out = FixedArray::make(1, 0UL)
    ignore(@engine.dev_alloc(sizes_a[i], out))
    dst_a2.push(out[0])
  }
  let dst_segs_a2 : Array[@engine.StateSegment] = [
    @engine.state_segment_new("a.kv", dst_a2[0], sizes_a[0]),
    @engine.state_segment_new("a.hid", dst_a2[1], sizes_a[1]),
  ]
  let op2 = FixedArray::make(1, 0)
  let or2 = Array::make(2, 0)
  match @engine.session_restore(catalog, root, "_l36_a", fp_a, dst_segs_a2, op2, or2,
                                stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("restore a2", "failed"); return }
  }
  assert_eq(op2[0], 4)
  assert_eq(or2[0], 3)
  let got_a2 = FixedArray::make(sizes_a[0].to_int(), (0 : Byte))
  ignore(@engine.dev_read_bytes(dst_a2[0], got_a2, sizes_a[0]))
  assert_eq(l36_diff(got_a2, pat_a2), 0)
  // delete session B: removes file + catalog row; A still restorable
  let b_file = eb.file_path
  match @engine.session_delete(catalog, root, "_l36_b") {
    Ok(_) => ()
    Err(e) => { println("L36 delete b: " + @engine.storage_error_string(e)); assert_eq("delete b", "failed"); return }
  }
  assert_eq(@engine.snapshot_header_v2(b_file) is Err(_), true)
  let list4 = match @engine.session_list(catalog) {
    Ok(l) => l
    Err(_) => { assert_eq("list4", "failed"); return }
  }
  assert_eq(list4.length(), 1)
  assert_eq(list4[0].id, "_l36_a")
  assert_eq(@engine.session_delete(catalog, root, "_l36_nope") is Err(_), true)
  // cleanup all files/devices
  match @engine.session_delete(catalog, root, "_l36_a") {
    Ok(_) => ()
    Err(e) => { println("L36 delete a: " + @engine.storage_error_string(e)); assert_eq("delete a", "failed") }
  }
  match @engine.block_delete_file(catalog) {
    Ok(_) => ()
    Err(e) => { println("L36 delete catalog: " + @engine.storage_error_string(e)); assert_eq("delete catalog", "failed") }
  }
  for p in src_a { ignore(@engine.dev_free(p)) }
  for p in dst_a { ignore(@engine.dev_free(p)) }
  for p in dst_a2 { ignore(@engine.dev_free(p)) }
  ignore(@engine.dev_free(src_b[0]))
  ignore(@engine.dev_free(src_a2[0]))
  ignore(@engine.dev_free(src_a2b[0]))
  ignore(@engine.stream_destroy(stream))
}
