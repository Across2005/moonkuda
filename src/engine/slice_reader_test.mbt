///| L39 T1: async slice reader tests (parallel pinned slots, bounds, reuse).

test "L39 T1: slice reader parallel pinned slots and bounds" {
  // Pinned host slots need the CUDA driver/context initialized first.
  match @engine.transport_init() {
    Ok(_) => ()
    Err(e) => {
      println("L39 T1 SKIP: " + @engine.transport_error_string(e))
      assert_eq("no CUDA driver: slice reader NOT verified", "verified")
      return
    }
  }
  // README.md exists at repo root, is 29KB and starts with "# MoonKUDA".
  let r = match @engine.slice_reader_open("README.md", 4, 1024, 4) {
    Ok(r) => r
    Err(e) => {
      println("L39 T1 FAIL: " + @engine.storage_error_string(e))
      assert_eq("slice reader open", "ok")
      return
    }
  }
  assert_eq(@engine.slice_reader_slot_count(r), 4)
  assert_eq(@engine.slice_reader_slot_bytes(r), 1024)
  assert_eq(@engine.slice_reader_post(r, 0L, 2048) is None, true)
  assert_eq(@engine.slice_reader_post(r, -1L, 16) is None, true)
  assert_eq(@engine.slice_reader_post(r, 0L, 0) is None, true)

  let offs : Array[Int64] = [0L, 4096L, 8192L, 12288L]
  let slots : Array[Int] = []
  for i in 0..<4 {
    match @engine.slice_reader_post(r, offs[i], 1024) {
      Some(s) => slots.push(s)
      None => {
        println("L39 T1 FAIL: slot ring full at " + i.to_string())
        assert_eq("post", "some")
        return
      }
    }
  }
  // All four slots are in flight -> fifth post must fail with None.
  assert_eq(@engine.slice_reader_post(r, 0L, 16) is None, true)
  for i in 0..<4 {
    assert_eq(@engine.slice_reader_wait(r, slots[i], 5000), 2)
  }

  let head = FixedArray::make(16, (0 : Byte))
  assert_eq(@engine.slice_reader_copy_out(r, slots[0], head, 16), true)
  assert_eq(head[0].to_int(), 35)
  assert_eq(head[1].to_int(), 32)
  assert_eq(head[2].to_int(), 77)

  for s in slots {
    assert_eq(@engine.slice_reader_done(r, s), true)
  }
  // Released slots are reusable; two independent reads match byte-for-byte.
  let s1 = match @engine.slice_reader_post(r, 0L, 1024) {
    Some(s) => s
    None => { assert_eq("repost1", "ok"); return }
  }
  let s2 = match @engine.slice_reader_post(r, 0L, 1024) {
    Some(s) => s
    None => { assert_eq("repost2", "ok"); return }
  }
  assert_eq(@engine.slice_reader_wait(r, s1, 5000), 2)
  assert_eq(@engine.slice_reader_wait(r, s2, 5000), 2)
  let b1 = FixedArray::make(1024, (0 : Byte))
  let b2 = FixedArray::make(1024, (0 : Byte))
  assert_eq(@engine.slice_reader_copy_out(r, s1, b1, 1024), true)
  assert_eq(@engine.slice_reader_copy_out(r, s2, b2, 1024), true)
  let mut diffs = 0
  for i in 0..<1024 {
    if b1[i] != b2[i] { diffs = diffs + 1 }
  }
  assert_eq(diffs, 0)
  assert_eq(@engine.slice_reader_done(r, s1), true)
  assert_eq(@engine.slice_reader_done(r, s2), true)

  @engine.slice_reader_close(r)
  assert_eq(@engine.slice_reader_post(r, 0L, 16) is None, true)
  @engine.slice_reader_close(r)
}
