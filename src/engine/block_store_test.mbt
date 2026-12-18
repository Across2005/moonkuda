///| L28 block-layer tests: 4 KiB-aligned asynchronous reads/writes on the
///| Windows host block layer, slot state machine, persistence and bounds.

fn kvtest_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 31 + seed * 17 + 7) % 251).to_byte()
  }
  out
}

fn kvtest_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L28 B1: Windows block store async 4K I/O is aligned and persistent" {
  let path = "_l28_block_test.bin"
  // invalid arguments are rejected before touching the disk
  assert_eq(@engine.block_open(path, 0, 4096, 2, false, true) is Err(_), true)
  assert_eq(@engine.block_open(path, 2, 5000, 2, false, true) is Err(_), true)
  let store = match @engine.block_open(path, 4, 4096, 2, false, true) {
    Ok(s) => s
    Err(e) => {
      println("L28 B1 FAIL: " + @engine.storage_error_string(e))
      assert_eq("open block store", "failed")
      return
    }
  }
  assert_eq(@engine.block_slot_count(store), 4)
  assert_eq(@engine.block_bytes_of(store), 4096)
  for i in 0..<4 {
    let p = @engine.block_slot_ptr(store, i)
    assert_eq(p % 4096UL, 0UL)
  }
  // write four blocks asynchronously (all slots in flight before any wait)
  let ids : Array[Int64] = [5L, 2L, 9L, 0L]
  let slots : Array[Int] = []
  for i in 0..<4 {
    let slot = match @engine.block_claim(store) {
      Ok(s) => s
      Err(e) => { println("B1 claim: " + @engine.storage_error_string(e)); assert_eq("claim", "failed"); return }
    }
    let data = kvtest_pattern(4096, 100 + ids[i].to_int())
    match @engine.block_copy_in(store, slot, data) {
      Ok(_) => ()
      Err(e) => { println("B1 copy_in: " + @engine.storage_error_string(e)); assert_eq("copy_in", "failed"); return }
    }
    match @engine.block_submit_write(store, slot, ids[i]) {
      Ok(_) => ()
      Err(e) => { println("B1 submit_write: " + @engine.storage_error_string(e)); assert_eq("submit", "failed"); return }
    }
    slots.push(slot)
  }
  for i in 0..<4 {
    match @engine.block_wait(store, slots[i], 5000) {
      Ok(_) => ()
      Err(e) => { println("B1 wait write: " + @engine.storage_error_string(e)); assert_eq("write wait", "failed"); return }
    }
    ignore(@engine.block_release(store, slots[i]))
  }
  assert_eq(@engine.block_count(store), 10L)
  match @engine.block_flush(store) {
    Ok(_) => ()
    Err(e) => { println("B1 flush: " + @engine.storage_error_string(e)); assert_eq("flush", "failed"); return }
  }
  @engine.block_close(store, false)

  // reopen without truncation: blocks must survive and reads can run in a batch
  let reopened = match @engine.block_open(path, 4, 4096, 2, false, false) {
    Ok(s) => s
    Err(e) => { println("B1 reopen: " + @engine.storage_error_string(e)); assert_eq("reopen", "failed"); return }
  }
  assert_eq(@engine.block_count(reopened), 10L)
  let rslots : Array[Int] = []
  for i in 0..<4 {
    let slot = match @engine.block_claim(reopened) {
      Ok(s) => s
      Err(e) => { println("B1 claim read: " + @engine.storage_error_string(e)); assert_eq("claim read", "failed"); return }
    }
    match @engine.block_submit_read(reopened, slot, ids[i]) {
      Ok(_) => ()
      Err(e) => { println("B1 submit_read: " + @engine.storage_error_string(e)); assert_eq("submit read", "failed"); return }
    }
    rslots.push(slot)
  }
  for i in 0..<4 {
    match @engine.block_wait(reopened, rslots[i], 5000) {
      Ok(_) => ()
      Err(e) => { println("B1 wait read: " + @engine.storage_error_string(e)); assert_eq("read wait", "failed"); return }
    }
    let out = FixedArray::make(4096, (0 : Byte))
    match @engine.block_copy_out(reopened, rslots[i], out) {
      Ok(_) => ()
      Err(e) => { println("B1 copy_out: " + @engine.storage_error_string(e)); assert_eq("copy_out", "failed"); return }
    }
    let want = kvtest_pattern(4096, 100 + ids[i].to_int())
    assert_eq(kvtest_diff(out, want), 0)
    ignore(@engine.block_release(reopened, rslots[i]))
  }
  // out-of-range block: submit is accepted, completion reports failure
  let bad = match @engine.block_claim(reopened) { Ok(s) => s; Err(_) => -1 }
  assert_eq(bad >= 0, true)
  if bad >= 0 {
    ignore(@engine.block_submit_read(reopened, bad, 22L))
    let failed = @engine.block_wait(reopened, bad, 5000) is Err(_)
    assert_eq(failed, true)
    assert_eq(@engine.block_state(reopened, bad), -1)
    ignore(@engine.block_release(reopened, bad))
    assert_eq(@engine.block_state(reopened, bad), 0)
  }
  // synchronous convenience helpers read the same bytes
  match @engine.block_read_block(reopened, 5L) {
    Ok(out) => assert_eq(kvtest_diff(out, kvtest_pattern(4096, 105)), 0)
    Err(e) => { println("B1 helper: " + @engine.storage_error_string(e)); assert_eq("helper", "failed") }
  }
  @engine.block_close(reopened, true)
}

test "L28 B2: pinned block slots align and work with the CUDA driver" {
  match @engine.transport_init() {
    Err(e) => {
      println("L28 B2 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let path = "_l28_block_pinned_test.bin"
  let store = match @engine.block_open(path, 2, 4096, 1, true, true) {
    Ok(s) => s
    Err(e) => { println("L28 B2 FAIL: " + @engine.storage_error_string(e)); assert_eq("pinned open", "failed"); return }
  }
  for i in 0..<2 {
    assert_eq(@engine.block_slot_ptr(store, i) % 4096UL, 0UL)
  }
  let data = kvtest_pattern(4096, 321)
  match @engine.block_write_block(store, 0L, data) {
    Ok(_) => ()
    Err(e) => { println("L28 B2 write: " + @engine.storage_error_string(e)); assert_eq("pinned write", "failed"); return }
  }
  match @engine.block_flush(store) {
    Ok(_) => ()
    Err(e) => { println("L28 B2 flush: " + @engine.storage_error_string(e)); assert_eq("pinned flush", "failed"); return }
  }
  match @engine.block_read_block(store, 0L) {
    Ok(out) => assert_eq(kvtest_diff(out, data), 0)
    Err(e) => { println("L28 B2 read: " + @engine.storage_error_string(e)); assert_eq("pinned read", "failed") }
  }
  @engine.block_close(store, true)
}

test "L28 B3: F: cold arena block I/O smoke (skip when F: is absent)" {
  let path = "F:/_moonkuda_block_test.tmp"
  let store = match @engine.block_open(path, 8, 4096, 2, false, true) {
    Ok(s) => s
    Err(e) => {
      println("L28 B3 SKIP: F: not available: " + @engine.storage_error_string(e))
      assert_eq(true, true)
      return
    }
  }
  // 256 sequential 4 KiB blocks, batches of 8 slots in flight
  let n_blocks = 256
  let t0 = @ffi.moonku_time_ms()
  for base in 0..<32 {
    let slots : Array[Int] = []
    for k in 0..<8 {
      let bid = (base * 8 + k).to_int64()
      let slot = match @engine.block_claim(store) {
        Ok(s) => s
        Err(e) => { println("B3 claim: " + @engine.storage_error_string(e)); assert_eq("claim", "failed"); return }
      }
      let data = kvtest_pattern(4096, 1000 + (bid % 97L).to_int())
      ignore(@engine.block_copy_in(store, slot, data))
      ignore(@engine.block_submit_write(store, slot, bid))
      slots.push(slot)
    }
    for slot in slots {
      match @engine.block_wait(store, slot, 5000) {
        Ok(_) => ()
        Err(e) => { println("B3 wait: " + @engine.storage_error_string(e)); assert_eq("wait", "failed"); return }
      }
      match @engine.block_release(store, slot) {
        Ok(_) => ()
        Err(e) => { println("B3 release: " + @engine.storage_error_string(e)); assert_eq("release", "failed"); return }
      }
    }
  }
  match @engine.block_flush(store) {
    Ok(_) => ()
    Err(e) => { println("B3 flush: " + @engine.storage_error_string(e)); assert_eq("flush", "failed"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  assert_eq(@engine.block_count(store), n_blocks.to_int64())
  // verify sampled blocks across the arena
  let mut mismatches = 0
  for bid in [0L, 1L, 127L, 254L, 255L] {
    match @engine.block_read_block(store, bid) {
      Ok(out) => {
        let want = kvtest_pattern(4096, 1000 + (bid % 97L).to_int())
        mismatches = mismatches + kvtest_diff(out, want)
      }
      Err(e) => { println("B3 read: " + @engine.storage_error_string(e)); mismatches = mismatches + 1 }
    }
  }
  let t2 = @ffi.moonku_time_ms()
  assert_eq(mismatches, 0)
  let write_ms = (t1 - t0).to_int()
  let read_ms = (t2 - t1).to_int()
  println("L28 B3 F: blocks=" + n_blocks.to_string() +
          " bytes=" + (n_blocks * 4096).to_string() +
          " write_ms=" + write_ms.to_string() +
          " read_ms=" + read_ms.to_string())
  @engine.block_close(store, true)
}

test "L28 B4: pending slot release is deferred and does not leak the slot" {
  let path = "_l28_block_pending.bin"
  let store = match @engine.block_open(path, 1, 4096, 1, false, true) {
    Ok(s) => s
    Err(e) => { println("L28 B4 FAIL: " + @engine.storage_error_string(e)); assert_eq("open", "failed"); return }
  }
  let data = kvtest_pattern(4096, 777)
  match @engine.block_write_block(store, 0L, data) {
    Ok(_) => ()
    Err(_) => { assert_eq("write", "failed"); @engine.block_close(store, true); return }
  }
  let slot = match @engine.block_claim(store) {
    Ok(s) => s
    Err(_) => { assert_eq("claim", "failed"); @engine.block_close(store, true); return }
  }
  ignore(@engine.block_submit_read(store, slot, 0L))
  // Release while the read may still be pending; it must be released by the
  // worker on completion instead of staying stuck in state 1 forever.
  assert_eq(@engine.block_release(store, slot) is Ok(_), true)
  let deadline = @ffi.moonku_time_ms() + 5000L
  while @engine.block_state(store, slot) != 0 && @ffi.moonku_time_ms() < deadline {
    ()
  }
  assert_eq(@engine.block_state(store, slot), 0)
  let again = match @engine.block_claim(store) {
    Ok(s) => s
    Err(_) => -1
  }
  assert_eq(again >= 0, true)
  if again >= 0 { ignore(@engine.block_release(store, again)) }
  @engine.block_close(store, true)
}

test "L28 B5: non-ASCII path round-trips through the UTF-8 block layer" {
  let path = "_l28_路径测试.bin"
  let store = match @engine.block_open(path, 1, 4096, 1, false, true) {
    Ok(s) => s
    Err(e) => { println("L28 B5 FAIL: " + @engine.storage_error_string(e)); assert_eq("open", "failed"); return }
  }
  let data = kvtest_pattern(4096, 555)
  match @engine.block_write_block(store, 0L, data) {
    Ok(_) => ()
    Err(e) => { println("L28 B5 write: " + @engine.storage_error_string(e)); assert_eq("write", "failed"); @engine.block_close(store, true); return }
  }
  match @engine.block_flush(store) {
    Ok(_) => ()
    Err(e) => { println("L28 B5 flush: " + @engine.storage_error_string(e)); assert_eq("flush", "failed"); @engine.block_close(store, true); return }
  }
  match @engine.block_read_block(store, 0L) {
    Ok(out) => assert_eq(kvtest_diff(out, data), 0)
    Err(e) => { println("L28 B5 read: " + @engine.storage_error_string(e)); assert_eq("read", "failed") }
  }
  @engine.block_close(store, true)
  assert_eq(@engine.block_open_existing(path, 1, 4096, 1, false) is Err(_), true)
}
