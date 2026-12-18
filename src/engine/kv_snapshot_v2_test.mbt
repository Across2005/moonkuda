///| L34 coalesced snapshot v2 tests: multi-segment packing at 64 KiB blocks
///| and real GPU <-> F: HDD round-trip at 1 MiB physical blocks.

fn l34_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 23 + seed * 41 + 9) % 251).to_byte()
  }
  out
}

fn l34_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L34 V2-A: coalesced 64KiB multi-segment snapshot header/restore/reject" {
  match @engine.transport_init() {
    Err(e) => {
      println("L34 V2-A SKIP: no GPU driver: " + @engine.transport_error_string(e))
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
  let path = "_l34_v2_synth.bin"
  let sizes : Array[Int64] = [70000L, 100L, 150000L, 4096L]
  let names : Array[String] = ["a.big", "b.tail", "c.mid", "d.page"]
  let src : Array[UInt64] = []
  let dst : Array[UInt64] = []
  let pats : Array[FixedArray[Byte]] = []
  for i in 0..<4 {
    let out = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes[i], out) != 0 { assert_eq("alloc", "failed"); return }
    src.push(out[0])
    let p = l34_pattern(sizes[i].to_int(), 10 + i)
    pats.push(p)
    if @engine.dev_write_bytes(out[0], p, sizes[i]) != 0 { assert_eq("write src", "failed"); return }
    let out2 = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes[i], out2) != 0 { assert_eq("alloc2", "failed"); return }
    dst.push(out2[0])
    let poison = l34_pattern(sizes[i].to_int(), 200 + i)
    ignore(@engine.dev_write_bytes(out2[0], poison, sizes[i]))
  }
  let segs : Array[@engine.StateSegment] = []
  for i in 0..<4 { segs.push(@engine.state_segment_new(names[i], src[i], sizes[i])) }
  let dst_segs : Array[@engine.StateSegment] = []
  for i in 0..<4 { dst_segs.push(@engine.state_segment_new(names[i], dst[i], sizes[i])) }
  let fp = @engine.snapshot_fingerprint("v2-unit", "synthetic", 1024, 8, 4)
  let ring : Array[Int] = [0, 1, 2]
  match @engine.snapshot_save_v2(path, 65536, fp, 9, ring, segs, true) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-A save: " + @engine.storage_error_string(e)); assert_eq("save", "failed"); return }
  }
  let hdr = match @engine.snapshot_header_v2(path) {
    Ok(h) => h
    Err(e) => { println("L34 V2-A header: " + @engine.storage_error_string(e)); assert_eq("header", "failed"); return }
  }
  assert_eq(hdr.fingerprint, fp)
  assert_eq(hdr.pos, 9)
  assert_eq(hdr.phys_bytes, 65536)
  assert_eq(hdr.segment_count, 4)
  assert_eq(hdr.names[0], "a.big")
  assert_eq(hdr.names[3], "d.page")
  assert_eq(hdr.sizes[0], 70000L)
  assert_eq(hdr.sizes[2], 150000L)
  assert_eq(hdr.ring_pos.length(), 3)
  assert_eq(hdr.ring_pos[2], 2)
  assert_eq(hdr.offsets[0], 0L)
  assert_eq(hdr.offsets[1], 73728L)
  assert_eq(hdr.offsets[2], 77824L)
  assert_eq(hdr.offsets[3], 229376L)
  assert_eq(hdr.payload_bytes, 233472L)
  assert_eq(hdr.payload_phys_blocks, 4L)
  let out_pos = FixedArray::make(1, 0)
  let out_ring = Array::make(3, 0)
  let bad = @engine.snapshot_restore_v2(path, fp ^ 12345L, dst_segs, out_pos, out_ring, stream)
  assert_eq(bad is Err(_), true)
  assert_eq(out_pos[0], 0)
  let poison0 = l34_pattern(70000, 200)
  let got0 = FixedArray::make(70000, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst[0], got0, 70000L))
  assert_eq(l34_diff(got0, poison0), 0)
  match @engine.snapshot_restore_v2(path, fp, dst_segs, out_pos, out_ring, stream) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-A restore: " + @engine.storage_error_string(e)); assert_eq("restore", "failed"); return }
  }
  assert_eq(out_pos[0], 9)
  assert_eq(out_ring[0], 0)
  assert_eq(out_ring[2], 2)
  for i in 0..<4 {
    let got = FixedArray::make(sizes[i].to_int(), (0 : Byte))
    ignore(@engine.dev_read_bytes(dst[i], got, sizes[i]))
    assert_eq(l34_diff(got, pats[i]), 0)
  }
  match @engine.snapshot_delete(path) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-A delete: " + @engine.storage_error_string(e)); assert_eq("delete", "failed") }
  }
  assert_eq(@engine.snapshot_header_v2(path) is Err(_), true)
  for p in src { ignore(@engine.dev_free(p)) }
  for p in dst { ignore(@engine.dev_free(p)) }
  ignore(@engine.stream_destroy(stream))
}

test "L34 V2-B: real GPU <-> F: 1MiB-block snapshot round-trip speed" {
  match @engine.transport_init() {
    Err(e) => {
      println("L34 V2-B SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let path = "F:/_moonkuda_v2_f.tmp"
  let probe = match @engine.block_open(path, 1, 65536, 1, false, true) {
    Ok(s) => s
    Err(e) => {
      println("L34 V2-B SKIP: F: unavailable: " + @engine.storage_error_string(e))
      assert_eq(true, true)
      return
    }
  }
  @engine.block_close(probe, true)
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) {
    Ok(s) => s
    Err(_) => { assert_eq(true, true); return }
  }
  let total = 8 * 1024 * 1024
  let pat = l34_pattern(total, 77)
  let src = FixedArray::make(1, 0UL)
  let dst = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total.to_int64(), src) != 0 { assert_eq("alloc", "failed"); return }
  if @engine.dev_alloc(total.to_int64(), dst) != 0 { assert_eq("alloc2", "failed"); return }
  if @engine.dev_write_bytes(src[0], pat, total.to_int64()) != 0 { assert_eq("write src", "failed"); return }
  let segs : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", src[0], total.to_int64()),
  ]
  let dst_segs : Array[@engine.StateSegment] = [
    @engine.state_segment_new("big", dst[0], total.to_int64()),
  ]
  let fp = @engine.snapshot_fingerprint("v2-F", "synthetic", 4096, 8, 8)
  let ring : Array[Int] = [1]
  let t0 = @ffi.moonku_time_ms()
  match @engine.snapshot_save_v2(path, 1048576, fp, 4, ring, segs, true) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-B save: " + @engine.storage_error_string(e)); assert_eq("save", "failed"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  let hdr = match @engine.snapshot_header_v2(path) {
    Ok(h) => h
    Err(e) => { println("L34 V2-B header: " + @engine.storage_error_string(e)); assert_eq("header", "failed"); return }
  }
  assert_eq(hdr.phys_bytes, 1048576)
  assert_eq(hdr.payload_phys_blocks, 8L)
  assert_eq(hdr.payload_bytes, total.to_int64())
  let out_pos = FixedArray::make(1, 0)
  let out_ring = Array::make(1, 0)
  let t2 = @ffi.moonku_time_ms()
  match @engine.snapshot_restore_v2(path, fp, dst_segs, out_pos, out_ring, stream) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-B restore: " + @engine.storage_error_string(e)); assert_eq("restore", "failed"); return }
  }
  let t3 = @ffi.moonku_time_ms()
  assert_eq(out_pos[0], 4)
  assert_eq(out_ring[0], 1)
  let got = FixedArray::make(total, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst[0], got, total.to_int64()))
  assert_eq(l34_diff(got, pat), 0)
  let sms = t1 - t0
  let rms = t3 - t2
  let smbps = (Float::from_int(total) * 1000.0) / (Float::from_int(sms.to_int()) * 1000000.0)
  let rmbps = (Float::from_int(total) * 1000.0) / (Float::from_int(rms.to_int()) * 1000000.0)
  println("L34 V2 F: bytes=" + total.to_string() +
          " phys_bytes=1048576 blocks=8" +
          " save_ms=" + sms.to_string() + " save_MBps=" + smbps.to_string() +
          " restore_ms=" + rms.to_string() + " restore_MBps=" + rmbps.to_string())
  ignore(@engine.dev_free(src[0]))
  ignore(@engine.dev_free(dst[0]))
  ignore(@engine.stream_destroy(stream))
  match @engine.snapshot_delete(path) {
    Ok(_) => ()
    Err(e) => { println("L34 V2-B delete: " + @engine.storage_error_string(e)); assert_eq("delete", "failed") }
  }
}
