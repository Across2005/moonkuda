///| L33: engine BlockStore throughput matrix on the external F: drive.
///| Measures sequential write/read at 4 KiB / 64 KiB / 1 MiB block sizes
///| plus random 4 KiB read latency, all byte-exact, and deletes its file.

fn l33_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 29 + seed * 13 + 11) % 251).to_byte()
  }
  out
}

fn l33_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

fn l33_seq_config(path : String, label : String, block_bytes : Int, nblocks : Int,
                  nslots : Int, batch : Int, remove_file : Bool) -> Unit raise {
  let store = match @engine.block_open(path, nslots, block_bytes, 2, false, true) {
    Ok(s) => s
    Err(e) => {
      println("L33 BLOCK BENCH FAIL open " + label + ": " +
              @engine.storage_error_string(e))
      assert_eq("open", "failed")
      return
    }
  }
  // sequential write, up to `batch` slots in flight
  let t0 = @ffi.moonku_time_ms()
  let mut base = 0
  while base < nblocks {
    let slots : Array[Int] = []
    let mut k = 0
    while k < batch && base + k < nblocks {
      let bid = (base + k).to_int64()
      let slot = match @engine.block_claim(store) {
        Ok(s) => s
        Err(e) => {
          println("L33 BLOCK BENCH FAIL claim " + label + ": " +
                  @engine.storage_error_string(e))
          assert_eq("claim", "failed")
          return
        }
      }
      let data = l33_pattern(block_bytes, 100 + (bid % 89L).to_int())
      match @engine.block_copy_in(store, slot, data) {
        Ok(_) => ()
        Err(e) => {
          println("L33 copy_in " + label + ": " + @engine.storage_error_string(e))
          assert_eq("copy_in", "failed")
          return
        }
      }
      match @engine.block_submit_write(store, slot, bid) {
        Ok(_) => ()
        Err(e) => {
          println("L33 write " + label + ": " + @engine.storage_error_string(e))
          assert_eq("write", "failed")
          return
        }
      }
      slots.push(slot)
      k = k + 1
    }
    for slot in slots {
      match @engine.block_wait(store, slot, 10000) {
        Ok(_) => ()
        Err(e) => {
          println("L33 wait write " + label + ": " + @engine.storage_error_string(e))
          assert_eq("wait write", "failed")
          return
        }
      }
      ignore(@engine.block_release(store, slot))
    }
    base = base + k
  }
  match @engine.block_flush(store) {
    Ok(_) => ()
    Err(e) => {
      println("L33 flush " + label + ": " + @engine.storage_error_string(e))
      assert_eq("flush", "failed")
      return
    }
  }
  let t1 = @ffi.moonku_time_ms()
  assert_eq(@engine.block_count(store), nblocks.to_int64())

  // sequential read, batch slots in flight, byte-exact
  let t2 = @ffi.moonku_time_ms()
  base = 0
  while base < nblocks {
    let slots : Array[Int] = []
    let mut k = 0
    while k < batch && base + k < nblocks {
      let bid = (base + k).to_int64()
      let slot = match @engine.block_claim(store) {
        Ok(s) => s
        Err(e) => {
          println("L33 claim read " + label + ": " + @engine.storage_error_string(e))
          assert_eq("claim read", "failed")
          return
        }
      }
      match @engine.block_submit_read(store, slot, bid) {
        Ok(_) => ()
        Err(e) => {
          println("L33 read " + label + ": " + @engine.storage_error_string(e))
          assert_eq("read", "failed")
          return
        }
      }
      slots.push(slot)
      k = k + 1
    }
    for i in 0..<slots.length() {
      match @engine.block_wait(store, slots[i], 10000) {
        Ok(_) => ()
        Err(e) => {
          println("L33 wait read " + label + ": " + @engine.storage_error_string(e))
          assert_eq("wait read", "failed")
          return
        }
      }
      let out = FixedArray::make(block_bytes, (0 : Byte))
      match @engine.block_copy_out(store, slots[i], out) {
        Ok(_) => ()
        Err(e) => {
          println("L33 copy_out " + label + ": " + @engine.storage_error_string(e))
          assert_eq("copy_out", "failed")
          return
        }
      }
      let bid = (base + i).to_int64()
      let want = l33_pattern(block_bytes, 100 + (bid % 89L).to_int())
      assert_eq(l33_diff(out, want), 0)
      ignore(@engine.block_release(store, slots[i]))
    }
    base = base + k
  }
  let t3 = @ffi.moonku_time_ms()
  let bytes = nblocks * block_bytes
  let wms = t1 - t0
  let rms = t3 - t2
  let wmbps = (Float::from_int(bytes) * 1000.0) / (Float::from_int(wms.to_int()) * 1000000.0)
  let rmbps = (Float::from_int(bytes) * 1000.0) / (Float::from_int(rms.to_int()) * 1000000.0)
  println("L33 BLOCK BENCH: seq " + label + " block_bytes=" + block_bytes.to_string() +
          " blocks=" + nblocks.to_string() + " bytes=" + bytes.to_string() +
          " write_ms=" + wms.to_string() + " write_MBps=" + wmbps.to_string() +
          " read_ms=" + rms.to_string() + " read_MBps=" + rmbps.to_string())
  // random 4K reads only on the 4 KiB sequential config
  if block_bytes == 4096 {
    let t4 = @ffi.moonku_time_ms()
    let mut sum = 0
    for i in 0..<200 {
      let bid = ((i * 37 + 11) % nblocks).to_int64()
      match @engine.block_read_block(store, bid) {
        Ok(out) => {
          let want = l33_pattern(4096, 100 + (bid % 89L).to_int())
          assert_eq(l33_diff(out, want), 0)
          sum = sum + (out[0].to_int() & 0xFF)
        }
        Err(e) => {
          println("L33 rand read: " + @engine.storage_error_string(e))
          assert_eq("rand read", "failed")
          return
        }
      }
    }
    let t5 = @ffi.moonku_time_ms()
    let ms = t5 - t4
    let iops = (200.0 : Float) * 1000.0 / Float::from_int(ms.to_int())
    let avg = Float::from_int(ms.to_int()) / 200.0
    println("L33 BLOCK BENCH: rand4k qd1 ops=200 ms=" + ms.to_string() +
            " iops=" + iops.to_string() + " avg_ms=" + avg.to_string() +
            " checksum=" + sum.to_string())
  }
  @engine.block_close(store, remove_file)
}

test "L33 F: block layer throughput matrix" {
  let path = "F:/_moonkuda_block_bench.tmp"
  // probe F: via a tiny open; absent drive skips the benchmark
  let probe = match @engine.block_open(path, 1, 4096, 1, false, true) {
    Ok(s) => s
    Err(e) => {
      println("L33 BLOCK BENCH SKIP: F: unavailable: " +
              @engine.storage_error_string(e))
      assert_eq(true, true)
      return
    }
  }
  @engine.block_close(probe, true)
  l33_seq_config(path, "4K", 4096, 1024, 16, 16, false)
  l33_seq_config(path, "64K", 65536, 64, 16, 16, false)
  l33_seq_config(path, "1M", 1048576, 8, 8, 8, true)
}
