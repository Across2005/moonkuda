///| L28: Windows host async block layer for cold KV pages.
///|
///| This is the MoonBit-side handle over the C block store (`ffi`):
///| a flat file of fixed-size aligned blocks (default 4 KiB, the MFlashKV
///| page unit), pre-allocated pinned/VirtualAlloc staging slots, and worker
///| threads doing FILE_FLAG_NO_BUFFERING I/O. The layer is data-agnostic:
///| KV pages, snapshots and weight slices are all just block ranges.

///| Storage-layer failures (kept separate from TransportError so the cold
///| tier can report file errors without pretending the GPU driver failed).
pub enum StorageError {
  Open(String)
  Invalid(String)
  Io(String)
  NotFound(String)
}

pub fn storage_error_string(e : StorageError) -> String {
  match e {
    Open(msg) => "storage open failed: " + msg
    Invalid(msg) => "storage invalid argument: " + msg
    Io(msg) => "storage I/O failed: " + msg
    NotFound(msg) => "storage block not found: " + msg
  }
}

///| One open block store. Fields are opaque to callers; use the functions
///| below. The C side owns the worker threads and aligned staging buffers.
pub struct BlockStore {
  handle : Int64
  n_slots : Int
  block_bytes : Int
  mut closed : Bool
}

///| Shared UTF-16 -> UTF-8 path encoder for the engine file layer.
///| Returns (bytes, byte_length); the fixed array may have spare capacity.
fn path_utf8_bytes(s : String) -> (FixedArray[Byte], Int) {
  let len = s.length()
  let out = FixedArray::make(len * 3, (0 : Byte))
  let mut n = 0
  let mut i = 0
  while i < len {
    let u = s[i].to_int()
    let cp : Int = if u >= 0xD800 && u <= 0xDBFF && i + 1 < len {
      let lo = s[i + 1].to_int()
      if lo >= 0xDC00 && lo <= 0xDFFF {
        i = i + 1
        0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00)
      } else {
        0xFFFD
      }
    } else if u >= 0xD800 && u <= 0xDFFF {
      0xFFFD
    } else {
      u
    }
    if cp <= 0x7F {
      out[n] = cp.to_byte()
      n = n + 1
    } else if cp <= 0x7FF {
      out[n] = (0xC0 | (cp >> 6)).to_byte()
      out[n + 1] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 2
    } else if cp <= 0xFFFF {
      out[n] = (0xE0 | (cp >> 12)).to_byte()
      out[n + 1] = (0x80 | ((cp >> 6) & 0x3F)).to_byte()
      out[n + 2] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 3
    } else {
      out[n] = (0xF0 | (cp >> 18)).to_byte()
      out[n + 1] = (0x80 | ((cp >> 12) & 0x3F)).to_byte()
      out[n + 2] = (0x80 | ((cp >> 6) & 0x3F)).to_byte()
      out[n + 3] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 4
    }
    i = i + 1
  }
  (out, n)
}

///| Default page/block size used by the cold KV tier (MFlashKV unit).
pub fn block_default_bytes() -> Int { 4096 }

///| Open/create a flat block file.
///| `pinned=true` allocates CUDA pinned slots so H2D can be issued straight
///| from a slot pointer; `pinned=false` uses VirtualAlloc (block-layer tests
///| work without a GPU). `truncate=true` starts an empty arena.
pub fn block_open(path : String, n_slots : Int, block_bytes : Int,
                  n_workers : Int, pinned : Bool, truncate : Bool)
                  -> Result[BlockStore, StorageError] {
  if n_slots <= 0 || n_slots > 256 {
    return Err(Invalid("n_slots must be in 1..256"))
  }
  if block_bytes < 4096 || block_bytes % 4096 != 0 || block_bytes > 4 * 1024 * 1024 {
    return Err(Invalid("block_bytes must be a 4096-aligned size up to 4 MiB"))
  }
  if n_workers <= 0 || n_workers > 4 {
    return Err(Invalid("n_workers must be in 1..4"))
  }
  let (pb, plen) = path_utf8_bytes(path)
  let ptrs = FixedArray::make(n_slots, 0UL)
  let pin = if pinned { 1 } else { 0 }
  let trunc = if truncate { 1 } else { 0 }
  let h = @ffi.moonku_block_open(pb, plen, n_slots, block_bytes,
                                 n_workers, pin, trunc, ptrs)
  if h <= 0L {
    return Err(Open("moonku_block_open rc=" + h.to_string() + " path=" + path))
  }
  Ok({ handle: h, n_slots: n_slots, block_bytes: block_bytes, closed: false })
}

///| Open an existing block file without creating one (read-only snapshot
///| header/restore paths must not leave an empty file when the path is gone).
pub fn block_open_existing(path : String, n_slots : Int, block_bytes : Int,
                           n_workers : Int, pinned : Bool)
                           -> Result[BlockStore, StorageError] {
  if n_slots <= 0 || n_slots > 256 {
    return Err(Invalid("n_slots must be in 1..256"))
  }
  if block_bytes < 4096 || block_bytes % 4096 != 0 || block_bytes > 4 * 1024 * 1024 {
    return Err(Invalid("block_bytes must be a 4096-aligned size up to 4 MiB"))
  }
  if n_workers <= 0 || n_workers > 4 {
    return Err(Invalid("n_workers must be in 1..4"))
  }
  let (pb, plen) = path_utf8_bytes(path)
  let ptrs = FixedArray::make(n_slots, 0UL)
  let pin = if pinned { 1 } else { 0 }
  let h = @ffi.moonku_block_open(pb, plen, n_slots, block_bytes,
                                 n_workers, pin, 2, ptrs)
  if h <= 0L {
    return Err(Open("moonku_block_open(existing) rc=" + h.to_string() +
                    " path=" + path))
  }
  Ok({ handle: h, n_slots: n_slots, block_bytes: block_bytes, closed: false })
}

fn block_live(b : BlockStore) -> Result[Unit, StorageError] {
  if b.closed { return Err(Invalid("block store is closed")) }
  Ok(())
}

pub fn block_slot_count(b : BlockStore) -> Int { b.n_slots }

pub fn block_bytes_of(b : BlockStore) -> Int { b.block_bytes }

///| Aligned host pointer of a slot (also usable as an H2D source when the
///| store was opened pinned).
pub fn block_slot_ptr(b : BlockStore, slot : Int) -> UInt64 {
  if b.closed || slot < 0 || slot >= b.n_slots { return 0UL }
  @ffi.moonku_block_ptr(b.handle, slot)
}

///| Claim a free slot (state 0 -> 4). Returns the slot index.
pub fn block_claim(b : BlockStore) -> Result[Int, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      let s = @ffi.moonku_block_claim(b.handle)
      if s < 0 {
        Err(Io("block_claim rc=" + s.to_string() + " (no free slot or closed)"))
      } else {
        Ok(s)
      }
    }
  }
}

fn block_submit(b : BlockStore, slot : Int, op : Int, block_id : Int64)
                -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      if slot < 0 || slot >= b.n_slots {
        return Err(Invalid("slot out of range: " + slot.to_string()))
      }
      if block_id < 0L {
        return Err(Invalid("negative block id"))
      }
      let rc = @ffi.moonku_block_submit(b.handle, slot, op, block_id)
      if rc != 0 {
        Err(Io("block submit rc=" + rc.to_string() + " slot=" + slot.to_string() +
               " block=" + block_id.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Submit a 4 KiB-equivalent read from block `block_id` into `slot`.
pub fn block_submit_read(b : BlockStore, slot : Int, block_id : Int64)
                         -> Result[Unit, StorageError] {
  block_submit(b, slot, 0, block_id)
}

///| Submit a write of `slot` to block `block_id`.
pub fn block_submit_write(b : BlockStore, slot : Int, block_id : Int64)
                          -> Result[Unit, StorageError] {
  block_submit(b, slot, 1, block_id)
}

///| Raw slot state: 0 free, 1 pending, 2 ready, -1 error, 4 claimed.
pub fn block_state(b : BlockStore, slot : Int) -> Int {
  if b.closed || slot < 0 || slot >= b.n_slots { return -2 }
  @ffi.moonku_block_state(b.handle, slot)
}

///| Wait for a submitted slot to become ready (2) or failed (-1).
pub fn block_wait(b : BlockStore, slot : Int, timeout_ms : Int)
                  -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      let st = @ffi.moonku_block_wait(b.handle, slot, timeout_ms)
      match st {
        2 => Ok(())
        -1 => Err(Io("block I/O failed slot=" + slot.to_string()))
        -3 => Err(Io("block wait timeout slot=" + slot.to_string() +
                     " timeout_ms=" + timeout_ms.to_string()))
        _ => Err(Invalid("block_wait rc=" + st.to_string() +
                         " slot=" + slot.to_string()))
      }
    }
  }
}

///| Return a slot to the free pool. A pending slot is released automatically
///| when its in-flight I/O completes, so a wait timeout cannot leak the slot.
pub fn block_release(b : BlockStore, slot : Int) -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      if slot < 0 || slot >= b.n_slots {
        return Err(Invalid("slot out of range: " + slot.to_string()))
      }
      let rc = @ffi.moonku_block_release(b.handle, slot)
      if rc != 0 {
        Err(Io("block_release rc=" + rc.to_string() +
               " slot=" + slot.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Copy host bytes into a claimed slot (before a write submit).
pub fn block_copy_in(b : BlockStore, slot : Int, src : FixedArray[Byte])
                     -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      if src.length() != b.block_bytes {
        return Err(Invalid("copy_in length mismatch: " + src.length().to_string() +
                           " != " + b.block_bytes.to_string()))
      }
      let n = @ffi.moonku_block_copy_in(b.handle, slot, src, src.length())
      if n != src.length() {
        Err(Io("block_copy_in rc=" + n.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Copy a slot's bytes out to host memory (after wait).
pub fn block_copy_out(b : BlockStore, slot : Int, dst : FixedArray[Byte])
                      -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      if dst.length() != b.block_bytes {
        return Err(Invalid("copy_out length mismatch: " + dst.length().to_string() +
                           " != " + b.block_bytes.to_string()))
      }
      let n = @ffi.moonku_block_copy_out(b.handle, slot, dst, dst.length())
      if n != dst.length() {
        Err(Io("block_copy_out rc=" + n.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Zero a claimed slot buffer (used before snapshots fill only part of a
///| block so padding never carries stale memory into the artifact).
pub fn block_zero_slot(b : BlockStore, slot : Int) -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      if slot < 0 || slot >= b.n_slots {
        return Err(Invalid("slot out of range: " + slot.to_string()))
      }
      let rc = @ffi.moonku_block_zero_slot(b.handle, slot)
      if rc != 0 {
        Err(Io("block_zero_slot rc=" + rc.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Number of complete blocks currently in the file (updated on writes).
pub fn block_count(b : BlockStore) -> Int64 {
  if b.closed { return 0L }
  let n = @ffi.moonku_block_count(b.handle)
  if n < 0L { 0L } else { n }
}

///| Flush completed writes to the volume (FlushFileBuffers).
pub fn block_flush(b : BlockStore) -> Result[Unit, StorageError] {
  match block_live(b) {
    Err(e) => Err(e)
    Ok(_) => {
      let rc = @ffi.moonku_block_flush(b.handle)
      if rc != 0 {
        Err(Io("block_flush rc=" + rc.to_string()))
      } else {
        Ok(())
      }
    }
  }
}

///| Synchronous convenience: write one whole block. Uses one slot; caller
///| should call block_flush at the checkpoint boundary.
pub fn block_write_block(b : BlockStore, block_id : Int64,
                         data : FixedArray[Byte])
                         -> Result[Unit, StorageError] {
  if data.length() != b.block_bytes {
    return Err(Invalid("block_write_block length mismatch"))
  }
  let slot = match block_claim(b) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match block_copy_in(b, slot, data) {
    Err(e) => {
      ignore(block_release(b, slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  match block_submit_write(b, slot, block_id) {
    Err(e) => {
      ignore(block_release(b, slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  let w = block_wait(b, slot, 5000)
  let r = block_release(b, slot)
  match w {
    Err(e) => Err(e)
    Ok(_) => r
  }
}

///| Synchronous convenience: read one whole block.
pub fn block_read_block(b : BlockStore, block_id : Int64)
                        -> Result[FixedArray[Byte], StorageError] {
  let slot = match block_claim(b) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match block_submit_read(b, slot, block_id) {
    Err(e) => {
      ignore(block_release(b, slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  let w = block_wait(b, slot, 5000)
  match w {
    Err(e) => {
      ignore(block_release(b, slot))
      return Err(e)
    }
    Ok(_) => {
      let out = FixedArray::make(b.block_bytes, (0 : Byte))
      let c = block_copy_out(b, slot, out)
      ignore(block_release(b, slot))
      match c {
        Err(e) => Err(e)
        Ok(_) => Ok(out)
      }
    }
  }
}

///| Close the store and join its workers. `remove_file=true` deletes the
///| arena file after closing (tests / disposable arenas).
pub fn block_close(b : BlockStore, remove_file : Bool) -> Unit {
  if b.closed { return }
  let rm = if remove_file { 1 } else { 0 }
  ignore(@ffi.moonku_block_close(b.handle, rm))
  b.closed = true
}

///| Delete a file atomically (missing file is not an error). Used by the
///| snapshot layer to clean up disposable arenas without opening a store.
pub fn block_delete_file(path : String) -> Result[Unit, StorageError] {
  if path.length() <= 0 { return Err(Invalid("empty path")) }
  let (pb, plen) = path_utf8_bytes(path)
  let rc = @ffi.moonku_file_delete(pb, plen)
  if rc != 0 {
    Err(Io("file delete failed rc=" + rc.to_string() + " path=" + path))
  } else {
    Ok(())
  }
}
