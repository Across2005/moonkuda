///| L39 T1: generic asynchronous slice reader for E: NVMe / GGUF weight slices.
///|
///| The C layer owns pre-pinned host slots and a configurable worker pool
///| (each worker keeps its own file handle and does synchronous ReadFile).
///| Workers never touch CUDA: the caller waits for a filled slot and enqueues
///| pinned_h2d_async from slice_reader_ptr on its own stream.
///
///| Slot state: 0 free, 1 pending, 2 filled, -1 error, 3 sent (legacy L25).
///| This wrapper uses explicit done() instead of reclaim() so prefetched slots
///| that are filled but not yet consumed are never recycled prematurely.

pub struct SliceReader {
  handle : Int64
  n_slots : Int
  slot_bytes : Int
  mut closed : Bool
}

///| Open a slice reader over a file path with fixed-size pinned slots.
pub fn slice_reader_open(path : String, n_slots : Int, slot_bytes : Int,
                        n_workers : Int) -> Result[SliceReader, StorageError] {
  if n_slots <= 0 || n_slots > 64 {
    return Err(Invalid("slice reader n_slots must be 1..64"))
  }
  if slot_bytes <= 0 {
    return Err(Invalid("slice reader slot_bytes must be > 0"))
  }
  if n_workers < 1 || n_workers > 16 {
    return Err(Invalid("slice reader n_workers must be 1..16"))
  }
  let (pb, plen) = path_utf8_bytes(path)
  let ptrs = FixedArray::make(n_slots, 0UL)
  let h = @ffi.moonku_reader_init_n(pb, plen, n_slots, slot_bytes, n_workers, ptrs)
  if h <= 0L {
    return Err(Open("slice reader open failed rc=" + h.to_string()))
  }
  Ok({ handle: h, n_slots: n_slots, slot_bytes: slot_bytes, closed: false })
}

///| Number of pinned slots in this reader.
pub fn slice_reader_slot_count(r : SliceReader) -> Int { r.n_slots }

///| Capacity of one pinned slot in bytes.
pub fn slice_reader_slot_bytes(r : SliceReader) -> Int { r.slot_bytes }

///| Post an async read of `len` bytes at absolute offset `off`.
///| Returns the claimed slot index, or None when the request is invalid or
///| all slots are currently busy.
pub fn slice_reader_post(r : SliceReader, off : Int64, len : Int) -> Int? {
  if r.closed || off < 0L || len <= 0 || len > r.slot_bytes { return None }
  let s = @ffi.moonku_reader_post(r.handle, off, len)
  if s <= 0 { None } else { Some(s - 1) }
}

///| Current slot state: 0 free, 1 pending, 2 filled, -1 error.
pub fn slice_reader_state(r : SliceReader, slot : Int) -> Int {
  if r.closed || slot < 0 || slot >= r.n_slots { return -1 }
  @ffi.moonku_reader_state(r.handle, slot)
}

///| Wait until a slot is no longer pending; returns 2 (filled), -1 (error),
///| or -3 (timeout).
pub fn slice_reader_wait(r : SliceReader, slot : Int, timeout_ms : Int) -> Int {
  if r.closed || slot < 0 || slot >= r.n_slots { return -2 }
  @ffi.moonku_reader_wait(r.handle, slot, timeout_ms)
}

///| Pinned host pointer of a slot (for pinned_h2d_async).
pub fn slice_reader_ptr(r : SliceReader, slot : Int) -> UInt64 {
  if r.closed || slot < 0 || slot >= r.n_slots { return 0UL }
  @ffi.moonku_reader_ptr(r.handle, slot)
}

///| Copy the first `len` bytes of a filled slot into `out` (host copy).
pub fn slice_reader_copy_out(r : SliceReader, slot : Int,
                             out : FixedArray[Byte], len : Int) -> Bool {
  if r.closed || slot < 0 || slot >= r.n_slots { return false }
  if len < 0 || len > r.slot_bytes || len > out.length() { return false }
  @ffi.moonku_reader_copy_out(r.handle, slot, out, len) == len
}

///| Release a completed slot back to free (call only after its H2D finished).
pub fn slice_reader_done(r : SliceReader, slot : Int) -> Bool {
  if r.closed || slot < 0 || slot >= r.n_slots { return false }
  @ffi.moonku_reader_done(r.handle, slot) == 0
}

///| Close the reader, stop workers and release pinned slots. Idempotent.
pub fn slice_reader_close(r : SliceReader) -> Unit {
  if !r.closed {
    ignore(@ffi.moonku_reader_free(r.handle))
    r.closed = true
  }
}
