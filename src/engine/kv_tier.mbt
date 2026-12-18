///| L28: two-tier KV store — hot pages in VRAM, cold pages in the Windows
///| block arena on an external disk.
///|
///| Design contract (functional first, no quantization changes):
///|  * page_bytes is a 4 KiB multiple; F32 K+V of one token in one attention
///|    layer is exactly 4096 B for the models MoonKUDA targets, so a page is
///|    one token/layer slice. Profiles may use larger aligned pages later.
///|  * hot tier is a fixed VRAM pool with global exact-LRU replacement;
///|    dirty pages are written back to the cold arena before reuse.
///|  * cold tier is a flat block file addressed by page_id; a hot miss loads
///|    the page through a pre-pinned block slot directly into VRAM (H2D).
///|  * decode never synchronously writes cold pages unless an eviction or an
///|    explicit checkpoint requires it; the caller decides via flush/put.
///|  * all operations are synchronous with respect to the stream for now;
///|    the async block workers still overlap disk I/O with posting callers
///|    and the layout leaves room for a pipelined prefetch stage later.

///| Result type alias kept local so the public surface matches the other
///| engine modules (Result[..., TransportError]).
pub fn kv_tier_error_string(e : StorageError) -> String {
  storage_error_string(e)
}

pub struct KvTier {
  ///| Cold block arena path (used to match a read-through snapshot cache).
  path : String
  ///| Cold block arena (pinned slots, 2 worker threads by default).
  block : BlockStore
  ///| One contiguous device buffer: capacity * page_bytes.
  dev : UInt64
  ///| Bytes per KV page (4096-aligned).
  page_bytes : Int
  ///| Number of hot slots.
  capacity : Int
  ///| Slot -> page id (-1 = empty).
  page_ids : FixedArray[Int64]
  ///| Slot -> LRU tick (higher = more recent).
  ticks : FixedArray[Int]
  ///| Slot -> dirty (modified while hot, not yet written to cold).
  dirty : FixedArray[Bool]
  ///| page id -> hot slot index.
  index : Map[Int64, Int]
  mut tick : Int
  mut hits : Int
  mut misses : Int
  mut evictions : Int
  mut writebacks : Int
  mut loads : Int
  stream : UInt64
  mut closed : Bool
}

fn kv_dev_ptr(t : KvTier, slot : Int) -> UInt64 {
  t.dev + (slot.to_int64() * t.page_bytes.to_int64()).reinterpret_as_uint64()
}

fn kv_touch(t : KvTier, slot : Int) -> Unit {
  t.tick = t.tick + 1
  t.ticks[slot] = t.tick
}

fn kv_find_slot(t : KvTier, page_id : Int64) -> Int {
  match t.index.get(page_id) {
    Some(s) => s
    None => -1
  }
}

///| Empty slot, or the least recently used slot (dirty pages write back
///| before their slot is reused).
fn kv_alloc_slot(t : KvTier) -> Result[Int, StorageError] {
  for i in 0..<t.capacity {
    if t.page_ids[i] < 0L {
      return Ok(i)
    }
  }
  let mut victim = 0
  let mut best = t.ticks[0]
  for i in 1..<t.capacity {
    if t.ticks[i] < best {
      best = t.ticks[i]
      victim = i
    }
  }
  if t.page_ids[victim] >= 0L {
    let old_id = t.page_ids[victim]
    if t.dirty[victim] {
      match kv_writeback_slot(t, victim) {
        Err(e) => return Err(e)
        Ok(_) => ()
      }
    }
    let _ = t.index.remove(old_id)
    t.page_ids[victim] = -1L
    t.dirty[victim] = false
    t.evictions = t.evictions + 1
  }
  Ok(victim)
}

///| Copy a hot dirty page back to the cold arena through a pinned block
///| slot, then mark it clean. The slot must be resident.
fn kv_writeback_slot(t : KvTier, slot : Int) -> Result[Unit, StorageError] {
  if slot < 0 || slot >= t.capacity { return Err(Invalid("hot slot out of range")) }
  if t.page_ids[slot] < 0L || !t.dirty[slot] { return Ok(()) }
  let page_id = t.page_ids[slot]
  let io_slot = match block_claim(t.block) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let host_ptr = block_slot_ptr(t.block, io_slot)
  let rc = @ffi.moonku_cu_memcpy_d2h_ptr(host_ptr, kv_dev_ptr(t, slot),
                                         t.page_bytes.to_int64())
  if rc != 0 {
    ignore(block_release(t.block, io_slot))
    return Err(Io("hot page D2H failed rc=" + rc.to_string()))
  }
  match block_submit_write(t.block, io_slot, page_id) {
    Err(e) => {
      ignore(block_release(t.block, io_slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  let w = block_wait(t.block, io_slot, 5000)
  let r = block_release(t.block, io_slot)
  match w {
    Err(e) => Err(e)
    Ok(_) => {
      match r {
        Err(e) => Err(e)
        Ok(_) => {
          t.dirty[slot] = false
          t.writebacks = t.writebacks + 1
          Ok(())
        }
      }
    }
  }
}

///| Upload one page from a host byte array into a hot slot (through a
///| pinned staging slot; no managed-heap copy on the device side).
fn kv_upload_host(t : KvTier, slot : Int, data : FixedArray[Byte])
                  -> Result[Unit, StorageError] {
  let io_slot = match block_claim(t.block) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match block_copy_in(t.block, io_slot, data) {
    Err(e) => {
      ignore(block_release(t.block, io_slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  let host_ptr = block_slot_ptr(t.block, io_slot)
  let rc = pinned_h2d_async(host_ptr, kv_dev_ptr(t, slot),
                            t.page_bytes.to_int64(), t.stream)
  if rc != 0 {
    ignore(block_release(t.block, io_slot))
    return Err(Io("hot page H2D failed rc=" + rc.to_string()))
  }
  let sync = stream_sync(t.stream)
  let rel = block_release(t.block, io_slot)
  if sync != 0 { return Err(Io("hot page H2D stream sync failed")) }
  match rel {
    Err(e) => Err(e)
    Ok(_) => Ok(())
  }
}

///| Load a cold page into an already chosen (empty) hot slot.
fn kv_load_cold(t : KvTier, slot : Int, page_id : Int64)
                -> Result[Unit, StorageError] {
  let io_slot = match block_claim(t.block) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match block_submit_read(t.block, io_slot, page_id) {
    Err(e) => {
      ignore(block_release(t.block, io_slot))
      return Err(e)
    }
    Ok(_) => ()
  }
  let w = block_wait(t.block, io_slot, 5000)
  match w {
    Err(e) => {
      ignore(block_release(t.block, io_slot))
      return Err(NotFound("cold page " + page_id.to_string() + " unavailable: " +
                          storage_error_string(e)))
    }
    Ok(_) => ()
  }
  let host_ptr = block_slot_ptr(t.block, io_slot)
  let rc = pinned_h2d_async(host_ptr, kv_dev_ptr(t, slot),
                            t.page_bytes.to_int64(), t.stream)
  if rc != 0 {
    ignore(block_release(t.block, io_slot))
    return Err(Io("cold page H2D failed rc=" + rc.to_string()))
  }
  let sync = stream_sync(t.stream)
  let rel = block_release(t.block, io_slot)
  if sync != 0 { return Err(Io("cold page H2D stream sync failed")) }
  match rel {
    Err(e) => Err(e)
    Ok(_) => {
      t.page_ids[slot] = page_id
      t.dirty[slot] = false
      t.index.set(page_id, slot)
      kv_touch(t, slot)
      t.loads = t.loads + 1
      Ok(())
    }
  }
}

///| Create a tier: empty/opened cold arena + a contiguous VRAM hot pool.
///| `stream` must belong to the current CUDA context (transport_init first).
pub fn kv_tier_new(path : String, hot_pages : Int, page_bytes : Int,
                   io_slots : Int, io_workers : Int, truncate : Bool,
                   stream : UInt64) -> Result[KvTier, StorageError] {
  if hot_pages <= 0 { return Err(Invalid("hot_pages must be positive")) }
  if page_bytes < 4096 || page_bytes % 4096 != 0 {
    return Err(Invalid("page_bytes must be a 4096-aligned size"))
  }
  match transport_init() {
    Err(e) => return Err(Open("GPU transport init failed: " + transport_error_string(e)))
    Ok(_) => ()
  }
  let block = match block_open(path, io_slots, page_bytes, io_workers,
                               true, truncate) {
    Ok(b) => b
    Err(e) => return Err(e)
  }
  let out = FixedArray::make(1, 0UL)
  let bytes = hot_pages.to_int64() * page_bytes.to_int64()
  if bytes <= 0L || dev_alloc(bytes, out) != 0 {
    block_close(block, false)
    return Err(Io("hot VRAM pool allocation failed: " + bytes.to_string() + " B"))
  }
  let page_ids = FixedArray::make(hot_pages, -1L)
  let ticks = FixedArray::make(hot_pages, 0)
  let dirty = FixedArray::make(hot_pages, false)
  let index : Map[Int64, Int] = Map([], capacity=hot_pages)
  Ok({
    path: path,
    block: block,
    dev: out[0],
    page_bytes: page_bytes,
    capacity: hot_pages,
    page_ids: page_ids,
    ticks: ticks,
    dirty: dirty,
    index: index,
    tick: 0,
    hits: 0,
    misses: 0,
    evictions: 0,
    writebacks: 0,
    loads: 0,
    stream: stream,
    closed: false,
  })
}

pub fn kv_tier_path(t : KvTier) -> String { t.path }

pub fn kv_tier_page_bytes(t : KvTier) -> Int { t.page_bytes }

pub fn kv_tier_capacity(t : KvTier) -> Int { t.capacity }

pub fn kv_tier_hot_bytes(t : KvTier) -> Int64 {
  t.capacity.to_int64() * t.page_bytes.to_int64()
}

///| Whether a page is currently resident in VRAM (does not touch cold).
pub fn kv_tier_is_hot(t : KvTier, page_id : Int64) -> Bool {
  kv_find_slot(t, page_id) >= 0
}

///| Device pointer of a hot page, or None when it is cold. Future paged
///| attention kernels consume this pointer directly; the test uses it to
///| assert the hot tier really lives in VRAM.
pub fn kv_tier_hot_dev_ptr(t : KvTier, page_id : Int64) -> UInt64? {
  let s = kv_find_slot(t, page_id)
  if s >= 0 { Some(kv_dev_ptr(t, s)) } else { None }
}

///| Acquire a page in VRAM for device consumers (read-through cache path).
///| Hit: touch LRU and return the hot device pointer. Miss: evict the LRU
///| slot (writeback if dirty), load the cold block into VRAM, return pointer.
pub fn kv_tier_acquire_dev(t : KvTier, page_id : Int64)
                           -> Result[UInt64, StorageError] {
  if page_id < 0L { return Err(Invalid("negative page id")) }
  let mut slot = kv_find_slot(t, page_id)
  if slot >= 0 {
    t.hits = t.hits + 1
    kv_touch(t, slot)
    return Ok(kv_dev_ptr(t, slot))
  }
  t.misses = t.misses + 1
  slot = match kv_alloc_slot(t) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  match kv_load_cold(t, slot, page_id) {
    Err(e) => {
      t.page_ids[slot] = -1L
      t.dirty[slot] = false
      return Err(e)
    }
    Ok(_) => ()
  }
  Ok(kv_dev_ptr(t, slot))
}

pub fn kv_tier_resident_count(t : KvTier) -> Int {
  let mut n = 0
  for i in 0..<t.capacity {
    if t.page_ids[i] >= 0L { n = n + 1 }
  }
  n
}

///| Complete blocks currently in the cold arena (diagnostic: proves dirty
///| hot pages are not written back until eviction or an explicit flush).
pub fn kv_tier_cold_blocks(t : KvTier) -> Int64 {
  block_count(t.block)
}

///| (hits, misses, evictions, writebacks, loads) for evidence/assertions.
pub fn kv_tier_counters(t : KvTier) -> (Int, Int, Int, Int, Int) {
  (t.hits, t.misses, t.evictions, t.writebacks, t.loads)
}

///| Write host bytes into a hot page (marks it dirty). An existing page is
///| updated in place; a new page may evict the LRU dirty page (write-back).
pub fn kv_tier_put_host(t : KvTier, page_id : Int64,
                        data : FixedArray[Byte]) -> Result[Unit, StorageError] {
  if page_id < 0L { return Err(Invalid("negative page id")) }
  if data.length() != t.page_bytes {
    return Err(Invalid("page length mismatch: " + data.length().to_string() +
                       " != " + t.page_bytes.to_string()))
  }
  let mut slot = kv_find_slot(t, page_id)
  if slot < 0 {
    slot = match kv_alloc_slot(t) {
      Ok(s) => s
      Err(e) => return Err(e)
    }
    match kv_upload_host(t, slot, data) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
    t.page_ids[slot] = page_id
    t.index.set(page_id, slot)
    t.dirty[slot] = true
    kv_touch(t, slot)
    Ok(())
  } else {
    match kv_upload_host(t, slot, data) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
    t.dirty[slot] = true
    kv_touch(t, slot)
    Ok(())
  }
}

///| Read a page from the hot pool; on a miss load it from the cold arena
///| into VRAM (evicting the LRU page if needed) and return its bytes.
pub fn kv_tier_get_host(t : KvTier, page_id : Int64)
                        -> Result[FixedArray[Byte], StorageError] {
  if page_id < 0L { return Err(Invalid("negative page id")) }
  let out = FixedArray::make(t.page_bytes, (0 : Byte))
  let mut slot = kv_find_slot(t, page_id)
  if slot >= 0 {
    t.hits = t.hits + 1
    kv_touch(t, slot)
  } else {
    t.misses = t.misses + 1
    slot = match kv_alloc_slot(t) {
      Ok(s) => s
      Err(e) => return Err(e)
    }
    match kv_load_cold(t, slot, page_id) {
      Err(e) => {
        // keep the slot clean/empty if the cold page was absent
        t.page_ids[slot] = -1L
        t.dirty[slot] = false
        return Err(e)
      }
      Ok(_) => ()
    }
  }
  let rc = dev_read_bytes(kv_dev_ptr(t, slot), out, t.page_bytes.to_int64())
  if rc != 0 {
    return Err(Io("hot page D2H read failed rc=" + rc.to_string()))
  }
  Ok(out)
}

///| Write all dirty hot pages back to cold, then flush the arena. This is
///| the session checkpoint / pause boundary; decode does not call it.
pub fn kv_tier_flush(t : KvTier) -> Result[Unit, StorageError] {
  for i in 0..<t.capacity {
    if t.page_ids[i] >= 0L && t.dirty[i] {
      match kv_writeback_slot(t, i) {
        Err(e) => return Err(e)
        Ok(_) => ()
      }
    }
  }
  match stream_sync(t.stream) {
    0 => ()
    _ => return Err(Io("flush stream sync failed"))
  }
  block_flush(t.block)
}

///| One-line residency report for evidence/tests.
pub fn kv_tier_stats(t : KvTier) -> String {
  "KV_TIER: hot=" + kv_tier_resident_count(t).to_string() + "/" +
  t.capacity.to_string() + " pages page_bytes=" + t.page_bytes.to_string() +
  " hot_bytes=" + kv_tier_hot_bytes(t).to_string() +
  " hits=" + t.hits.to_string() + " misses=" + t.misses.to_string() +
  " evictions=" + t.evictions.to_string() +
  " writebacks=" + t.writebacks.to_string() +
  " loads=" + t.loads.to_string()
}

///| Flush dirty pages, free VRAM, and close the cold arena. `remove_file`
///| deletes the arena file after closing (test/disposable stores).
pub fn kv_tier_close(t : KvTier, remove_file : Bool) -> Unit {
  if t.closed { return }
  ignore(kv_tier_flush(t))
  t.closed = true
  ignore(dev_free(t.dev))
  block_close(t.block, remove_file)
}
