///| L34: coalesced snapshot v2.
///|
///| Logical segmentation stays 4 KiB-aligned (same StateSegment adapters and
///| FNV-1a fingerprint as v1), but physical I/O uses 64 KiB / 1 MiB blocks so
///| the external HDD is driven at its large-block sequential rate (L33) instead
///| of its slow 4 KiB random rate. v1 format and APIs remain untouched.

const SNAP2_MAGIC : String = "MKVSP002"
const SNAP2_VERSION : Int = 2
const SNAP2_LOGICAL_PAGE : Int = 4096
const SNAP2_TABLE_OFFSET : Int = 4096
const SNAP2_MAX_RING : Int = 512
const SNAP2_MAX_SEGMENTS : Int = 1024
const SNAP2_MIN_PHYS : Int = 65536
const SNAP2_MAX_PHYS : Int = 4 * 1024 * 1024
const SNAP2_MAX_PAYLOAD_BLOCKS : Int64 = 1000000L

///| Parsed header + segment table of a coalesced v2 snapshot.
pub struct SnapshotHeaderV2 {
  fingerprint : Int64
  pos : Int
  ring_pos : Array[Int]
  phys_bytes : Int
  segment_count : Int
  names : Array[String]
  sizes : Array[Int64]
  offsets : Array[Int64]
  payload_bytes : Int64
  payload_phys_blocks : Int64
}

priv struct Snap2RawHeader {
  fingerprint : Int64
  pos : Int
  ring_pos : Array[Int]
  phys_bytes : Int
  segment_count : Int
  payload_bytes : Int64
  payload_phys_blocks : Int64
}

fn snap2_align4096(v : Int64) -> Int64 {
  (v + 4095L) / 4096L * 4096L
}

fn snap2_check_phys(phys_bytes : Int) -> Result[Unit, StorageError] {
  if phys_bytes < SNAP2_MIN_PHYS || phys_bytes > SNAP2_MAX_PHYS ||
     phys_bytes % 4096 != 0 {
    return Err(Invalid("v2 phys_bytes must be 4KiB-aligned in 64KiB..4MiB: " +
                       phys_bytes.to_string()))
  }
  Ok(())
}

fn snap2_table_capacity(phys_bytes : Int) -> Int {
  (phys_bytes - SNAP2_TABLE_OFFSET) / SNAP_ENTRY_BYTES
}

fn snap2_parse_header_bytes(b : FixedArray[Byte], len : Int)
                             -> Result[Snap2RawHeader, StorageError] {
  if len < 4096 {
    return Err(Invalid("v2 snapshot header too short"))
  }
  for i in 0..<8 {
    if b[i] != SNAP2_MAGIC[i].to_byte() {
      return Err(Invalid("bad v2 snapshot magic"))
    }
  }
  let version = snap_rd_u32(b, 8)
  if version != SNAP2_VERSION {
    return Err(Invalid("unsupported snapshot v2 version: " + version.to_string()))
  }
  let logical = snap_rd_u32(b, 12)
  if logical != SNAP2_LOGICAL_PAGE {
    return Err(Invalid("unsupported v2 logical page: " + logical.to_string()))
  }
  let phys = snap_rd_u32(b, 16)
  match snap2_check_phys(phys) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let fingerprint = snap_rd_i64(b, 24)
  let pos = snap_rd_u32(b, 32)
  let ring_count = snap_rd_u32(b, 36)
  let seg_count = snap_rd_u32(b, 40)
  let payload_bytes = snap_rd_i64(b, 48)
  let payload_blocks = snap_rd_i64(b, 56)
  if ring_count > SNAP2_MAX_RING {
    return Err(Invalid("v2 ring_pos count exceeds 512"))
  }
  let cap = snap2_table_capacity(phys)
  if seg_count > SNAP2_MAX_SEGMENTS || seg_count > cap {
    return Err(Invalid("v2 segment count exceeds metadata capacity"))
  }
  if payload_bytes < 0L || payload_blocks < 0L ||
     payload_blocks > SNAP2_MAX_PAYLOAD_BLOCKS {
    return Err(Invalid("invalid v2 payload geometry"))
  }
  let ring_pos : Array[Int] = []
  for i in 0..<ring_count {
    let v = snap_rd_u32(b, 64 + i * 4)
    ring_pos.push(v)
  }
  Ok({
    fingerprint: fingerprint,
    pos: pos,
    ring_pos: ring_pos,
    phys_bytes: phys,
    segment_count: seg_count,
    payload_bytes: payload_bytes,
    payload_phys_blocks: payload_blocks,
  })
}

fn snap2_parse_meta(meta : FixedArray[Byte])
                     -> Result[SnapshotHeaderV2, StorageError] {
  let raw = match snap2_parse_header_bytes(meta, meta.length()) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let names : Array[String] = []
  let sizes : Array[Int64] = []
  let offsets : Array[Int64] = []
  for i in 0..<raw.segment_count {
    let off = SNAP2_TABLE_OFFSET + i * SNAP_ENTRY_BYTES
    if off + SNAP_ENTRY_BYTES > meta.length() {
      return Err(Invalid("v2 segment table overflows metadata block"))
    }
    let name = snap_read_name(meta, off)
    let bytes = snap_rd_i64(meta, off + 24)
    let offset = snap_rd_i64(meta, off + 32)
    if !snap_name_valid(name) || bytes < 0L || offset < 0L {
      return Err(Invalid("corrupt v2 segment entry " + i.to_string()))
    }
    names.push(name)
    sizes.push(bytes)
    offsets.push(offset)
  }
  let mut expected_off : Int64 = 0L
  for i in 0..<sizes.length() {
    if offsets[i] != expected_off {
      return Err(Invalid("v2 segment offset mismatch at " + i.to_string()))
    }
    expected_off = snap2_align4096(expected_off + sizes[i])
  }
  if expected_off != raw.payload_bytes {
    return Err(Invalid("v2 payload_bytes mismatch: " + raw.payload_bytes.to_string() +
                       " != " + expected_off.to_string()))
  }
  let phys64 = raw.phys_bytes.to_int64()
  let expect_blocks = if raw.payload_bytes <= 0L {
    0L
  } else {
    (raw.payload_bytes + phys64 - 1L) / phys64
  }
  if expect_blocks != raw.payload_phys_blocks {
    return Err(Invalid("v2 payload_phys_blocks mismatch"))
  }
  Ok({
    fingerprint: raw.fingerprint,
    pos: raw.pos,
    ring_pos: raw.ring_pos,
    phys_bytes: raw.phys_bytes,
    segment_count: raw.segment_count,
    names: names,
    sizes: sizes,
    offsets: offsets,
    payload_bytes: raw.payload_bytes,
    payload_phys_blocks: raw.payload_phys_blocks,
  })
}

fn snap2_build_meta(phys_bytes : Int, fingerprint : Int64, pos : Int,
                    ring_pos : Array[Int], segments : Array[StateSegment],
                    offsets : Array[Int64], payload_bytes : Int64,
                    payload_blocks : Int64) -> Result[FixedArray[Byte], StorageError] {
  if segments.length() > snap2_table_capacity(phys_bytes) {
    return Err(Invalid("v2 segment table does not fit metadata block"))
  }
  let b = FixedArray::make(phys_bytes, (0 : Byte))
  for i in 0..<8 { b[i] = SNAP2_MAGIC[i].to_byte() }
  snap_wr_u32(b, 8, SNAP2_VERSION)
  snap_wr_u32(b, 12, SNAP2_LOGICAL_PAGE)
  snap_wr_u32(b, 16, phys_bytes)
  snap_wr_u32(b, 20, 0)
  snap_wr_i64(b, 24, fingerprint)
  snap_wr_u32(b, 32, pos)
  snap_wr_u32(b, 36, ring_pos.length())
  snap_wr_u32(b, 40, segments.length())
  snap_wr_u32(b, 44, 0)
  snap_wr_i64(b, 48, payload_bytes)
  snap_wr_i64(b, 56, payload_blocks)
  for i in 0..<ring_pos.length() {
    snap_wr_u32(b, 64 + i * 4, ring_pos[i])
  }
  for i in 0..<segments.length() {
    let off = SNAP2_TABLE_OFFSET + i * SNAP_ENTRY_BYTES
    let seg = segments[i]
    for k in 0..<seg.name.length() { b[off + k] = seg.name[k].to_byte() }
    snap_wr_i64(b, off + 24, seg.bytes)
    snap_wr_i64(b, off + 32, offsets[i])
    snap_wr_i64(b, off + 40, 0L)
  }
  Ok(b)
}

fn snap2_compute_offsets(segments : Array[StateSegment])
                          -> (Array[Int64], Int64) {
  let offsets : Array[Int64] = []
  let mut cur : Int64 = 0L
  for i in 0..<segments.length() {
    offsets.push(cur)
    cur = snap2_align4096(cur + segments[i].bytes)
  }
  (offsets, cur)
}

fn snap2_validate_common(pos : Int, ring_pos : Array[Int],
                         segments : Array[StateSegment]) -> Result[Unit, StorageError] {
  if pos < 0 { return Err(Invalid("negative snapshot pos")) }
  if ring_pos.length() > SNAP2_MAX_RING {
    return Err(Invalid("ring_pos exceeds 512 entries"))
  }
  for i in 0..<ring_pos.length() {
    if ring_pos[i] < 0 { return Err(Invalid("negative ring_pos entry")) }
  }
  if segments.length() > SNAP2_MAX_SEGMENTS {
    return Err(Invalid("too many segments for v2"))
  }
  for i in 0..<segments.length() {
    let s = segments[i]
    if !snap_name_valid(s.name) {
      return Err(Invalid("invalid segment name at " + i.to_string()))
    }
    if s.bytes < 0L {
      return Err(Invalid("negative segment bytes at " + i.to_string()))
    }
    if s.bytes > 0L && s.dev == 0UL {
      return Err(Invalid("null device pointer for segment " + s.name))
    }
  }
  Ok(())
}

///| Read and validate a v2 snapshot header/table without touching the GPU.
pub fn snapshot_header_v2(path : String) -> Result[SnapshotHeaderV2, StorageError] {
  let (pb, plen) = path_utf8_bytes(path)
  let first = FixedArray::make(4096, (0 : Byte))
  let got = @ffi.moonku_read_file_at(pb, plen, 0L, first, 4096)
  if got != 4096 {
    return Err(NotFound("v2 snapshot header unreadable: " + path))
  }
  let raw = match snap2_parse_header_bytes(first, 4096) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let meta = FixedArray::make(raw.phys_bytes, (0 : Byte))
  let got2 = @ffi.moonku_read_file_at(pb, plen, 0L, meta, raw.phys_bytes)
  if got2 != raw.phys_bytes {
    return Err(NotFound("v2 snapshot metadata block truncated"))
  }
  snap2_parse_meta(meta)
}

fn snap2_save_store(store : BlockStore, meta : FixedArray[Byte],
                    segments : Array[StateSegment], offsets : Array[Int64],
                    payload_blocks : Int64, phys_bytes : Int)
                    -> Result[Unit, StorageError] {
  match block_write_block(store, 0L, meta) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let nblocks = payload_blocks.to_int()
  let phys64 = phys_bytes.to_int64()
  for b in 0..<nblocks {
    let block_start = b.to_int64() * phys64
    let block_end = block_start + phys64
    let slot = match block_claim(store) {
      Ok(s) => s
      Err(e) => return Err(e)
    }
    match block_zero_slot(store, slot) {
      Err(e) => {
        ignore(block_release(store, slot))
        return Err(e)
      }
      Ok(_) => ()
    }
    let host_ptr = block_slot_ptr(store, slot)
    let mut copy_err : StorageError? = None
    for j in 0..<segments.length() {
      let s_start = offsets[j]
      if s_start >= block_end { break }
      let s_end = s_start + segments[j].bytes
      if s_end <= block_start { continue }
      let ov_start = if s_start > block_start { s_start } else { block_start }
      let ov_end = if s_end < block_end { s_end } else { block_end }
      if ov_end > ov_start {
        let dst = host_ptr + (ov_start - block_start).reinterpret_as_uint64()
        let src = segments[j].dev + (ov_start - s_start).reinterpret_as_uint64()
        let len = (ov_end - ov_start).to_int()
        match snap_d2h_to_slot(dst, src, len) {
          Err(e) => {
            copy_err = Some(e)
            break
          }
          Ok(_) => ()
        }
      }
    }
    match copy_err {
      Some(e) => {
        ignore(block_release(store, slot))
        return Err(e)
      }
      None => ()
    }
    match block_submit_write(store, slot, (1 + b).to_int64()) {
      Err(e) => {
        ignore(block_release(store, slot))
        return Err(e)
      }
      Ok(_) => ()
    }
    let w = block_wait(store, slot, 10000)
    let r = block_release(store, slot)
    match w {
      Err(e) => return Err(e)
      Ok(_) => match r {
        Err(e) => return Err(e)
        Ok(_) => ()
      }
    }
  }
  block_flush(store)
}

///| Save runtime state with coalesced physical blocks.
pub fn snapshot_save_v2(path : String, phys_bytes : Int, fingerprint : Int64,
                        pos : Int, ring_pos : Array[Int],
                        segments : Array[StateSegment], truncate : Bool)
                        -> Result[Unit, StorageError] {
  match snap2_check_phys(phys_bytes) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  match snap2_validate_common(pos, ring_pos, segments) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  if segments.length() > snap2_table_capacity(phys_bytes) {
    return Err(Invalid("v2 segment table does not fit metadata block"))
  }
  let (offsets, payload_bytes) = snap2_compute_offsets(segments)
  let phys64 = phys_bytes.to_int64()
  let payload_blocks = if payload_bytes <= 0L {
    0L
  } else {
    (payload_bytes + phys64 - 1L) / phys64
  }
  if payload_blocks > SNAP2_MAX_PAYLOAD_BLOCKS {
    return Err(Invalid("v2 payload too large"))
  }
  match transport_init() {
    Err(e) => return Err(Open("GPU transport init failed: " + transport_error_string(e)))
    Ok(_) => ()
  }
  let meta = match snap2_build_meta(phys_bytes, fingerprint, pos, ring_pos,
                                    segments, offsets, payload_bytes,
                                    payload_blocks) {
    Ok(m) => m
    Err(e) => return Err(e)
  }
  let store = match block_open(path, 2, phys_bytes, 2, true, truncate) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let res = snap2_save_store(store, meta, segments, offsets, payload_blocks,
                             phys_bytes)
  block_close(store, false)
  res
}

fn snap2_restore_store(store : BlockStore, hdr : SnapshotHeaderV2,
                       segments : Array[StateSegment], stream : UInt64)
                       -> Result[Unit, StorageError] {
  let nblocks = hdr.payload_phys_blocks.to_int()
  let phys64 = hdr.phys_bytes.to_int64()
  for b in 0..<nblocks {
    let block_start = b.to_int64() * phys64
    let block_end = block_start + phys64
    let slot = match block_claim(store) {
      Ok(s) => s
      Err(e) => return Err(e)
    }
    match block_submit_read(store, slot, (1 + b).to_int64()) {
      Err(e) => {
        ignore(block_release(store, slot))
        return Err(e)
      }
      Ok(_) => ()
    }
    match block_wait(store, slot, 10000) {
      Err(e) => {
        ignore(block_release(store, slot))
        return Err(e)
      }
      Ok(_) => ()
    }
    let host_ptr = block_slot_ptr(store, slot)
    let mut enq_err : StorageError? = None
    for j in 0..<segments.length() {
      let s_start = hdr.offsets[j]
      if s_start >= block_end { break }
      let s_end = s_start + segments[j].bytes
      if s_end <= block_start { continue }
      let ov_start = if s_start > block_start { s_start } else { block_start }
      let ov_end = if s_end < block_end { s_end } else { block_end }
      if ov_end > ov_start {
        let src = host_ptr + (ov_start - block_start).reinterpret_as_uint64()
        let dst = segments[j].dev + (ov_start - s_start).reinterpret_as_uint64()
        let len = ov_end - ov_start
        let rc = pinned_h2d_async(src, dst, len, stream)
        if rc != 0 {
          enq_err = Some(Io("v2 snapshot H2D failed rc=" + rc.to_string()))
          break
        }
      }
    }
    let sync = stream_sync(stream)
    let rel = block_release(store, slot)
    match enq_err {
      Some(e) => return Err(e)
      None => ()
    }
    if sync != 0 { return Err(Io("v2 snapshot H2D stream sync failed")) }
    match rel {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

///| Restore a coalesced v2 snapshot into the device segments.
pub fn snapshot_restore_v2(path : String, expected_fingerprint : Int64,
                           segments : Array[StateSegment],
                           out_pos : FixedArray[Int],
                           out_ring_pos : Array[Int],
                           stream : UInt64) -> Result[Unit, StorageError] {
  let hdr = match snapshot_header_v2(path) {
    Ok(h) => h
    Err(e) => return Err(e)
  }
  if hdr.fingerprint != expected_fingerprint {
    return Err(Invalid("v2 snapshot fingerprint mismatch: file=" +
                       hdr.fingerprint.to_string() + " expected=" +
                       expected_fingerprint.to_string()))
  }
  if hdr.segment_count != segments.length() {
    return Err(Invalid("v2 snapshot segment count mismatch: file=" +
                       hdr.segment_count.to_string() + " expected=" +
                       segments.length().to_string()))
  }
  for i in 0..<segments.length() {
    let s = segments[i]
    if hdr.names[i] != s.name || hdr.sizes[i] != s.bytes {
      return Err(Invalid("v2 snapshot segment mismatch at " + i.to_string() +
                         ": file=" + hdr.names[i] + "/" + hdr.sizes[i].to_string() +
                         " expected=" + s.name + "/" + s.bytes.to_string()))
    }
    if s.bytes > 0L && s.dev == 0UL {
      return Err(Invalid("null device pointer for segment " + s.name))
    }
  }
  if out_ring_pos.length() < hdr.ring_pos.length() {
    return Err(Invalid("out_ring_pos too small"))
  }
  if out_pos.length() <= 0 {
    return Err(Invalid("out_pos must have at least one element"))
  }
  match transport_init() {
    Err(e) => return Err(Open("GPU transport init failed: " + transport_error_string(e)))
    Ok(_) => ()
  }
  let store = match block_open_existing(path, 2, hdr.phys_bytes, 2, true) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let need_blocks = 1L + hdr.payload_phys_blocks
  if block_count(store) < need_blocks {
    block_close(store, false)
    return Err(NotFound("v2 snapshot file truncated: blocks=" +
                        block_count(store).to_string() + " need=" +
                        need_blocks.to_string()))
  }
  let res = snap2_restore_store(store, hdr, segments, stream)
  block_close(store, false)
  match res {
    Err(e) => Err(e)
    Ok(_) => {
      out_pos[0] = hdr.pos
      for i in 0..<hdr.ring_pos.length() { out_ring_pos[i] = hdr.ring_pos[i] }
      Ok(())
    }
  }
}

///| Restore a v2 snapshot through a VRAM read-through block cache.
///| The cache must be opened on the same snapshot path with
///| page_bytes == snapshot phys_bytes; cache page ids are physical block ids
///| (payload starts at block 1). Hot blocks are copied device-to-device into
///| the target segments; cold misses load through KvTier's coalesced block
///| store and stay resident for later restores.
pub fn snapshot_restore_v2_cached(path : String, expected_fingerprint : Int64,
                                  segments : Array[StateSegment],
                                  out_pos : FixedArray[Int],
                                  out_ring_pos : Array[Int],
                                  cache : KvTier, stream : UInt64)
                                  -> Result[Unit, StorageError] {
  let hdr = match snapshot_header_v2(path) {
    Ok(h) => h
    Err(e) => return Err(e)
  }
  if hdr.fingerprint != expected_fingerprint {
    return Err(Invalid("v2 cached snapshot fingerprint mismatch: file=" +
                       hdr.fingerprint.to_string() + " expected=" +
                       expected_fingerprint.to_string()))
  }
  if hdr.segment_count != segments.length() {
    return Err(Invalid("v2 cached snapshot segment count mismatch"))
  }
  for i in 0..<segments.length() {
    let s = segments[i]
    if hdr.names[i] != s.name || hdr.sizes[i] != s.bytes {
      return Err(Invalid("v2 cached snapshot segment mismatch at " + i.to_string()))
    }
    if s.bytes > 0L && s.dev == 0UL {
      return Err(Invalid("null device pointer for segment " + s.name))
    }
  }
  if out_ring_pos.length() < hdr.ring_pos.length() {
    return Err(Invalid("out_ring_pos too small"))
  }
  if out_pos.length() <= 0 {
    return Err(Invalid("out_pos must have at least one element"))
  }
  if kv_tier_path(cache) != path {
    return Err(Invalid("hot cache path mismatch: cache=" + kv_tier_path(cache) +
                       " snapshot=" + path))
  }
  if kv_tier_page_bytes(cache) != hdr.phys_bytes {
    return Err(Invalid("hot cache page_bytes mismatch: cache=" +
                       kv_tier_page_bytes(cache).to_string() + " snapshot=" +
                       hdr.phys_bytes.to_string()))
  }
  let need_blocks = 1L + hdr.payload_phys_blocks
  if kv_tier_cold_blocks(cache) < need_blocks {
    return Err(NotFound("v2 cached snapshot file truncated: blocks=" +
                        kv_tier_cold_blocks(cache).to_string() + " need=" +
                        need_blocks.to_string()))
  }
  let nblocks = hdr.payload_phys_blocks.to_int()
  let phys64 = hdr.phys_bytes.to_int64()
  for b in 0..<nblocks {
    let blk_id = 1L + b.to_int64()
    let blk_dev = match kv_tier_acquire_dev(cache, blk_id) {
      Ok(p) => p
      Err(e) => return Err(e)
    }
    let block_start = b.to_int64() * phys64
    let block_end = block_start + phys64
    let mut enq_err : StorageError? = None
    for j in 0..<segments.length() {
      let s_start = hdr.offsets[j]
      if s_start >= block_end { break }
      let s_end = s_start + segments[j].bytes
      if s_end <= block_start { continue }
      let ov_start = if s_start > block_start { s_start } else { block_start }
      let ov_end = if s_end < block_end { s_end } else { block_end }
      if ov_end > ov_start {
        let src = blk_dev + (ov_start - block_start).reinterpret_as_uint64()
        let dst = segments[j].dev + (ov_start - s_start).reinterpret_as_uint64()
        let len = ov_end - ov_start
        let rc = d2d_async(dst, src, len, stream)
        if rc != 0 {
          enq_err = Some(Io("v2 cached D2D copy failed rc=" + rc.to_string()))
          break
        }
      }
    }
    let sync = stream_sync(stream)
    match enq_err {
      Some(e) => return Err(e)
      None => ()
    }
    if sync != 0 { return Err(Io("v2 cached D2D stream sync failed")) }
  }
  out_pos[0] = hdr.pos
  for i in 0..<hdr.ring_pos.length() { out_ring_pos[i] = hdr.ring_pos[i] }
  Ok(())
}
