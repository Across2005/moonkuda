///| L30: model runtime-state snapshot/restore over the L29 cold block layer.
///|
///| The snapshot protocol is model-agnostic: a model exposes its runtime
///| state as a list of StateSegment {name, device_ptr, bytes}; the snapshot
///| layer owns the block layout, metadata, fingerprint validation and the
///| device <-> pinned slot <-> block file movement. The first adapter exports
///| DeviceStates (qwen35: KV + SSM conv/delta) plus the current hidden state.

///| One runtime-state segment on the device.
pub struct StateSegment {
  name : String
  dev : UInt64
  bytes : Int64
}

pub fn state_segment_new(name : String, dev : UInt64, bytes : Int64) -> StateSegment {
  { name: name, dev: dev, bytes: bytes }
}

///| Parsed snapshot header + segment table (read-only view for callers/tests).
pub struct SnapshotHeader {
  fingerprint : Int64
  pos : Int
  ring_pos : Array[Int]
  segment_count : Int
  names : Array[String]
  sizes : Array[Int64]
  block_starts : Array[Int64]
  table_blocks : Int
  data_start : Int64
  payload_blocks : Int64
}

const SNAP_PAGE_BYTES : Int = 4096
const SNAP_ENTRY_BYTES : Int = 48
const SNAP_ENTRIES_PER_BLOCK : Int = 85
const SNAP_MAGIC : String = "MKVSP001"
const SNAP_VERSION : Int = 1
const SNAP_MAX_RING : Int = 512
const SNAP_MAX_SEGMENTS : Int = 4096
const SNAP_FNV_OFFSET : Int64 = -3750763034362895579L
const SNAP_FNV_PRIME : Int64 = 1099511628211L

fn snap_wr_u32(b : FixedArray[Byte], off : Int, v : Int) -> Unit {
  b[off] = (v & 0xFF).to_byte()
  b[off + 1] = ((v >> 8) & 0xFF).to_byte()
  b[off + 2] = ((v >> 16) & 0xFF).to_byte()
  b[off + 3] = ((v >> 24) & 0xFF).to_byte()
}

fn snap_rd_u32(b : FixedArray[Byte], off : Int) -> Int {
  (b[off].to_int() & 0xFF) | ((b[off + 1].to_int() & 0xFF) << 8) |
  ((b[off + 2].to_int() & 0xFF) << 16) | ((b[off + 3].to_int() & 0xFF) << 24)
}

fn snap_wr_i64(b : FixedArray[Byte], off : Int, v : Int64) -> Unit {
  let mut x = v
  for i in 0..<8 {
    b[off + i] = (x & 0xFFL).to_int().to_byte()
    x = x >> 8
  }
}

fn snap_rd_i64(b : FixedArray[Byte], off : Int) -> Int64 {
  let mut v : Int64 = 0L
  for i in 0..<8 {
    v = v | ((b[off + i].to_int() & 0xFF).to_int64() << (i * 8))
  }
  v
}

fn snap_fnv_bytes(h : Int64, s : String) -> Int64 {
  let mut x = h
  for i in 0..<s.length() {
    let c = s[i].to_int()
    x = (x ^ (c & 0xFF).to_int64()) * SNAP_FNV_PRIME
    x = (x ^ ((c >> 8) & 0xFF).to_int64()) * SNAP_FNV_PRIME
  }
  x
}

fn snap_fnv_int(h : Int64, v : Int) -> Int64 {
  let mut x = h
  for i in 0..<4 {
    let byte = (v >> (i * 8)) & 0xFF
    x = (x ^ byte.to_int64()) * SNAP_FNV_PRIME
  }
  x
}

///| Stable 64-bit fingerprint for a snapshot: model key + architecture +
///| KV geometry + layer count. A mismatch is rejected before restoring any
///| device bytes. (FNV-1a is a change detector here, not a security MAC.)
pub fn snapshot_fingerprint(model_key : String, arch : String, kv_stride : Int,
                            kv_capacity : Int, layer_count : Int) -> Int64 {
  let mut h = SNAP_FNV_OFFSET
  h = snap_fnv_bytes(h, model_key)
  h = snap_fnv_bytes(h, arch)
  h = snap_fnv_int(h, kv_stride)
  h = snap_fnv_int(h, kv_capacity)
  h = snap_fnv_int(h, layer_count)
  h
}

fn snap_name_valid(name : String) -> Bool {
  if name.length() <= 0 || name.length() > 23 { return false }
  for i in 0..<name.length() {
    let c = name[i].to_int()
    if c <= 0 || c > 126 { return false }
  }
  true
}

fn snap_table_blocks(seg_count : Int) -> Int {
  if seg_count <= 0 { 0 } else { (seg_count + SNAP_ENTRIES_PER_BLOCK - 1) / SNAP_ENTRIES_PER_BLOCK }
}

fn snap_payload_blocks_of(bytes : Int64) -> Int64 {
  if bytes <= 0L { 0L } else { (bytes + 4095L) / 4096L }
}

fn snap_write_header_block(fingerprint : Int64, pos : Int, ring_pos : Array[Int],
                           seg_count : Int, table_blocks : Int,
                           data_start : Int64, payload_blocks : Int64)
                           -> FixedArray[Byte] {
  let b = FixedArray::make(SNAP_PAGE_BYTES, (0 : Byte))
  for i in 0..<8 { b[i] = SNAP_MAGIC[i].to_byte() }
  snap_wr_u32(b, 8, SNAP_VERSION)
  snap_wr_u32(b, 12, SNAP_PAGE_BYTES)
  snap_wr_i64(b, 16, fingerprint)
  snap_wr_u32(b, 24, pos)
  snap_wr_u32(b, 28, ring_pos.length())
  snap_wr_u32(b, 32, seg_count)
  snap_wr_u32(b, 36, table_blocks)
  snap_wr_i64(b, 40, data_start)
  snap_wr_i64(b, 48, payload_blocks)
  snap_wr_i64(b, 56, 0L)
  for i in 0..<ring_pos.length() {
    snap_wr_u32(b, 64 + i * 4, ring_pos[i])
  }
  b
}

fn snap_write_table_block(segments : Array[StateSegment], starts : Array[Int64],
                          tb : Int, table_blocks : Int) -> FixedArray[Byte] {
  let b = FixedArray::make(SNAP_PAGE_BYTES, (0 : Byte))
  let base = tb * SNAP_ENTRIES_PER_BLOCK
  for entry_i in 0..<SNAP_ENTRIES_PER_BLOCK {
    let idx = base + entry_i
    if idx >= segments.length() { break }
    let off = entry_i * SNAP_ENTRY_BYTES
    let seg = segments[idx]
    for i in 0..<seg.name.length() {
      b[off + i] = seg.name[i].to_byte()
    }
    snap_wr_i64(b, off + 24, seg.bytes)
    snap_wr_i64(b, off + 32, starts[idx])
    snap_wr_i64(b, off + 40, 0L)
  }
  ignore(table_blocks)
  b
}

fn snap_read_name(b : FixedArray[Byte], off : Int) -> String {
  let sb = StringBuilder()
  for i in 0..<24 {
    let v = b[off + i].to_int() & 0xFF
    if v == 0 { break }
    if v > 127 { break }
    sb.write_char(v.unsafe_to_char())
  }
  sb.to_string()
}

priv struct SnapRawHeader {
  fingerprint : Int64
  pos : Int
  ring_pos : Array[Int]
  segment_count : Int
  table_blocks : Int
  data_start : Int64
  payload_blocks : Int64
}

fn snap_parse_raw_header(hb : FixedArray[Byte]) -> Result[SnapRawHeader, StorageError] {
  if hb.length() < SNAP_PAGE_BYTES {
    return Err(Invalid("snapshot header block too short"))
  }
  for i in 0..<8 {
    if hb[i] != SNAP_MAGIC[i].to_byte() {
      return Err(Invalid("bad snapshot magic"))
    }
  }
  let version = snap_rd_u32(hb, 8)
  if version != SNAP_VERSION {
    return Err(Invalid("unsupported snapshot version: " + version.to_string()))
  }
  let page = snap_rd_u32(hb, 12)
  if page != SNAP_PAGE_BYTES {
    return Err(Invalid("unsupported snapshot page_bytes: " + page.to_string()))
  }
  let fingerprint = snap_rd_i64(hb, 16)
  let pos = snap_rd_u32(hb, 24)
  let ring_count = snap_rd_u32(hb, 28)
  let seg_count = snap_rd_u32(hb, 32)
  let table_blocks = snap_rd_u32(hb, 36)
  let data_start = snap_rd_i64(hb, 40)
  let payload_blocks = snap_rd_i64(hb, 48)
  if ring_count > SNAP_MAX_RING {
    return Err(Invalid("ring_pos count exceeds 512"))
  }
  if seg_count > SNAP_MAX_SEGMENTS {
    return Err(Invalid("segment count exceeds 4096"))
  }
  let expect_tb = snap_table_blocks(seg_count)
  if table_blocks != expect_tb {
    return Err(Invalid("table_blocks mismatch: " + table_blocks.to_string() +
                       " != " + expect_tb.to_string()))
  }
  if data_start != (1 + table_blocks).to_int64() || payload_blocks < 0L {
    return Err(Invalid("invalid snapshot data_start/payload_blocks"))
  }
  let ring_pos : Array[Int] = []
  for i in 0..<ring_count {
    let v = snap_rd_u32(hb, 64 + i * 4)
    ring_pos.push(v)
  }
  Ok({
    fingerprint: fingerprint,
    pos: pos,
    ring_pos: ring_pos,
    segment_count: seg_count,
    table_blocks: table_blocks,
    data_start: data_start,
    payload_blocks: payload_blocks,
  })
}

fn snap_read_header_store(store : BlockStore) -> Result[SnapshotHeader, StorageError] {
  let hb = match block_read_block(store, 0L) {
    Ok(b) => b
    Err(e) => return Err(e)
  }
  let raw = match snap_parse_raw_header(hb) {
    Ok(r) => r
    Err(e) => return Err(e)
  }
  let names : Array[String] = []
  let sizes : Array[Int64] = []
  let starts : Array[Int64] = []
  for tb in 0..<raw.table_blocks {
    let blk = match block_read_block(store, (1 + tb).to_int64()) {
      Ok(b) => b
      Err(e) => return Err(e)
    }
    let base = tb * SNAP_ENTRIES_PER_BLOCK
    for entry_i in 0..<SNAP_ENTRIES_PER_BLOCK {
      let idx = base + entry_i
      if idx >= raw.segment_count { break }
      let off = entry_i * SNAP_ENTRY_BYTES
      let name = snap_read_name(blk, off)
      let bytes = snap_rd_i64(blk, off + 24)
      let start = snap_rd_i64(blk, off + 32)
      if bytes < 0L || start < 0L || !snap_name_valid(name) {
        return Err(Invalid("corrupt segment table entry " + idx.to_string()))
      }
      names.push(name)
      sizes.push(bytes)
      starts.push(start)
    }
  }
  if names.length() != raw.segment_count {
    return Err(Invalid("snapshot segment table truncated"))
  }
  let mut expected_start = raw.data_start
  let mut expected_blocks : Int64 = 0L
  for i in 0..<sizes.length() {
    if starts[i] != expected_start {
      return Err(Invalid("segment block_start mismatch at " + i.to_string()))
    }
    let nb = snap_payload_blocks_of(sizes[i])
    expected_start = expected_start + nb
    expected_blocks = expected_blocks + nb
  }
  if expected_blocks != raw.payload_blocks {
    return Err(Invalid("payload_blocks mismatch: " + raw.payload_blocks.to_string() +
                       " != " + expected_blocks.to_string()))
  }
  Ok({
    fingerprint: raw.fingerprint,
    pos: raw.pos,
    ring_pos: raw.ring_pos,
    segment_count: raw.segment_count,
    names: names,
    sizes: sizes,
    block_starts: starts,
    table_blocks: raw.table_blocks,
    data_start: raw.data_start,
    payload_blocks: raw.payload_blocks,
  })
}

///| Read and validate a snapshot header/table without touching the GPU.
pub fn snapshot_header(path : String) -> Result[SnapshotHeader, StorageError] {
  let store = match block_open_existing(path, 1, SNAP_PAGE_BYTES, 1, false) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let res = snap_read_header_store(store)
  block_close(store, false)
  res
}

fn snap_d2h_to_slot(host_ptr : UInt64, dev : UInt64, bytes : Int) -> Result[Unit, StorageError] {
  let rc = @ffi.moonku_cu_memcpy_d2h_ptr(host_ptr, dev, bytes.to_int64())
  if rc != 0 {
    Err(Io("snapshot D2H failed rc=" + rc.to_string()))
  } else {
    Ok(())
  }
}

const SNAP_IO_BATCH : Int = 16

///| Wait for and release a batch of submitted write slots, returning the
///| first error after every slot is back in the free pool.
fn snap_drain_writes(store : BlockStore, slots : Array[Int])
                      -> Result[Unit, StorageError] {
  let mut first : StorageError? = None
  for slot in slots {
    match block_wait(store, slot, 5000) {
      Err(e) => if first is None { first = Some(e) }
      Ok(_) => ()
    }
  }
  for slot in slots {
    match block_release(store, slot) {
      Err(e) => if first is None { first = Some(e) }
      Ok(_) => ()
    }
  }
  match first {
    Some(e) => Err(e)
    None => Ok(())
  }
}

///| Wait for and release a batch of submitted read slots without H2D.
fn snap_abort_reads(store : BlockStore, slots : Array[Int]) -> Unit {
  for slot in slots { ignore(block_wait(store, slot, 5000)) }
  for slot in slots { ignore(block_release(store, slot)) }
}

fn snap_save_payload(store : BlockStore, seg : StateSegment,
                     start_block : Int64) -> Result[Unit, StorageError] {
  let mut cur_dev = seg.dev
  let mut remaining = seg.bytes
  let mut block = start_block
  while remaining > 0L {
    let slots : Array[Int] = []
    while remaining > 0L && slots.length() < SNAP_IO_BATCH {
      let chunk = if remaining > SNAP_PAGE_BYTES.to_int64() {
        SNAP_PAGE_BYTES
      } else {
        remaining.to_int()
      }
      let slot = match block_claim(store) {
        Ok(s) => s
        Err(e) => {
          ignore(snap_drain_writes(store, slots))
          return Err(e)
        }
      }
      match block_zero_slot(store, slot) {
        Err(e) => {
          ignore(block_release(store, slot))
          ignore(snap_drain_writes(store, slots))
          return Err(e)
        }
        Ok(_) => ()
      }
      let host_ptr = block_slot_ptr(store, slot)
      match snap_d2h_to_slot(host_ptr, cur_dev, chunk) {
        Err(e) => {
          ignore(block_release(store, slot))
          ignore(snap_drain_writes(store, slots))
          return Err(e)
        }
        Ok(_) => ()
      }
      match block_submit_write(store, slot, block) {
        Err(e) => {
          ignore(block_release(store, slot))
          ignore(snap_drain_writes(store, slots))
          return Err(e)
        }
        Ok(_) => ()
      }
      slots.push(slot)
      cur_dev = cur_dev + chunk.to_uint64()
      block = block + 1L
      remaining = remaining - chunk.to_int64()
    }
    match snap_drain_writes(store, slots) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

fn snap_save_store(store : BlockStore, fingerprint : Int64, pos : Int,
                    ring_pos : Array[Int], segments : Array[StateSegment],
                    starts : Array[Int64], table_blocks : Int,
                    data_start : Int64, payload_blocks : Int64)
                    -> Result[Unit, StorageError] {
  let hb = snap_write_header_block(fingerprint, pos, ring_pos,
                                   segments.length(), table_blocks,
                                   data_start, payload_blocks)
  match block_write_block(store, 0L, hb) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  for tb in 0..<table_blocks {
    let tb_blk = snap_write_table_block(segments, starts, tb, table_blocks)
    match block_write_block(store, (1 + tb).to_int64(), tb_blk) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  for i in 0..<segments.length() {
    match snap_save_payload(store, segments[i], starts[i]) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  block_flush(store)
}

///| Save model runtime state into a flat 4 KiB-block snapshot file.
///| D2H goes device -> pinned block slot -> disk; the managed heap never
///| holds the payload.
pub fn snapshot_save(path : String, fingerprint : Int64, pos : Int,
                     ring_pos : Array[Int], segments : Array[StateSegment],
                     truncate : Bool) -> Result[Unit, StorageError] {
  if pos < 0 { return Err(Invalid("negative snapshot pos")) }
  if ring_pos.length() > SNAP_MAX_RING {
    return Err(Invalid("ring_pos exceeds 512 entries"))
  }
  for i in 0..<ring_pos.length() {
    if ring_pos[i] < 0 { return Err(Invalid("negative ring_pos entry")) }
  }
  if segments.length() > SNAP_MAX_SEGMENTS {
    return Err(Invalid("too many segments"))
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
  match transport_init() {
    Err(e) => return Err(Open("GPU transport init failed: " + transport_error_string(e)))
    Ok(_) => ()
  }
  let tb = snap_table_blocks(segments.length())
  let data_start = (1 + tb).to_int64()
  let starts : Array[Int64] = []
  let mut total : Int64 = 0L
  for i in 0..<segments.length() {
    starts.push(data_start + total)
    total = total + snap_payload_blocks_of(segments[i].bytes)
  }
  let store = match block_open(path, SNAP_IO_BATCH, SNAP_PAGE_BYTES, 2, true, truncate) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let res = snap_save_store(store, fingerprint, pos, ring_pos, segments,
                            starts, tb, data_start, total)
  block_close(store, false)
  res
}

fn snap_drain_reads_and_h2d(store : BlockStore, slots : Array[Int],
                            chunks : Array[Int], devs : Array[UInt64],
                            stream : UInt64) -> Result[Unit, StorageError] {
  let mut first : StorageError? = None
  for slot in slots {
    match block_wait(store, slot, 5000) {
      Err(e) => if first is None { first = Some(e) }
      Ok(_) => ()
    }
  }
  if first is None {
    for i in 0..<slots.length() {
      let host_ptr = block_slot_ptr(store, slots[i])
      let rc = pinned_h2d_async(host_ptr, devs[i], chunks[i].to_int64(), stream)
      if rc != 0 && first is None {
        first = Some(Io("snapshot H2D failed rc=" + rc.to_string()))
      }
    }
    let sync = stream_sync(stream)
    if sync != 0 && first is None {
      first = Some(Io("snapshot H2D stream sync failed"))
    }
  }
  for slot in slots {
    match block_release(store, slot) {
      Err(e) => if first is None { first = Some(e) }
      Ok(_) => ()
    }
  }
  match first {
    Some(e) => Err(e)
    None => Ok(())
  }
}

fn snap_restore_payload(store : BlockStore, seg : StateSegment,
                        start_block : Int64, stream : UInt64)
                        -> Result[Unit, StorageError] {
  let mut cur_dev = seg.dev
  let mut remaining = seg.bytes
  let mut block = start_block
  while remaining > 0L {
    let slots : Array[Int] = []
    let chunks : Array[Int] = []
    let devs : Array[UInt64] = []
    while remaining > 0L && slots.length() < SNAP_IO_BATCH {
      let chunk = if remaining > SNAP_PAGE_BYTES.to_int64() {
        SNAP_PAGE_BYTES
      } else {
        remaining.to_int()
      }
      let slot = match block_claim(store) {
        Ok(s) => s
        Err(e) => {
          snap_abort_reads(store, slots)
          return Err(e)
        }
      }
      match block_submit_read(store, slot, block) {
        Err(e) => {
          ignore(block_release(store, slot))
          snap_abort_reads(store, slots)
          return Err(e)
        }
        Ok(_) => ()
      }
      slots.push(slot)
      chunks.push(chunk)
      devs.push(cur_dev)
      cur_dev = cur_dev + chunk.to_uint64()
      block = block + 1L
      remaining = remaining - chunk.to_int64()
    }
    match snap_drain_reads_and_h2d(store, slots, chunks, devs, stream) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

fn snap_restore_store(store : BlockStore, hdr : SnapshotHeader,
                      segments : Array[StateSegment], stream : UInt64)
                      -> Result[Unit, StorageError] {
  for i in 0..<segments.length() {
    match snap_restore_payload(store, segments[i], hdr.block_starts[i], stream) {
      Err(e) => return Err(e)
      Ok(_) => ()
    }
  }
  Ok(())
}

///| Restore a snapshot into the device segments. The header, fingerprint and
///| every segment name/size must match before any device byte is written.
pub fn snapshot_restore(path : String, expected_fingerprint : Int64,
                        segments : Array[StateSegment],
                        out_pos : FixedArray[Int],
                        out_ring_pos : Array[Int],
                        stream : UInt64) -> Result[Unit, StorageError] {
  let hdr = match snapshot_header(path) {
    Ok(h) => h
    Err(e) => return Err(e)
  }
  if hdr.fingerprint != expected_fingerprint {
    return Err(Invalid("snapshot fingerprint mismatch: file=" +
                       hdr.fingerprint.to_string() + " expected=" +
                       expected_fingerprint.to_string()))
  }
  if hdr.segment_count != segments.length() {
    return Err(Invalid("snapshot segment count mismatch: file=" +
                       hdr.segment_count.to_string() + " expected=" +
                       segments.length().to_string()))
  }
  for i in 0..<segments.length() {
    let s = segments[i]
    if hdr.names[i] != s.name || hdr.sizes[i] != s.bytes {
      return Err(Invalid("snapshot segment mismatch at " + i.to_string() +
                         ": file=" + hdr.names[i] + "/" + hdr.sizes[i].to_string() +
                         " expected=" + s.name + "/" + s.bytes.to_string()))
    }
    if s.bytes > 0L && s.dev == 0UL {
      return Err(Invalid("null device pointer for segment " + s.name))
    }
  }
  if out_ring_pos.length() < hdr.ring_pos.length() {
    return Err(Invalid("out_ring_pos too small: " +
                       out_ring_pos.length().to_string() + " < " +
                       hdr.ring_pos.length().to_string()))
  }
  if out_pos.length() <= 0 {
    return Err(Invalid("out_pos must have at least one element"))
  }
  match transport_init() {
    Err(e) => return Err(Open("GPU transport init failed: " + transport_error_string(e)))
    Ok(_) => ()
  }
  let store = match block_open_existing(path, SNAP_IO_BATCH, SNAP_PAGE_BYTES, 2, true) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let need_blocks = hdr.data_start + hdr.payload_blocks
  let actual_blocks = block_count(store)
  if actual_blocks < need_blocks {
    block_close(store, false)
    return Err(NotFound("snapshot file truncated: blocks=" +
                        actual_blocks.to_string() + " need=" +
                        need_blocks.to_string()))
  }
  let res = snap_restore_store(store, hdr, segments, stream)
  block_close(store, false)
  match res {
    Err(e) => Err(e)
    Ok(_) => {
      out_pos[0] = hdr.pos
      for i in 0..<hdr.ring_pos.length() {
        out_ring_pos[i] = hdr.ring_pos[i]
      }
      Ok(())
    }
  }
}

///| Delete a snapshot/arena file (missing file is not an error).
pub fn snapshot_delete(path : String) -> Result[Unit, StorageError] {
  block_delete_file(path)
}

///| Adapter for any model whose runtime state is a DeviceStates (qwen35 and
///| compatible architectures): 6 KV + 18 conv + 18 delta segments + the
///| current hidden state. Names are stable and model-shape independent.
pub fn device_state_segments(st : DeviceStates, hidden_dev : UInt64,
                             dim : Int) -> Array[StateSegment] {
  let out : Array[StateSegment] = []
  let kv_bytes = (st.kv_stride * st.kv_capacity * 4).to_int64()
  for i in 0..<st.kv_dev.length() {
    out.push(state_segment_new("kv." + st.kv_layers[i].to_string(),
                               st.kv_dev[i], kv_bytes))
  }
  let conv_bytes = (st.conv_len * 4).to_int64()
  for i in 0..<st.conv_dev.length() {
    out.push(state_segment_new("conv." + st.conv_layers[i].to_string(),
                               st.conv_dev[i], conv_bytes))
  }
  let delta_bytes = (st.delta_len * 4).to_int64()
  for i in 0..<st.delta_dev.length() {
    out.push(state_segment_new("delta." + st.delta_layers[i].to_string(),
                               st.delta_dev[i], delta_bytes))
  }
  out.push(state_segment_new("hidden", hidden_dev, (dim * 4).to_int64()))
  out
}

///| Adapter for hy_v3 (hy-mt3): per-layer K and V device caches + hidden.
///| The protocol is identical; this adapter is compiled now and gets its
///| end-to-end resume test in the next slice.
pub fn hy_state_segments(f : HyForward, hidden_dev : UInt64) -> Array[StateSegment] {
  let out : Array[StateSegment] = []
  let kv_bytes = (f.nkv * f.kv_cap * f.hd * 4).to_int64()
  for i in 0..<f.kvks.length() {
    out.push(state_segment_new("kvk." + i.to_string(), f.kvks[i], kv_bytes))
    out.push(state_segment_new("kvv." + i.to_string(), f.kvvs[i], kv_bytes))
  }
  out.push(state_segment_new("hidden", hidden_dev, (f.dim * 4).to_int64()))
  out
}

///| hy_v3 adapter entry point: the current hidden state lives in f.hA
///| (48 even layers bring the ping-pong result back to hA).
pub fn hy_state_segments_current(f : HyForward) -> Array[StateSegment] {
  hy_state_segments(f, f.hA)
}
