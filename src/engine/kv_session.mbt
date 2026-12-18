///| L36: persistent session/prefix catalog over L34 v2 snapshots.
///|
///| One small binary catalog maps session ids to snapshot files + fingerprint +
///| geometry. Session snapshots reuse the coalesced v2 format; restores can go
///| through the L35 KvTier VRAM hot-block cache. No C ABI or v2 format change.

const SESS_MAGIC : String = "MKSSC001"
const SESS_VERSION : Int = 1
const SESS_HEADER_BYTES : Int = 16
const SESS_ENTRY_BYTES : Int = 320
const SESS_MAX_ENTRIES : Int = 4096

///| One session snapshot registered in the catalog.
pub struct SessionEntry {
  id : String
  fingerprint : Int64
  pos : Int
  phys_bytes : Int
  segment_count : Int
  payload_bytes : Int64
  file_path : String
}

fn sess_ascii_valid(s : String, max_len : Int, id_mode : Bool) -> Bool {
  let n = s.length()
  if n <= 0 || n > max_len { return false }
  for i in 0..<n {
    let c = s[i].to_int()
    if c <= 0 || c > 126 { return false }
    if id_mode {
      let ok = (c >= 48 && c <= 57) || (c >= 65 && c <= 90) ||
        (c >= 97 && c <= 122) || c == 95 || c == 45 || c == 46
      if !ok { return false }
    }
  }
  true
}

fn sess_ascii_write(b : FixedArray[Byte], off : Int, max_len : Int, s : String) -> Unit {
  let n = if s.length() < max_len { s.length() } else { max_len - 1 }
  for i in 0..<n { b[off + i] = s[i].to_byte() }
}

fn sess_ascii_read(b : FixedArray[Byte], off : Int, max_len : Int) -> String {
  let sb = StringBuilder()
  for i in 0..<max_len {
    let v = b[off + i].to_int() & 0xFF
    if v == 0 { break }
    if v > 127 { break }
    sb.write_char(v.unsafe_to_char())
  }
  sb.to_string()
}

fn sess_entry_valid(e : SessionEntry) -> Bool {
  if !sess_ascii_valid(e.id, 31, true) { return false }
  if !sess_ascii_valid(e.file_path, 255, false) { return false }
  // The stored path must be <root>/<id>.mkv2 with a real separator; the
  // operation APIs additionally recompute and compare the root_dir path.
  let suffix = e.id + ".mkv2"
  let n = e.file_path.length()
  let sl = suffix.length()
  if n <= sl { return false }
  for i in 0..<sl {
    if e.file_path[n - sl + i] != suffix[i] { return false }
  }
  let sep = e.file_path[n - sl - 1].to_int()
  if sep != 47 && sep != 92 { return false }
  if e.phys_bytes < SNAP2_MIN_PHYS || e.phys_bytes > SNAP2_MAX_PHYS ||
     e.phys_bytes % 4096 != 0 {
    return false
  }
  if e.pos < 0 || e.segment_count < 0 || e.segment_count > SNAP2_MAX_SEGMENTS ||
     e.payload_bytes < 0L {
    return false
  }
  true
}

///| Load the catalog. A missing catalog file is an empty catalog; a corrupt
///| file is an explicit Invalid error.
pub fn session_catalog_load(catalog_path : String)
                            -> Result[Array[SessionEntry], StorageError] {
  if catalog_path.length() <= 0 {
    return Err(Invalid("empty catalog path"))
  }
  let (pb, plen) = path_utf8_bytes(catalog_path)
  let sz = @ffi.moonku_file_size(pb, plen)
  if sz == -2L { return Ok([]) }
  if sz < 0L {
    return Err(Io("catalog size failed rc=" + sz.to_string()))
  }
  let max_sz = (SESS_HEADER_BYTES + SESS_MAX_ENTRIES * SESS_ENTRY_BYTES).to_int64()
  if sz < SESS_HEADER_BYTES.to_int64() || sz > max_sz {
    return Err(Invalid("invalid session catalog size: " + sz.to_string()))
  }
  let n = sz.to_int()
  let buf = FixedArray::make(n, (0 : Byte))
  let got = @ffi.moonku_read_file(pb, plen, buf, n)
  if got != n {
    return Err(Io("catalog read failed got=" + got.to_string() +
                  " need=" + n.to_string()))
  }
  for i in 0..<8 {
    if buf[i] != SESS_MAGIC[i].to_byte() {
      return Err(Invalid("bad session catalog magic"))
    }
  }
  let version = snap_rd_u32(buf, 8)
  if version != SESS_VERSION {
    return Err(Invalid("unsupported session catalog version: " + version.to_string()))
  }
  let count = snap_rd_u32(buf, 12)
  if count < 0 || count > SESS_MAX_ENTRIES ||
     SESS_HEADER_BYTES + count * SESS_ENTRY_BYTES != n {
    return Err(Invalid("session catalog size/count mismatch"))
  }
  let entries : Array[SessionEntry] = []
  let seen : Map[String, Bool] = Map([], capacity=count)
  for i in 0..<count {
    let off = SESS_HEADER_BYTES + i * SESS_ENTRY_BYTES
    let id = sess_ascii_read(buf, off, 32)
    let fingerprint = snap_rd_i64(buf, off + 32)
    let pos = snap_rd_u32(buf, off + 40)
    let phys = snap_rd_u32(buf, off + 44)
    let seg = snap_rd_u32(buf, off + 48)
    let payload = snap_rd_i64(buf, off + 56)
    let fpath = sess_ascii_read(buf, off + 64, 256)
    let e : SessionEntry = {
      id: id,
      fingerprint: fingerprint,
      pos: pos,
      phys_bytes: phys,
      segment_count: seg,
      payload_bytes: payload,
      file_path: fpath,
    }
    if !sess_entry_valid(e) {
      return Err(Invalid("corrupt session catalog entry " + i.to_string()))
    }
    if seen.contains(id) {
      return Err(Invalid("duplicate session id in catalog: " + id))
    }
    seen.set(id, true)
    entries.push(e)
  }
  Ok(entries)
}

///| Persist the catalog (full overwrite; single-process sequential use).
pub fn session_catalog_save(catalog_path : String,
                            entries : Array[SessionEntry])
                            -> Result[Unit, StorageError] {
  if catalog_path.length() <= 0 {
    return Err(Invalid("empty catalog path"))
  }
  if entries.length() > SESS_MAX_ENTRIES {
    return Err(Invalid("too many session entries"))
  }
  let seen : Map[String, Bool] = Map([], capacity=entries.length())
  for i in 0..<entries.length() {
    let e = entries[i]
    if !sess_entry_valid(e) {
      return Err(Invalid("invalid session entry at " + i.to_string()))
    }
    if seen.contains(e.id) {
      return Err(Invalid("duplicate session id: " + e.id))
    }
    seen.set(e.id, true)
  }
  let n = SESS_HEADER_BYTES + entries.length() * SESS_ENTRY_BYTES
  let buf = FixedArray::make(n, (0 : Byte))
  for i in 0..<8 { buf[i] = SESS_MAGIC[i].to_byte() }
  snap_wr_u32(buf, 8, SESS_VERSION)
  snap_wr_u32(buf, 12, entries.length())
  for i in 0..<entries.length() {
    let e = entries[i]
    let off = SESS_HEADER_BYTES + i * SESS_ENTRY_BYTES
    sess_ascii_write(buf, off, 32, e.id)
    snap_wr_i64(buf, off + 32, e.fingerprint)
    snap_wr_u32(buf, off + 40, e.pos)
    snap_wr_u32(buf, off + 44, e.phys_bytes)
    snap_wr_u32(buf, off + 48, e.segment_count)
    snap_wr_u32(buf, off + 52, 0)
    snap_wr_i64(buf, off + 56, e.payload_bytes)
    sess_ascii_write(buf, off + 64, 256, e.file_path)
  }
  let (pb, plen) = path_utf8_bytes(catalog_path)
  let got = @ffi.moonku_write_file(pb, plen, buf, n)
  if got != n {
    return Err(Io("catalog write failed got=" + got.to_string() +
                  " need=" + n.to_string()))
  }
  Ok(())
}

///| Deterministic session snapshot path: `<root_dir>/<id>.mkv2`.
pub fn session_file_path(root_dir : String, id : String) -> Result[String, StorageError] {
  if !sess_ascii_valid(id, 31, true) {
    return Err(Invalid("invalid session id: " + id))
  }
  if root_dir.length() <= 0 {
    return Err(Invalid("empty session root_dir"))
  }
  let last = root_dir[root_dir.length() - 1].to_int()
  let sep = if last == 47 || last == 92 { "" } else { "/" }
  let path = root_dir + sep + id + ".mkv2"
  if path.length() > 255 || !sess_ascii_valid(path, 255, false) {
    return Err(Invalid("session file path invalid or exceeds 255 chars"))
  }
  Ok(path)
}

///| List all session entries (persisted catalog view).
pub fn session_list(catalog_path : String)
                    -> Result[Array[SessionEntry], StorageError] {
  session_catalog_load(catalog_path)
}

///| Find one session entry by id.
pub fn session_find(catalog_path : String, id : String)
                    -> Result[SessionEntry, StorageError] {
  let entries = match session_catalog_load(catalog_path) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  for e in entries {
    if e.id == id { return Ok(e) }
  }
  Err(NotFound("session not found: " + id))
}

///| Save runtime state as a v2 session snapshot and upsert the catalog.
pub fn session_save(root_dir : String, catalog_path : String, id : String,
                    phys_bytes : Int, fingerprint : Int64, pos : Int,
                    ring_pos : Array[Int], segments : Array[StateSegment])
                    -> Result[SessionEntry, StorageError] {
  let fpath = match session_file_path(root_dir, id) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  // Validate the existing catalog before touching the snapshot file.
  let entries = match session_catalog_load(catalog_path) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let mut existed = false
  for e in entries {
    if e.id == id { existed = true }
  }
  match snapshot_save_v2(fpath, phys_bytes, fingerprint, pos, ring_pos,
                         segments, true) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let hdr = match snapshot_header_v2(fpath) {
    Ok(h) => h
    Err(e) => {
      if !existed { ignore(block_delete_file(fpath)) }
      return Err(e)
    }
  }
  let entry : SessionEntry = {
    id: id,
    fingerprint: fingerprint,
    pos: pos,
    phys_bytes: hdr.phys_bytes,
    segment_count: hdr.segment_count,
    payload_bytes: hdr.payload_bytes,
    file_path: fpath,
  }
  let mut found = false
  for i in 0..<entries.length() {
    if entries[i].id == id {
      entries[i] = entry
      found = true
    }
  }
  if !found { entries.push(entry) }
  match session_catalog_save(catalog_path, entries) {
    Err(e) => {
      if !existed { ignore(block_delete_file(fpath)) }
      return Err(e)
    }
    Ok(_) => ()
  }
  Ok(entry)
}

///| Restore a session by id through the plain v2 path.
pub fn session_restore(catalog_path : String, root_dir : String, id : String,
                       expected_fingerprint : Int64,
                       segments : Array[StateSegment],
                       out_pos : FixedArray[Int],
                       out_ring_pos : Array[Int],
                       stream : UInt64) -> Result[Unit, StorageError] {
  let e = match session_find(catalog_path, id) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let fpath = match session_file_path(root_dir, id) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  if e.file_path != fpath {
    return Err(Invalid("session file path does not match root_dir/id for " + id))
  }
  if e.fingerprint != expected_fingerprint {
    return Err(Invalid("session fingerprint mismatch for " + id + ": catalog=" +
                       e.fingerprint.to_string() + " expected=" +
                       expected_fingerprint.to_string()))
  }
  snapshot_restore_v2(fpath, expected_fingerprint, segments, out_pos,
                      out_ring_pos, stream)
}

///| Restore a session by id through the L35 VRAM hot-block cache.
pub fn session_restore_cached(catalog_path : String, root_dir : String, id : String,
                              expected_fingerprint : Int64,
                              segments : Array[StateSegment],
                              out_pos : FixedArray[Int],
                              out_ring_pos : Array[Int],
                              cache : KvTier, stream : UInt64)
                              -> Result[Unit, StorageError] {
  let e = match session_find(catalog_path, id) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let fpath = match session_file_path(root_dir, id) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  if e.file_path != fpath {
    return Err(Invalid("session file path does not match root_dir/id for " + id))
  }
  if e.fingerprint != expected_fingerprint {
    return Err(Invalid("session fingerprint mismatch for " + id + ": catalog=" +
                       e.fingerprint.to_string() + " expected=" +
                       expected_fingerprint.to_string()))
  }
  snapshot_restore_v2_cached(fpath, expected_fingerprint, segments,
                             out_pos, out_ring_pos, cache, stream)
}

///| Delete a session: remove its catalog entry, then its snapshot file.
///| The path is recomputed from root_dir/id and must match the stored entry,
///| so a corrupted catalog cannot delete an arbitrary file.
pub fn session_delete(catalog_path : String, root_dir : String, id : String)
                      -> Result[Unit, StorageError] {
  let entries = match session_catalog_load(catalog_path) {
    Ok(e) => e
    Err(e) => return Err(e)
  }
  let mut idx = -1
  for i in 0..<entries.length() {
    if entries[i].id == id {
      idx = i
      break
    }
  }
  if idx < 0 { return Err(NotFound("session not found: " + id)) }
  let target = entries[idx]
  let fpath = match session_file_path(root_dir, id) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  if target.file_path != fpath {
    return Err(Invalid("session file path does not match root_dir/id for " + id))
  }
  let kept : Array[SessionEntry] = []
  for i in 0..<entries.length() {
    if i != idx { kept.push(entries[i]) }
  }
  // Commit the catalog change before deleting the data file: a catalog write
  // failure then leaves an orphan file, not a dangling entry.
  match session_catalog_save(catalog_path, kept) {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  snapshot_delete(fpath)
}
