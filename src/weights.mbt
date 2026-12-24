///| Real GGUF weight snapshot loader (MKW1 format from tools/export_gguf_weights.py).
///| Pure MoonBit decoding + FNV-1a integrity check. The C stub performs only
///| one file-size query and one atomic fread(); all parsing/validation policy
///| lives here.

///| One decoded tensor from a snapshot.
pub struct WeightTensor {
  name : String
  dims : Array[Int]
  src_type : Int
  data : FixedArray[Float]
}

///| Loaded snapshot: architecture + tensor dictionary.
pub struct WeightSnapshot {
  model_key : String
  dim : Int
  ffn : Int
  head_dim : Int
  n_heads : Int
  n_kv : Int
  eps : Float
  layers : Int
  ssm_state : Int
  ssm_group : Int
  ssm_dt_rank : Int
  ssm_inner : Int
  ssm_conv : Int
  tensors : Array[WeightTensor]
}

///| Convert an ASCII path to UTF-8 bytes (paths in this project are ASCII).
fn path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() {
    let c = path[i]
    b[i] = (c.to_uint() & 0xFF).to_byte()
  }
  b
}

struct SnapshotBytes {
  buf : FixedArray[Byte]
  len : Int
}

///| Read the snapshot into an exact-size buffer. `cap` is a hard guard against
///| accidental multi-GB reads; no trimming copy is made.
fn read_snapshot_bytes(path : String, cap : Int) -> SnapshotBytes? {
  let p = path_bytes(path)
  let sz64 = @ffi.moonku_file_size(p, path.length())
  if sz64 <= 0 || (cap > 0 && sz64 > cap.to_int64()) { return None }
  if sz64 > 2147483647L { return None }
  let sz = sz64.to_int()
  let out = FixedArray::make(sz, b'\x00')
  let chunk = 512 * 1024 * 1024
  let mut off = 0
  while off < sz {
    let len = if chunk < sz - off { chunk } else { sz - off }
    let got = @ffi.moonku_read_file_at(p, path.length(), off.to_int64(), out, len)
    if got != len { return None }
    off = off + len
  }
  Some({ buf: out, len: sz })
}

// ---- little-endian byte readers over FixedArray[Byte] ----

fn rd_u8(b : FixedArray[Byte], pos : Int) -> Int { b[pos].to_int() }

fn rd_u32(b : FixedArray[Byte], pos : Int) -> Int {
  let b0 = rd_u8(b, pos)
  let b1 = rd_u8(b, pos + 1)
  let b2 = rd_u8(b, pos + 2)
  let b3 = rd_u8(b, pos + 3)
  b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

fn rd_f32(b : FixedArray[Byte], pos : Int) -> Float {
  let bits = rd_u32(b, pos)
  Float::reinterpret_from_uint(bits.reinterpret_as_uint())
}

fn ascii_string(b : FixedArray[Byte], pos : Int, n : Int) -> String {
  let mut s = ""
  for i in 0..<n {
    let c = (rd_u8(b, pos + i)).unsafe_to_char()
    s = s + c.to_string()
  }
  s
}

fn fnv1a(b : FixedArray[Byte], pos : Int, len : Int) -> Int {
  let mut h = 0x811C9DC5
  for i in 0..<len {
    h = h ^ rd_u8(b, pos + i)
    h = (h * 0x01000193) & 0xFFFFFFFF
  }
  h
}

///| Sampled FNV-1a for v2 snapshots: per 256KB f32 chunk, hash first 4096 bytes.
fn fnv1a_sampled(b : FixedArray[Byte], pos : Int, len : Int) -> Int {
  let chunk = 262144
  let sample = 4096
  let mut h = 0x811C9DC5
  let mut base = 0
  while base < len {
    let n = if sample < len - base { sample } else { len - base }
    for i in 0..<n {
      h = h ^ rd_u8(b, pos + base + i)
      h = (h * 0x01000193) & 0xFFFFFFFF
    }
    base = base + chunk
  }
  h
}

///| Parse a full MKW1 snapshot. Returns None on magic/version/checksum failure.
pub fn load_snapshot(path : String, cap : Int) -> WeightSnapshot? {
  let sb = match read_snapshot_bytes(path, cap) {
    Some(v) => v
    None => { return None }
  }
  let bytes = sb.buf
  let len = sb.len
  if len < 12 { return None }
  let magic = ascii_string(bytes, 0, 4)
  if magic != "MKW1" { return None }
  let version = rd_u32(bytes, 4)
  if version != 1 && version != 2 { return None }

  let mut pos = 8
  let klen = rd_u32(bytes, pos)
  pos = pos + 4
  if klen <= 0 || klen > 1024 || pos + klen > len { return None }
  let model_key = ascii_string(bytes, pos, klen)
  pos = pos + klen

  if pos + 24 > len { return None }
  let dim = rd_u32(bytes, pos)
  let ffn = rd_u32(bytes, pos + 4)
  let head_dim = rd_u32(bytes, pos + 8)
  let n_heads = rd_u32(bytes, pos + 12)
  let n_kv = rd_u32(bytes, pos + 16)
  let eps = rd_f32(bytes, pos + 20)
  pos = pos + 24
  let mut layers = 0
  let mut ssm_state = 0
  let mut ssm_group = 0
  let mut ssm_dt_rank = 0
  let mut ssm_inner = 0
  let mut ssm_conv = 0
  if version >= 2 {
    if pos + 24 > len { return None }
    layers = rd_u32(bytes, pos)
    ssm_state = rd_u32(bytes, pos + 4)
    ssm_group = rd_u32(bytes, pos + 8)
    ssm_dt_rank = rd_u32(bytes, pos + 12)
    ssm_inner = rd_u32(bytes, pos + 16)
    ssm_conv = rd_u32(bytes, pos + 20)
    pos = pos + 24
  }

  if pos + 4 > len { return None }
  let n_tensors = rd_u32(bytes, pos)
  pos = pos + 4
  let tensors : Array[WeightTensor] = []
  for _ in 0..<n_tensors {
    if pos + 4 > len { return None }
    let nlen = rd_u32(bytes, pos)
    pos = pos + 4
    if nlen <= 0 || nlen > 1024 || pos + nlen > len { return None }
    let name = ascii_string(bytes, pos, nlen)
    pos = pos + nlen

    if pos + 4 > len { return None }
    let nd = rd_u32(bytes, pos)
    pos = pos + 4
    if nd <= 0 || nd > 4 || pos + nd * 8 > len { return None }
    let dims : Array[Int] = []
    for _ in 0..<nd {
      dims.push(rd_u32(bytes, pos)) // low 32 bits; sizes are < 2^31
      pos = pos + 8
    }

    if pos + 16 > len { return None }
    let src_type = rd_u32(bytes, pos)
    // n_elems is u64 on disk; project tensors are well below 2^31 elements.
    let n_elems = rd_u32(bytes, pos + 4)
    let checksum = rd_u32(bytes, pos + 12)
    pos = pos + 16

    if n_elems < 0 || n_elems > (len - pos) / 4 { return None }
    let data_bytes = n_elems * 4
    if checksum != 0 {
      let computed = if version >= 2 { fnv1a_sampled(bytes, pos, data_bytes) } else { fnv1a(bytes, pos, data_bytes) }
      if computed != checksum { return None }
    }

    let data : FixedArray[Float] = FixedArray::make(n_elems, 0.0)
    for i in 0..<n_elems {
      data[i] = rd_f32(bytes, pos + i * 4)
    }
    pos = pos + data_bytes
    tensors.push({ name: name, dims: dims, src_type: src_type, data: data })
  }

  Some({
    model_key: model_key,
    dim: dim,
    ffn: ffn,
    head_dim: head_dim,
    n_heads: n_heads,
    n_kv: n_kv,
    eps: eps,
    layers: layers, ssm_state: ssm_state, ssm_group: ssm_group,
    ssm_dt_rank: ssm_dt_rank, ssm_inner: ssm_inner, ssm_conv: ssm_conv,
    tensors: tensors,
  })
}

///| Look up a tensor by its snapshot name (e.g. "blk.3.attn_q.weight").
pub fn find_tensor(snap : WeightSnapshot, name : String) -> FixedArray[Float]? {
  for t in snap.tensors {
    if t.name == name { return Some(t.data) }
  }
  None
}

///| Look up tensor dimensions; used to validate matrix mapping before GEMV.
pub fn find_dims(snap : WeightSnapshot, name : String) -> Array[Int]? {
  for t in snap.tensors {
    if t.name == name { return Some(t.dims) }
  }
  None
}

///| Count tensors in a snapshot (for tests / diagnostics).
pub fn tensor_count(snap : WeightSnapshot) -> Int { snap.tensors.length() }

// ---- active snapshot cache -------------------------------------------------

struct ActiveWeights {
  mut tried : Bool
  mut snap : WeightSnapshot?
}

let active_weights : ActiveWeights = { tried: false, snap: None }

///| Return the snapshot named by MOONKUDA_WEIGHTS, loading it at most once.
///| Without the env var the engine keeps its synthetic deterministic path.
pub fn active_snapshot() -> WeightSnapshot? {
  if active_weights.tried { return active_weights.snap }
  active_weights.tried = true
  match @env.get_env_var("MOONKUDA_WEIGHTS") {
    Some(path) => {
      let snap = load_snapshot(path, 400000000)
      match snap {
        Some(s) => { println("WEIGHTS: loaded key=\{s.model_key} tensors=\{s.tensors.length()}") }
        None => { println("WEIGHTS: load FAILED path=\{path}") }
      }
      active_weights.snap = snap
      snap
    }
    None => None
  }
}

///| Drop the cached snapshot so the next request can wake a different model.
///| Called on model switch and on idle release; no payload is freed explicitly,
///| the allocator reclaims it once no longer referenced.
pub fn reset_active_snapshot() -> Unit {
  active_weights.tried = false
  active_weights.snap = None
}

test "MKW1 snapshot loads and validates tensor payloads" {
  match load_snapshot("tests/fixtures/test_small.bin", 100000) {
    Some(s) => {
      assert_eq(s.model_key, "unit")
      assert_eq(s.dim, 4)
      assert_eq(s.head_dim, 2)
      assert_eq(tensor_count(s), 2)
      match find_tensor(s, "a.weight") {
        Some(v) => {
          assert_eq(v.length(), 4)
          assert_eq(v[2], Float::from_int(3))
        }
        None => assert_eq(1, 0)
      }
      match find_dims(s, "b.weight") {
        Some(d) => assert_eq(d.length(), 2)
        None => assert_eq(1, 0)
      }
    }
    None => assert_eq(1, 0)
  }
}
