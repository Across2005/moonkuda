///| GGUF reader for the engine: metadata KV + tensor index.
///|
///| Only the header and the tensor index are read; tensor payloads are fetched
///| on demand by byte offset, so an 800 MB GGUF never has to be materialised on
///| the host. P1-0 uses it to reconcile the layer inventory and to pin
///| head_dim to the GGUF metadata; P1-2 uses it to upload raw quantized bytes
///| to the device without dequantizing them.
///|
///| Two facts about GGUF headers drive the design here:
///|  * the metadata block of a modern model is large (the 0.8B tokenizer vocab
///|    alone puts it at 10.4 MiB), so the header read must be sized for it;
///|  * a malformed or truncated file must not panic, so every read is bounds
///|    checked and a failure returns None.

///| One tensor entry from the GGUF index.
pub struct GgufTensor {
  name : String
  dims : Array[Int]
  ggml_type : Int
  offset : Int64
}

///| One integer-valued metadata key.
pub struct GgufIntKv {
  key : String
  value : Int
}

///| One boolean-array metadata key (e.g. the per-layer recurrent flags).
pub struct GgufBoolArrayKv {
  key : String
  values : Array[Bool]
}

///| One float-valued metadata key (e.g. rope.freq_base).
pub struct GgufFloatKv {
  key : String
  value : Float
}

///| One integer-array metadata key (e.g. rope.dimension_sections).
pub struct GgufIntArrayKv {
  key : String
  values : Array[Int]
}

///| GGUF metadata: architecture, integer KV values, tensor index.
pub struct GgufMeta {
  path : String
  arch : String
  kv_ints : Array[GgufIntKv]
  kv_floats : Array[GgufFloatKv]
  kv_bool_arrays : Array[GgufBoolArrayKv]
  kv_int_arrays : Array[GgufIntArrayKv]
  tensors : Array[GgufTensor]
  data_offset : Int64
}

///| Look up an integer metadata value. Returns -1 when the key is absent.
pub fn gguf_int(m : GgufMeta, key : String) -> Int {
  for kv in m.kv_ints {
    if kv.key == key { return kv.value }
  }
  -1
}

///| Look up a float metadata value. Returns -1.0 when the key is absent.
pub fn gguf_float(m : GgufMeta, key : String) -> Float {
  for kv in m.kv_floats {
    if kv.key == key { return kv.value }
  }
  (-1.0 : Float)
}

///| Look up an integer-array metadata value.
pub fn gguf_int_array(m : GgufMeta, key : String) -> Array[Int] {
  for kv in m.kv_int_arrays {
    if kv.key == key { return kv.values }
  }
  []
}

///| Look up a boolean-array metadata value.
pub fn gguf_bool_array(m : GgufMeta, key : String) -> Array[Bool] {
  for kv in m.kv_bool_arrays {
    if kv.key == key { return kv.values }
  }
  []
}

///| Look up a tensor by exact name.
pub fn gguf_tensor(m : GgufMeta, name : String) -> GgufTensor? {
  for t in m.tensors {
    if t.name == name { return Some(t) }
  }
  None
}

///| Readable metadata getters for callers outside the engine package.
pub fn tensor_ggml_type(t : GgufTensor) -> Int { t.ggml_type }

pub fn tensor_dims(t : GgufTensor) -> Array[Int] { t.dims }

///| Number of elements in a tensor.
pub fn tensor_elems(t : GgufTensor) -> Int {
  let mut n = 1
  for d in t.dims { n = n * d }
  n
}

///| Bytes occupied by a tensor of the given ggml type.
///| K-quants and Q8_0 are block-quantized: (elems/block) * block_bytes.
pub fn tensor_bytes(t : GgufTensor) -> Int {
  let n = tensor_elems(t)
  match t.ggml_type {
    0 => n * 4            // F32
    1 => n * 2            // F16
    2 => (n / 32) * 18    // Q4_0
    6 => (n / 32) * 22    // Q5_0
    8 => (n / 32) * 34    // Q8_0
    11 => (n / 256) * 110 // Q3_K
    12 => (n / 256) * 144 // Q4_K
    13 => (n / 256) * 176 // Q5_K
    14 => (n / 256) * 210 // Q6_K
    30 => n * 2           // BF16
    _ => 0
  }
}

///| Byte offset of a tensor's payload inside the file.
pub fn tensor_file_offset(m : GgufMeta, t : GgufTensor) -> Int64 {
  m.data_offset + t.offset
}

priv enum GgufParseFail {
  GgufBad
  GgufNeedMore
}

fn gg_ok(b : FixedArray[Byte], p : Int, n : Int) -> Bool {
  p >= 0 && n >= 0 && p <= b.length() && n <= b.length() - p
}

fn gg_rd_u32(b : FixedArray[Byte], p : Int) -> Int {
  if !gg_ok(b, p, 4) { return -1 }
  b[p].to_int() | (b[p + 1].to_int() << 8) |
  (b[p + 2].to_int() << 16) | (b[p + 3].to_int() << 24)
}

fn gg_rd_u64(b : FixedArray[Byte], p : Int) -> Int64 {
  if !gg_ok(b, p, 8) { return -1L }
  let mut v : Int64 = 0L
  for i in 0..<8 {
    v = v | (b[p + i].to_int().to_int64() << (i * 8))
  }
  v
}

fn gg_ascii(b : FixedArray[Byte], p : Int, n : Int) -> String {
  if !gg_ok(b, p, n) { return "" }
  let mut s = ""
  for i in 0..<n { s = s + (b[p + i].to_int()).unsafe_to_char().to_string() }
  s
}

fn gg_path_bytes(path : String) -> FixedArray[Byte] {
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  pb
}

///| Width in bytes of a scalar metadata value of the given GGUF type.
fn gg_scalar_width(t : Int) -> Int {
  match t {
    0 => 1
    1 => 1
    2 => 2
    3 => 2
    4 => 4
    5 => 4
    6 => 4
    7 => 1
    10 => 8
    11 => 8
    12 => 8
    _ => 0
  }
}

///| Read a scalar metadata value, returning (value, new_position).
///| Returns (-1, -1) when the read would run past the buffer.
fn gg_rd_scalar(b : FixedArray[Byte], p : Int, t : Int) -> (Int, Int) {
  let w = gg_scalar_width(t)
  if !gg_ok(b, p, w) { return (-1, -1) }
  match t {
    0 => (b[p].to_int(), p + 1)
    1 => (b[p].to_int(), p + 1)
    2 => (gg_rd_u32(b, p) & 0xFFFF, p + 2)
    3 => (gg_rd_u32(b, p) & 0xFFFF, p + 2)
    4 => (gg_rd_u32(b, p), p + 4)
    5 => (gg_rd_u32(b, p), p + 4)
    7 => (if b[p].to_int() != 0 { 1 } else { 0 }, p + 1)
    10 => (gg_rd_u64(b, p).to_int(), p + 8)
    11 => (gg_rd_u64(b, p).to_int(), p + 8)
    _ => (0, p + w)
  }
}

///| Skip a metadata value of the given type, returning the new position.
///| -1 = malformed/unsupported, -2 = buffer ended before the value did.
fn gg_skip_value(b : FixedArray[Byte], p : Int, t : Int) -> Int {
  match t {
    8 => {
      if !gg_ok(b, p, 8) { return -2 }
      let n = gg_rd_u64(b, p).to_int()
      if n < 0 { return -1 }
      if !gg_ok(b, p + 8, n) { return -2 }
      p + 8 + n
    }
    9 => {
      if !gg_ok(b, p, 12) { return -2 }
      let et = gg_rd_u32(b, p)
      let cnt = gg_rd_u64(b, p + 4).to_int()
      if cnt < 0 { return -1 }
      let mut q = p + 12
      if et == 8 {
        for _ in 0..<cnt {
          if !gg_ok(b, q, 8) { return -2 }
          let n = gg_rd_u64(b, q).to_int()
          if n < 0 { return -1 }
          if !gg_ok(b, q + 8, n) { return -2 }
          q = q + 8 + n
        }
      } else {
        let w = gg_scalar_width(et)
        if w == 0 { return -1 }
        if cnt > (b.length() - q) / w { return -2 }
        q = q + w * cnt
      }
      q
    }
    _ => {
      let w = gg_scalar_width(t)
      if w == 0 { return -1 }
      if !gg_ok(b, p, w) { return -2 }
      p + w
    }
  }
}

///| Read an integer array value, returning (values, new_position).
///| new_position: -1 = malformed, -2 = needs a larger header buffer.
fn gg_rd_int_array(b : FixedArray[Byte], p : Int) -> (Array[Int], Int) {
  if !gg_ok(b, p, 12) { return ([], -2) }
  let et = gg_rd_u32(b, p)
  let cnt = gg_rd_u64(b, p + 4).to_int()
  let w = gg_scalar_width(et)
  if w == 0 || cnt < 0 { return ([], -1) }
  if cnt > (b.length() - (p + 12)) / w { return ([], -2) }
  let vals : Array[Int] = []
  for i in 0..<cnt {
    let (v, _) = gg_rd_scalar(b, p + 12 + i * w, et)
    vals.push(v)
  }
  (vals, p + 12 + w * cnt)
}

///| Read a boolean array value, returning (values, new_position).
///| new_position: -1 = not a bool array/malformed, -2 = needs larger buffer.
fn gg_rd_bool_array(b : FixedArray[Byte], p : Int) -> (Array[Bool], Int) {
  if !gg_ok(b, p, 12) { return ([], -2) }
  let et = gg_rd_u32(b, p)
  let cnt = gg_rd_u64(b, p + 4).to_int()
  if et != 7 || cnt < 0 { return ([], -1) }
  if !gg_ok(b, p + 12, cnt) { return ([], -2) }
  let vals : Array[Bool] = []
  for i in 0..<cnt {
    vals.push(b[p + 12 + i].to_int() != 0)
  }
  (vals, p + 12 + cnt)
}

fn gg_parse_meta(path : String, buf : FixedArray[Byte])
  -> Result[GgufMeta, GgufParseFail] {
  if buf.length() < 24 { return Err(GgufNeedMore) }
  if buf[0] != b'G' || buf[1] != b'G' || buf[2] != b'U' || buf[3] != b'F' {
    return Err(GgufBad)
  }
  let version = gg_rd_u32(buf, 4)
  if version != 2 && version != 3 { return Err(GgufBad) }
  let n_tensors = gg_rd_u64(buf, 8).to_int()
  let n_kv = gg_rd_u64(buf, 16).to_int()
  if n_tensors < 0 || n_kv < 0 { return Err(GgufBad) }
  if n_kv > buf.length() / 12 { return Err(GgufNeedMore) }
  let mut p = 24
  let mut arch = ""
  let kvs : Array[GgufIntKv] = []
  let floats : Array[GgufFloatKv] = []
  let bools : Array[GgufBoolArrayKv] = []
  let int_arrays : Array[GgufIntArrayKv] = []
  for _ in 0..<n_kv {
    if !gg_ok(buf, p, 8) { return Err(GgufNeedMore) }
    let nlen = gg_rd_u64(buf, p).to_int()
    if nlen < 0 { return Err(GgufBad) }
    if !gg_ok(buf, p + 8, nlen) { return Err(GgufNeedMore) }
    let key = gg_ascii(buf, p + 8, nlen)
    p = p + 8 + nlen
    if !gg_ok(buf, p, 4) { return Err(GgufNeedMore) }
    let vtype = gg_rd_u32(buf, p)
    p = p + 4
    if key == "general.architecture" && vtype == 8 {
      if !gg_ok(buf, p, 8) { return Err(GgufNeedMore) }
      let slen = gg_rd_u64(buf, p).to_int()
      if slen < 0 { return Err(GgufBad) }
      if !gg_ok(buf, p + 8, slen) { return Err(GgufNeedMore) }
      arch = gg_ascii(buf, p + 8, slen)
      p = p + 8 + slen
    } else if vtype == 9 {
      let (bvals, bnp) = gg_rd_bool_array(buf, p)
      if bnp >= 0 {
        bools.push({ key: key, values: bvals })
        p = bnp
      } else if bnp == -2 {
        return Err(GgufNeedMore)
      } else {
        let (ivals, inp) = gg_rd_int_array(buf, p)
        if inp >= 0 {
          int_arrays.push({ key: key, values: ivals })
          p = inp
        } else if inp == -2 {
          return Err(GgufNeedMore)
        } else {
          let np = gg_skip_value(buf, p, vtype)
          if np == -2 { return Err(GgufNeedMore) }
          if np < 0 { return Err(GgufBad) }
          p = np
        }
      }
    } else if vtype == 6 {
      if !gg_ok(buf, p, 4) { return Err(GgufNeedMore) }
      let bits = gg_rd_u32(buf, p)
      floats.push({ key: key, value: Float::reinterpret_from_int(bits) })
      p = p + 4
    } else if vtype == 0 || vtype == 1 || vtype == 2 || vtype == 3 || vtype == 4 ||
              vtype == 5 || vtype == 7 || vtype == 10 || vtype == 11 {
      let (v, np) = gg_rd_scalar(buf, p, vtype)
      if np < 0 { return Err(GgufNeedMore) }
      p = np
      kvs.push({ key: key, value: v })
    } else {
      let np = gg_skip_value(buf, p, vtype)
      if np == -2 { return Err(GgufNeedMore) }
      if np < 0 { return Err(GgufBad) }
      p = np
    }
  }
  if n_tensors > (buf.length() - p) / 24 { return Err(GgufNeedMore) }
  let tensors : Array[GgufTensor] = []
  for _ in 0..<n_tensors {
    if !gg_ok(buf, p, 8) { return Err(GgufNeedMore) }
    let nlen = gg_rd_u64(buf, p).to_int()
    if nlen < 0 { return Err(GgufBad) }
    if !gg_ok(buf, p + 8, nlen) { return Err(GgufNeedMore) }
    let name = gg_ascii(buf, p + 8, nlen)
    p = p + 8 + nlen
    if !gg_ok(buf, p, 4) { return Err(GgufNeedMore) }
    let nd = gg_rd_u32(buf, p)
    p = p + 4
    if nd < 0 || nd > 8 { return Err(GgufBad) }
    let dims : Array[Int] = []
    for _ in 0..<nd {
      if !gg_ok(buf, p, 8) { return Err(GgufNeedMore) }
      dims.push(gg_rd_u64(buf, p).to_int())
      p = p + 8
    }
    if !gg_ok(buf, p, 4) { return Err(GgufNeedMore) }
    let ttype = gg_rd_u32(buf, p)
    p = p + 4
    if !gg_ok(buf, p, 8) { return Err(GgufNeedMore) }
    let off = gg_rd_u64(buf, p)
    p = p + 8
    tensors.push({ name: name, dims: dims, ggml_type: ttype, offset: off })
  }
  // tensor data starts at the next `general.alignment` boundary (32 by default)
  let mut align = 32
  for kv in kvs {
    if kv.key == "general.alignment" && kv.value > 0 &&
      (kv.value & (kv.value - 1)) == 0 {
      align = kv.value
    }
  }
  let data_off = (p + align - 1) / align * align
  Ok({
    path: path,
    arch: arch,
    kv_ints: kvs,
    kv_floats: floats,
    kv_bool_arrays: bools,
    kv_int_arrays: int_arrays,
    tensors: tensors,
    data_offset: data_off.to_int64(),
  })
}

///| Parse the GGUF header and tensor index.
///| `head_bytes` is only the initial read window: a larger header (for example
///| a huge tokenizer vocabulary) automatically grows the window up to the file
///| size (capped at 512 MiB) instead of failing at a fixed caller limit.
pub fn read_gguf_meta(path : String, head_bytes : Int) -> GgufMeta? {
  let pb = gg_path_bytes(path)
  let fsz = @ffi.moonku_file_size(pb, path.length())
  let max_cap = 512 * 1024 * 1024
  let mut cap = if head_bytes > 0 { head_bytes } else { 16 * 1024 * 1024 }
  if cap > max_cap { cap = max_cap }
  while true {
    if fsz > 0L && fsz < cap.to_int64() { cap = fsz.to_int() }
    if cap < 24 { return None }
    let raw = FixedArray::make(cap, b'\x00')
    let got = @ffi.moonku_read_file_at(pb, path.length(), 0L, raw, cap)
    if got < 24 { return None }
    let buf = if got == cap {
      raw
    } else {
      let b = FixedArray::make(got, b'\x00')
      for i in 0..<got { b[i] = raw[i] }
      b
    }
    match gg_parse_meta(path, buf) {
      Ok(m) => return Some(m)
      Err(GgufBad) => return None
      Err(GgufNeedMore) => {
        if fsz > 0L && cap.to_int64() >= fsz { return None }
        let mut next = cap * 2
        if next <= cap { return None }
        if next > max_cap { next = max_cap }
        if fsz > 0L && next.to_int64() > fsz { next = fsz.to_int() }
        if next <= cap { return None }
        cap = next
      }
    }
  }
  None
}

///| Layer index encoded in a `blk.N....` tensor name, or -1 when absent.
pub fn layer_of(name : String) -> Int {
  if name.length() < 5 { return -1 }
  if name[0].to_int() != 98 || name[1].to_int() != 108 || name[2].to_int() != 107 ||
     name[3].to_int() != 46 {
    return -1
  }
  let mut v = 0
  let mut i = 4
  let mut any = false
  while i < name.length() {
    let c = name[i].to_int()
    if c >= 48 && c <= 57 {
      v = v * 10 + (c - 48)
      any = true
    } else {
      break
    }
    i = i + 1
  }
  if any { v } else { -1 }
}

///| Membership test for an Int array.
pub fn contains_int(a : Array[Int], v : Int) -> Bool {
  for x in a {
    if x == v { return true }
  }
  false
}

///| Sort an Int array ascending (insertion sort into a fresh array).
pub fn sort_ints(a : Array[Int]) -> Array[Int] {
  let out : Array[Int] = []
  for v in a {
    let mut i = out.length()
    while i > 0 && out[i - 1] > v { i = i - 1 }
    out.insert(i, v)
  }
  out
}

///| Distinct layer indices that carry block tensors (blk.N.*), ascending.
///| The GGUF stores tensors in lexicographic layer order (0, 1, 10, 11, ...,
///| 19, 2, 20, ...), so this list MUST be sorted before it is used to index
///| anything: otherwise a layer silently gets another layer's structure.
pub fn gguf_layer_indices(m : GgufMeta) -> Array[Int] {
  let seen : Array[Int] = []
  for t in m.tensors {
    let v = layer_of(t.name)
    if v >= 0 && !contains_int(seen, v) { seen.push(v) }
  }
  sort_ints(seen)
}

///| Layer indices whose tensors include an attention projection.
pub fn gguf_attention_layers(m : GgufMeta) -> Array[Int] {
  let seen : Array[Int] = []
  for t in m.tensors {
    if t.name.contains(".attn_") {
      let v = layer_of(t.name)
      if v >= 0 && !contains_int(seen, v) { seen.push(v) }
    }
  }
  sort_ints(seen)
}

///| Layer indices whose tensors include an SSM path.
pub fn gguf_ssm_layers(m : GgufMeta) -> Array[Int] {
  let seen : Array[Int] = []
  for t in m.tensors {
    if t.name.contains("ssm") {
      let v = layer_of(t.name)
      if v >= 0 && !contains_int(seen, v) { seen.push(v) }
    }
  }
  sort_ints(seen)
}