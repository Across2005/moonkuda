///| GGUF header parser for local model discovery.
///| Reads metadata and tensor shapes only. No weight data is loaded.
///| Implements the same field derivation as tools/export_model_configs.py.

struct Cursor {
  mut pos : Int
  buf : FixedArray[Byte]
  len : Int
}

fn Cursor::u8(self : Cursor) -> Int {
  if self.pos >= self.len { return 0 }
  let v = self.buf[self.pos].to_int()
  self.pos = self.pos + 1
  v
}

fn Cursor::u16(self : Cursor) -> Int {
  let a = self.u8()
  let b = self.u8()
  a | (b << 8)
}

fn Cursor::u32(self : Cursor) -> Int {
  let a = self.u8()
  let b = self.u8()
  let c = self.u8()
  let d = self.u8()
  a | (b << 8) | (c << 16) | (d << 24)
}

fn Cursor::u64(self : Cursor) -> Int {
  let mut v = 0
  for i in 0..<8 {
    let b = self.u8()
    v = v | (b << (i * 8))
  }
  v
}

fn Cursor::str(self : Cursor) -> String {
  let n = self.u64()
  if n <= 0 || n > self.len - self.pos {
    self.pos = self.len
    return ""
  }
  let mut s = ""
  for _ in 0..<n {
    s = s + (self.u8()).unsafe_to_char().to_string()
  }
  s
}

///| GGUF metadata + derived architecture numbers.
pub struct GgufInfo {
  arch : String
  name : String
  dim : Int
  ffn : Int
  n_heads : Int
  n_kv : Int
  head_dim : Int
  layers : Int
  full_attn : Int
  eps : Float
  ctx : Int
  quant : String
  tok_count : Int
  merge_count : Int
  eos : Int
  bos : Int
  expert_count : Int
  expert_used : Int
  ffn_exp : Int
  is_moe : Bool
  ok : Bool
  note : String
}

fn quant_name(ft : Int) -> String {
  match ft {
    0 => "F32"
    1 => "F16"
    2 => "Q4_0"
    3 => "Q4_1"
    4 => "Q5_0"
    5 => "Q5_1"
    6 => "Q8_0"
    7 => "Q8_1"
    8 => "Q2_K"
    9 => "Q3_K_S"
    10 => "Q3_K_M"
    11 => "Q3_K_L"
    12 => "Q4_K_S"
    13 => "Q4_K_M"
    14 => "Q5_K_S"
    15 => "Q5_K_M"
    16 => "Q6_K"
    17 => "Q8_K"
    _ => "UNKNOWN(\{ft})"
  }
}

fn empty_info(note : String) -> GgufInfo {
  {
    arch: "", name: "", dim: 0, ffn: 0, n_heads: 0, n_kv: 0,
    head_dim: 0, layers: 0, full_attn: 0, eps: 0.00001,
    ctx: 0, quant: "", tok_count: 0, merge_count: 0,
    eos: -1, bos: -1, expert_count: 0, expert_used: 0, ffn_exp: 0,
    is_moe: false, ok: false, note,
  }
}

///| Read one GGUF metadata value and return a tagged representation.
///| type 8 = string, 9 = array, 0-7/10-12 = scalars.
struct MetaValue {
  _kind : Int
  num : Int
  flt : Float
  text : String
  arr_len : Int
  _arr_elem_type : Int
  arr_first : Int
}

fn read_meta_value(c : Cursor, vtype : Int) -> MetaValue {
  if vtype == 8 {
    return { _kind: 8, num: 0, flt: 0.0, text: c.str(), arr_len: 0, _arr_elem_type: 0, arr_first: 0 }
  }
  if vtype == 9 {
    let etype = c.u32()
    let n = c.u64()
    let mut first = 0
    if etype == 8 {
      for _ in 0..<n {
        if c.pos >= c.len { break }
        ignore(c.str())
      }
    } else {
      for i in 0..<n {
        if c.pos >= c.len { break }
        let elem = read_meta_value(c, etype)
        if i == 0 { first = elem.num }
      }
    }
    return { _kind: 9, num: 0, flt: 0.0, text: "", arr_len: n, _arr_elem_type: etype, arr_first: first }
  }
  let width = match vtype {
    0 | 1 | 7 => 1
    2 | 3 => 2
    4 | 5 | 6 => 4
    10 | 11 | 12 => 8
    _ => 0
  }
  if width == 0 { return { _kind: vtype, num: 0, flt: 0.0, text: "", arr_len: 0, _arr_elem_type: 0, arr_first: 0 } }
  let raw = if width == 1 {
    c.u8()
  } else if width == 2 {
    c.u16()
  } else if width == 4 {
    c.u32()
  } else {
    c.u64()
  }
  let f = if vtype == 6 || vtype == 12 {
    Float::reinterpret_from_uint(raw.reinterpret_as_uint())
  } else {
    0.0
  }
  { _kind: vtype, num: raw, flt: f, text: "", arr_len: 0, _arr_elem_type: 0, arr_first: 0 }
}

fn block_id(name : String) -> String {
  if !name.has_prefix("blk.") { return "" }
  let mut out = ""
  let mut i = 4
  while i < name.length() && name[i] != '.' {
    out = out + name[i].to_string()
    i = i + 1
  }
  out
}

///| Parse a GGUF header from the first `len` bytes of a file.
pub fn parse_gguf_header(buf : FixedArray[Byte], len : Int) -> GgufInfo {
  if len < 24 { return empty_info("too short") }
  let c : Cursor = { pos: 0, buf, len }
  let m0 = c.u8()
  let m1 = c.u8()
  let m2 = c.u8()
  let m3 = c.u8()
  if m0 != 0x47 || m1 != 0x47 || m2 != 0x55 || m3 != 0x46 {
    return empty_info("bad magic")
  }
  let version = c.u32()
  let n_tensors = c.u64()
  let n_kv = c.u64()

  let mut arch = ""
  let mut name = ""
  let mut dim = 0
  let mut n_heads = 0
  let mut n_kv_heads = 0
  let mut layers = 0
  let mut eps : Float = 0.00001
  let mut ctx = 0
  let mut ft = 0
  let mut tok_count = 0
  let mut merge_count = 0
  let mut eos = -1
  let mut bos = -1
  let mut expert_count = 0
  let mut expert_used = 0
  let mut ffn_exp = 0

  for _ in 0..<n_kv {
    if c.pos >= len { break }
    let key = c.str()
    let vtype = c.u32()
    let v = read_meta_value(c, vtype)
    if key == "general.architecture" {
      arch = v.text
    } else if key == "general.name" {
      name = v.text
    } else if key == "general.file_type" {
      ft = v.num
    } else if key == "tokenizer.ggml.tokens" {
      tok_count = v.arr_len
    } else if key == "tokenizer.ggml.merges" {
      merge_count = v.arr_len
    } else if key == "tokenizer.ggml.eos_token_id" {
      eos = v.num
    } else if key == "tokenizer.ggml.bos_token_id" {
      bos = v.num
    } else if arch != "" {
      let prefix = arch + "."
      if key == prefix + "embedding_length" {
        dim = v.num
      } else if key == prefix + "attention.head_count" {
        n_heads = v.num
      } else if key == prefix + "attention.head_count_kv" {
        // gemma4 stores per-layer kv heads as an array; use the first value.
        n_kv_heads = if v.arr_len > 0 { v.arr_first } else { v.num }
      } else if key == prefix + "block_count" {
        layers = v.num
      } else if key == prefix + "context_length" {
        ctx = v.num
      } else if key == prefix + "attention.layer_norm_rms_epsilon" {
        eps = v.flt
      } else if key == prefix + "expert_count" {
        expert_count = v.num
      } else if key == prefix + "expert_used_count" {
        expert_used = v.num
      } else if key == prefix + "expert_feed_forward_length" {
        ffn_exp = v.num
      }
    }
  }

  // Tensor descriptors: name, n_dims, dims[], type, offset.
  let mut ffn = 0
  let mut head_dim = 0
  let mut has_exps = false
  let q_blocks : Array[String] = []
  let ssm_blocks : Array[String] = []
  for _ in 0..<n_tensors {
    if c.pos >= len { break }
    let tname = c.str()
    let ndims = c.u32()
    let dims : Array[Int] = []
    for _ in 0..<ndims { dims.push(c.u64()) }
    ignore(c.u32()) // ggml type
    ignore(c.u64()) // relative offset

    // Exact gate weight: gemma4 also has ffn_gate_inp / ffn_gate_up_exps,
    // which must not be mistaken for the dense gate projection.
    if tname.has_suffix(".ffn_gate.weight") && ffn == 0 && dims.length() > 0 {
      ffn = dims[dims.length() - 1]
    }
    if tname.has_suffix(".attn_q_norm.weight") && head_dim == 0 && dims.length() > 0 {
      head_dim = dims[0]
    }
    if tname.contains("_exps.") { has_exps = true }
    let bid = block_id(tname)
    if bid != "" {
      if tname.has_suffix(".attn_q.weight") { q_blocks.push(bid) }
      if tname.contains(".ssm_") { ssm_blocks.push(bid) }
    }
  }
  let is_moe = has_exps && expert_count > 0
  let mut full_attn = 0
  for b in q_blocks {
    let mut in_ssm = false
    for s in ssm_blocks { if s == b { in_ssm = true } }
    if !in_ssm { full_attn = full_attn + 1 }
  }
  if head_dim == 0 && n_heads > 0 { head_dim = dim / n_heads }

  {
    arch, name, dim, ffn, n_heads, n_kv: n_kv_heads, head_dim,
    layers, full_attn, eps, ctx, quant: quant_name(ft),
    tok_count, merge_count, eos, bos,
    expert_count, expert_used, ffn_exp, is_moe,
    ok: true, note: "gguf-v\{version}",
  }
}
