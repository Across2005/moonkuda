///| MKT1 tokenizer: GGUF-exported BPE vocab + merges, pure MoonBit.
///| Encoding uses merge-rank BPE over UTF-8 byte tokens.

pub struct Tokenizer {
  tokens : Array[String]
  token_ids : Map[String, Int]
  merge_ranks : Map[String, Int]
  bos : Int
  eos : Int
  ok : Bool
  note : String
}

fn tk_path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() { b[i] = (path[i].to_uint() & 0xFF).to_byte() }
  b
}

fn tk_rd_u32(b : FixedArray[Byte], p : Int) -> Int {
  b[p].to_int() | (b[p + 1].to_int() << 8) |
  (b[p + 2].to_int() << 16) | (b[p + 3].to_int() << 24)
}

fn rd_u64(b : FixedArray[Byte], p : Int) -> Int {
  let mut v = 0
  for i in 0..<8 { v = v | (b[p + i].to_int() << (i * 8)) }
  v
}

fn bytes_to_str(b : FixedArray[Byte], p : Int, n : Int) -> String {
  let mut s = ""
  for i in 0..<n { s = s + Char::from_int(b[p + i].to_int()).to_string() }
  s
}

///| Load an MKT1 file. Returns ok=false tokenizer on any format error.
pub fn load_tokenizer(path : String, cap : Int) -> Tokenizer {
  let p = tk_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 || sz > cap.to_int64() {
    return { tokens: [], token_ids: Map::new(), merge_ranks: Map::new(),
      bos: 0, eos: 0, ok: false, note: "file missing or too large" }
  }
  let buf = FixedArray::make(sz.to_int(), b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, sz.to_int()) != sz.to_int() {
    return { tokens: [], token_ids: Map::new(), merge_ranks: Map::new(),
      bos: 0, eos: 0, ok: false, note: "read failed" }
  }
  if sz.to_int() < 24 || buf[0].to_int() != 77 || buf[1].to_int() != 75 ||
     buf[2].to_int() != 84 || buf[3].to_int() != 49 {
    return { tokens: [], token_ids: Map::new(), merge_ranks: Map::new(),
      bos: 0, eos: 0, ok: false, note: "bad magic" }
  }
  var pos = 8
  let n_tokens = rd_u64(buf, pos)
  pos = pos + 8
  let tokens : Array[String] = []
  let ids : Map[String, Int] = Map::new()
  for _ in 0..<n_tokens {
    let len = tk_rd_u32(buf, pos)
    pos = pos + 4
    let tok = bytes_to_str(buf, pos, len)
    pos = pos + len
    tokens.push(tok)
    ids.set(tok, tokens.length() - 1)
  }
  let n_merges = rd_u64(buf, pos)
  pos = pos + 8
  let ranks : Map[String, Int] = Map::new()
  for i in 0..<n_merges {
    let len = tk_rd_u32(buf, pos)
    pos = pos + 4
    let m = bytes_to_str(buf, pos, len)
    pos = pos + len
    ranks.set(m, i)
  }
  let bos = rd_u32(buf, pos)
  let eos = rd_u32(buf, pos + 4)
  {
    tokens, token_ids: ids, merge_ranks: ranks, bos, eos,
    ok: true, note: "tokens=\{n_tokens} merges=\{n_merges}",
  }
}

fn merge_key(a : String, b : String) -> String { a + " " + b }

///| Encode text to token ids with merge-rank BPE.
pub fn encode(tk : Tokenizer, text : String) -> Array[Int] {
  let out : Array[Int] = []
  if !tk.ok { return out }
  // start from byte-level tokens (ASCII fast path; UTF-8 bytes map to tokens)
  let mut pieces : Array[String] = []
  for i in 0..<text.length() {
    let code = text[i].to_int()
    let ch = Char::from_int(code).to_string()
    if tk.token_ids.contains(ch) {
      pieces.push(ch)
    } else {
      // emit raw byte as a token string if present
      let b = Char::from_int(code & 0xFF).to_string()
      if tk.token_ids.contains(b) { pieces.push(b) }
    }
  }
  // greedily merge adjacent pairs using the lowest merge rank
  while pieces.length() > 1 {
    let mut best_rank = -1
    let mut best_idx = -1
    for i in 0..<(pieces.length() - 1) {
      let key = merge_key(pieces[i], pieces[i + 1])
      match tk.merge_ranks.get(key) {
        Some(r) => if best_rank < 0 || r < best_rank {
          best_rank = r
          best_idx = i
        }
        None => ignore(())
      }
    }
    if best_idx < 0 { break }
    let merged = pieces[best_idx] + pieces[best_idx + 1]
    let next : Array[String] = []
    for i in 0..<pieces.length() {
      if i == best_idx {
        next.push(merged)
      } else if i != best_idx + 1 {
        next.push(pieces[i])
      }
    }
    pieces = next
  }
  for p in pieces {
    match tk.token_ids.get(p) {
      Some(id) => out.push(id)
      None => ignore(())
    }
  }
  out
}

///| Decode token ids back to text.
pub fn decode(tk : Tokenizer, ids : Array[Int]) -> String {
  let mut out = ""
  for id in ids {
    if id >= 0 && id < tk.tokens.length() { out = out + tk.tokens[id] }
  }
  out
}
