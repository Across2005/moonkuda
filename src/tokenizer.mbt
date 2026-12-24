///| MKT1 tokenizer: GGUF-exported BPE vocab + merges, pure MoonBit.
///| Encoding uses merge-rank BPE over UTF-8 byte tokens.

///| L42 Phase 4: tokenizer family tree. Both families read MKT1 files but
///| differ in pre-tokenization and byte fallback (GPT-2 byte-unicode vs
///| SentencePiece Metaspace + `<0xXX>`).
pub(all) enum TokenizerKind {
  Gpt2ByteBpe
  SentencePieceBpe
}

pub fn tokenizer_kind_name(kind : TokenizerKind) -> String {
  match kind {
    TokenizerKind::Gpt2ByteBpe => "gpt2_bpe"
    TokenizerKind::SentencePieceBpe => "sentencepiece_bpe"
  }
}

pub struct Tokenizer {
  tokens : Array[String]
  token_ids : Map[String, Int]
  merge_ranks : Map[String, Int]
  bos : Int
  eos : Int
  add_bos : Bool
  add_eos : Bool
  ok : Bool
  note : String
  kind : TokenizerKind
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

///| Decode a byte range as UTF-8 text. The vocab and merge strings are
///| UTF-8 encoded; treating every byte as its own code point would corrupt
///| multi-byte characters such as the space marker.
fn bytes_to_str(b : FixedArray[Byte], p : Int, n : Int) -> String {
  let bytes : Array[Int] = []
  for i in 0..<n { bytes.push(b[p + i].to_int() & 0xFF) }
  tk_utf8_string(bytes)
}

///| Detect the tokenizer family from MKT1 vocabulary content. SentencePiece
///| vocabularies carry the Metaspace marker U+2581 and/or `<0xXX>` fallback
///| tokens; GPT-2 byte-unicode vocabularies do not.
fn tk_detect_kind(tokens : Array[String]) -> TokenizerKind {
  for tok in tokens {
    if tok.contains("\u{2581}") || tok.contains("<0x") || tok.contains("<0X") {
      return TokenizerKind::SentencePieceBpe
    }
  }
  TokenizerKind::Gpt2ByteBpe
}

fn tk_invalid(note : String) -> Tokenizer {
  { tokens: [], token_ids: Map([], capacity=8), merge_ranks: Map([], capacity=8),
    bos: 0, eos: 0, add_bos: false, add_eos: false, ok: false,
    note, kind: TokenizerKind::Gpt2ByteBpe }
}

///| Load an MKT1 file. Returns ok=false tokenizer on any format error.
pub fn load_tokenizer(path : String, cap : Int) -> Tokenizer {
  let p = tk_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 || sz > cap.to_int64() {
    return { tokens: [], token_ids: Map([], capacity=8), merge_ranks: Map([], capacity=8),
      bos: 0, eos: 0, add_bos: false, add_eos: false, ok: false,
      note: "file missing or too large", kind: TokenizerKind::Gpt2ByteBpe }
  }
  let buf = FixedArray::make(sz.to_int(), b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, sz.to_int()) != sz.to_int() {
    return { tokens: [], token_ids: Map([], capacity=8), merge_ranks: Map([], capacity=8),
      bos: 0, eos: 0, add_bos: false, add_eos: false, ok: false,
      note: "read failed", kind: TokenizerKind::Gpt2ByteBpe }
  }
  if sz.to_int() < 24 || buf[0].to_int() != 77 || buf[1].to_int() != 75 ||
     buf[2].to_int() != 84 || buf[3].to_int() != 49 {
    return { tokens: [], token_ids: Map([], capacity=8), merge_ranks: Map([], capacity=8),
      bos: 0, eos: 0, add_bos: false, add_eos: false, ok: false,
      note: "bad magic", kind: TokenizerKind::Gpt2ByteBpe }
  }
  let size = sz.to_int()
  let mut pos = 8
  let n_tokens = rd_u64(buf, pos)
  pos = pos + 8
  if n_tokens < 0 || n_tokens > size { return tk_invalid("bad token count") }
  let tokens : Array[String] = []
  let ids : Map[String, Int] = Map([], capacity=8)
  for _ in 0..<n_tokens {
    if pos + 4 > size { return tk_invalid("truncated token table") }
    let len = tk_rd_u32(buf, pos)
    pos = pos + 4
    if len < 0 || pos + len > size { return tk_invalid("truncated token entry") }
    let tok = bytes_to_str(buf, pos, len)
    pos = pos + len
    tokens.push(tok)
    ids.set(tok, tokens.length() - 1)
  }
  if pos + 8 > size { return tk_invalid("truncated merge table") }
  let n_merges = rd_u64(buf, pos)
  pos = pos + 8
  if n_merges < 0 || n_merges > size { return tk_invalid("bad merge count") }
  let ranks : Map[String, Int] = Map([], capacity=8)
  for i in 0..<n_merges {
    if pos + 4 > size { return tk_invalid("truncated merge table") }
    let len = tk_rd_u32(buf, pos)
    pos = pos + 4
    if len < 0 || pos + len > size { return tk_invalid("truncated merge entry") }
    let m = bytes_to_str(buf, pos, len)
    pos = pos + len
    ranks.set(m, i)
  }
  if pos + 8 > size { return tk_invalid("truncated header tail") }
  let bos = rd_u32(buf, pos)
  let eos = rd_u32(buf, pos + 4)
  let mut add_bos = false
  let mut add_eos = false
  if pos + 10 <= sz.to_int() {
    add_bos = buf[pos + 8].to_int() != 0
    add_eos = buf[pos + 9].to_int() != 0
  }
  let kind = tk_detect_kind(tokens)
  {
    tokens, token_ids: ids, merge_ranks: ranks, bos, eos, add_bos, add_eos,
    ok: true, note: "tokens=\{n_tokens} merges=\{n_merges} kind=\{tokenizer_kind_name(kind)}",
    kind,
  }
}

fn merge_key(a : String, b : String) -> String { a + " " + b }

///| GPT-2 byte-unicode BPE encoder (the original MKT1 path).
fn encode_gpt2(tk : Tokenizer, text : String) -> Array[Int] {
  let out : Array[Int] = []
  if !tk.ok { return out }
  // start from byte-level tokens: the vocab stores raw UTF-8 bytes, so the
  // text must be encoded to UTF-8 bytes first (one vocab entry per byte).
  let mut pieces : Array[String] = []
  for b in tk_utf8_bytes(text) {
    let ch = (tk_byte_to_unicode(b)).unsafe_to_char().to_string()
    if tk.token_ids.contains(ch) { pieces.push(ch) }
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

///| GPT-2 byte-to-unicode mapping used by GGUF vocabularies: printable
///| ASCII maps to itself, every other byte maps to U+0100 + index.
fn tk_byte_to_unicode(b : Int) -> Int {
  if b >= 33 && b <= 126 { return b }
  if b >= 161 && b <= 172 { return b }
  if b >= 174 && b <= 255 { return b }
  if b <= 32 { return 256 + b }
  256 + 33 + (b - 127)
}

///| Inverse of tk_byte_to_unicode. Returns -1 for unknown code points.
fn tk_unicode_to_byte(u : Int) -> Int {
  if u >= 33 && u <= 126 { return u }
  if u >= 161 && u <= 172 { return u }
  if u >= 174 && u <= 255 { return u }
  if u >= 256 && u <= 288 { return u - 256 }
  if u >= 289 && u <= 417 { return 127 + (u - 289) }
  -1
}

///| UTF-8 encode a MoonBit string into bytes.
///| Handles surrogate pairs so astral characters survive the round trip.
fn tk_utf8_bytes(s : String) -> Array[Int] {
  let out : Array[Int] = []
  let mut i = 0
  while i < s.length() {
    let cp = s[i].to_int()
    if cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.length() {
      let lo = s[i + 1].to_int()
      if lo >= 0xDC00 && lo <= 0xDFFF {
        let full = 0x10000 + ((cp - 0xD800) * 0x400) + (lo - 0xDC00)
        out.push(0xF0 | (full >> 18))
        out.push(0x80 | ((full >> 12) & 0x3F))
        out.push(0x80 | ((full >> 6) & 0x3F))
        out.push(0x80 | (full & 0x3F))
        i = i + 2
        continue
      }
    }
    if cp < 0x80 {
      out.push(cp)
    } else if cp < 0x800 {
      out.push(0xC0 | (cp >> 6))
      out.push(0x80 | (cp & 0x3F))
    } else if cp < 0x10000 {
      out.push(0xE0 | (cp >> 12))
      out.push(0x80 | ((cp >> 6) & 0x3F))
      out.push(0x80 | (cp & 0x3F))
    } else {
      out.push(0xF0 | (cp >> 18))
      out.push(0x80 | ((cp >> 12) & 0x3F))
      out.push(0x80 | ((cp >> 6) & 0x3F))
      out.push(0x80 | (cp & 0x3F))
    }
    i = i + 1
  }
  out
}

///| UTF-8 decode bytes into a MoonBit string.
///| Malformed sequences become U+FFFD instead of corrupting the text.
fn tk_utf8_string(bytes : Array[Int]) -> String {
  let mut out = ""
  let mut i = 0
  while i < bytes.length() {
    let b0 = bytes[i]
    if b0 < 0x80 {
      out = out + (b0).unsafe_to_char().to_string()
      i = i + 1
    } else if b0 >= 0xC0 && b0 < 0xE0 && i + 1 < bytes.length() {
      let cp = ((b0 & 0x1F) << 6) | (bytes[i + 1] & 0x3F)
      out = out + (cp).unsafe_to_char().to_string()
      i = i + 2
    } else if b0 >= 0xE0 && b0 < 0xF0 && i + 2 < bytes.length() {
      let cp = ((b0 & 0x0F) << 12) | ((bytes[i + 1] & 0x3F) << 6) | (bytes[i + 2] & 0x3F)
      out = out + (cp).unsafe_to_char().to_string()
      i = i + 3
    } else if b0 >= 0xF0 && i + 3 < bytes.length() {
      let cp = ((b0 & 0x07) << 18) | ((bytes[i + 1] & 0x3F) << 12) |
        ((bytes[i + 2] & 0x3F) << 6) | (bytes[i + 3] & 0x3F)
      out = out + (cp).unsafe_to_char().to_string()
      i = i + 4
    } else {
      out = out + "\u{FFFD}"
      i = i + 1
    }
  }
  out
}

///| GPT-2 byte-unicode BPE decoder.
///| Every vocab entry holds raw UTF-8 bytes (one byte per code unit), so the
///| bytes are concatenated first and decoded as UTF-8 afterwards. Concatenating
///| the code units directly would mojibake every multi-byte character.
fn decode_gpt2(tk : Tokenizer, ids : Array[Int]) -> String {
  let bytes : Array[Int] = []
  for id in ids {
    if id >= 0 && id < tk.tokens.length() {
      let tok = tk.tokens[id]
      for i in 0..<tok.length() {
        let b = tk_unicode_to_byte(tok[i].to_int())
        if b >= 0 { bytes.push(b) }
      }
    }
  }
  tk_utf8_string(bytes)
}

///| L42 Phase 4 unified tokenizer entry: dispatch on `Tokenizer.kind`.
pub fn encode(tk : Tokenizer, text : String) -> Array[Int] {
  match tk.kind {
    TokenizerKind::Gpt2ByteBpe => encode_gpt2(tk, text)
    TokenizerKind::SentencePieceBpe => encode_sp(tk, text)
  }
}

///| L42 Phase 4 unified decoder entry: dispatch on `Tokenizer.kind`.
pub fn decode(tk : Tokenizer, ids : Array[Int]) -> String {
  match tk.kind {
    TokenizerKind::Gpt2ByteBpe => decode_gpt2(tk, ids)
    TokenizerKind::SentencePieceBpe => decode_sp(tk, ids)
  }
}

test "tokenizer byte round trip keeps ASCII intact" {
  let tk = load_tokenizer("E:/model/_snapshots/.moonkuda/qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf.mkt1", 400000000)
  assert_eq(tk.ok, true)
  let text = "The capital of France is Paris."
  let ids = encode(tk, text)
  assert_true(ids.length() > 0)
  assert_eq(decode(tk, ids), text)
}

test "tokenizer byte round trip keeps multibyte text intact" {
  let tk = load_tokenizer("E:/model/_snapshots/.moonkuda/qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf.mkt1", 400000000)
  assert_eq(tk.ok, true)
  let text = "\u{4f60}\u{597d}\u{4e16}\u{754c}"
  let ids = encode(tk, text)
  assert_true(ids.length() > 0)
  let back = decode(tk, ids)
  assert_eq(back, text)
  assert_false(back.contains("\u{c3}"))
}
