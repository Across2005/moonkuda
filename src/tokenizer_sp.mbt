///| SentencePiece-style BPE tokenizer path (Metaspace marker U+2581, byte
///| fallback tokens `<0xXX>`), used by the Nanbeige MKT1 tokenizer.
///| The GPT-2 byte-unicode path in tokenizer.mbt is left untouched.

fn sp_hex_val(c : Int) -> Int {
  if c >= 48 && c <= 57 { return c - 48 }
  if c >= 65 && c <= 70 { return c - 55 }
  if c >= 97 && c <= 102 { return c - 87 }
  -1
}

fn sp_byte_token(b : Int) -> String {
  let hex = "0123456789ABCDEF"
  let hi = hex[(b >> 4) & 15].to_int().unsafe_to_char().to_string()
  let lo = hex[b & 15].to_int().unsafe_to_char().to_string()
  "<0x" + hi + lo + ">"
}

///| Split UTF-8 bytes into per-codepoint byte chunks.
fn sp_split_utf8(bytes : Array[Int]) -> Array[Array[Int]] {
  let out : Array[Array[Int]] = []
  let mut i = 0
  while i < bytes.length() {
    let b0 = bytes[i]
    let n = if b0 < 0x80 {
      1
    } else if b0 >= 0xC0 && b0 < 0xE0 {
      2
    } else if b0 >= 0xE0 && b0 < 0xF0 {
      3
    } else if b0 >= 0xF0 {
      4
    } else {
      1
    }
    let chunk : Array[Int] = []
    let mut j = 0
    while j < n && i + j < bytes.length() {
      chunk.push(bytes[i + j])
      j += 1
    }
    out.push(chunk)
    i += n
  }
  out
}

///| Metaspace transform: replace ASCII space with U+2581 and prepend U+2581
///| when the text does not start with a space (prepend_scheme="first").
fn sp_metaspace_bytes(text : String) -> Array[Int] {
  let raw = tk_utf8_bytes(text)
  let out : Array[Int] = []
  if raw.length() == 0 || raw[0] != 32 {
    out.push(0xE2)
    out.push(0x96)
    out.push(0x81)
  }
  for b in raw {
    if b == 32 {
      out.push(0xE2)
      out.push(0x96)
      out.push(0x81)
    } else {
      out.push(b)
    }
  }
  out
}

///| Encode text with SentencePiece-style BPE + byte fallback. Honors the
///| MKT1 add_bos/add_eos flags.
pub fn encode_sp(tk : Tokenizer, text : String) -> Array[Int] {
  let out : Array[Int] = []
  if !tk.ok { return out }
  if tk.add_bos && tk.bos >= 0 { out.push(tk.bos) }
  let mbytes = sp_metaspace_bytes(text)
  let chunks = sp_split_utf8(mbytes)
  let mut pieces : Array[String] = []
  for chunk in chunks {
    let c = tk_utf8_string(chunk)
    if tk.token_ids.contains(c) {
      pieces.push(c)
    } else {
      for b in chunk { pieces.push(sp_byte_token(b)) }
    }
  }
  while pieces.length() > 1 {
    let mut best_rank = -1
    let mut best_idx = -1
    for i in 0..<(pieces.length() - 1) {
      let key = pieces[i] + " " + pieces[i + 1]
      match tk.merge_ranks.get(key) {
        Some(r) =>
          if best_rank < 0 || r < best_rank {
            best_rank = r
            best_idx = i
          }
        None => ()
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
      None => out.push(0)
    }
  }
  if tk.add_eos && tk.eos >= 0 { out.push(tk.eos) }
  out
}

///| Decode SentencePiece tokens: `<0xXX>` -> raw byte, U+2581 -> space,
///| strip one leading space (matching the HF decoder Strip/Fuse chain).
pub fn decode_sp(tk : Tokenizer, ids : Array[Int]) -> String {
  let bytes : Array[Int] = []
  for id in ids {
    if id >= 0 && id < tk.tokens.length() {
      let tok = tk.tokens[id]
      let mut handled = false
      if tok.length() == 6 && tok[0].to_int() == 60 && tok[1].to_int() == 48 &&
        tok[2].to_int() == 120 && tok[5].to_int() == 62 {
        let hi = sp_hex_val(tok[3].to_int())
        let lo = sp_hex_val(tok[4].to_int())
        if hi >= 0 && lo >= 0 {
          bytes.push(hi * 16 + lo)
          handled = true
        }
      }
      if !handled {
        let tb = tk_utf8_bytes(tok)
        let mut i = 0
        while i < tb.length() {
          if i + 2 < tb.length() && tb[i] == 0xE2 && tb[i + 1] == 0x96 &&
            tb[i + 2] == 0x81 {
            bytes.push(32)
            i += 3
          } else {
            bytes.push(tb[i])
            i += 1
          }
        }
      }
    }
  }
  let mut start = 0
  if bytes.length() > 0 && bytes[0] == 32 { start = 1 }
  let out : Array[Int] = []
  for i in start..<bytes.length() { out.push(bytes[i]) }
  tk_utf8_string(out)
}

test "sentencepiece tokenizer encode/decode" {
  let tks : Array[String] = [
    "<unk>", "<s>", "</s>", "<0x0A>", "\u{2581}", "\u{2581}H", "i",
    "\u{2581}Hi", "a", "\u{2581}a", "\u{4f60}", "\u{597d}", "\u{2581}\u{4f60}",
    "\u{2581}\u{4f60}\u{597d}", "H",
  ]
  let tk : Tokenizer = {
    tokens: tks,
    token_ids: Map([], capacity=32),
    merge_ranks: Map([], capacity=16),
    bos: 1,
    eos: 2,
    add_bos: true,
    add_eos: false,
    ok: true,
    note: "test",
    kind: TokenizerKind::SentencePieceBpe,
  }
  for i, t in tks { tk.token_ids.set(t, i) }
  tk.merge_ranks.set("\u{2581} H", 0)
  tk.merge_ranks.set("\u{2581}H i", 1)
  tk.merge_ranks.set("\u{2581} \u{4f60}", 2)
  tk.merge_ranks.set("\u{2581}\u{4f60} \u{597d}", 3)
  assert_eq(encode_sp(tk, "Hi"), [1, 7])
  assert_eq(encode_sp(tk, "Hi\n"), [1, 7, 3])
  assert_eq(encode_sp(tk, "\u{4f60}\u{597d}"), [1, 13])
  assert_eq(decode_sp(tk, [7, 3]), "Hi\n")
  assert_eq(decode_sp(tk, [13]), "\u{4f60}\u{597d}")
  assert_eq(decode_sp(tk, [7, 3, 13]), "Hi\n \u{4f60}\u{597d}")
  // Unified entry dispatches on Tokenizer.kind.
  assert_eq(encode(tk, "Hi"), [1, 7])
  assert_eq(encode(tk, "\u{4f60}\u{597d}"), [1, 13])
  assert_eq(decode(tk, [7, 3]), "Hi\n")
  assert_eq(decode(tk, [13]), "\u{4f60}\u{597d}")
}
