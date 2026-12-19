///| Load catalog.json into typed entries for the HTTP service.
///| Uses core/json; malformed catalogs are rejected with an empty result.

pub fn load_catalog(path : String) -> Array[ModelEntry] {
  let p = cat_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 || sz > 16 * 1024 * 1024 { return [] }
  let buf = FixedArray::make(sz.to_int(), b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, sz.to_int()) != sz.to_int() { return [] }
  let mut text = ""
  for i in 0..<sz.to_int() {
    text = text + (buf[i].to_int()).unsafe_to_char().to_string()
  }
  let parsed = @json.parse(text) catch {
    (_ : @json.ParseError) => return []
  }
  let models = (if parsed is Object(__obj) { __obj.get("models") } else { None })
  if models is None { return [] }
  guard models is Some(models_json) else { return [] }
  let arr = (if models_json is Array(__arr) { Some(__arr) } else { None })
  guard arr is Some(items) else { return [] }
  let out : Array[ModelEntry] = []
  for item in items {
    let key = json_str(item, "key")
    let gguf = json_str(item, "gguf")
    if key.length() == 0 || gguf.length() == 0 { continue }
    out.push({
      key, label: json_str(item, "label"), gguf,
      arch: json_str(item, "arch"), quant: json_str(item, "quant"),
      dim: json_int(item, "dim"), ffn: json_int(item, "ffn"),
      n_heads: json_int(item, "n_heads"), n_kv_heads: json_int(item, "n_kv_heads"),
      head_dim: json_int(item, "head_dim"), layers: json_int(item, "layers"),
      full_attn: json_int(item, "full_attn"),
      eps: 0.000001, ctx: json_int(item, "ctx"),
      tok_count: json_int(item, "tok_count"), merge_count: json_int(item, "merge_count"),
      eos: json_int(item, "eos"), bos: json_int(item, "bos"),
      expert_count: json_int(item, "expert_count"),
      expert_used: json_int(item, "expert_used"),
      ffn_exp: json_int(item, "ffn_exp"),
      is_moe: json_bool(item, "is_moe"),
      snapshot: json_str(item, "snapshot"),
      snapshot_ready: json_bool(item, "snapshot_ready"),
      gidx: json_str(item, "gidx"),
      tree_path: json_str(item, "tree_path"),
      capability: json_str(item, "capability"),
      missing_nodes: json_str_array_field(item, "missing_nodes"),
    })
  }
  out
}

fn json_str(j : Json, key : String) -> String {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}

fn json_int(j : Json, key : String) -> Int {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { Number(n, ..) => n.to_int(); _ => 0 }
    None => 0
  }
}

fn json_bool(j : Json, key : String) -> Bool {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { True => true; False => false; _ => false }
    None => false
  }
}

fn json_str_array_field(j : Json, key : String) -> Array[String] {
  let out : Array[String] = []
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) =>
      match (if v is Array(__arr) { Some(__arr) } else { None }) {
        Some(arr) =>
          for item in arr {
            match item {
              String(s) => out.push(s)
              _ => ()
            }
          }
        None => ()
      }
    None => ()
  }
  out
}
