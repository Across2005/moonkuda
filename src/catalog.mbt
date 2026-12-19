///| Local model catalog: recursive GGUF discovery + JSON persistence.
///| Discovery never exports snapshots: it only records their state.

pub struct ModelEntry {
  key : String
  label : String
  gguf : String
  arch : String
  quant : String
  dim : Int
  ffn : Int
  n_heads : Int
  n_kv_heads : Int
  head_dim : Int
  layers : Int
  full_attn : Int
  eps : Float
  ctx : Int
  tok_count : Int
  merge_count : Int
  eos : Int
  bos : Int
  expert_count : Int
  expert_used : Int
  ffn_exp : Int
  is_moe : Bool
  snapshot : String
  snapshot_ready : Bool
  gidx : String
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

fn cat_path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() {
    b[i] = (path[i].to_uint() & 0xFF).to_byte()
  }
  b
}

///| Read at most `cap` bytes of a file. Returns None when path is missing.
fn read_head(path : String, cap : Int) -> (FixedArray[Byte], Int)? {
  let p = cat_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 { return None }
  let n = if sz < cap.to_int64() { sz.to_int() } else { cap }
  let buf = FixedArray::make(n, b'\x00')
  let got = @ffi.moonku_read_file(p, path.length(), buf, n)
  if got != n { return None }
  Some((buf, n))
}

fn tail_from(path : String, start : Int) -> String {
  let mut out = ""
  for i in start..<path.length() { out = out + (path[i].to_int()).unsafe_to_char().to_string() }
  out
}

fn base_name(path : String) -> String {
  let mut last = 0
  for i in 0..<path.length() {
    if path[i] == '/' || path[i] == '\\' { last = i + 1 }
  }
  tail_from(path, last)
}

fn join_path(dir : String, name : String) -> String {
  if dir.length() > 0 && (dir[dir.length() - 1] == '/' || dir[dir.length() - 1] == '\\') {
    dir + name
  } else {
    dir + "/" + name
  }
}

fn normalize_key(name : String) -> String {
  let mut out = ""
  let mut prev_dash = false
  for i in 0..<name.length() {
    let code = name[i].to_int()
    let lower = if code >= 65 && code <= 90 { code + 32 } else { code }
    let ok = (lower >= 97 && lower <= 122) || (lower >= 48 && lower <= 57)
    if ok {
      out = out + (lower).unsafe_to_char().to_string()
      prev_dash = false
    } else if !prev_dash && out.length() > 0 {
      out = out + "-"
      prev_dash = true
    }
  }
  if out.length() > 0 && out[out.length() - 1].to_int() == 45 {
    let mut trimmed = ""
    for i in 0..<(out.length() - 1) { trimmed = trimmed + out[i].to_string() }
    trimmed
  } else {
    out
  }
}

fn safe_label(info : GgufInfo, fallback : String) -> String {
  if info.name.length() > 0 { info.name } else { fallback }
}

fn is_gguf(name : String) -> Bool {
  let n = name.length()
  if n < 5 { return false }
  name[n - 5].to_int() == 46 && name[n - 4].to_int() == 103 &&
  name[n - 3].to_int() == 103 && name[n - 2].to_int() == 117 &&
  name[n - 1].to_int() == 102
}

///| Recursively scan one root up to `max_depth`. Skips dot-directories.
pub fn scan_root(root : String, max_depth : Int, out : Array[String]) -> Unit {
  scan_dir(root, max_depth, out)
}

fn scan_dir(dir : String, depth : Int, out : Array[String]) -> Unit {
  if depth < 0 { return }
  let handles = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_dir_open(handles, cat_path_bytes(dir), dir.length())
  if rc != 0 { return }
  let h = handles[0]
  let namebuf = FixedArray::make(512, b'\x00')
  let isdir = FixedArray::make(1, 0)
  while true {
    let n = @ffi.moonku_dir_next(h, namebuf, namebuf.length(), isdir)
    if n <= 0 { break }
    let mut name = ""
    for i in 0..<n { name = name + (namebuf[i].to_int()).unsafe_to_char().to_string() }
    if name == "." || name == ".." { continue }
    if name.length() > 0 && name[0].to_int() == 46 { continue }
    let full = join_path(dir, name)
    if isdir[0] == 1 {
      scan_dir(full, depth - 1, out)
    } else if is_gguf(name) {
      out.push(full)
    }
  }
  ignore(@ffi.moonku_dir_close(h))
}

///| Infer quantization label from filename (GGUF files may omit file_type).
fn infer_quant(name : String) -> String {
  let upper = name.to_upper()
  if upper.contains("-Q8_0") || upper.contains("_Q8_0") { return "Q8_0" }
  if upper.contains("-Q4_K_M") || upper.contains("_Q4_K_M") { return "Q4_K_M" }
  if upper.contains("-Q4_K_S") || upper.contains("_Q4_K_S") { return "Q4_K_S" }
  if upper.contains("-Q5_K_M") || upper.contains("_Q5_K_M") { return "Q5_K_M" }
  if upper.contains("-Q6_K") || upper.contains("_Q6_K") { return "Q6_K" }
  if upper.contains("-F16") || upper.contains("_F16") { return "F16" }
  if upper.contains("-F32") || upper.contains("_F32") { return "F32" }
  ""
}

///| Build a catalog entry from a GGUF path. Returns None for non-GGUF files.
pub fn inspect_model(path : String, snapshot_root : String) -> ModelEntry? {
  let head_opt = read_head(path, 32 * 1024 * 1024)
  guard head_opt is Some(head) else { return None }
  let info = parse_gguf_header(head.0, head.1)
  if !info.ok { return None }
  let label = safe_label(info, base_name(path))
  let fname = base_name(path)
  let quant_by_name = infer_quant(fname)
  let final_quant = if quant_by_name != "" { quant_by_name } else { info.quant }
  let key_base = info.name + "-" + fname
  let key = normalize_key(key_base)
  let final_key = if key.length() > 0 { key } else { normalize_key(base_name(path)) }
  let snap = join_path(snapshot_root, final_key + ".bin")
  let snap_size = @ffi.moonku_file_size(cat_path_bytes(snap), snap.length())
  let cap : SpecCapability = if snap_size > 0 {
    spec_capability_for_path(snap)
  } else {
    {
      ok: false,
      tree_path: "",
      capability: "meta-only",
      missing_nodes: [],
    }
  }
  Some({
    key: final_key, label, gguf: path, arch: info.arch, quant: final_quant,
    dim: info.dim, ffn: info.ffn, n_heads: info.n_heads,
    n_kv_heads: info.n_kv, head_dim: info.head_dim,
    layers: info.layers, full_attn: info.full_attn, eps: info.eps,
    ctx: info.ctx, tok_count: info.tok_count, merge_count: info.merge_count,
    eos: info.eos, bos: info.bos,
    expert_count: info.expert_count, expert_used: info.expert_used,
    ffn_exp: info.ffn_exp, is_moe: info.is_moe,
    snapshot: snap, snapshot_ready: snap_size > 0, gidx: "",
    tree_path: cap.tree_path, capability: cap.capability,
    missing_nodes: cap.missing_nodes,
  })
}

fn json_escape(s : String) -> String {
  let mut out = ""
  for i in 0..<s.length() {
    let code = s[i].to_int()
    if code == 34 {
      out = out + "\\\""
    } else if code == 92 {
      out = out + "\\\\"
    } else if code == 10 {
      out = out + "\\n"
    } else {
      out = out + (code).unsafe_to_char().to_string()
    }
  }
  out
}

fn f32_str(x : Float) -> String {
  let mut s = x.to_string()
  if !s.contains(".") { s = s + ".0" }
  s
}

fn cat_str_array_json(items : Array[String]) -> String {
  let mut out = "["
  for i in 0..<items.length() {
    if i > 0 { out = out + "," }
    out = out + "\"" + json_escape(items[i]) + "\""
  }
  out + "]"
}

fn entry_json(e : ModelEntry) -> String {
  "{\"key\":\"" + json_escape(e.key) +
  "\",\"label\":\"" + json_escape(e.label) +
  "\",\"gguf\":\"" + json_escape(e.gguf) +
  "\",\"arch\":\"" + json_escape(e.arch) +
  "\",\"quant\":\"" + json_escape(e.quant) +
  "\",\"dim\":" + e.dim.to_string() +
  ",\"ffn\":" + e.ffn.to_string() +
  ",\"n_heads\":" + e.n_heads.to_string() +
  ",\"n_kv_heads\":" + e.n_kv_heads.to_string() +
  ",\"head_dim\":" + e.head_dim.to_string() +
  ",\"layers\":" + e.layers.to_string() +
  ",\"full_attn\":" + e.full_attn.to_string() +
  ",\"eps\":" + f32_str(e.eps) +
  ",\"ctx\":" + e.ctx.to_string() +
  ",\"tok_count\":" + e.tok_count.to_string() +
  ",\"merge_count\":" + e.merge_count.to_string() +
  ",\"eos\":" + e.eos.to_string() +
  ",\"bos\":" + e.bos.to_string() +
  ",\"expert_count\":" + e.expert_count.to_string() +
  ",\"expert_used\":" + e.expert_used.to_string() +
  ",\"ffn_exp\":" + e.ffn_exp.to_string() +
  ",\"is_moe\":" + (if e.is_moe { "true" } else { "false" }) +
  ",\"snapshot\":\"" + json_escape(e.snapshot) +
  "\",\"snapshot_ready\":" + (if e.snapshot_ready { "true" } else { "false" }) +
  ",\"gidx\":\"" + json_escape(e.gidx) +
  "\",\"tree_path\":\"" + json_escape(e.tree_path) +
  "\",\"capability\":\"" + json_escape(e.capability) +
  "\",\"missing_nodes\":" + cat_str_array_json(e.missing_nodes) + "}"
}

///| Attach GIDX indexes to the catalog entries whose GGUF they point at.
///| A GIDX records its own GGUF path, so matching is by path, not by name.
pub fn apply_gidx(models : Array[ModelEntry], gidx_dir : String) -> Array[ModelEntry] {
  if gidx_dir.length() == 0 { return models }
  let files : Array[String] = []
  scan_ext(gidx_dir, 2, ".gidx", files)
  let out : Array[ModelEntry] = []
  for e in models { out.push(e) }
  for f in files {
    if !f.to_lower().has_suffix(".gidx") { continue }
    match load_gguf_direct(f) {
      None => ()
      Some(s) => {
        let cap = spec_capability_for_path(f)
        for i in 0..<out.length() {
          if wb_norm_path(out[i].gguf) == wb_norm_path(s.path) {
            let e = out[i]
            out[i] = {
              key: e.key, label: e.label, gguf: e.gguf, arch: e.arch, quant: e.quant,
              dim: e.dim, ffn: e.ffn, n_heads: e.n_heads, n_kv_heads: e.n_kv_heads,
              head_dim: e.head_dim, layers: e.layers, full_attn: e.full_attn, eps: e.eps,
              ctx: e.ctx, tok_count: e.tok_count, merge_count: e.merge_count,
              eos: e.eos, bos: e.bos, expert_count: e.expert_count,
              expert_used: e.expert_used, ffn_exp: e.ffn_exp, is_moe: e.is_moe,
              snapshot: e.snapshot, snapshot_ready: e.snapshot_ready, gidx: f,
              tree_path: cap.tree_path, capability: cap.capability,
              missing_nodes: cap.missing_nodes,
            }
          }
        }
      }
    }
  }
  out
}

///| Serialize the catalog. `roots` is the list of scanned directories.
pub fn catalog_json(roots : Array[String], models : Array[ModelEntry]) -> String {
  let mut out = "{\"version\":1,\"roots\":["
  for i in 0..<roots.length() {
    if i > 0 { out = out + "," }
    out = out + "\"" + json_escape(roots[i]) + "\""
  }
  out = out + "],\"models\":["
  for i in 0..<models.length() {
    if i > 0 { out = out + "," }
    out = out + entry_json(models[i])
  }
  out + "]}"
}

///| True when `name` ends with `ext` (case-insensitive).
fn ends_with_ext(name : String, ext : String) -> Bool {
  let n = name.length()
  let m = ext.length()
  if m == 0 || n < m { return false }
  let l = name.to_lower()
  let e = ext.to_lower()
  for i in 0..<m {
    if l[n - m + i].to_int() != e[i].to_int() { return false }
  }
  true
}

///| Recursively collect files whose name ends with `ext` (for example
///| ".gidx"). `scan_root` only collects .gguf files, so indexes need
///| their own traversal.
pub fn scan_ext(root : String, max_depth : Int, ext : String, out : Array[String]) -> Unit {
  scan_dir_ext(root, max_depth, ext, out)
}

fn scan_dir_ext(dir : String, depth : Int, ext : String, out : Array[String]) -> Unit {
  if depth < 0 { return }
  let handles = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_dir_open(handles, cat_path_bytes(dir), dir.length())
  if rc != 0 { return }
  let h = handles[0]
  let namebuf = FixedArray::make(512, b'\x00')
  let isdir = FixedArray::make(1, 0)
  while true {
    let n = @ffi.moonku_dir_next(h, namebuf, namebuf.length(), isdir)
    if n <= 0 { break }
    let mut name = ""
    for i in 0..<n { name = name + (namebuf[i].to_int()).unsafe_to_char().to_string() }
    if name == "." || name == ".." { continue }
    if name.length() > 0 && name[0].to_int() == 46 { continue }
    let full = join_path(dir, name)
    if isdir[0] == 1 {
      scan_dir_ext(full, depth - 1, ext, out)
    } else if ends_with_ext(name, ext) {
      out.push(full)
    }
  }
  ignore(@ffi.moonku_dir_close(h))
}
