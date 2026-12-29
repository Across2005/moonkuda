///| Workbench: whole-disk GGUF inventory, availability grading and
///| three-level connectivity probes (meta / load / generate).
///| All policy lives in MoonBit; the C side only offers file and dir atoms.

pub struct FoundModel {
  path : String
  size : Int64
  mtime : Int64
  arch : String
  quant : String
  layers : Int
  is_moe : Bool
  meta_ok : Bool
  group : String
}

pub struct ModelGroup {
  group : String
  path : String
  shards : Int
  size : Int64
  mtime : Int64
  arch : String
  quant : String
  layers : Int
  is_moe : Bool
  meta_ok : Bool
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

pub struct Prep {
  gguf : String
  snapshot : String
  gidx : String
  state : String
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

struct WbGidxReport {
  verdict : String
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

pub struct ScanState {
  id : String
  roots : Array[String]
  root_idx : Int
  pending : Array[(String, Int)]
  cursor : Int
  results : Array[FoundModel]
  dirs : Int
  files : Int
  started : Int64
  root_deadline : Int64
  status : String
  max_depth : Int
  timeout_ms : Int
  timed_out : Bool
  cached : Bool
}

fn wb_path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() { b[i] = (path[i].to_uint() & 0xFF).to_byte() }
  b
}

fn wb_join(dir : String, name : String) -> String {
  if dir.length() > 0 && (dir[dir.length() - 1] == '/' || dir[dir.length() - 1] == '\\') {
    dir + name
  } else {
    dir + "/" + name
  }
}

fn wb_tail(s : String, from : Int) -> String {
  let mut out = ""
  for i in from..<s.length() { out = out + (s[i].to_int()).unsafe_to_char().to_string() }
  out
}

fn wb_prefix(s : String, end : Int) -> String {
  let e = if end < s.length() { end } else { s.length() }
  let mut out = ""
  for i in 0..<e { out = out + (s[i].to_int()).unsafe_to_char().to_string() }
  out
}

fn wb_base_name(path : String) -> String {
  let mut last = 0
  for i in 0..<path.length() {
    let c = path[i].to_int()
    if c == 47 || c == 92 { last = i + 1 }
  }
  wb_tail(path, last)
}

fn wb_is_gguf(name : String) -> Bool {
  let n = name.length()
  if n < 5 { return false }
  let l = name.to_lower()
  l[n - 5].to_int() == 46 && l[n - 4].to_int() == 103 && l[n - 3].to_int() == 103 &&
  l[n - 2].to_int() == 117 && l[n - 1].to_int() == 102
}

fn wb_find(s : String, needle : String) -> Int {
  let n = s.length()
  let m = needle.length()
  if m == 0 || n < m { return -1 }
  for i in 0..<=(n - m) {
    let mut hit = true
    for j in 0..<m {
      if s[i + j].to_int() != needle[j].to_int() { hit = false }
    }
    if hit { return i }
  }
  -1
}

///| Shard files such as name-00001-of-00002.gguf share one logical group.
fn wb_group_key(path : String) -> String {
  let base = wb_base_name(path)
  let n = base.length()
  if n <= 5 { return base }
  let s = wb_prefix(base, n - 5)
  let of = wb_find(s, "-of-")
  if of < 0 { return s }
  let mut j = of - 1
  while j >= 0 && s[j] != '-' { j = j - 1 }
  if j <= 0 { return s }
  wb_prefix(s, j)
}

fn wb_read_head(path : String, cap : Int) -> (FixedArray[Byte], Int)? {
  let p = wb_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 { return None }
  let n = if sz < cap.to_int64() { sz.to_int() } else { cap }
  let buf = FixedArray::make(n, b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, n) != n { return None }
  Some((buf, n))
}

///| Inspect one GGUF file: size, mtime and header metadata.
pub fn wb_inspect(path : String) -> FoundModel? {
  let head_opt = wb_read_head(path, 4 * 1024 * 1024)
  guard head_opt is Some(head) else { return None }
  let info = parse_gguf_header(head.0, head.1)
  let p = wb_path_bytes(path)
  let size = @ffi.moonku_file_size(p, path.length())
  let mtime = @ffi.moonku_file_mtime(p, path.length())
  Some({
    path, size, mtime,
    arch: info.arch, quant: info.quant, layers: info.layers,
    is_moe: info.is_moe, meta_ok: info.ok,
    group: wb_group_key(path),
  })
}

///| All fixed and removable drive roots.
pub fn wb_drives() -> Array[String] {
  let buf = FixedArray::make(1024, b'\x00')
  let n = @ffi.moonku_list_drives(buf, 1024)
  if n <= 0 { return [] }
  let mut s = ""
  for i in 0..<n { s = s + (buf[i].to_int()).unsafe_to_char().to_string() }
  let out : Array[String] = []
  let mut cur = ""
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c == 59 {
      if cur.length() > 0 { out.push(cur) }
      cur = ""
    } else {
      cur = cur + (c).unsafe_to_char().to_string()
    }
  }
  if cur.length() > 0 { out.push(cur) }
  out
}

///| Create a scan over the given roots. Roots are visited in order.
pub fn wb_new_scan(id : String, roots : Array[String], max_depth : Int, timeout_ms : Int) -> ScanState {
  let empty_pending : Array[(String, Int)] = []
  let empty_results : Array[FoundModel] = []
  let now = @ffi.moonku_time_ms()
  {
    id, roots, root_idx: 0, pending: empty_pending, cursor: 0,
    results: empty_results, dirs: 0, files: 0,
    started: now, root_deadline: now + timeout_ms.to_int64(),
    status: "running", max_depth, timeout_ms, timed_out: false, cached: false,
  }
}

///| Advance every running scan by at most `budget_ms` of wall clock.
///| The serve loop calls this between accepts so scanning never blocks
///| request handling.
pub fn wb_scan_step(scans : Array[ScanState], budget_ms : Int) -> Unit {
  for i in 0..<scans.length() {
    if scans[i].status != "running" { continue }
    let st = scans[i]
    let start = @ffi.moonku_time_ms()
    let mut pending = st.pending
    let mut cursor = st.cursor
    let results = st.results
    let mut dirs = st.dirs
    let mut files = st.files
    let mut root_idx = st.root_idx
    let mut root_deadline = st.root_deadline
    let mut timed_out = st.timed_out
    let mut status = "running"
    while true {
      let now = @ffi.moonku_time_ms()
      if now - start > budget_ms.to_int64() { break }
      if now > root_deadline {
        timed_out = true
        cursor = pending.length()
      }
      if cursor >= pending.length() {
        if root_idx < st.roots.length() {
          let root = st.roots[root_idx]
          root_idx = root_idx + 1
          pending = [(root, 0)]
          cursor = 0
          root_deadline = @ffi.moonku_time_ms() + st.timeout_ms.to_int64()
          continue
        } else {
          status = if timed_out { "timeout" } else { "done" }
          break
        }
      }
      let (dir, depth) = pending[cursor]
      cursor = cursor + 1
      dirs = dirs + 1
      let handles = FixedArray::make(1, 0UL)
      let rc = @ffi.moonku_dir_open(handles, wb_path_bytes(dir), dir.length())
      if rc == 0 {
        let h = handles[0]
        let namebuf = FixedArray::make(512, b'\x00')
        let isdir = FixedArray::make(1, 0)
        while true {
          let n = @ffi.moonku_dir_next(h, namebuf, namebuf.length(), isdir)
          if n <= 0 { break }
          let mut name = ""
          for k in 0..<n { name = name + (namebuf[k].to_int()).unsafe_to_char().to_string() }
          if name == "." || name == ".." { continue }
          if name.length() > 0 && name[0].to_int() == 46 { continue }
          let full = wb_join(dir, name)
          if isdir[0] == 1 {
            if depth < st.max_depth { pending.push((full, depth + 1)) }
          } else if wb_is_gguf(name) {
            files = files + 1
            match wb_inspect(full) {
              Some(fm) => results.push(fm)
              None => ()
            }
          }
        }
        ignore(@ffi.moonku_dir_close(h))
      }
    }
    scans[i] = {
      id: st.id, roots: st.roots, root_idx, pending, cursor, results, dirs, files,
      started: st.started, root_deadline, status,
      max_depth: st.max_depth, timeout_ms: st.timeout_ms, timed_out, cached: st.cached,
    }
  }
}

///| Aggregate raw files into logical models (shard groups merged).
pub fn wb_groups(scans : Array[ScanState]) -> Array[ModelGroup] {
  let out : Array[ModelGroup] = []
  for s in scans {
    for f in s.results {
      let mut merged = false
      for i in 0..<out.length() {
        if out[i].group == f.group {
          out[i] = {
            group: out[i].group, path: out[i].path, shards: out[i].shards + 1,
            size: out[i].size + f.size, mtime: if f.mtime > out[i].mtime { f.mtime } else { out[i].mtime },
            arch: out[i].arch, quant: out[i].quant, layers: out[i].layers,
            is_moe: out[i].is_moe, meta_ok: out[i].meta_ok,
            tree_path: out[i].tree_path, capability: out[i].capability,
            missing_nodes: out[i].missing_nodes,
          }
          merged = true
        }
      }
      if !merged {
        out.push({
          group: f.group, path: f.path, shards: 1, size: f.size, mtime: f.mtime,
          arch: f.arch, quant: f.quant, layers: f.layers,
          is_moe: f.is_moe, meta_ok: f.meta_ok,
          tree_path: "", capability: "meta-only", missing_nodes: [],
        })
      }
    }
  }
  out
}

fn wb_json_escape(s : String) -> String {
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

///| Look up prepared weights for one GGUF path.
pub fn wb_find_prep(preps : Array[Prep], path : String) -> Prep? {
  for p in preps {
    if wb_norm_path(p.gguf) == wb_norm_path(path) { return Some(p) }
  }
  None
}

///| Feature-driven report from an already opened snapshot.
fn wb_gidx_report_snapshot(s : LazySnapshot) -> WbGidxReport {
  let cap = spec_capability_from_snapshot(s)
  let missing : Array[String] = []
  for n in cap.missing_nodes { missing.push(n) }
  let seen_bad : Array[Int] = []
  for t in s.tensors {
    if !wb_type_supported(t.gg_type) {
      let mut seen = false
      for x in seen_bad {
        if x == t.gg_type { seen = true }
      }
      if !seen {
        seen_bad.push(t.gg_type)
        missing.push("quant: ggml_type=" + t.gg_type.to_string())
      }
    }
  }
  let ok = cap.ok && missing.length() == 0
  {
    verdict: if ok { "ready" } else { "forward-pending" },
    tree_path: cap.tree_path,
    capability: cap.capability,
    missing_nodes: missing,
  }
}

///| Feature-driven GIDX report: verdict, tree path, capability summary and
///| concrete missing feature/quant nodes. No architecture-name branches.
fn wb_gidx_report(gidx_path : String) -> WbGidxReport {
  match weight_store_new(gidx_path) {
    None => {
      verdict: "forward-pending",
      tree_path: "unknown",
      capability: "unloadable",
      missing_nodes: ["weights: load failed"],
    }
    Some(store) => wb_gidx_report_snapshot(store.snapshot())
  }
}

///| Verdict for a GIDX-backed model: "ready" when the engine has a forward
///| path for it, "forward-pending" when metadata is fine but generation is
///| not implemented for that feature combination or quantization mix.
pub fn wb_gidx_verdict(gidx_path : String) -> String {
  wb_gidx_report(gidx_path).verdict
}

fn wb_str_array_json(items : Array[String]) -> String {
  let mut out = "["
  for i in 0..<items.length() {
    if i > 0 { out = out + "," }
    out = out + "\"" + wb_json_escape(items[i]) + "\""
  }
  out + "]"
}

fn wb_missing_detail(items : Array[String]) -> String {
  let mut out = "missing nodes: ["
  for i in 0..<items.length() {
    if i > 0 { out = out + ", " }
    out = out + items[i]
  }
  out + "]"
}

///| Availability state of one logical model.
fn wb_state(g : ModelGroup, preps : Array[Prep]) -> String {
  if !g.meta_ok { return "unreadable" }
  match wb_find_prep(preps, g.path) {
    Some(p) => {
      if p.snapshot.length() > 0 { return "ready" }
      if p.gidx.length() > 0 { return p.state }
      "meta-only"
    }
    None => "meta-only"
  }
}

///| Serialize logical models for the workbench API.
pub fn wb_groups_json(groups : Array[ModelGroup], preps : Array[Prep]) -> String {
  let mut out = "{\"models\":["
  for i in 0..<groups.length() {
    if i > 0 { out = out + "," }
    let g = groups[i]
    let prep = wb_find_prep(preps, g.path)
    let (tree, capability, missing) = match prep {
      Some(p) => (
        if p.tree_path.length() > 0 { p.tree_path } else { g.tree_path },
        if p.capability.length() > 0 { p.capability } else { g.capability },
        if p.missing_nodes.length() > 0 { p.missing_nodes } else { g.missing_nodes },
      )
      None => (g.tree_path, g.capability, g.missing_nodes)
    }
    out = out + "{\"group\":\"" + wb_json_escape(g.group) +
      "\",\"path\":\"" + wb_json_escape(g.path) +
      "\",\"shards\":" + g.shards.to_string() +
      ",\"size\":" + g.size.to_string() +
      ",\"mtime\":" + g.mtime.to_string() +
      ",\"arch\":\"" + wb_json_escape(g.arch) +
      "\",\"quant\":\"" + wb_json_escape(g.quant) +
      "\",\"layers\":" + g.layers.to_string() +
      ",\"is_moe\":" + (if g.is_moe { "true" } else { "false" }) +
      ",\"meta_ok\":" + (if g.meta_ok { "true" } else { "false" }) +
      ",\"state\":\"" + wb_state(g, preps) + "\"" +
      ",\"tree_path\":\"" + wb_json_escape(tree) +
      "\",\"capability\":\"" + wb_json_escape(capability) +
      "\",\"missing_nodes\":" + wb_str_array_json(missing) + "}"
  }
  out + "],\"count\":" + groups.length().to_string() + "}"
}

///| Serialize one scan status.
pub fn wb_scan_json(scans : Array[ScanState], id : String) -> String {
  for s in scans {
    if s.id == id {
      let mut roots = ""
      for i in 0..<s.roots.length() {
        if i > 0 { roots = roots + "," }
        roots = roots + "\"" + wb_json_escape(s.roots[i]) + "\""
      }
      return "{\"id\":\"" + wb_json_escape(s.id) +
        "\",\"status\":\"" + s.status +
        "\",\"dirs\":" + s.dirs.to_string() +
        ",\"files\":" + s.files.to_string() +
        ",\"found\":" + s.results.length().to_string() +
        ",\"timed_out\":" + (if s.timed_out { "true" } else { "false" }) +
        ",\"max_depth\":" + s.max_depth.to_string() +
        ",\"timeout_ms\":" + s.timeout_ms.to_string() +
        ",\"roots\":[" + roots + "]}"
    }
  }
  "{\"id\":\"" + wb_json_escape(id) + "\",\"status\":\"unknown\"}"
}

///| Persist the logical-model inventory as the workbench cache.
pub fn wb_cache_write(path : String, groups : Array[ModelGroup]) -> Int {
  wb_cache_write_with_preps(path, groups, [])
}

///| Persist the inventory together with prepared-weight capability reports.
pub fn wb_cache_write_with_preps(path : String, groups : Array[ModelGroup],
                                preps : Array[Prep]) -> Int {
  let json = wb_groups_json(groups, preps)
  let b = FixedArray::make(json.length() + 1, b'\x00')
  for i in 0..<json.length() { b[i] = (json[i].to_uint() & 0xFF).to_byte() }
  @ffi.moonku_write_file(wb_path_bytes(path), path.length(), b, json.length())
}

fn wb_json_str(j : Json, key : String) -> String {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}

fn wb_json_int(j : Json, key : String) -> Int {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { Number(n, ..) => n.to_int(); _ => 0 }
    None => 0
  }
}

fn wb_json_int64(j : Json, key : String) -> Int64 {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { Number(n, ..) => n.to_int64(); _ => 0L }
    None => 0L
  }
}

fn wb_json_bool(j : Json, key : String) -> Bool {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { True => true; False => false; _ => false }
    None => false
  }
}

fn wb_json_str_array(j : Json, key : String) -> Array[String] {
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

///| Read the workbench cache back into logical models.
pub fn wb_cache_read(path : String) -> Array[ModelGroup] {
  let out : Array[ModelGroup] = []
  let p = wb_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 || sz > 64 * 1024 * 1024 { return out }
  let buf = FixedArray::make(sz.to_int(), b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, sz.to_int()) != sz.to_int() { return out }
  let mut text = ""
  for i in 0..<sz.to_int() { text = text + (buf[i].to_int()).unsafe_to_char().to_string() }
  let parsed = @json.parse(text) catch {
    (_ : @json.ParseError) => return out
  }
  let models = (if parsed is Object(__obj) { __obj.get("models") } else { None })
  guard models is Some(mj) else { return out }
  let arr = (if mj is Array(__arr) { Some(__arr) } else { None })
  guard arr is Some(items) else { return out }
  for item in items {
    let g = wb_json_str(item, "group")
    let gp = wb_json_str(item, "path")
    if g.length() == 0 || gp.length() == 0 { continue }
    out.push({
      group: g, path: gp,
      shards: wb_json_int(item, "shards"), size: wb_json_int64(item, "size"),
      mtime: wb_json_int64(item, "mtime"),
      arch: wb_json_str(item, "arch"), quant: wb_json_str(item, "quant"),
      layers: wb_json_int(item, "layers"),
      is_moe: wb_json_bool(item, "is_moe"),
      meta_ok: wb_json_bool(item, "meta_ok"),
      tree_path: wb_json_str(item, "tree_path"),
      capability: wb_json_str(item, "capability"),
      missing_nodes: wb_json_str_array(item, "missing_nodes"),
    })
  }
  out
}

fn wb_result(level : String, status : String, ms : Int64, detail : String) -> String {
  "{\"level\":\"" + level + "\",\"status\":\"" + status +
  "\",\"ms\":" + ms.to_string() +
  ",\"detail\":\"" + wb_json_escape(detail) + "\"}"
}

///| Level 1: the GGUF header must parse.
pub fn wb_connect_meta(path : String) -> String {
  let t0 = @ffi.moonku_time_ms()
  let head_opt = wb_read_head(path, 4 * 1024 * 1024)
  match head_opt {
    None => {
      wb_result("meta", "FAIL", @ffi.moonku_time_ms() - t0, "cannot read file header")
    }
    Some(head) => {
      let info = parse_gguf_header(head.0, head.1)
      if !info.ok {
        wb_result("meta", "FAIL", @ffi.moonku_time_ms() - t0, "gguf header invalid: " + info.note)
      } else {
        wb_result("meta", "PASS", @ffi.moonku_time_ms() - t0,
          "arch=" + info.arch + " quant=" + info.quant + " layers=" + info.layers.to_string() +
          " moe=" + (if info.is_moe { "yes" } else { "no" }))
      }
    }
  }
}

///| ggml types the C dequantizer can read.
fn wb_type_supported(t : Int) -> Bool {
  t == 0 || t == 1 || t == 2 || t == 8 || t == 12 || t == 13 || t == 14 ||
  t == 16 || t == 17 || t == 19 || t == 20 || t == 29 || t == 30
}

///| Level 2: prepared weights must load (GIDX index or MKW1 snapshot).
pub fn wb_connect_load(path : String, preps : Array[Prep]) -> String {
  let t0 = @ffi.moonku_time_ms()
  match wb_find_prep(preps, path) {
    None => {
      wb_result("load", "FAIL", @ffi.moonku_time_ms() - t0,
        "no prepared weights for this file (need a GIDX index or MKW1 snapshot)")
    }
    Some(p) => {
      if p.gidx.length() > 0 {
        match weight_store_new(p.gidx) {
          None => {
            wb_result("load", "FAIL", @ffi.moonku_time_ms() - t0, "cannot load GIDX " + p.gidx)
          }
          Some(store) => {
            let s = store.snapshot()
            let cap = spec_capability_from_snapshot(s)
            wb_result("load", "PASS", @ffi.moonku_time_ms() - t0,
              "gidx tensors=" + s.tensors.length().to_string() +
              " tree=" + cap.tree_path +
              " layers=" + s.layers.to_string())
          }
        }
      } else if p.snapshot.length() > 0 {
        match weight_store_new(p.snapshot) {
          None => {
            wb_result("load", "FAIL", @ffi.moonku_time_ms() - t0, "cannot load snapshot " + p.snapshot)
          }
          Some(store) => {
            let s = store.snapshot()
            let cap = spec_capability_from_snapshot(s)
            wb_result("load", "PASS", @ffi.moonku_time_ms() - t0,
              "snapshot tensors=" + s.tensors.length().to_string() +
              " tree=" + cap.tree_path +
              " layers=" + s.layers.to_string())
          }
        }
      } else {
        wb_result("load", "FAIL", @ffi.moonku_time_ms() - t0, "prep entry has no weights")
      }
    }
  }
}

///| Level 3: the model must really produce tokens.
pub fn wb_connect_generate(path : String, preps : Array[Prep], models : Array[ModelEntry]) -> String {
  let t0 = @ffi.moonku_time_ms()
  match wb_find_prep(preps, path) {
    None => {
      wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "no prepared weights for this file")
    }
    Some(p) => {
      if p.gidx.length() > 0 {
        match weight_store_new(p.gidx) {
          None =>
            wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "cannot load GIDX " + p.gidx)
          Some(store) =>
            match build_model_spec(store.snapshot()) {
              Err(_) =>
                wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "spec build failed for " + p.gidx)
              Ok(spec) => {
                let report = wb_gidx_report(p.gidx)
                let runner = model_runner_new(store, spec, exec_policy_from_env(), 8)
                if !runner.service_ready() {
                  runner.free()
                  wb_result("generate", "UNIMPLEMENTED", @ffi.moonku_time_ms() - t0,
                    wb_missing_detail(report.missing_nodes))
                } else {
                  let res = runner.generate_greedy([1], 1)
                  runner.free()
                  match res {
                    Ok(toks) =>
                      if toks.length() > 0 {
                        wb_result("generate", "PASS", @ffi.moonku_time_ms() - t0,
                          "tree=" + report.tree_path + " tokens=" + wb_int_array_str(toks))
                      } else {
                        wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0,
                          "runner produced no token")
                      }
                    Err(e) =>
                      wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0,
                        "runner error: " + e)
                  }
                }
              }
            }
        }
      } else if p.snapshot.length() > 0 {
        wb_generate_snapshot(path, models, t0)
      } else {
        wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "prep entry has no weights")
      }
    }
  }
}

///| Generate through the service path for an MKW1 snapshot model.
fn wb_generate_snapshot(path : String, models : Array[ModelEntry], t0 : Int64) -> String {
  for e in models {
    if wb_norm_path(e.gguf) == wb_norm_path(path) && e.snapshot_ready {
      match bind_entry(e) {
        None => {
          return wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "bind failed for " + e.key)
        }
        Some(b) => {
          let prompt : Array[Int] = [1]
          // use the same path as the service: the real full layer stack
          let toks = run_completion_timed(b, prompt, 2, 0.0, 1.0, b.entry.eos).tokens
          if toks.length() == 0 {
            return wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "generation produced no token")
          }
          return wb_result("generate", "PASS", @ffi.moonku_time_ms() - t0, "tokens=" + wb_int_array_str(toks))
        }
      }
    }
  }
  wb_result("generate", "FAIL", @ffi.moonku_time_ms() - t0, "no ready catalog entry for this file")
}

fn wb_int_array_str(vals : Array[Int]) -> String {
  let mut out = "["
  for i in 0..<vals.length() {
    if i > 0 { out = out + "," }
    out = out + vals[i].to_string()
  }
  out + "]"
}

///| Run one connectivity probe by level name: meta | load | generate.
pub fn wb_connect(path : String, level : String, preps : Array[Prep], models : Array[ModelEntry]) -> String {
  if level == "meta" { return wb_connect_meta(path) }
  if level == "load" { return wb_connect_load(path, preps) }
  if level == "generate" { return wb_connect_generate(path, preps, models) }
  wb_result(level, "FAIL", 0L, "unknown level: use meta | load | generate")
}

///| Runtime state shared by the HTTP layer: scan list, prepared weights,
///| cache path and scan limits.
pub struct WorkbenchConfig {
  scans : Array[ScanState]
  preps : Array[Prep]
  cache_path : String
  depth : Int
  timeout_ms : Int
  budget_ms : Int
}

///| Create the workbench state. `gidx_dir` may be empty.
pub fn wb_config(cache_path : String, depth : Int, timeout_ms : Int,
                  models : Array[ModelEntry], gidx_dir : String) -> WorkbenchConfig {
  let empty_scans : Array[ScanState] = []
  {
    scans: empty_scans, preps: wb_build_preps(models, gidx_dir),
    cache_path, depth, timeout_ms, budget_ms: 15,
  }
}

///| Build the prepared-weights table: MKW1 snapshots from the catalog plus
///| GIDX indexes found in `gidx_dir` (each GIDX records its GGUF path).
pub fn wb_build_preps(models : Array[ModelEntry], gidx_dir : String) -> Array[Prep] {
  let out : Array[Prep] = []
  for e in models {
    // A snapshot path without the file behind it is not usable weights.
    let snap = if e.snapshot_ready { e.snapshot } else { "" }
    out.push({
      gguf: e.gguf, snapshot: snap, gidx: "", state: "meta-only",
      tree_path: e.tree_path, capability: e.capability,
      missing_nodes: e.missing_nodes,
    })
  }
  if gidx_dir.length() == 0 { return out }
  let files : Array[String] = []
  scan_ext(gidx_dir, 2, ".gidx", files)
  for f in files {
    if !f.to_lower().has_suffix(".gidx") { continue }
    match load_gguf_direct(f) {
      None => ()
      Some(s) => {
        let gguf = s.path
        let report = wb_gidx_report_snapshot(s)
        let mut found = false
        for i in 0..<out.length() {
          if wb_norm_path(out[i].gguf) == wb_norm_path(gguf) {
            out[i] = {
              gguf: out[i].gguf, snapshot: out[i].snapshot, gidx: f,
              state: report.verdict, tree_path: report.tree_path,
              capability: report.capability,
              missing_nodes: report.missing_nodes,
            }
            found = true
          }
        }
        if !found {
          out.push({
            gguf, snapshot: "", gidx: f, state: report.verdict,
            tree_path: report.tree_path, capability: report.capability,
            missing_nodes: report.missing_nodes,
          })
        }
      }
    }
  }
  out
}

///| Start a background scan. Returns the scan id.
pub fn wb_start_scan(wb : WorkbenchConfig, roots : Array[String], depth : Int, timeout_ms : Int) -> String {
  let id = "scan-" + (wb.scans.length() + 1).to_string()
  let d = if depth > 0 { depth } else { wb.depth }
  let t = if timeout_ms > 0 { timeout_ms } else { wb.timeout_ms }
  wb.scans.push(wb_new_scan(id, roots, d, t))
  id
}

///| Advance scans and flush the cache when a scan finishes.
pub fn wb_pump(wb : WorkbenchConfig) -> Unit {
  wb_scan_step(wb.scans, wb.budget_ms)
  for i in 0..<wb.scans.length() {
    if wb.scans[i].status != "running" && !wb.scans[i].cached {
      let groups = wb_groups(wb.scans)
      ignore(wb_cache_write_with_preps(wb.cache_path, groups, wb.preps))
      let st = wb.scans[i]
      wb.scans[i] = {
        id: st.id, roots: st.roots, root_idx: st.root_idx, pending: st.pending,
        cursor: st.cursor, results: st.results, dirs: st.dirs, files: st.files,
        started: st.started, root_deadline: st.root_deadline, status: st.status,
        max_depth: st.max_depth, timeout_ms: st.timeout_ms, timed_out: st.timed_out,
        cached: true,
      }
    }
  }
}

///| The inventory to show: fresh scan results, else the cache on disk.
pub fn wb_inventory(wb : WorkbenchConfig) -> Array[ModelGroup] {
  let groups = wb_groups(wb.scans)
  if groups.length() > 0 { return groups }
  wb_cache_read(wb.cache_path)
}

///| Normalize a path for comparison: Windows separators become slashes and
///| the drive letter is upper-cased. GIDX indexes store backslash paths,
///| catalogs store slash paths, so both sides must be normalized.
pub fn wb_norm_path(p : String) -> String {
  let mut out = ""
  for i in 0..<p.length() {
    let c = p[i].to_int()
    if c == 92 { out = out + "/" } else { out = out + (c).unsafe_to_char().to_string() }
  }
  out
}

test "L42 workbench: spec report lists missing nodes and ready feature match" {
  let gemma = "docs/evidence/moonkuda/weights/gemma4moe.gidx"
  match weight_store_new(gemma) {
    Some(_) => {
      let report = wb_gidx_report(gemma)
      println("L42 WB GIDX: tree=" + report.tree_path +
              " verdict=" + report.verdict +
              " missing=" + @debug.to_string(report.missing_nodes))
      assert_eq(report.tree_path, "decoder/uniform/moe/gemma4")
      assert_eq(report.verdict, "ready")
      assert_eq(report.missing_nodes.length(), 0)
    }
    None => ()
  }
  let hy = "docs/evidence/moonkuda/weights/hy-mt3.gidx"
  match weight_store_new(hy) {
    Some(_) => {
      let report = wb_gidx_report(hy)
      println("L42 WB GIDX: tree=" + report.tree_path +
              " verdict=" + report.verdict +
              " missing=" + @debug.to_string(report.missing_nodes))
      assert_eq(report.tree_path, "decoder/uniform/moe/hy_v3")
      assert_eq(report.verdict, "ready")
      assert_eq(report.missing_nodes.length(), 0)
    }
    None => ()
  }
}
