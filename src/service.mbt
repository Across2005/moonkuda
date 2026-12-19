///| Service layer: bind one ready model and expose token-id generation.
///| Snapshot cache is process-wide, so the engine serves one model per run.

pub struct BoundModel {
  entry : ModelEntry
  cfg : ModelConfig
  runtime : RuntimeConfig
  tokenizer : Tokenizer
  gidx : String
  full_stack : Bool
  forward_ready : Bool
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

///| One generation with its timing and weight-traffic accounting.
pub struct GenResult {
  tokens : Array[Int]
  ms : Int64
  bytes_per_token : Int64
  scope : String
}

///| Find a ready catalog entry by model id.
pub fn find_entry(models : Array[ModelEntry], key : String) -> ModelEntry? {
  for e in models {
    if e.key == key && ((e.snapshot_ready && e.snapshot.length() > 0) || e.gidx.length() > 0) {
      return Some(e)
    }
  }
  None
}

///| Unified wake path for snapshot and GIDX entries. Format selection and
///| capability reporting are shared; architecture-specific dispatch lives in
///| the feature checks, not in separate bind functions.
fn bind_model(e : ModelEntry, force_gidx : Bool) -> BoundModel? {
  let use_gidx = force_gidx ||
    (e.gidx.length() > 0 && (!e.snapshot_ready || e.snapshot.length() == 0))
  if use_gidx {
    if e.gidx.length() == 0 { return None }
    @env.set_env_var("MOONKUDA_GIDX", e.gidx)
    @env.set_env_var("MOONKUDA_MODEL", e.key)
    reset_active_snapshot()
    let cfg = make_config(e.key, e.label, e.arch, e.dim, e.ffn,
      e.n_heads, e.n_kv_heads, e.head_dim, e.layers, e.full_attn, 0.000001)
    let runtime = service_runtime(32, 12345UL)
    // Sidecar tokenizer next to the GGUF (tools/export_tokenizer.py); empty when
    // absent, which keeps prompt_tokens-only usage working as before.
    let tk_path = if e.gguf.length() > 5 {
      substring_compat(e.gguf, 0, e.gguf.length() - 5) + ".mkt1"
    } else { "" }
    let tokenizer = load_tokenizer(tk_path, 400000000)
    let cap = spec_capability_for_path(e.gidx)
    let forward_ready = cap.ok && cap.missing_nodes.length() == 0
    println("MODEL: wake key=\{e.key} gidx=\{e.gidx} layers=\{e.layers} " +
            "tree=\{cap.tree_path} tokenizer.kind=\{tokenizer_kind_name(tokenizer.kind)} " +
            "tokenizer.ok=\{tokenizer.ok} forward_ready=\{forward_ready}")
    if !forward_ready {
      for n in cap.missing_nodes { println("PLAN: missing " + n) }
    }
    Some({
      entry: e, cfg, runtime, tokenizer, gidx: e.gidx, full_stack: false,
      forward_ready, tree_path: cap.tree_path, capability: cap.capability,
      missing_nodes: cap.missing_nodes,
    })
  } else {
    if !e.snapshot_ready || e.snapshot.length() == 0 { return None }
    @env.set_env_var("MOONKUDA_WEIGHTS", e.snapshot)
    @env.set_env_var("MOONKUDA_MODEL", e.key)
    reset_active_snapshot()
    let cfg = make_config(e.key, e.label, e.arch, e.dim, e.ffn,
      e.n_heads, e.n_kv_heads, e.head_dim, e.layers, e.full_attn, 0.000001)
    let runtime = service_runtime(32, 12345UL)
    let tk_path = if e.snapshot.length() > 4 {
      substring_compat(e.snapshot, 0, e.snapshot.length() - 4) + ".mkt1"
    } else { "" }
    let tokenizer = load_tokenizer(tk_path, 400000000)
    let cap = spec_capability_for_path(e.snapshot)
    println("MODEL: wake key=\{e.key} snapshot=\{e.snapshot} " +
            "tree=\{cap.tree_path} tokenizer.kind=\{tokenizer_kind_name(tokenizer.kind)} " +
            "tokenizer.ok=\{tokenizer.ok}")
    Some({
      entry: e, cfg, runtime, tokenizer, gidx: "", full_stack: true,
      forward_ready: true, tree_path: cap.tree_path,
      capability: cap.capability, missing_nodes: cap.missing_nodes,
    })
  }
}

///| Wake one ready catalog entry. Called on demand by the HTTP layer,
///| never during engine startup.
pub fn bind_entry(e : ModelEntry) -> BoundModel? {
  bind_model(e, false)
}

///| Compatibility alias: force the GIDX-backed path for entries carrying an
///| index even when a snapshot is also present.
pub fn bind_gidx_entry(e : ModelEntry) -> BoundModel? {
  if e.gidx.length() == 0 { return None }
  bind_model(e, true)
}

///| Bind the first ready model. Kept for CLI compatibility only.
pub fn bind_first(models : Array[ModelEntry]) -> BoundModel? {
  bind_key(models, "")
}

///| Bind a ready model by catalog key. Empty key binds the first ready model.
pub fn bind_key(models : Array[ModelEntry], key : String) -> BoundModel? {
  if key.length() == 0 {
    for e in models {
      if (e.snapshot_ready && e.snapshot.length() > 0) || e.gidx.length() > 0 {
        return bind_entry(e)
      }
    }
    return None
  }
  match find_entry(models, key) {
    Some(e) => bind_entry(e)
    None => None
  }
}

///| Extract the requested model id from a JSON body.
pub fn request_model(body : String) -> String {
  let parsed = @json.parse(body) catch {
    (_ : @json.ParseError) => return ""
  }
  match (if parsed is Object(__obj) { __obj.get("model") } else { None }) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}

///| Activate the requested model, switching when the active model differs.
///| An unknown or not-ready id returns None so the HTTP layer can reject it.
pub fn ensure_bound(models : Array[ModelEntry], bound : BoundModel?, key : String) -> BoundModel? {
  if key.length() == 0 { return bound }
  match bound {
    Some(b) => {
      if b.entry.key == key { return Some(b) }
    }
    None => ()
  }
  match find_entry(models, key) {
    Some(e) => bind_entry(e)
    None => None
  }
}

fn substring_compat(s : String, from : Int, to : Int) -> String {
  let mut out = ""
  for i in from..<to { out = out + (s[i].to_int()).unsafe_to_char().to_string() }
  out
}

fn json_str_field(j : Json, key : String) -> String {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}

fn json_int_field(j : Json, key : String, default : Int) -> Int {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { Number(n, ..) => n.to_int(); _ => default }
    None => default
  }
}

fn json_float_field(j : Json, key : String, default : Float) -> Float {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { Number(n, ..) => Float::from_double(n); _ => default }
    None => default
  }
}

fn json_bool_field(j : Json, key : String) -> Bool {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { True => true; False => false; _ => false }
    None => false
  }
}

fn json_token_array(j : Json, key : String) -> Array[Int]? {
  match (if j is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match (if v is Array(__arr) { Some(__arr) } else { None }) {
      Some(arr) => {
        let out : Array[Int] = []
        for item in arr {
          match item {
            Number(n, ..) => out.push(n.to_int())
            _ => out.push(0)
          }
        }
        Some(out)
      }
      None => None
    }
    None => None
  }
}

///| Parse a completions request. Returns None for malformed body.
pub fn parse_completion(body : String) -> (String, Array[Int], Int, Float, Float, Int, Bool)? {
  let parsed = @json.parse(body) catch {
    (_ : @json.ParseError) => return None
  }
  let model = json_str_field(parsed, "model")
  let tokens = json_token_array(parsed, "prompt_tokens")
  guard tokens is Some(prompt) else { return None }
  let max_tokens = json_int_field(parsed, "max_tokens", 8)
  let temperature = json_float_field(parsed, "temperature", 0.0)
  let top_p = json_float_field(parsed, "top_p", 1.0)
  let eos = json_int_field(parsed, "eos_token_id", -1)
  let stream = json_bool_field(parsed, "stream")
  Some((model, prompt, max_tokens, temperature, top_p, eos, stream))
}

///| Parse an OpenAI-style completion request that carries a text prompt.
///| Returns (model, prompt text, max_tokens, temperature, top_p, eos, stream).
pub fn parse_completion_text(body : String) -> (String, String, Int, Float, Float, Int, Bool)? {
  let parsed = @json.parse(body) catch {
    (_ : @json.ParseError) => return None
  }
  let prompt = json_str_field(parsed, "prompt")
  guard prompt.length() > 0 else { return None }
  let model = json_str_field(parsed, "model")
  let max_tokens = json_int_field(parsed, "max_tokens", 8)
  let temperature = json_float_field(parsed, "temperature", 0.0)
  let top_p = json_float_field(parsed, "top_p", 1.0)
  let eos = json_int_field(parsed, "eos_token_id", -1)
  let stream = json_bool_field(parsed, "stream")
  Some((model, prompt, max_tokens, temperature, top_p, eos, stream))
}

///| Path bytes for the C ABI (path length in bytes equals character count
///| for the ASCII paths the engine uses).
fn svc_path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() { b[i] = (path[i].to_uint() & 0xFF).to_byte() }
  b
}

///| Generate with timing and weight-traffic accounting.
///| Snapshot models run the real full layer stack (real vocab, real LM head);
///| the legacy runner path stays for models without a full snapshot.
pub fn run_completion_timed(bound : BoundModel, prompt : Array[Int],
                           max_tokens : Int, temperature : Float,
                           top_p : Float, eos : Int) -> GenResult {
  let t0 = @ffi.moonku_time_ms()
  let mut tokens : Array[Int] = []
  let mut scope = "single-full-attention-layer"
  let mut bpt = 0L
  if bound.gidx.length() > 0 {
    if bound.forward_ready {
      scope = "gidx-multi-token"
      tokens = hyv3_generate(bound.gidx, prompt, max_tokens)
    } else {
      scope = "forward-pending"
    }
  } else if bound.full_stack && bound.entry.snapshot.length() > 0 {
    scope = "full-stack"
    tokens = full_generate_ids(bound.entry.snapshot, prompt, max_tokens)
    bpt = @ffi.moonku_file_size(svc_path_bytes(bound.entry.snapshot), bound.entry.snapshot.length())
  } else {
    tokens = run_completion(bound, prompt, max_tokens, temperature, top_p, eos)
  }
  let ms = @ffi.moonku_time_ms() - t0
  { tokens, ms, bytes_per_token: bpt, scope }
}

///| Run one generation and return token ids. Empty array means rejected input.
pub fn run_completion(bound : BoundModel, prompt : Array[Int],
                      max_tokens : Int, temperature : Float,
                      top_p : Float, eos : Int) -> Array[Int] {
  let sp = service_params(max_tokens, temperature, top_p, eos)
  if validate_sampling(sp) != 0 { return [] }
  let rt = bound.runtime
  if validate_runtime(rt) != 0 { return [] }
  generate(bound.cfg, rt, prompt, sp)
}

///| Metrics block: TTFT, per-token latency, token rate and weight traffic.
pub fn metrics_json(count : Int, ms : Int64, bpt : Int64, scope : String) -> String {
  let tpot = if count > 0 { ms / count.to_int64() } else { 0L }
  let tps = if ms > 0 {
    Float::from_int(count) * 1000.0 / Float::from_int(ms.to_int())
  } else {
    0.0
  }
  "{\"ttft_ms\":" + ms.to_string() +
  ",\"tpot_ms\":" + tpot.to_string() +
  ",\"tokens_per_s\":" + tps.to_string() +
  ",\"bytes_per_token\":" + bpt.to_string() +
  ",\"engine_scope\":\"" + scope + "\"}"
}

///| Build an OpenAI-shaped completion response. Tokens are carried as
///| a JSON array string in `text`; `engine_scope` marks the limited coverage.
pub fn completion_json(model : String, tokens : Array[Int], stream : Bool, scope : String, ms : Int64, bpt : Int64) -> String {
  let mut arr = "["
  for i in 0..<tokens.length() {
    if i > 0 { arr = arr + "," }
    arr = arr + tokens[i].to_string()
  }
  arr = arr + "]"
  "{\"id\":\"cmpl-moonkuda\",\"object\":\"text_completion\",\"created\":0," +
  "\"model\":\"" + srv_json_escape(model) + "\"," +
  "\"choices\":[{\"index\":0,\"text\":" + arr +
  ",\"finish_reason\":\"stop\"}]," +
  "\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":" + tokens.length().to_string() + "}," +
  "\"engine_scope\":\"" + scope + "\",\"stream\":" +
  (if stream { "true" } else { "false" }) +
  ",\"metrics\":" + metrics_json(tokens.length(), ms, bpt, scope) + "}"
}

///| Build one SSE `data:` frame for a token.
pub fn sse_token_frame(model : String, token : Int, finish : Bool) -> String {
  "data: {\"id\":\"cmpl-moonkuda\",\"object\":\"text_completion\",\"created\":0," +
  "\"model\":\"" + srv_json_escape(model) + "\"," +
  "\"choices\":[{\"index\":0,\"delta\":" +
  (if finish { "{}" } else { "{\"token\":" + token.to_string() + "}" }) +
  ",\"finish_reason\":" + (if finish { "\"stop\"" } else { "null" }) + "}]}\n\n"
}

pub fn sse_done_frame() -> String {
  "data: [DONE]\n\n"
}

///| Parse chat request: extract the last user message content as text.
pub fn parse_chat(body : String) -> (String, String, Int, Bool)? {
  let parsed = @json.parse(body) catch {
    (_ : @json.ParseError) => return None
  }
  let model = json_str_field(parsed, "model")
  let stream = json_bool_field(parsed, "stream")
  let max_tokens = json_int_field(parsed, "max_tokens", 8)
  let messages = (if parsed is Object(__obj) { __obj.get("messages") } else { None })
  guard messages is Some(mj) else { return None }
  let arr = (if mj is Array(__arr) { Some(__arr) } else { None })
  guard arr is Some(items) else { return None }
  let mut text = ""
  for item in items {
    let role = json_str_field(item, "role")
    if role == "user" {
      text = json_str_field(item, "content")
    }
  }
  if text.length() == 0 { return None }
  Some((model, text, max_tokens, stream))
}

///| OpenAI-shaped chat response with decoded text.
pub fn chat_json(model : String, text : String, tokens : Int) -> String {
  "{\"id\":\"chatcmpl-moonkuda\",\"object\":\"chat.completion\",\"created\":0," +
  "\"model\":\"" + srv_json_escape(model) + "\"," +
  "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
  srv_json_escape(text) + "\"},\"finish_reason\":\"stop\"}]," +
  "\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":" + tokens.to_string() + "}," +
  "\"engine_scope\":\"single-full-attention-layer\"}"
}

///| SSE chat frame carrying decoded text delta.
pub fn sse_chat_frame(model : String, text : String, finish : Bool) -> String {
  "data: {\"id\":\"chatcmpl-moonkuda\",\"object\":\"chat.completion.chunk\",\"created\":0," +
  "\"model\":\"" + srv_json_escape(model) + "\"," +
  "\"choices\":[{\"index\":0,\"delta\":" +
  (if finish { "{}" } else { "{\"content\":\"" + srv_json_escape(text) + "\"}" }) +
  ",\"finish_reason\":" + (if finish { "\"stop\"" } else { "null" }) + "}]}\n\n"
}
