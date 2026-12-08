///| Service layer: bind one ready model and expose token-id generation.
///| Snapshot cache is process-wide, so the engine serves one model per run.

pub struct BoundModel {
  entry : ModelEntry
  cfg : ModelConfig
  runtime : RuntimeConfig
  tokenizer : Tokenizer
  gidx : String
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

///| Wake one ready catalog entry. Called on demand by the HTTP layer,
///| never during engine startup.
pub fn bind_entry(e : ModelEntry) -> BoundModel? {
  if e.gidx.length() > 0 && (!e.snapshot_ready || e.snapshot.length() == 0) {
    return bind_gidx_entry(e)
  }
  if !e.snapshot_ready || e.snapshot.length() == 0 { return None }
  @env.set_env_var("MOONKUDA_WEIGHTS", e.snapshot)
  @env.set_env_var("MOONKUDA_MODEL", e.key)
  reset_active_snapshot()
  let cfg = make_config(e.key, e.label, e.arch, e.dim, e.ffn,
    e.n_heads, e.n_kv_heads, e.head_dim, e.layers, e.full_attn, 0.000001)
  let runtime = service_runtime(32, e.eos, 12345UL)
  let tk_path = if e.snapshot.length() > 4 {
    substring_compat(e.snapshot, 0, e.snapshot.length() - 4) + ".mkt1"
  } else { "" }
  let tokenizer = load_tokenizer(tk_path, 400000000)
  println("MODEL: wake key=\{e.key} snapshot=\{e.snapshot} tokenizer.ok=\{tokenizer.ok}")
  Some({ entry: e, cfg, runtime, tokenizer, gidx: "" })
}

///| Wake a GIDX-backed model: weights stay in the original GGUF and are read
///| on demand. No MKW1 snapshot is materialized.
pub fn bind_gidx_entry(e : ModelEntry) -> BoundModel? {
  if e.gidx.length() == 0 { return None }
  @env.set_env_var("MOONKUDA_GIDX", e.gidx)
  @env.set_env_var("MOONKUDA_MODEL", e.key)
  reset_active_snapshot()
  let cfg = make_config(e.key, e.label, e.arch, e.dim, e.ffn,
    e.n_heads, e.n_kv_heads, e.head_dim, e.layers, e.full_attn, 0.000001)
  let runtime = service_runtime(32, e.eos, 12345UL)
  let tokenizer = load_tokenizer("", 0)
  println("MODEL: wake key=\{e.key} gidx=\{e.gidx} layers=\{e.layers}")
  Some({ entry: e, cfg, runtime, tokenizer, gidx: e.gidx })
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
  match parsed.value("model") {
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
  for i in from..<to { out = out + Char::from_int(s[i].to_int()).to_string() }
  out
}

fn json_str_field(j : Json, key : String) -> String {
  match j.value(key) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}

fn json_int_field(j : Json, key : String, default : Int) -> Int {
  match j.value(key) {
    Some(v) => match v { Number(n, ..) => n.to_int(); _ => default }
    None => default
  }
}

fn json_float_field(j : Json, key : String, default : Float) -> Float {
  match j.value(key) {
    Some(v) => match v { Number(n, ..) => Float::from_double(n); _ => default }
    None => default
  }
}

fn json_bool_field(j : Json, key : String) -> Bool {
  match j.value(key) {
    Some(v) => match v { True => true; False => false; _ => false }
    None => false
  }
}

fn json_token_array(j : Json, key : String) -> Array[Int]? {
  match j.value(key) {
    Some(v) => match v.as_array() {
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

///| Build an OpenAI-shaped completion response. Tokens are carried as
///| a JSON array string in `text`; `engine_scope` marks the limited coverage.
pub fn completion_json(model : String, tokens : Array[Int], stream : Bool, scope : String) -> String {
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
  (if stream { "true" } else { "false" }) + "}"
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
  let messages = parsed.value("messages")
  guard messages is Some(mj) else { return None }
  let arr = mj.as_array()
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
