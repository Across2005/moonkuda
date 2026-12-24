///| Minimal loopback HTTP/1.1 server. MoonBit owns all protocol policy;
///| the C stub only provides accept/recv/send/close atoms.

pub struct HttpRequest {
  http_method : String
  path : String
  body : String
  ok : Bool
}

fn bytes_to_string(buf : FixedArray[Byte], n : Int) -> String {
  let mut s = ""
  let mut i = 0
  while i < n {
    let b0 = buf[i].to_int() & 0xFF
    if b0 < 0x80 {
      s = s + (b0).unsafe_to_char().to_string()
      i = i + 1
    } else if b0 >= 0xC2 && b0 < 0xE0 && i + 1 < n {
      let b1 = buf[i + 1].to_int() & 0xFF
      if (b1 & 0xC0) == 0x80 {
        let cp = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
        s = s + (cp).unsafe_to_char().to_string()
        i = i + 2
      } else {
        s = s + "\u{FFFD}"
        i = i + 1
      }
    } else if b0 >= 0xE0 && b0 < 0xF0 && i + 2 < n {
      let b1 = buf[i + 1].to_int() & 0xFF
      let b2 = buf[i + 2].to_int() & 0xFF
      if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
        let cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
        if cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF) {
          s = s + (cp).unsafe_to_char().to_string()
          i = i + 3
        } else {
          s = s + "\u{FFFD}"
          i = i + 1
        }
      } else {
        s = s + "\u{FFFD}"
        i = i + 1
      }
    } else if b0 >= 0xF0 && b0 < 0xF5 && i + 3 < n {
      let b1 = buf[i + 1].to_int() & 0xFF
      let b2 = buf[i + 2].to_int() & 0xFF
      let b3 = buf[i + 3].to_int() & 0xFF
      if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
        let cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) |
          ((b2 & 0x3F) << 6) | (b3 & 0x3F)
        if cp >= 0x10000 && cp <= 0x10FFFF {
          let v = cp - 0x10000
          let hi = 0xD800 + (v >> 10)
          let lo = 0xDC00 + (v & 0x3FF)
          s = s + (hi).unsafe_to_char().to_string() +
            (lo).unsafe_to_char().to_string()
          i = i + 4
        } else {
          s = s + "\u{FFFD}"
          i = i + 1
        }
      } else {
        s = s + "\u{FFFD}"
        i = i + 1
      }
    } else {
      s = s + "\u{FFFD}"
      i = i + 1
    }
  }
  s
}

fn string_to_bytes(s : String) -> (FixedArray[Byte], Int) {
  let b = FixedArray::make(s.length() * 4 + 1, b'\x00')
  let mut n = 0
  let mut i = 0
  while i < s.length() {
    let cp = s[i].to_int()
    if cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.length() {
      let lo = s[i + 1].to_int()
      if lo >= 0xDC00 && lo <= 0xDFFF {
        let full = 0x10000 + ((cp - 0xD800) * 0x400) + (lo - 0xDC00)
        b[n] = (0xF0 | (full >> 18)).to_byte()
        b[n + 1] = (0x80 | ((full >> 12) & 0x3F)).to_byte()
        b[n + 2] = (0x80 | ((full >> 6) & 0x3F)).to_byte()
        b[n + 3] = (0x80 | (full & 0x3F)).to_byte()
        n = n + 4
        i = i + 2
        continue
      }
    }
    if cp < 0x80 {
      b[n] = cp.to_byte()
      n = n + 1
    } else if cp < 0x800 {
      b[n] = (0xC0 | (cp >> 6)).to_byte()
      b[n + 1] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 2
    } else if cp < 0x10000 {
      b[n] = (0xE0 | (cp >> 12)).to_byte()
      b[n + 1] = (0x80 | ((cp >> 6) & 0x3F)).to_byte()
      b[n + 2] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 3
    } else {
      b[n] = (0xF0 | (cp >> 18)).to_byte()
      b[n + 1] = (0x80 | ((cp >> 12) & 0x3F)).to_byte()
      b[n + 2] = (0x80 | ((cp >> 6) & 0x3F)).to_byte()
      b[n + 3] = (0x80 | (cp & 0x3F)).to_byte()
      n = n + 4
    }
    i = i + 1
  }
  (b, n)
}

fn utf8_len(s : String) -> Int {
  let mut n = 0
  let mut i = 0
  while i < s.length() {
    let cp = s[i].to_int()
    if cp >= 0xD800 && cp <= 0xDBFF && i + 1 < s.length() {
      let lo = s[i + 1].to_int()
      if lo >= 0xDC00 && lo <= 0xDFFF {
        n = n + 4
        i = i + 2
        continue
      }
    }
    let step = if cp < 0x80 { 1 } else if cp < 0x800 { 2 } else if cp < 0x10000 { 3 } else { 4 }
    n = n + step
    i = i + 1
  }
  n
}

///| Parse one HTTP request from a complete receive buffer.
pub fn parse_request(buf : FixedArray[Byte], n : Int) -> HttpRequest {
  let text = bytes_to_string(buf, n)
  let split = find_sub(text, "\r\n\r\n")
  if split < 0 {
    return { http_method: "", path: "", body: "", ok: false }
  }
  let head = slice_str(text, 0, split)
  let body = slice_str(text, split + 4, n)
  let first_end = find_sub(head, "\n")
  let first = if first_end < 0 { head } else { slice_str(head, 0, first_end) }
  let trimmed = trim_str(first)
  let sp = find_char(trimmed, 32)
  if sp < 0 {
    return { http_method: "", path: "", body: "", ok: false }
  }
  let http_method = slice_str(trimmed, 0, sp)
  let rest = slice_str(trimmed, sp + 1, trimmed.length())
  let sp2 = find_char(rest, 32)
  let path = if sp2 < 0 { rest } else { slice_str(rest, 0, sp2) }
  {
    http_method: trim_str(http_method), path: trim_str(path),
    body, ok: true,
  }
}

fn slice_str(s : String, from : Int, to : Int) -> String {
  let mut out = ""
  let end = if to < s.length() { to } else { s.length() }
  for i in from..<end { out = out + (s[i].to_int()).unsafe_to_char().to_string() }
  out
}

fn trim_str(s : String) -> String {
  let mut start = 0
  let mut end = s.length()
  while start < end && (s[start].to_int() == 32 || s[start].to_int() == 13) { start = start + 1 }
  while end > start && (s[end - 1].to_int() == 32 || s[end - 1].to_int() == 13) { end = end - 1 }
  slice_str(s, start, end)
}

fn find_char(s : String, code : Int) -> Int {
  for i in 0..<s.length() {
    if s[i].to_int() == code { return i }
  }
  -1
}

fn find_sub(s : String, needle : String) -> Int {
  let n = s.length()
  let m = needle.length()
  if m == 0 || n < m { return -1 }
  for i in 0..<=(n - m) {
    let mut match_all = true
    for j in 0..<m {
      if s[i + j].to_int() != needle[j].to_int() { match_all = false }
    }
    if match_all { return i }
  }
  -1
}

const SRV_MAX_REQUEST_BYTES : Int = 4 * 1024 * 1024
const SRV_RECV_CHUNK : Int = 65536

fn srv_find_header_end(buf : FixedArray[Byte], n : Int) -> Int {
  if n < 4 { return -1 }
  let mut i = 0
  while i + 3 < n {
    if buf[i] == b'\r' && buf[i + 1] == b'\n' &&
      buf[i + 2] == b'\r' && buf[i + 3] == b'\n' {
      return i + 4
    }
    i += 1
  }
  -1
}

fn srv_lower_byte(c : Int) -> Int {
  if c >= 65 && c <= 90 { c + 32 } else { c }
}

///| Parse Content-Length from the header lines in [0, header_end).
///| Returns -1 when absent, -2 when malformed.
fn srv_content_length(buf : FixedArray[Byte], header_end : Int) -> Int {
  let name = "content-length:"
  let name_len = name.length()
  let mut line_start = 0
  while line_start < header_end && buf[line_start] != b'\n' {
    line_start += 1
  }
  if line_start < header_end { line_start += 1 }
  while line_start < header_end {
    let mut line_end = line_start
    while line_end < header_end && buf[line_end] != b'\n' {
      line_end += 1
    }
    if line_end - line_start >= name_len {
      let mut matched = true
      for k in 0..<name_len {
        if srv_lower_byte(buf[line_start + k].to_int()) !=
          name[k].to_int() {
          matched = false
          break
        }
      }
      if matched {
        let mut j = line_start + name_len
        while j < line_end &&
          (buf[j].to_int() == 32 || buf[j].to_int() == 9) {
          j += 1
        }
        if j >= line_end { return -2 }
        let mut v = 0
        let mut digits = 0
        while j < line_end && buf[j].to_int() != 13 &&
          buf[j].to_int() != 32 && buf[j].to_int() != 9 {
          let d = buf[j].to_int()
          if d < 48 || d > 57 { return -2 }
          v = v * 10 + (d - 48)
          if v > SRV_MAX_REQUEST_BYTES { return -2 }
          digits += 1
          j += 1
        }
        if digits == 0 { return -2 }
        return v
      }
    }
    line_start = line_end + 1
  }
  -1
}

fn srv_json_escape(s : String) -> String {
  let mut out = ""
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c == 34 {
      out = out + "\\\""
    } else if c == 92 {
      out = out + "\\\\"
    } else if c == 10 {
      out = out + "\\n"
    } else if c == 13 {
      out = out + "\\r"
    } else if c == 9 {
      out = out + "\\t"
    } else if c < 32 {
      let hex = "0123456789abcdef"
      let hi = (hex[(c >> 4) & 15].to_int()).unsafe_to_char().to_string()
      let lo = (hex[(c & 15)].to_int()).unsafe_to_char().to_string()
      out = out + "\\u00" + hi + lo
    } else {
      out = out + (c).unsafe_to_char().to_string()
    }
  }
  out
}

fn cors_headers() -> String {
  "Access-Control-Allow-Origin: *\r\n" +
  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
  "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
}

fn http_response(status : String, ctype : String, body : String) -> String {
  "HTTP/1.1 " + status + "\r\n" +
  "Content-Type: " + ctype + "\r\n" +
  cors_headers() +
  "Content-Length: " + utf8_len(body).to_string() + "\r\n" +
  "Connection: close\r\n" +
  "\r\n" + body
}

fn send_all(sock : UInt64, text : String) -> Bool {
  let (b, n) = string_to_bytes(text)
  let sent = @ffi.moonku_sock_send(sock, b, n)
  sent == n
}

fn models_json(models : Array[ModelEntry]) -> String {
  let mut out = "{\"object\":\"list\",\"data\":["
  for i in 0..<models.length() {
    if i > 0 { out = out + "," }
    let m = models[i]
    out = out + "{\"id\":\"" + srv_json_escape(m.key) +
      "\",\"object\":\"model\",\"created\":0," +
      "\"owned_by\":\"moonkuda\",\"arch\":\"" + srv_json_escape(m.arch) +
      "\",\"quant\":\"" + srv_json_escape(m.quant) +
      "\",\"dim\":" + m.dim.to_string() +
      ",\"ctx\":" + m.ctx.to_string() +
      ",\"snapshot_ready\":" + (if m.snapshot_ready { "true" } else { "false" }) +
      ",\"gidx_ready\":" + (if m.gidx.length() > 0 { "true" } else { "false" }) +
      ",\"tree_path\":\"" + srv_json_escape(m.tree_path) +
      "\",\"capability\":\"" + srv_json_escape(m.capability) +
      "\",\"missing_nodes\":" + srv_string_array_json(m.missing_nodes) + "}"
  }
  out + "]}"
}

fn health_json(models : Array[ModelEntry], active : BoundModel?) -> String {
  let mut ready = 0
  for m in models { if m.snapshot_ready { ready = ready + 1 } }
  let active_key = match active {
    Some(b) => b.entry.key
    None => ""
  }
  "{\"status\":\"ok\",\"models\":" + models.length().to_string() +
  ",\"ready\":" + ready.to_string() +
  ",\"active_model\":\"" + srv_json_escape(active_key) + "\"" +
  ",\"backend\":\"" + (if using_sim() { "sim" } else { "gpu" }) + "\"}"
}

///| Build the full HTTP response for one completion request (JSON or SSE).
fn srv_completion_reply(b : BoundModel, model : String, prompt : Array[Int],
                        max_tokens : Int, temperature : Float, top_p : Float,
                        eos : Int, stream : Bool) -> String {
  let gen = run_completion_timed(b, prompt, max_tokens, temperature, top_p, eos)
  let tokens = gen.tokens
  if stream {
    let mut sse = ""
    for t in tokens { sse = sse + sse_token_frame(model, t, false) }
    sse = sse + sse_token_frame(model, 0, true) + sse_done_frame()
    return "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" +
      cors_headers() +
      "Cache-Control: no-cache\r\nConnection: close\r\n" +
      "Content-Length: " + utf8_len(sse).to_string() + "\r\n\r\n" + sse
  }
  http_response("200 OK", "application/json",
    completion_json(model, tokens, stream, gen.scope, gen.ms, gen.bytes_per_token))
}

///| Handle one request and write the response.
///| Returns (socket_ok, active_model) so the serve loop can keep the woken
///| model and release it after the dialog goes idle.
pub fn handle_connection(sock : UInt64, models : Array[ModelEntry], bound : BoundModel?,
                         wb : WorkbenchConfig) -> (Bool, BoundModel?) {
  let buf = FixedArray::make(SRV_MAX_REQUEST_BYTES, b'\x00')
  let chunk = FixedArray::make(SRV_RECV_CHUNK, b'\x00')
  let mut n = 0
  let mut header_end = -1
  let mut need = -1
  let mut bad = false
  let mut too_large = false
  while !bad {
    if header_end >= 0 && n >= need { break }
    if n >= SRV_MAX_REQUEST_BYTES {
      too_large = true
      bad = true
      break
    }
    let room = SRV_MAX_REQUEST_BYTES - n
    let ask = if room < SRV_RECV_CHUNK { room } else { SRV_RECV_CHUNK }
    let got = @ffi.moonku_sock_recv(sock, chunk, ask)
    if got <= 0 {
      if n == 0 {
        ignore(@ffi.moonku_sock_close(sock))
        return (false, bound)
      }
      bad = true
      break
    }
    if got > ask {
      bad = true
      break
    }
    for i in 0..<got { buf[n + i] = chunk[i] }
    n += got
    if header_end < 0 {
      header_end = srv_find_header_end(buf, n)
      if header_end >= 0 {
        let cl = srv_content_length(buf, header_end)
        if cl == -2 {
          bad = true
          break
        }
        let body_len = if cl >= 0 { cl } else { 0 }
        if header_end + body_len > SRV_MAX_REQUEST_BYTES {
          too_large = true
          bad = true
          break
        }
        need = header_end + body_len
      }
    }
  }
  if bad || header_end < 0 || n < need {
    let status = if too_large { "413 Payload Too Large" } else { "400 Bad Request" }
    let msg = if too_large { "request too large" } else { "malformed request" }
    let resp = http_response(status, "application/json",
      "{\"error\":{\"message\":\"" + msg + "\",\"type\":\"invalid_request\"}}")
    let ok = send_all(sock, resp)
    ignore(@ffi.moonku_sock_close(sock))
    return (ok, bound)
  }
  let req_len = if need > 0 { need } else { n }
  let req = parse_request(buf, req_len)
  if !req.ok {
    let resp = http_response("400 Bad Request", "application/json",
      "{\"error\":{\"message\":\"malformed request\",\"type\":\"invalid_request\"}}")
    let ok = send_all(sock, resp)
    ignore(@ffi.moonku_sock_close(sock))
    return (ok, bound)
  }
  let active = ensure_bound(models, bound, request_model(req.body))
  let (path, params) = srv_split_query(req.path)
  if req.http_method == "OPTIONS" {
    let ok = send_all(sock, http_response("200 OK", "text/plain", ""))
    ignore(@ffi.moonku_sock_close(sock))
    return (ok, active)
  }
  let mut resp = ""
  if path == "/ui" || path == "/" {
    resp = http_response("200 OK", "text/html; charset=utf-8", @console.page())
  } else if path == "/health" && req.http_method == "GET" {
    resp = http_response("200 OK", "application/json", health_json(models, active))
  } else if (path == "/v1/models" || path == "/models") && req.http_method == "GET" {
    resp = http_response("200 OK", "application/json", models_json(models))
  } else if path == "/v1/models" || path == "/models" {
    resp = http_response("405 Method Not Allowed", "application/json",
      "{\"error\":{\"message\":\"http_method not allowed\",\"type\":\"invalid_request\"}}")
  } else if (path == "/v1/chat/completions" || path == "/chat/completions") && req.http_method == "POST" {
    match parse_chat(req.body) {
      None => {
        resp = http_response("400 Bad Request", "application/json",
          "{\"error\":{\"message\":\"invalid chat body\",\"type\":\"invalid_request\"}}")
      }
      Some(reqp) => {
        guard active is Some(b) else {
          let r = http_response("503 Service Unavailable", "application/json",
            "{\"error\":{\"message\":\"model not ready or unknown\",\"type\":\"server_error\"}}")
          let ok = send_all(sock, r)
          ignore(@ffi.moonku_sock_close(sock))
          return (ok, active)
        }
        let (model, text, max_tokens, stream) = reqp
        let prompt = encode(b.tokenizer, text)
        if prompt.length() == 0 {
          resp = http_response("400 Bad Request", "application/json",
            "{\"error\":{\"message\":\"tokenizer produced no tokens\",\"type\":\"invalid_request\"}}")
        } else {
          let toks = run_completion_timed(b, prompt, max_tokens, 0.0, 1.0, b.entry.eos).tokens
          let decoded = decode(b.tokenizer, toks)
          if stream {
            let mut sse = ""
            for t in toks {
              let one : Array[Int] = [t]
              sse = sse + sse_chat_frame(model, decode(b.tokenizer, one), false)
            }
            sse = sse + sse_chat_frame(model, "", true) + sse_done_frame()
            let h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" +
              cors_headers() +
              "Cache-Control: no-cache\r\nConnection: close\r\n" +
              "Content-Length: " + utf8_len(sse).to_string() + "\r\n\r\n"
            let ok = send_all(sock, h + sse)
            ignore(@ffi.moonku_sock_close(sock))
            return (ok, active)
          }
          resp = http_response("200 OK", "application/json", chat_json(model, decoded, toks.length()))
        }
      }
    }
  } else if (path == "/v1/completions" || path == "/completions") && req.http_method == "POST" {
    match parse_completion(req.body) {
      None => {
        // OpenAI clients often send a text prompt; accept that shape too.
        match parse_completion_text(req.body) {
          None => {
            resp = http_response("400 Bad Request", "application/json",
              "{\"error\":{\"message\":\"invalid completion body\",\"type\":\"invalid_request\"}}")
          }
          Some(textp) => {
            guard active is Some(b) else {
              let resp_no_model = http_response("503 Service Unavailable", "application/json",
                "{\"error\":{\"message\":\"model not ready or unknown\",\"type\":\"server_error\"}}")
              let ok = send_all(sock, resp_no_model)
              ignore(@ffi.moonku_sock_close(sock))
              return (ok, active)
            }
            let (model, ptext, max_tokens, temperature, top_p, eos, stream) = textp
            let prompt = encode(b.tokenizer, ptext)
            if prompt.length() == 0 {
              resp = http_response("400 Bad Request", "application/json",
                "{\"error\":{\"message\":\"tokenizer produced no tokens\",\"type\":\"invalid_request\"}}")
            } else {
              resp = srv_completion_reply(b, model, prompt, max_tokens, temperature, top_p, eos, stream)
            }
          }
        }
      }
      Some(reqp) => {
        guard active is Some(b) else {
          let resp_no_model = http_response("503 Service Unavailable", "application/json",
            "{\"error\":{\"message\":\"model not ready or unknown\",\"type\":\"server_error\"}}")
          let ok = send_all(sock, resp_no_model)
          ignore(@ffi.moonku_sock_close(sock))
          return (ok, active)
        }
        let (model, prompt, max_tokens, temperature, top_p, eos, stream) = reqp
        resp = srv_completion_reply(b, model, prompt, max_tokens, temperature, top_p, eos, stream)
      }
    }
  } else if path == "/api/workbench/models" && req.http_method == "GET" {
    let groups = wb_inventory(wb)
    resp = http_response("200 OK", "application/json", wb_groups_json(groups, wb.preps))
  } else if path == "/api/workbench/scan" && req.http_method == "POST" {
    let roots = srv_param_roots(params)
    let depth = srv_param_int(params, "depth", 0)
    let timeout_ms = srv_param_int(params, "timeout_ms", 0)
    let id = wb_start_scan(wb, roots, depth, timeout_ms)
    resp = http_response("200 OK", "application/json",
      "{\"id\":\"" + id + "\",\"status\":\"running\",\"roots\":" +
      srv_string_array_json(roots) + "}")
  } else if path.has_prefix("/api/workbench/scan/") && req.http_method == "GET" {
    let id = slice_str(path, "/api/workbench/scan/".length(), path.length())
    resp = http_response("200 OK", "application/json", wb_scan_json(wb.scans, id))
  } else if path == "/api/workbench/connect" && req.http_method == "POST" {
    let target = srv_body_str(req.body, "path")
    let level = srv_body_str(req.body, "level")
    if target.length() == 0 {
      resp = http_response("400 Bad Request", "application/json",
        "{\"error\":{\"message\":\"connect needs a path field\",\"type\":\"invalid_request\"}}")
    } else {
      let t0 = @ffi.moonku_time_ms()
      let raw = wb_connect(target, level, wb.preps, models)
      let limit = if level == "meta" { 5 } else if level == "load" { 60 } else { 300 }
      let elapsed = @ffi.moonku_time_ms() - t0
      if elapsed > limit.to_int64() * 1000L {
        resp = http_response("200 OK", "application/json",
          "{\"level\":\"" + level + "\",\"status\":\"TIMEOUT\",\"ms\":" +
          elapsed.to_string() + ",\"detail\":\"exceeded " + limit.to_string() + "s budget\"}")
      } else {
        resp = http_response("200 OK", "application/json", raw)
      }
    }
  } else {
    resp = http_response("404 Not Found", "application/json",
      "{\"error\":{\"message\":\"unknown path\",\"type\":\"invalid_request\"}}")
  }
  let ok = send_all(sock, resp)
  ignore(@ffi.moonku_sock_close(sock))
  (ok, active)
}

fn host_bytes(host : String) -> FixedArray[Byte] {
  let b = FixedArray::make(host.length() + 1, b'\x00')
  for i in 0..<host.length() { b[i] = (host[i].to_uint() & 0xFF).to_byte() }
  b
}

///| Start the accept loop. Models are woken by requests and released when idle.
///| idle_exit_sec > 0 terminates the process after that many idle seconds.
pub fn serve(port : Int, host : String, models : Array[ModelEntry],
             idle_unload_sec : Int, idle_exit_sec : Int, wb : WorkbenchConfig) -> Int {
  let handles = FixedArray::make(1, 0UL)
  let hb = host_bytes(host)
  let rc = @ffi.moonku_sock_listen_at(handles, hb, host.length(), port, 16)
  if rc != 0 {
    println("SERVE: listen failed rc=\{rc} host=\{host} port=\{port}")
    return rc
  }
  let listener = handles[0]
  let mut active : BoundModel? = None
  let mut last_request = @ffi.moonku_time_ms()
  println("SERVE: listening on \{host}:\{port} models=\{models.length()} lazy-load=on idle_unload=\{idle_unload_sec}s")
  while true {
    let now = @ffi.moonku_time_ms()
    let idle_ms = now - last_request
    if idle_exit_sec > 0 && idle_ms > idle_exit_sec.to_int64() * 1000L {
      println("SERVE: idle exit after \{idle_exit_sec}s")
      return 0
    }
    match active {
      Some(b) => {
        if idle_unload_sec > 0 && idle_ms > idle_unload_sec.to_int64() * 1000L {
          println("MODEL: sleep key=\{b.entry.key} idle=\{idle_unload_sec}s")
          bound_free(b)
          reset_active_snapshot()
          active = None
        }
      }
      None => ()
    }
    wb_pump(wb)
    let clients = FixedArray::make(1, 0UL)
    let arc = @ffi.moonku_sock_accept_timeout(listener, clients, 1000)
    if arc == -3 { continue }
    if arc != 0 {
      println("SERVE: accept error \{arc}")
      continue
    }
    let (ok, next) = handle_connection(clients[0], models, active, wb)
    ignore(ok)
    active = next
    match active {
      Some(_) => last_request = @ffi.moonku_time_ms()
      None => ()
    }
  }
  0
}

///| Split a request path into its path and decoded query parameters.
fn srv_split_query(path : String) -> (String, Array[(String, String)]) {
  let params : Array[(String, String)] = []
  let q = find_char(path, 63)
  if q < 0 { return (path, params) }
  let base = slice_str(path, 0, q)
  let query = slice_str(path, q + 1, path.length())
  let mut start = 0
  while start <= query.length() {
    let rest = slice_str(query, start, query.length())
    let amp = find_char(rest, 38)
    let seg = if amp < 0 { rest } else { slice_str(rest, 0, amp) }
    let eq = find_char(seg, 61)
    if eq >= 0 {
      params.push((srv_url_decode(slice_str(seg, 0, eq)), srv_url_decode(slice_str(seg, eq + 1, seg.length()))))
    }
    if amp < 0 { break }
    start = start + amp + 1
  }
  (base, params)
}

///| Minimal percent-decoding for query and path values.
fn srv_url_decode(s : String) -> String {
  let mut out = ""
  let mut i = 0
  while i < s.length() {
    let c = s[i].to_int()
    if c == 37 && i + 2 < s.length() {
      let h = srv_hex(s[i + 1].to_int())
      let l = srv_hex(s[i + 2].to_int())
      if h >= 0 && l >= 0 {
        out = out + (h * 16 + l).unsafe_to_char().to_string()
        i = i + 3
        continue
      }
    }
    out = out + (c).unsafe_to_char().to_string()
    i = i + 1
  }
  out
}

fn srv_hex(code : Int) -> Int {
  let v = code
  if v >= 48 && v <= 57 { return v - 48 }
  if v >= 65 && v <= 70 { return v - 55 }
  if v >= 97 && v <= 102 { return v - 87 }
  -1
}

fn srv_parse_int(s : String, fallback : Int) -> Int {
  let t = s.trim()
  if t.length() == 0 { return fallback }
  let mut n = 0
  let mut ok = false
  for i in 0..<t.length() {
    let c = t[i].to_int()
    if c < 48 || c > 57 { return fallback }
    n = n * 10 + (c - 48)
    ok = true
  }
  if ok { n } else { fallback }
}

fn srv_param_int(params : Array[(String, String)], key : String, fallback : Int) -> Int {
  for p in params {
    if p.0 == key { return srv_parse_int(p.1, fallback) }
  }
  fallback
}

///| Scan roots: the roots parameter, or every fixed and removable drive.
fn srv_param_roots(params : Array[(String, String)]) -> Array[String] {
  let out : Array[String] = []
  for p in params {
    if p.0 != "roots" { continue }
    let mut start = 0
    let v = p.1
    while start <= v.length() {
      let rest = slice_str(v, start, v.length())
      let sep = find_char(rest, 59)
      let seg = if sep < 0 { rest } else { slice_str(rest, 0, sep) }
      if seg.length() > 0 { out.push(seg) }
      if sep < 0 { break }
      start = start + sep + 1
    }
  }
  if out.length() == 0 { return wb_drives() }
  out
}

fn srv_string_array_json(items : Array[String]) -> String {
  let mut out = "["
  for i in 0..<items.length() {
    if i > 0 { out = out + "," }
    out = out + "\"" + srv_json_escape(items[i]) + "\""
  }
  out + "]"
}

///| Read one string field from a JSON request body.
fn srv_body_str(body : String, key : String) -> String {
  let parsed = @json.parse(body) catch {
    (_ : @json.ParseError) => return ""
  }
  match (if parsed is Object(__obj) { __obj.get(key) } else { None }) {
    Some(v) => match v { String(s) => s; _ => "" }
    None => ""
  }
}
