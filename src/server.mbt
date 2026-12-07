///| Minimal loopback HTTP/1.1 server. MoonBit owns all protocol policy;
///| the C stub only provides accept/recv/send/close atoms.

pub struct HttpRequest {
  method : String
  path : String
  body : String
  ok : Bool
}

fn bytes_to_string(buf : FixedArray[Byte], n : Int) -> String {
  let mut s = ""
  for i in 0..<n { s = s + Char::from_int(buf[i].to_int()).to_string() }
  s
}

fn string_to_bytes(s : String) -> (FixedArray[Byte], Int) {
  let b = FixedArray::make(s.length() * 4 + 1, b'\x00')
  let mut n = 0
  for i in 0..<s.length() {
    let cp = s[i].to_int()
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
  }
  (b, n)
}

fn utf8_len(s : String) -> Int {
  let mut n = 0
  for i in 0..<s.length() {
    let cp = s[i].to_int()
    let step = if cp < 0x80 { 1 } else if cp < 0x800 { 2 } else if cp < 0x10000 { 3 } else { 4 }
    n = n + step
  }
  n
}

///| Parse one HTTP request from a complete receive buffer.
pub fn parse_request(buf : FixedArray[Byte], n : Int) -> HttpRequest {
  let text = bytes_to_string(buf, n)
  let split = find_sub(text, "\r\n\r\n")
  if split < 0 {
    return { method: "", path: "", body: "", ok: false }
  }
  let head = slice_str(text, 0, split)
  let body = slice_str(text, split + 4, n)
  let first_end = find_sub(head, "\n")
  let first = if first_end < 0 { head } else { slice_str(head, 0, first_end) }
  let trimmed = trim_str(first)
  let sp = find_char(trimmed, 32)
  if sp < 0 {
    return { method: "", path: "", body: "", ok: false }
  }
  let method = slice_str(trimmed, 0, sp)
  let rest = slice_str(trimmed, sp + 1, trimmed.length())
  let sp2 = find_char(rest, 32)
  let path = if sp2 < 0 { rest } else { slice_str(rest, 0, sp2) }
  {
    method: trim_str(method), path: trim_str(path),
    body, ok: true,
  }
}

fn slice_str(s : String, from : Int, to : Int) -> String {
  let mut out = ""
  let end = if to < s.length() { to } else { s.length() }
  for i in from..<end { out = out + Char::from_int(s[i].to_int()).to_string() }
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
    } else {
      out = out + Char::from_int(c).to_string()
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
      ",\"snapshot_ready\":" + (if m.snapshot_ready { "true" } else { "false" }) + "}"
  }
  out + "]}"
}

fn health_json(models : Array[ModelEntry], active : BoundModel?) -> String {
  var ready = 0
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

///| Handle one request and write the response.
///| Returns (socket_ok, active_model) so the serve loop can keep the woken
///| model and release it after the dialog goes idle.
pub fn handle_connection(sock : UInt64, models : Array[ModelEntry], bound : BoundModel?) -> (Bool, BoundModel?) {
  let buf = FixedArray::make(65536, b'\x00')
  let n = @ffi.moonku_sock_recv(sock, buf, buf.length())
  if n <= 0 { ignore(@ffi.moonku_sock_close(sock)); return (false, bound) }
  let req = parse_request(buf, n)
  if !req.ok {
    let resp = http_response("400 Bad Request", "application/json",
      "{\"error\":{\"message\":\"malformed request\",\"type\":\"invalid_request\"}}")
    let ok = send_all(sock, resp)
    ignore(@ffi.moonku_sock_close(sock))
    return (ok, bound)
  }
  let active = ensure_bound(models, bound, request_model(req.body))
  let path = req.path
  if req.method == "OPTIONS" {
    let ok = send_all(sock, http_response("200 OK", "text/plain", ""))
    ignore(@ffi.moonku_sock_close(sock))
    return (ok, active)
  }
  let mut resp = ""
  if path == "/ui" || path == "/" {
    resp = http_response("200 OK", "text/html; charset=utf-8", @console.page())
  } else if path == "/health" && req.method == "GET" {
    resp = http_response("200 OK", "application/json", health_json(models, active))
  } else if (path == "/v1/models" || path == "/models") && req.method == "GET" {
    resp = http_response("200 OK", "application/json", models_json(models))
  } else if path == "/v1/models" || path == "/models" {
    resp = http_response("405 Method Not Allowed", "application/json",
      "{\"error\":{\"message\":\"method not allowed\",\"type\":\"invalid_request\"}}")
  } else if (path == "/v1/chat/completions" || path == "/chat/completions") && req.method == "POST" {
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
          let toks = run_completion(b, prompt, max_tokens, 0.0, 1.0, b.entry.eos)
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
  } else if (path == "/v1/completions" || path == "/completions") && req.method == "POST" {
    match parse_completion(req.body) {
      None => {
        resp = http_response("400 Bad Request", "application/json",
          "{\"error\":{\"message\":\"invalid completion body\",\"type\":\"invalid_request\"}}")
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
        let tokens = run_completion(b, prompt, max_tokens, temperature, top_p, eos)
        if stream {
          let mut sse = ""
          for t in tokens { sse = sse + sse_token_frame(model, t, false) }
          sse = sse + sse_token_frame(model, 0, true) + sse_done_frame()
          let h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" +
            cors_headers() +
            "Cache-Control: no-cache\r\nConnection: close\r\n" +
            "Content-Length: " + utf8_len(sse).to_string() + "\r\n\r\n"
          let ok = send_all(sock, h + sse)
          ignore(@ffi.moonku_sock_close(sock))
          return (ok, active)
        }
        resp = http_response("200 OK", "application/json", completion_json(model, tokens, stream))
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
             idle_unload_sec : Int, idle_exit_sec : Int) -> Int {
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
          reset_active_snapshot()
          active = None
        }
      }
      None => ()
    }
    let clients = FixedArray::make(1, 0UL)
    let arc = @ffi.moonku_sock_accept_timeout(listener, clients, 1000)
    if arc == -3 { continue }
    if arc != 0 {
      println("SERVE: accept error \{arc}")
      continue
    }
    let (ok, next) = handle_connection(clients[0], models, active)
    ignore(ok)
    active = next
    match active {
      Some(_) => last_request = @ffi.moonku_time_ms()
      None => ()
    }
  }
  0
}
