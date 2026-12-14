///| P1-7 assertions: the unified device layer against host ports of
///| src/stack.mbt (attention + FFN) and src/ssm.mbt (recurrent path).
///| The host ports are written here from the same semantics so that a
///| mismatch points at the device code, not at a shared helper.

///| fp16 -> f32 (the ggml conversion).
fn t2_fp16(h : UInt) -> Float {
  let s = (h >> 15) & 1U
  let e = (h >> 10) & 0x1FU
  let m = h & 0x3FFU
  let mut bits : UInt = 0U
  if e == 0U {
    if m == 0U {
      bits = s << 31
    } else {
      let mut mm = m
      let mut ex = 0
      while (mm & 0x400U) == 0U {
        mm = mm << 1
        ex = ex + 1
      }
      mm = mm & 0x3FFU
      let exp = 127U - 15U - ex.reinterpret_as_uint()
      bits = (s << 31) | (exp << 23) | (mm << 13)
    }
  } else {
    if e == 31U {
      bits = (s << 31) | 0x7F800000U | (m << 13)
    } else {
      let exp = e + 127U - 15U
      bits = (s << 31) | (exp << 23) | (m << 13)
    }
  }
  Float::reinterpret_from_uint(bits)
}

///| Decode one Q8_0 row (32 blocks of 34 bytes) into F32.
fn t2_q8_row(w : FixedArray[Byte], row_bytes : Int, dim : Int,
              out : FixedArray[Float]) -> Unit {
  let nblk = dim / 32
  for b in 0..<nblk {
    let base = row_bytes + b * 34
    let h = ((w[base].to_int() & 0xFF) | ((w[base + 1].to_int() & 0xFF) << 8)).reinterpret_as_uint()
    let d = t2_fp16(h)
    for i in 0..<32 {
      let q = w[base + 2 + i].to_int()
      let qf = if q < 128 { Float::from_int(q) } else { Float::from_int(q - 256) }
      out[b * 32 + i] = qf * d
    }
  }
}

///| RMS norm over a whole vector (test-local copy).
fn t2_rmsnorm_f32(w : FixedArray[Float], x : FixedArray[Float], n : Int,
                   eps : Float) -> FixedArray[Float] {
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = (1.0 : Float) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  let out = FixedArray::make(n, (0.0 : Float))
  for i in 0..<n { out[i] = x[i] * w[i] * inv }
  out
}

///| NeoX rope over the first 64 dims of one head (test-local copy).
fn t2_rope64(v : FixedArray[Float], off : Int, pos : Int, base : Float) -> Unit {
  let scale = @math.powf(base, (-2.0 : Float) / (64.0 : Float))
  let mut th = Float::from_int(pos)
  for p in 0..<32 {
    let c = @math.cosf(th)
    let s = @math.sinf(th)
    let x0 = v[off + p]
    let x1 = v[off + p + 32]
    v[off + p] = x0 * c - x1 * s
    v[off + p + 32] = x0 * s + x1 * c
    th = th * scale
  }
}

///| Sigmoid (test-local copy).
fn t2_sigmoid(x : Float) -> Float {
  (1.0 : Float) / ((1.0 : Float) + @math.expf(-x))
}

///| Max abs diff over n elements.
fn t2_maxdiff(a : FixedArray[Float], b : FixedArray[Float], n : Int) -> Float {
  let mut mx : Float = 0.0
  for i in 0..<n {
    let d = (a[i] - b[i]).abs()
    if d > mx { mx = d }
  }
  mx
}

///| Decode raw F32 bytes into a vector (test-local helper).
fn t2_f32_vec(bytes : FixedArray[Byte], n : Int) -> FixedArray[Float] {
  let out = FixedArray::make(n, (0.0 : Float))
  for i in 0..<n {
    let bits = (bytes[i * 4].to_int() & 0xFF) | ((bytes[i * 4 + 1].to_int() & 0xFF) << 8) |
      ((bytes[i * 4 + 2].to_int() & 0xFF) << 16) | ((bytes[i * 4 + 3].to_int() & 0xFF) << 24)
    out[i] = Float::reinterpret_from_uint(bits.reinterpret_as_uint())
  }
  out
}

///| Host FFN: post_attention_norm -> SwiGLU -> down projection -> residual.
///| post is the decoded post_attention_norm vector; gate/up/down are the raw
///| Q8_0 bytes; res is the residual sum produced by the attention or SSM half.
fn t2_ffn_host(post : FixedArray[Float], gate : FixedArray[Byte],
               up : FixedArray[Byte], down : FixedArray[Byte],
               res : FixedArray[Float], dim : Int, ffn : Int,
               eps : Float) -> FixedArray[Float] {
  let hn = t2_rmsnorm_f32(post, res, dim, eps)
  let g = FixedArray::make(ffn, (0.0 : Float))
  let u = FixedArray::make(ffn, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(gate, hn, g, ffn, dim, 8))
  ignore(@engine.oracle_gemv_quantized(up, hn, u, ffn, dim, 8))
  for i in 0..<ffn { g[i] = g[i] * t2_sigmoid(g[i]) * u[i] }
  let fo = FixedArray::make(dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(down, g, fo, dim, ffn, 8))
  let out = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = res[i] + fo[i] }
  out
}

///| Host attention layer (src/stack.mbt semantics) followed by the host FFN.
///| raws: [attn_norm, attn_q, attn_k, attn_v, attn_output, post_norm,
///| ffn_gate, ffn_up, ffn_down]; qnrm/knrm are the per-head F32 norms;
///| kv is the host KV cache [2 * seq_cap * kv_dim].
fn t2_attn_layer_host(raws : Array[FixedArray[Byte]],
                       qnrm : FixedArray[Float], knrm : FixedArray[Float],
                       hidden : FixedArray[Float], kv : FixedArray[Float],
                       pos : Int, seq_cap : Int, dim : Int, ffn : Int,
                       n_heads : Int, n_kv : Int, head_dim : Int,
                       eps : Float, base : Float) -> FixedArray[Float] {
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let an = t2_f32_vec(raws[0], dim)
  let x = t2_rmsnorm_f32(an, hidden, dim, eps)
  let qfull = FixedArray::make(2 * q_dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(raws[1], x, qfull, 2 * q_dim, dim, 8))
  let q = FixedArray::make(q_dim, (0.0 : Float))
  for h in 0..<n_heads {
    for d in 0..<head_dim { q[h * head_dim + d] = qfull[h * 2 * head_dim + d] }
  }
  let k = FixedArray::make(kv_dim, (0.0 : Float))
  let v = FixedArray::make(kv_dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(raws[2], x, k, kv_dim, dim, 8))
  ignore(@engine.oracle_gemv_quantized(raws[3], x, v, kv_dim, dim, 8))
  for h in 0..<n_heads {
    let seg = FixedArray::make(head_dim, (0.0 : Float))
    for d in 0..<head_dim { seg[d] = q[h * head_dim + d] }
    let ns = t2_rmsnorm_f32(qnrm, seg, head_dim, eps)
    for d in 0..<head_dim { q[h * head_dim + d] = ns[d] }
  }
  for h in 0..<n_kv {
    let seg = FixedArray::make(head_dim, (0.0 : Float))
    for d in 0..<head_dim { seg[d] = k[h * head_dim + d] }
    let ns = t2_rmsnorm_f32(knrm, seg, head_dim, eps)
    for d in 0..<head_dim { k[h * head_dim + d] = ns[d] }
  }
  for h in 0..<n_heads { t2_rope64(q, h * head_dim, pos, base) }
  for h in 0..<n_kv { t2_rope64(k, h * head_dim, pos, base) }
  let vbase = seq_cap * kv_dim
  for d in 0..<kv_dim { kv[pos * kv_dim + d] = k[d] }
  for d in 0..<kv_dim { kv[vbase + pos * kv_dim + d] = v[d] }
  let scale = (1.0 : Float) / @math.powf(Float::from_int(head_dim), (0.5 : Float))
  let group = n_heads / n_kv
  let attn = FixedArray::make(q_dim, (0.0 : Float))
  for h in 0..<n_heads {
    let kh = h / group
    let scores = FixedArray::make(pos + 1, (0.0 : Float))
    let mut mx : Float = -1000000000.0
    for t in 0..=(pos) {
      let mut sc : Float = 0.0
      for d in 0..<head_dim {
        sc = sc + q[h * head_dim + d] * kv[t * kv_dim + kh * head_dim + d]
      }
      sc = sc * scale
      scores[t] = sc
      if sc > mx { mx = sc }
    }
    let mut den : Float = 0.0
    for t in 0..=(pos) { scores[t] = @math.expf(scores[t] - mx); den = den + scores[t] }
    for d in 0..<head_dim {
      let mut acc : Float = 0.0
      for t in 0..=(pos) {
        acc = acc + scores[t] * kv[vbase + t * kv_dim + kh * head_dim + d]
      }
      attn[h * head_dim + d] = acc / den
    }
  }
  for h in 0..<n_heads {
    for d in 0..<head_dim {
      let gv = t2_sigmoid(qfull[h * 2 * head_dim + head_dim + d])
      attn[h * head_dim + d] = attn[h * head_dim + d] * gv
    }
  }
  let proj = FixedArray::make(dim, (0.0 : Float))
  ignore(@engine.oracle_gemv_quantized(raws[4], attn, proj, dim, q_dim, 8))
  let res = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { res[i] = hidden[i] + proj[i] }
  let post = t2_f32_vec(raws[5], dim)
  t2_ffn_host(post, raws[6], raws[7], raws[8], res, dim, ffn, eps)
}
///| Read one tensor's raw bytes from the GGUF.
fn t2_read(m : @engine.GgufMeta, name : String) -> FixedArray[Byte]? {
  let t = match @engine.gguf_tensor(m, name) { Some(x) => x; None => return None }
  let n = @engine.tensor_bytes(t)
  if n <= 0 { return None }
  let buf = FixedArray::make(n, (0 : Byte))
  if @engine.read_tensor_bytes(m, t, buf) != n { return None }
  Some(buf)
}

///| Read one F32 tensor from the GGUF.
fn t2_read_f32(m : @engine.GgufMeta, name : String) -> FixedArray[Float]? {
  match t2_read(m, name) {
    None => None
    Some(b) => Some(t2_f32_vec(b, b.length() / 4))
  }
}

///| Upload a host byte array to the device.
fn t2_upload_bytes(v : FixedArray[Byte]) -> UInt64? {
  let n = v.length()
  let hres = @engine.pinned_alloc(n.to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return None }
  if @engine.pinned_write(host, v, n.to_int64()) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let out = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(n.to_int64(), out) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.pinned_h2d_async(host, out[0], n.to_int64(), stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.stream_sync(stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  ignore(@engine.pinned_release(host))
  ignore(@engine.stream_destroy(stream))
  Some(out[0])
}

///| Upload a host float array to the device.
fn t2_upload(v : FixedArray[Float]) -> UInt64? {
  let n = v.length()
  let b = FixedArray::make(n * 4, (0 : Byte))
  for i in 0..<n {
    let bits = v[i].reinterpret_as_uint()
    b[i * 4] = (bits & 0xFFU).to_byte()
    b[i * 4 + 1] = ((bits >> 8) & 0xFFU).to_byte()
    b[i * 4 + 2] = ((bits >> 16) & 0xFFU).to_byte()
    b[i * 4 + 3] = ((bits >> 24) & 0xFFU).to_byte()
  }
  let hres = @engine.pinned_alloc((n * 4).to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return None }
  if @engine.pinned_write(host, b, (n * 4).to_int64()) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let out = FixedArray::make(1, 0UL)
  if @engine.dev_alloc((n * 4).to_int64(), out) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.pinned_h2d_async(host, out[0], (n * 4).to_int64(), stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  if @engine.stream_sync(stream) != 0 {
    ignore(@engine.pinned_release(host)); return None
  }
  ignore(@engine.pinned_release(host))
  ignore(@engine.stream_destroy(stream))
  Some(out[0])
}

///| Read back n F32 values from the device.
fn t2_readback(devp : UInt64, n : Int) -> FixedArray[Float] {
  let b = FixedArray::make(n * 4, (0 : Byte))
  ignore(@engine.dev_read_bytes(devp, b, (n * 4).to_int64()))
  t2_f32_vec(b, n)
}

test "P1-7a: embed_q8_0_row dequantizes one token row on the device" {
  match @engine.transport_init() {
    Err(e) => { println("P1-7a skip: " + @engine.transport_error_string(e)); assert_eq(true, true); return }
    Ok(_) => ()
  }
  let kn = match @engine.load_layer_kernels() {
    Ok(x) => x; Err(e) => { println("P1-7a load fail: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let dim = 1024
  // a synthetic Q8_0 table: two rows of 32 blocks (34 bytes each)
  let nblk = dim / 32
  let row_bytes = nblk * 34
  let table = FixedArray::make(row_bytes * 2, (0 : Byte))
  for r in 0..<2 {
    for b in 0..<nblk {
      let base = r * row_bytes + b * 34
      // scale 0.5 as fp16 (0x3800)
      table[base] = (0x00 : Byte)
      table[base + 1] = (0x38 : Byte)
      for i in 0..<32 {
        let q = (b * 3 + i + r * 7) % 256
        table[base + 2 + i] = q.to_byte()
      }
    }
  }
  let d_tab = match t2_upload_bytes(table) { Some(d) => d; None => { assert_eq("ok", "up"); return } }
  let out = FixedArray::make(dim, (0.0 : Float))
  let d_out = match t2_upload(out) { Some(d) => d; None => { assert_eq("ok", "up out"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let r = @engine.embed_dev(kn, d_tab, d_out, 1, dim)
  guard r is Ok(_) else { assert_eq("ok", "embed"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  let back = t2_readback(d_out, dim)
  let host = FixedArray::make(dim, (0.0 : Float))
  t2_q8_row(table, row_bytes, dim, host)
  let d = t2_maxdiff(back, host, dim)
  println("P1-7a EMBED: maxdiff=" + d.to_string() + " v0=" + back[0].to_string() + "/" + host[0].to_string())
  assert_eq(d < (0.000001 : Float), true)
  ignore(@engine.dev_free(d_tab))
  ignore(@engine.dev_free(d_out))
  ignore(@engine.stream_destroy(stream))
}

test "P1-7b: device FFN matches the host SwiGLU reference" {
  if !@engine.qwen08b_gguf_present() { println("P1-7b SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let ffn = 3584
  let eps : Float = 0.000001
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let kn = match @engine.load_ffn_kernels() {
    Ok(x) => x; Err(e) => { println("P1-7b load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let pre = "blk.3."
  let post = match t2_read_f32(m, pre + "post_attention_norm.weight") {
    Some(v) => v; None => { assert_eq("ok", "post"); return }
  }
  let gate = match t2_read(m, pre + "ffn_gate.weight") {
    Some(v) => v; None => { assert_eq("ok", "gate"); return }
  }
  let up = match t2_read(m, pre + "ffn_up.weight") {
    Some(v) => v; None => { assert_eq("ok", "up"); return }
  }
  let down = match t2_read(m, pre + "ffn_down.weight") {
    Some(v) => v; None => { assert_eq("ok", "down"); return }
  }
  let d_post = match t2_upload(post) { Some(d) => d; None => { assert_eq("ok", "up post"); return } }
  let d_gate = match t2_upload_bytes(gate) { Some(d) => d; None => { assert_eq("ok", "up gate"); return } }
  let d_up = match t2_upload_bytes(up) { Some(d) => d; None => { assert_eq("ok", "up up"); return } }
  let d_down = match t2_upload_bytes(down) { Some(d) => d; None => { assert_eq("ok", "up down"); return } }
  let fw = @engine.ffn_weights_new(d_post, d_gate, d_up, d_down)
  let sc = match @engine.ffn_scratch_alloc(dim, ffn) {
    Ok(x) => x; Err(e) => { println("P1-7b scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  // residual sum: hidden + proj, both deterministic
  let hidden = FixedArray::make(dim, (0.0 : Float))
  let proj = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim {
    hidden[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float)
    proj[i] = @math.cosf(Float::from_int(i) * (0.21 : Float)) * (0.5 : Float)
  }
  let res = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { res[i] = hidden[i] + proj[i] }
  let d_res = match t2_upload(res) { Some(d) => d; None => { assert_eq("ok", "up res"); return } }
  let r = @engine.ffn_dev(kn, fw, sc, d_res, dim, ffn, eps, stream)
  guard r is Ok(_) else { assert_eq("ok", "ffn"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  let dev = t2_readback(sc.out, dim)
  let host = t2_ffn_host(post, gate, up, down, res, dim, ffn, eps)
  let mut maxrel : Float = 0.0
  for i in 0..<dim {
    let d = (dev[i] - host[i]).abs()
    let sc = if host[i].abs() > (1.0 : Float) { host[i].abs() } else { (1.0 : Float) }
    if d / sc > maxrel { maxrel = d / sc }
  }
  // the residual input must survive the FFN untouched
  let res_back = t2_readback(d_res, dim)
  let res_diff = t2_maxdiff(res_back, res, dim)
  println("P1-7b FFN: maxrel=" + maxrel.to_string() + " res_diff=" + res_diff.to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  assert_eq(res_diff < (0.000001 : Float), true)
  ignore(@engine.ffn_scratch_free(sc))
  for dp in [d_post, d_gate, d_up, d_down, d_res] { ignore(@engine.dev_free(dp)) }
  ignore(@engine.stream_destroy(stream))
}

test "P1-7c: device attention layer plus FFN matches the host layer" {
  if !@engine.qwen08b_gguf_present() { println("P1-7c SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let ffn = 3584
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let seq = 4
  let pos = 3
  let eps : Float = 0.000001
  let base : Float = 10000000.0
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let kn = match @engine.load_attn_kernels() {
    Ok(x) => x; Err(e) => { println("P1-7c load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let fkn = match @engine.load_ffn_kernels() {
    Ok(x) => x; Err(_) => { assert_eq("ok", "load ffn"); return }
  }
  let pre = "blk.3."
  let an = match t2_read(m, pre + "attn_norm.weight") { Some(v) => v; None => { assert_eq("ok", "an"); return } }
  let qw = match t2_read(m, pre + "attn_q.weight") { Some(v) => v; None => { assert_eq("ok", "q"); return } }
  let kw = match t2_read(m, pre + "attn_k.weight") { Some(v) => v; None => { assert_eq("ok", "k"); return } }
  let vw = match t2_read(m, pre + "attn_v.weight") { Some(v) => v; None => { assert_eq("ok", "v"); return } }
  let ow = match t2_read(m, pre + "attn_output.weight") { Some(v) => v; None => { assert_eq("ok", "o"); return } }
  let qn = match t2_read_f32(m, pre + "attn_q_norm.weight") { Some(v) => v; None => { assert_eq("ok", "qn"); return } }
  let knm = match t2_read_f32(m, pre + "attn_k_norm.weight") { Some(v) => v; None => { assert_eq("ok", "kn"); return } }
  let post = match t2_read(m, pre + "post_attention_norm.weight") { Some(v) => v; None => { assert_eq("ok", "post"); return } }
  let fg = match t2_read(m, pre + "ffn_gate.weight") { Some(v) => v; None => { assert_eq("ok", "fg"); return } }
  let fu = match t2_read(m, pre + "ffn_up.weight") { Some(v) => v; None => { assert_eq("ok", "fu"); return } }
  let fd = match t2_read(m, pre + "ffn_down.weight") { Some(v) => v; None => { assert_eq("ok", "fd"); return } }
  let d_an = match t2_upload(t2_f32_vec(an, dim)) { Some(d) => d; None => { assert_eq("ok", "up an"); return } }
  let d_q = match t2_upload_bytes(qw) { Some(d) => d; None => { assert_eq("ok", "up q"); return } }
  let d_k = match t2_upload_bytes(kw) { Some(d) => d; None => { assert_eq("ok", "up k"); return } }
  let d_v = match t2_upload_bytes(vw) { Some(d) => d; None => { assert_eq("ok", "up v"); return } }
  let d_o = match t2_upload_bytes(ow) { Some(d) => d; None => { assert_eq("ok", "up o"); return } }
  let d_qn = match t2_upload(qn) { Some(d) => d; None => { assert_eq("ok", "up qn"); return } }
  let d_kn = match t2_upload(knm) { Some(d) => d; None => { assert_eq("ok", "up kn"); return } }
  let d_post = match t2_upload(t2_f32_vec(post, dim)) { Some(d) => d; None => { assert_eq("ok", "up post"); return } }
  let d_fg = match t2_upload_bytes(fg) { Some(d) => d; None => { assert_eq("ok", "up fg"); return } }
  let d_fu = match t2_upload_bytes(fu) { Some(d) => d; None => { assert_eq("ok", "up fu"); return } }
  let d_fd = match t2_upload_bytes(fd) { Some(d) => d; None => { assert_eq("ok", "up fd"); return } }
  let aw = @engine.attn_weights_new(d_an, d_q, d_k, d_v, d_o, d_qn, d_kn)
  let fw = @engine.ffn_weights_new(d_post, d_fg, d_fu, d_fd)
  let sc = match @engine.attn_scratch_alloc(dim, q_dim, kv_dim, seq, n_heads, seq) {
    Ok(x) => x; Err(e) => { println("P1-7c scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let fsc = match @engine.ffn_scratch_alloc(dim, ffn) { Ok(x) => x; Err(_) => { assert_eq("ok", "ffn scratch"); return } }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.upload_rope_tables(sc, base, 32, stream) {
    Ok(_) => (); Err(_) => { assert_eq("ok", "rope tables"); return }
  }
  // device KV cache: K [kh][t][d] and V [kh][d][t]
  let kv_zero = FixedArray::make(kv_dim * seq, (0.0 : Float))
  let d_kk = match t2_upload(kv_zero) { Some(d) => d; None => { assert_eq("ok", "up kv"); return } }
  let d_vv = match t2_upload(kv_zero) { Some(d) => d; None => { assert_eq("ok", "up vv"); return } }
  let hidden = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { hidden[i] = @math.sinf(Float::from_int(i) * (0.37 : Float)) * (0.8 : Float) }
  let d_hidden = match t2_upload(hidden) { Some(d) => d; None => { assert_eq("ok", "up hidden"); return } }
  let r = @engine.attn_forward_dev(kn, aw, sc, d_hidden, d_kk, d_vv, dim, n_heads,
                                   n_kv, head_dim, seq, pos, eps, stream)
  guard r is Ok(_) else { assert_eq("ok", "attn"); return }
  let fr = @engine.ffn_dev(fkn, fw, fsc, sc.y, dim, ffn, eps, stream)
  guard fr is Ok(_) else { assert_eq("ok", "ffn"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  let dev = t2_readback(fsc.out, dim)
  // host layer
  let raws = [an, qw, kw, vw, ow, post, fg, fu, fd]
  let kv_host = FixedArray::make(2 * seq * kv_dim, (0.0 : Float))
  let host = t2_attn_layer_host(raws, qn, knm, hidden, kv_host, pos, seq, dim,
                                ffn, n_heads, n_kv, head_dim, eps, base)
  let mut maxrel : Float = 0.0
  for i in 0..<dim {
    let d = (dev[i] - host[i]).abs()
    let sc = if host[i].abs() > (1.0 : Float) { host[i].abs() } else { (1.0 : Float) }
    if d / sc > maxrel { maxrel = d / sc }
  }
  println("P1-7c LAYER: maxrel=" + maxrel.to_string() + " dev0=" + dev[0].to_string() + " host0=" + host[0].to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.attn_scratch_free(sc))
  ignore(@engine.ffn_scratch_free(fsc))
  for dp in [d_an, d_q, d_k, d_v, d_o, d_qn, d_kn, d_post, d_fg, d_fu, d_fd, d_kk, d_vv, d_hidden] {
    ignore(@engine.dev_free(dp))
  }
  ignore(@engine.stream_destroy(stream))
}

test "P1-7d: device greedy generation matches the host full-stack anchor" {
  if !@engine.qwen08b_gguf_present() { println("P1-7d SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let ffn = 3584
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let conv_dim = 6144
  let inner = 2048
  let ss = 128
  let vocab = 248320
  let eps : Float = 0.000001
  let seq_cap = 8
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let a = match @engine.arch_from_gguf(m) { Some(x) => x; None => { assert_eq("ok", "arch"); return } }
  let kn = match @engine.load_gen_kernels() {
    Ok(x) => x; Err(e) => { println("P1-7d load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  // upload every tensor (the P1-2 path) so the stack is fully resident
  let names = @engine.resident_tensor_names(m, a)
  let mut largest = 0
  for nm in names {
    match @engine.gguf_tensor(m, nm) {
      Some(t) => { let b = @engine.tensor_bytes(t); if b > largest { largest = b } }
      None => ()
    }
  }
  let res = match @engine.upload_all(m, names, largest + 1024) {
    Ok(x) => x
    Err(e) => { println("P1-7d upload: " + @engine.transport_error_string(e)); assert_eq("ok", "upload"); return }
  }
  let states = match @engine.alloc_device_states(a, seq_cap) {
    Ok(x) => x; Err(e) => { println("P1-7d states: " + @engine.transport_error_string(e)); assert_eq("ok", "states"); return }
  }
  @engine.gen_state_zero(states)
  // every layer weight set
  let lw : Array[@engine.LayerWeightsDev] = []
  for i in 0..<@engine.arch_layer_count(a) {
    match @engine.layer_weights_build(res, a, i) {
      Some(w) => lw.push(w)
      None => { println("P1-7d FAIL: layer " + i.to_string() + " weights"); assert_eq("ok", "layer weights"); return }
    }
  }
  println("P1-7d LAYERS: n=" + lw.length().to_string() + " attn=" + @engine.arch_full_attention_count(a).to_string() +
    " recurrent=" + @engine.arch_recurrent_count(a).to_string())
  let sc = match @engine.gen_scratch_alloc(lw.length(), dim, q_dim, kv_dim, conv_dim,
                                        inner, 16, 16, ss, seq_cap, n_heads,
                                        vocab, seq_cap) {
    Ok(x) => x; Err(e) => { println("P1-7d scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  // the rope tables of the attention layers
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.upload_rope_tables(sc.layer.attn, 10000000.0, 32, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope tables"); return }
  }
  let lmw = match @engine.lmhead_from_resident(res) {
    Some(x) => x; None => { println("P1-7d FAIL: lm head weights"); assert_eq("ok", "lmhead"); return }
  }
  let prompt : Array[Int] = [1, 2, 3]
  let toks = match @engine.gen_dev_greedy(kn, lw, states, sc, lmw, prompt, 2, -1,
                                        dim, ffn, vocab, n_heads, n_kv, head_dim,
                                        eps, stream) {
    Ok(x) => x
    Err(e) => { println("P1-7d gen: " + @engine.transport_error_string(e)); assert_eq("ok", "gen"); return }
  }
  // the host anchor: src.exe full docs/evidence/moonkuda/weights/qwen08b-full.bin
  // -> FULL FORWARD: tokens=[15, 1] (regenerated 2026-12-14)
  let got = toks.length().to_string() + ":" + toks[0].to_string() + "," + toks[1].to_string()
  println("P1-7d GEN: tokens=" + got + " (host anchor 2:15,1)")
  assert_eq(toks.length(), 2)
  assert_eq(toks[0], 15)
  assert_eq(toks[1], 1)
  ignore(@engine.gen_scratch_free(sc))
  @engine.free_device_states(states)
  @engine.free_resident(res)
  ignore(@engine.stream_destroy(stream))
}

test "P1-9b: device decode throughput on the 24-layer stack" {
  if !@engine.qwen08b_gguf_present() { println("P1-9b SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let ffn = 3584
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let conv_dim = 6144
  let inner = 2048
  let ss = 128
  let vocab = 248320
  let eps : Float = 0.000001
  let seq_cap = 64
  let n_prompt = 3
  let n_decode = 16
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let a = match @engine.arch_from_gguf(m) { Some(x) => x; None => { assert_eq("ok", "arch"); return } }
  let kn = match @engine.load_gen_kernels() {
    Ok(x) => x; Err(e) => { println("P1-9b load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let names = @engine.resident_tensor_names(m, a)
  let mut largest = 0
  for nm in names {
    match @engine.gguf_tensor(m, nm) {
      Some(t) => { let b = @engine.tensor_bytes(t); if b > largest { largest = b } }
      None => ()
    }
  }
  let res = match @engine.upload_all(m, names, largest + 1024) {
    Ok(x) => x
    Err(e) => { println("P1-9b upload: " + @engine.transport_error_string(e)); assert_eq("ok", "upload"); return }
  }
  let states = match @engine.alloc_device_states(a, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "states"); return }
  }
  @engine.gen_state_zero(states)
  let lw : Array[@engine.LayerWeightsDev] = []
  for i in 0..<@engine.arch_layer_count(a) {
    match @engine.layer_weights_build(res, a, i) {
      Some(w) => lw.push(w)
      None => { println("P1-9b FAIL: layer " + i.to_string()); assert_eq("ok", "layer weights"); return }
    }
  }
  let sc = match @engine.gen_scratch_alloc(lw.length(), dim, q_dim, kv_dim, conv_dim,
                                        inner, 16, 16, ss, seq_cap, n_heads,
                                        vocab, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.upload_rope_tables(sc.layer.attn, 10000000.0, 32, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope tables"); return }
  }
  let lmw = match @engine.lmhead_from_resident(res) {
    Some(x) => x; None => { assert_eq("ok", "lmhead"); return }
  }
  // prefill: three prompt tokens
  let p0 = @ffi.moonku_time_ms()
  for i in 0..<n_prompt {
    let tok = 1 + i
    let e = @engine.embed_dev(kn.layer, lmw.token_embd, sc.layer.embed_out, tok, dim)
    guard e is Ok(_) else { assert_eq("ok", "embed"); return }
    let r = @engine.layer_exec_dev(kn.layer, lw, states, sc.layer, sc.layer.embed_out,
                                sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                                head_dim, eps, stream)
    guard r is Ok(_) else { assert_eq("ok", "layer"); return }
    @engine.gen_advance_pos(sc)
  }
  let p1 = @ffi.moonku_time_ms()
  // warmup: two more tokens, not timed
  for _w in 0..<2 {
    let tok = 1
    let e = @engine.embed_dev(kn.layer, lmw.token_embd, sc.layer.embed_out, tok, dim)
    ignore(e)
    let r = @engine.layer_exec_dev(kn.layer, lw, states, sc.layer, sc.layer.embed_out,
                                sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                                head_dim, eps, stream)
    ignore(r)
    @engine.gen_advance_pos(sc)
  }
  // timed decode: the LM head plus one layer stack per token
  let d0 = @ffi.moonku_time_ms()
  let mut last = sc.layer.ffn.out
  for _i in 0..<n_decode {
    let tok = match @engine.lmhead_argmax_dev(kn.lmhead, lmw, sc.lmhead, last,
                                           dim, vocab, eps, stream) {
      Ok(t) => t
      Err(_) => { assert_eq("ok", "lmhead"); return }
    }
    let e = @engine.embed_dev(kn.layer, lmw.token_embd, sc.layer.embed_out, tok, dim)
    guard e is Ok(_) else { assert_eq("ok", "embed"); return }
    let r = @engine.layer_exec_dev(kn.layer, lw, states, sc.layer, sc.layer.embed_out,
                                sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                                head_dim, eps, stream)
    guard r is Ok(v) else { assert_eq("ok", "layer"); return }
    last = v
    @engine.gen_advance_pos(sc)
  }
  let d1 = @ffi.moonku_time_ms()
  let prefill_ms = p1 - p0
  let decode_ms = d1 - d0
  let dms = Float::from_int(decode_ms.to_int())
  let per_token = dms / Float::from_int(n_decode)
  let tps = Float::from_int(n_decode) * 1000.0 / dms
  println("P1-9b PERF: prefill_ms=" + prefill_ms.to_string() + " (" + n_prompt.to_string() +
    " tokens) decode_ms=" + decode_ms.to_string() + " (" + n_decode.to_string() +
    " tokens) ms_per_token=" + per_token.to_string() + " tok_per_s=" + tps.to_string())
  assert_eq(tps > (0.0 : Float), true)
  ignore(@engine.gen_scratch_free(sc))
  @engine.free_device_states(states)
  @engine.free_resident(res)
  ignore(@engine.stream_destroy(stream))
}

test "P1-9c: device greedy tokens match the llama.cpp oracle on the same prompt" {
  if !@engine.qwen08b_gguf_present() { println("P1-9c SKIP"); assert_eq(true, true); return }
  let dim = 1024
  let ffn = 3584
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let conv_dim = 6144
  let inner = 2048
  let ss = 128
  let vocab = 248320
  let eps : Float = 0.000001
  let seq_cap = 16
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let a = match @engine.arch_from_gguf(m) { Some(x) => x; None => { assert_eq("ok", "arch"); return } }
  let kn = match @engine.load_gen_kernels() {
    Ok(x) => x; Err(e) => { println("P1-9c load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let names = @engine.resident_tensor_names(m, a)
  let mut largest = 0
  for nm in names {
    match @engine.gguf_tensor(m, nm) {
      Some(t) => { let b = @engine.tensor_bytes(t); if b > largest { largest = b } }
      None => ()
    }
  }
  let res = match @engine.upload_all(m, names, largest + 1024) {
    Ok(x) => x
    Err(e) => { println("P1-9c upload: " + @engine.transport_error_string(e)); assert_eq("ok", "upload"); return }
  }
  let states = match @engine.alloc_device_states(a, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "states"); return }
  }
  @engine.gen_state_zero(states)
  let lw : Array[@engine.LayerWeightsDev] = []
  for i in 0..<@engine.arch_layer_count(a) {
    match @engine.layer_weights_build(res, a, i) {
      Some(w) => lw.push(w)
      None => { println("P1-9c FAIL: layer " + i.to_string()); assert_eq("ok", "layer weights"); return }
    }
  }
  let sc = match @engine.gen_scratch_alloc(lw.length(), dim, q_dim, kv_dim, conv_dim,
                                        inner, 16, 16, ss, seq_cap, n_heads,
                                        vocab, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.upload_rope_tables(sc.layer.attn, 10000000.0, 32, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope tables"); return }
  }
  let lmw = match @engine.lmhead_from_resident(res) {
    Some(x) => x; None => { assert_eq("ok", "lmhead"); return }
  }
  // prompt: the token id of "Hello" (9419); the oracle uses the same prompt
  let prompt : Array[Int] = [9419]
  let toks = match @engine.gen_dev_greedy(kn, lw, states, sc, lmw, prompt, 8, -1,
                                        dim, ffn, vocab, n_heads, n_kv, head_dim,
                                        eps, stream) {
    Ok(x) => x
    Err(e) => { println("P1-9c gen: " + @engine.transport_error_string(e)); assert_eq("ok", "gen"); return }
  }
  // llama.cpp oracle (split-form GGUF, chat template replaced by the raw
  // prompt): llama-cli -m qwen08b-split.gguf -p "Hello" --temp 0 -n 8
  // -> next token: 11 353 599 264 3296 883 279 4864
  let oracle = [11, 353, 599, 264, 3296, 883, 279, 4864]
  let mut got = ""
  let mut ok = true
  for i in 0..<8 {
    got = got + toks[i].to_string()
    if i < 7 { got = got + "," }
    if toks[i] != oracle[i] { ok = false }
  }
  println("P1-9c ORACLE: device=" + got + " oracle=11,353,599,264,3296,883,279,4864")
  assert_eq(toks.length(), 8)
  assert_eq(ok, true)
  ignore(@engine.gen_scratch_free(sc))
  @engine.free_device_states(states)
  @engine.free_resident(res)
  ignore(@engine.stream_destroy(stream))
}

test "P1-8a: batched Q8_0 GEMV matches the host oracle" {
  if !@engine.qwen08b_gguf_present() { println("P1-8a SKIP"); assert_eq(true, true); return }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 1024
  let n_tok = 4
  let n_out = 64
  let raw = match t2_read(m, "blk.3.ffn_gate.weight") {
    Some(v) => v; None => { assert_eq("ok", "weight"); return }
  }
  // the first n_out output rows of ffn_gate ([dim, ffn] in ggml layout)
  let row_bytes = (dim / 32) * 34
  let a = match t2_upload_bytes(raw) { Some(d) => d; None => { assert_eq("ok", "up a"); return } }
  let x = FixedArray::make(n_tok * dim, (0.0 : Float))
  for i in 0..<(n_tok * dim) {
    x[i] = @math.sinf(Float::from_int(i) * (0.13 : Float)) * (0.7 : Float)
  }
  let d_x = match t2_upload(x) { Some(d) => d; None => { assert_eq("ok", "up x"); return } }
  let d_y = match t2_upload(FixedArray::make(n_tok * n_out, (0.0 : Float))) {
    Some(d) => d; None => { assert_eq("ok", "up y"); return }
  }
  let kh = match @engine.load_fused_q8_batch() {
    Ok(h) => h; Err(e) => { println("P1-8a load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let r = @engine.launch2(kh, [a, d_x, d_y, dim.to_uint64(), n_tok.to_uint64()],
                          n_out.reinterpret_as_uint(), n_tok.reinterpret_as_uint(),
                          32U, stream)
  guard r is Ok(_) else { assert_eq("ok", "launch"); return }
  assert_eq(@engine.stream_sync(stream), 0)
  let dev = t2_readback(d_y, n_tok * n_out)
  // host reference: the same rows through the CPU oracle, token by token
  let rows = match t2_read(m, "blk.3.ffn_gate.weight") {
    Some(v) => v; None => { assert_eq("ok", "weight2"); return }
  }
  let mut maxrel : Float = 0.0
  for t in 0..<n_tok {
    let xv = FixedArray::make(dim, (0.0 : Float))
    for i in 0..<dim { xv[i] = x[t * dim + i] }
    let yv = FixedArray::make(n_out, (0.0 : Float))
    // the oracle needs the weight matrix; the first n_out rows are a slice of
    // the ggml rows, so build it row by row
    let sliced = FixedArray::make(n_out * row_bytes, (0 : Byte))
    for rr in 0..<n_out {
      for bb in 0..<row_bytes { sliced[rr * row_bytes + bb] = rows[rr * row_bytes + bb] }
    }
    ignore(@engine.oracle_gemv_quantized(sliced, xv, yv, n_out, dim, 8))
    if t == 0 { println("P1-8a HOST t0: " + yv[0].to_string() + "," + yv[1].to_string() + "," + yv[2].to_string() + "," + yv[3].to_string()) }
    if t == 1 { println("P1-8a HOST t1: " + yv[0].to_string() + "," + yv[1].to_string() + "," + yv[2].to_string() + "," + yv[3].to_string()) }
    for o in 0..<n_out {
      let dv = dev[o * n_tok + t]
      let hv = yv[o]
      let sc = if hv.abs() > (1.0 : Float) { hv.abs() } else { (1.0 : Float) }
      let d = (dv - hv).abs() / sc
      if d > maxrel { maxrel = d }
    }
  }
  let p2v = t2_readback(d_y, n_tok * 4)
  println("P1-8a BATCHGEMV: maxrel=" + maxrel.to_string() + " dev=" + p2v[0].to_string() + "," + p2v[1].to_string() + "," + p2v[2].to_string() + "," + p2v[3].to_string() + "," + p2v[4].to_string() + "," + p2v[5].to_string() + "," + p2v[6].to_string() + "," + p2v[7].to_string())
  assert_eq(maxrel < (0.00001 : Float), true)
  ignore(@engine.dev_free(a))
  ignore(@engine.dev_free(d_x))
  ignore(@engine.dev_free(d_y))
  ignore(@engine.stream_destroy(stream))
}
