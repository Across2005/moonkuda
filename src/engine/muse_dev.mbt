///| Muse Glimmer 1.5 (muse-glimmer) GPU dense runner.
///|
///| 52-layer dense decoder (39 SWA window=2048 + 13 full/NoPE), GQA 32/2x128,
///| gated attention output, pre/post attention/FFN RMSNorm (eps 1e-5 / 1e-8),
///| dense SwiGLU FFN, output.weight LM head. Weights stream via per-layer
///| contiguous GGUF spans (SliceReader pinned prefetch + one reusable device
///| slot); as many layers as fit stay resident in VRAM. All quantized types in
///| the Q4_LynnStyle GGUF (F32, Q8_0, Q4_K, Q5_K, Q6_K) use existing fused GEMV
///| kernels that read raw quantized bytes directly.

pub struct MuseLayerSpan {
  file_off : Int64
  bytes : Int
}

pub struct MuseKernels {
  rms : KernelHandle
  add : KernelHandle
  silu_mul : KernelHandle
  gate_mul : KernelHandle
  rope : KernelHandle
  kvwrite : KernelHandle
  attn : KernelHandle
  a1 : KernelHandle
  a2 : KernelHandle
  a3 : KernelHandle
  f32 : KernelHandle
  q8 : KernelHandle
  q4k : KernelHandle
  q5k : KernelHandle
  q6k : KernelHandle
}

pub struct MuseScratch {
  xnorm : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  gate : UInt64
  gated : UInt64
  attn : UInt64
  scores : UInt64
  probs : UInt64
  proj : UInt64
  postn : UInt64
  ffn_inp : UInt64
  hn : UInt64
  fg : UInt64
  fu : UInt64
  fact : UInt64
  fdown : UInt64
  fpost : UInt64
  outnorm : UInt64
  logits : UInt64
  v1 : UInt64
  i1 : UInt64
  v2 : UInt64
  i2 : UInt64
  result : UInt64
  bytes : Int64
}

pub struct MuseDev {
  m : GgufMeta
  path : String
  dim : Int
  ffn : Int
  n_heads : Int
  n_kv : Int
  head_dim : Int
  layers : Int
  vocab : Int
  eps : Float
  post_eps : Float
  window : Int
  swa : Array[Bool]
  seq_cap : Int
  mut pos : Int
  token_embd : GgufTensor
  lm_head : GgufTensor
  output_norm : GgufTensor
  lm_head_t : Int
  resident_layers : Int
  streamed_layers : Int
  layer_span : Int
  spans : Array[MuseLayerSpan]
  rels : Array[Array[Int]]
  types : Array[Array[Int]]
  resident_bufs : Array[UInt64]
  stream_buf : UInt64
  lm_head_dev : UInt64
  output_norm_dev : UInt64
  ones_dev : UInt64
  sk : MuseKernels
  sc : MuseScratch
  hidden_a : UInt64
  hidden_b : UInt64
  kv_k : Array[UInt64]
  kv_v : Array[UInt64]
  cos_tab : UInt64
  sin_tab : UInt64
  stream : UInt64
  reader : SliceReader?
  alloc_bytes : Int64
  mut streamed_reads : Int
  mut bytes_read : Int64
  mut resident_hits : Int
  mut freed : Bool
}

fn muse_ptr_add(base : UInt64, off : Int) -> UInt64 {
  base + off.to_int64().reinterpret_as_uint64()
}

fn muse_alloc(bytes : Int64) -> Result[UInt64, TransportError] {
  let out = FixedArray::make(1, 0UL)
  if dev_alloc(bytes, out) != 0 {
    return Err(Unsupported("muse device alloc failed (" + bytes.to_string() + " B)"))
  }
  Ok(out[0])
}

fn muse_zero(ptr : UInt64, bytes : Int) -> Unit {
  ignore(@ffi.moonku_cu_memset(ptr, 0L, (0 : Byte), bytes.to_int64()))
}

fn muse_upload_range(path : String, file_off : Int64, nbytes : Int,
                     dev_dst : UInt64, stream : UInt64)
  -> Result[Unit, TransportError] {
  if nbytes <= 0 { return Ok(()) }
  let pb = gg_path_bytes(path)
  let chunk = if nbytes < 16 * 1024 * 1024 { nbytes } else { 16 * 1024 * 1024 }
  let buf = FixedArray::make(chunk, (0 : Byte))
  let ph = FixedArray::make(1, 0UL)
  let pinned = match pinned_alloc(chunk.to_int64(), 0U, ph) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  let mut off = 0
  while off < nbytes {
    let n = if chunk < nbytes - off { chunk } else { nbytes - off }
    let got = @ffi.moonku_read_file_at(pb, path.length(),
                                       file_off + off.to_int64(), buf, n)
    if got != n {
      ignore(pinned_release(pinned))
      return Err(Unsupported("muse read range failed at " + off.to_string()))
    }
    if pinned_write(pinned, buf, n.to_int64()) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("muse pinned_write failed"))
    }
    let dst = dev_dst + off.to_int64().reinterpret_as_uint64()
    if pinned_h2d_async(pinned, dst, n.to_int64(), stream) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("muse H2D failed"))
    }
    if stream_sync(stream) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("muse H2D sync failed"))
    }
    off = off + n
  }
  ignore(pinned_release(pinned))
  Ok(())
}

fn muse_upload_f32(values : FixedArray[Float], dev_dst : UInt64,
                   stream : UInt64) -> Result[Unit, TransportError] {
  let bytes = (values.length() * 4).to_int64()
  if h2d_async(dev_dst, values, bytes, stream) != 0 {
    return Err(Unsupported("muse f32 H2D failed"))
  }
  if stream_sync(stream) != 0 {
    return Err(Unsupported("muse f32 H2D sync failed"))
  }
  Ok(())
}

fn muse_upload_rope(cos_dev : UInt64, sin_dev : UInt64, seq_cap : Int,
                    half : Int, base : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  let scale = @math.powf(base, (-2.0 : Float) / Float::from_int(half * 2))
  let cosb = FixedArray::make(seq_cap * half, (0.0 : Float))
  let sinb = FixedArray::make(seq_cap * half, (0.0 : Float))
  for pos in 0..<seq_cap {
    let mut th = Float::from_int(pos)
    for p in 0..<half {
      cosb[pos * half + p] = @math.cosf(th)
      sinb[pos * half + p] = @math.sinf(th)
      th = th * scale
    }
  }
  match muse_upload_f32(cosb, cos_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  muse_upload_f32(sinb, sin_dev, stream)
}

fn muse_row_bytes(t : Int, k : Int) -> Int {
  let (be, bs) = match t {
    0 => (1, 4)
    8 => (32, 34)
    12 => (256, 144)
    13 => (256, 176)
    14 => (256, 210)
    _ => (0, 0)
  }
  if be == 0 || k <= 0 || k % be != 0 { -1 } else { (k / be) * bs }
}

fn muse_kernel_for(kn : MuseKernels, t : Int) -> Result[KernelHandle, TransportError] {
  match t {
    0 => Ok(kn.f32)
    8 => Ok(kn.q8)
    12 => Ok(kn.q4k)
    13 => Ok(kn.q5k)
    14 => Ok(kn.q6k)
    _ => Err(Unsupported("muse unsupported weight type " + t.to_string()))
  }
}

fn muse_ld(ptx : String, entry : String) -> Result[KernelHandle, TransportError] {
  match load_kernel(ptx, entry) {
    Ok(h) => Ok(h)
    Err(_) => Err(Unsupported("load failed: " + entry))
  }
}

fn load_muse_kernels() -> Result[MuseKernels, TransportError] {
  match transport_init() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let rms = match muse_ld(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let add = match muse_ld(PTX_VEC_ADD, "vec_add") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let silu_mul = match muse_ld(PTX_SILU_MUL, "silu_mul_k") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let gate_mul = match muse_ld(PTX_MUSE_GATE_MUL, "muse_gate_mul") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let rope = match muse_ld(PTX_MUSE_ROPE_INTERLEAVED, "muse_rope_interleaved") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let kvwrite = match muse_ld(PTX_MUSE_KV_WRITE, "muse_kv_write") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let attn = match muse_ld(PTX_ATTN_G4_V, "attn_g4_v") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let a1 = match muse_ld(PTX_ARGMAX_SCAN1, "argmax_scan1") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let a2 = match muse_ld(PTX_ARGMAX_SCAN2, "argmax_scan2") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let a3 = match muse_ld(PTX_ARGMAX_SCAN3, "argmax_scan3") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let f32 = match muse_ld(PTX_GEMV_F32, "gemv_f32") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let q8 = match muse_ld(ptx_for_fused(Q8_0), name_for_fused(Q8_0)) {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let q4k = match muse_ld(ptx_for_fused(Q4K), name_for_fused(Q4K)) {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let q5k = match muse_ld(PTX_GEMV_Q5K, "gemv_q5k") {
    Ok(h) => h; Err(e) => return Err(e)
  }
  let q6k = match muse_ld(ptx_for_fused(Q6K), name_for_fused(Q6K)) {
    Ok(h) => h; Err(e) => return Err(e)
  }
  Ok({
    rms, add, silu_mul, gate_mul, rope, kvwrite, attn, a1, a2, a3,
    f32, q8, q4k, q5k, q6k,
  })
}

fn muse_role_names() -> Array[String] {
  [
    "attn_norm.weight", "attn_gate.weight", "attn_q.weight", "attn_k.weight",
    "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight",
    "attn_output.weight", "post_attention_norm.weight", "ffn_norm.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "post_ffw_norm.weight",
  ]
}

pub fn muse_dev_build(path : String, seq_cap : Int, resident_override : Int)
  -> Result[MuseDev, TransportError] {
  if seq_cap <= 0 { return Err(Unsupported("muse invalid seq_cap")) }
  match transport_init() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let st = FixedArray::make(1, 0UL)
  let stream = match stream_create(st) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  let m = match read_gguf_meta(path, 16 * 1024 * 1024) {
    Some(m) => m
    None => return Err(Unsupported("muse cannot read GGUF metadata"))
  }
  let token_embd = match gguf_tensor(m, "token_embd.weight") {
    Some(t) => t
    None => return Err(Unsupported("muse missing token_embd.weight"))
  }
  let lm_head = match gguf_tensor(m, "output.weight") {
    Some(t) => t
    None => return Err(Unsupported("muse missing output.weight"))
  }
  let output_norm = match gguf_tensor(m, "output_norm.weight") {
    Some(t) => t
    None => return Err(Unsupported("muse missing output_norm.weight"))
  }
  let layers = gguf_int(m, "muse-glimmer.block_count")
  let dim = gguf_int(m, "muse-glimmer.embedding_length")
  let ffn = gguf_int(m, "muse-glimmer.feed_forward_length")
  let n_heads = gguf_int(m, "muse-glimmer.attention.head_count")
  let n_kv = gguf_int(m, "muse-glimmer.attention.head_count_kv")
  let head_dim = gguf_int(m, "muse-glimmer.attention.key_length")
  if layers <= 0 || dim <= 0 || ffn <= 0 || n_heads <= 0 || n_kv <= 0 || head_dim <= 0 {
    return Err(Unsupported("muse invalid GGUF geometry metadata"))
  }
  let td = tensor_dims(token_embd)
  if td.length() < 2 { return Err(Unsupported("muse token_embd dims invalid")) }
  let vocab = td[1]
  let eps0 = gguf_float(m, "muse-glimmer.attention.layer_norm_rms_epsilon")
  let eps = if eps0 > 0.0 { eps0 } else { 0.00001 }
  let post_eps : Float = 0.00000001
  let w0 = gguf_int(m, "muse-glimmer.attention.sliding_window")
  let window = if w0 > 0 { w0 } else { 2048 }
  let r0 = gguf_float(m, "muse-glimmer.rope.freq_base")
  let rope_theta = if r0 > 0.0 { r0 } else { 500000.0 }
  let swa_pat = gguf_bool_array(m, "muse-glimmer.attention.sliding_window_pattern")
  let swa : Array[Bool] = []
  for layer in 0..<layers {
    if swa_pat.length() >= layers {
      swa.push(swa_pat[layer])
    } else {
      swa.push((layer % 4) != 3)
    }
  }
  let lm_head_t = tensor_ggml_type(lm_head)
  let emb_t = tensor_ggml_type(token_embd)
  if muse_row_bytes(emb_t, dim) <= 0 {
    return Err(Unsupported("muse unsupported token_embd type " + emb_t.to_string()))
  }
  // Layer spans + per-tensor relative offsets/types.
  let roles = muse_role_names()
  let spans : Array[MuseLayerSpan] = []
  let rels : Array[Array[Int]] = []
  let types : Array[Array[Int]] = []
  let mut max_span = 0
  for layer in 0..<layers {
    let pre = "blk." + layer.to_string() + "."
    let offs : Array[Int64] = []
    let tps : Array[Int] = []
    let mut min_off = 0L
    let mut max_end = 0L
    let mut first = true
    for suffix in roles {
      let t = match gguf_tensor(m, pre + suffix) {
        Some(t) => t
        None => return Err(Unsupported("muse missing " + pre + suffix))
      }
      let off = tensor_file_offset(m, t)
      let sz = tensor_bytes(t)
      if sz <= 0 {
        return Err(Unsupported("muse unsupported tensor type at " + pre + suffix))
      }
      if first || off < min_off { min_off = off }
      if first || off + sz.to_int64() > max_end { max_end = off + sz.to_int64() }
      first = false
      offs.push(off)
      tps.push(tensor_ggml_type(t))
    }
    let span_bytes = (max_end - min_off).to_int()
    if span_bytes <= 0 { return Err(Unsupported("muse empty layer span")) }
    if span_bytes > max_span { max_span = span_bytes }
    spans.push({ file_off: min_off, bytes: span_bytes })
    let rel : Array[Int] = []
    for i in 0..<offs.length() {
      rel.push((offs[i] - min_off).to_int())
    }
    rels.push(rel)
    types.push(tps)
  }
  let sk = match load_muse_kernels() {
    Ok(k) => k
    Err(e) => return Err(e)
  }
  // Check every layer matrix type has a kernel.
  for tps in types {
    for t in tps {
      match muse_kernel_for(sk, t) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
    }
  }
  match muse_kernel_for(sk, lm_head_t) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // Scratch.
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let mut alloc : Int64 = 0L
  let alloc_f = fn(n : Int) -> Result[UInt64, TransportError] {
    let p = match muse_alloc((n * 4).to_int64()) {
      Ok(p) => p
      Err(e) => return Err(e)
    }
    alloc = alloc + (n * 4).to_int64()
    Ok(p)
  }
  let xnorm = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let q = match alloc_f(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let k = match alloc_f(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let v = match alloc_f(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let gate = match alloc_f(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let gated = match alloc_f(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let attn = match alloc_f(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let scores = match alloc_f(seq_cap * n_heads) { Ok(v) => v; Err(e) => return Err(e) }
  let probs = match alloc_f(seq_cap * n_heads) { Ok(v) => v; Err(e) => return Err(e) }
  let proj = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let postn = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let ffn_inp = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let hn = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let fg = match alloc_f(ffn) { Ok(v) => v; Err(e) => return Err(e) }
  let fu = match alloc_f(ffn) { Ok(v) => v; Err(e) => return Err(e) }
  let fact = match alloc_f(ffn) { Ok(v) => v; Err(e) => return Err(e) }
  let fdown = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let fpost = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let outnorm = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let logits = match alloc_f(vocab) { Ok(v) => v; Err(e) => return Err(e) }
  let v1 = match alloc_f(vocab) { Ok(v) => v; Err(e) => return Err(e) }
  let i1 = match alloc_f(vocab) { Ok(v) => v; Err(e) => return Err(e) }
  let v2 = match alloc_f(1024) { Ok(v) => v; Err(e) => return Err(e) }
  let i2 = match alloc_f(1024) { Ok(v) => v; Err(e) => return Err(e) }
  let result = match alloc_f(1) { Ok(v) => v; Err(e) => return Err(e) }
  let hidden_a = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let hidden_b = match alloc_f(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let sc : MuseScratch = {
    xnorm, q, k, v, gate, gated, attn, scores, probs, proj, postn,
    ffn_inp, hn, fg, fu, fact, fdown, fpost, outnorm, logits, v1, i1,
    v2, i2, result, bytes: alloc,
  }
  let half = head_dim / 2
  let cos_tab = match muse_alloc((seq_cap * half * 4).to_int64()) {
    Ok(p) => p; Err(e) => return Err(e)
  }
  let sin_tab = match muse_alloc((seq_cap * half * 4).to_int64()) {
    Ok(p) => p; Err(e) => return Err(e)
  }
  alloc = alloc + (seq_cap * half * 8).to_int64()
  match muse_upload_rope(cos_tab, sin_tab, seq_cap, half, rope_theta, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // KV caches [layer][kv_head][cap][hd] F32 (K and V).
  let kv_floats = kv_dim * seq_cap
  let kv_bytes = kv_floats * 4
  let kv_k : Array[UInt64] = []
  let kv_v : Array[UInt64] = []
  for _ in 0..<layers {
    let kk = match muse_alloc(kv_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    let vv = match muse_alloc(kv_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    muse_zero(kk, kv_bytes)
    muse_zero(vv, kv_bytes)
    kv_k.push(kk)
    kv_v.push(vv)
    alloc = alloc + kv_bytes.to_int64() * 2L
  }
  // Resident LM head / output norm / embedding-norm ones.
  let lm_bytes = tensor_bytes(lm_head)
  let lm_head_dev = match muse_alloc(lm_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + lm_bytes.to_int64()
  match muse_upload_range(path, tensor_file_offset(m, lm_head), lm_bytes, lm_head_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let norm_bytes = tensor_bytes(output_norm)
  if norm_bytes != dim * 4 {
    return Err(Unsupported("muse output_norm must be F32 [dim]"))
  }
  let output_norm_dev = match muse_alloc(norm_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + norm_bytes.to_int64()
  match muse_upload_range(path, tensor_file_offset(m, output_norm), norm_bytes, output_norm_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let ones_dev = match muse_alloc((dim * 4).to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + (dim * 4).to_int64()
  let ones = FixedArray::make(dim, (1.0 : Float))
  match muse_upload_f32(ones, ones_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // Residency planning.
  let gf = FixedArray::make(1, 0UL)
  let gt = FixedArray::make(1, 0UL)
  let span64 = max_span.to_int64()
  let mut resident = 0
  let mut need_stream = false
  let mut free_before = 0L
  if resident_override >= 0 {
    resident = if resident_override > layers { layers } else { resident_override }
    need_stream = resident < layers
  } else {
    let rc = mem_get_info(gf, gt)
    if rc != 0 { return Err(Unsupported("muse mem_get_info failed")) }
    free_before = gf[0].reinterpret_as_int64()
    let reserve = 384L * 1024L * 1024L
    let avail = free_before - reserve
    if avail < 0L { return Err(Unsupported("muse VRAM too low")) }
    if avail >= layers.to_int64() * span64 {
      resident = layers
    } else {
      if avail < span64 { return Err(Unsupported("muse VRAM too low for stream slot")) }
      need_stream = true
      let n = (avail - span64) / span64
      resident = n.to_int()
      if resident >= layers { resident = layers - 1 }
      if resident < 0 { resident = 0 }
    }
  }
  let mut stream_buf = 0UL
  let mut reader_opt : SliceReader? = None
  if need_stream {
    stream_buf = match muse_alloc(span64) { Ok(p) => p; Err(e) => return Err(e) }
    alloc = alloc + span64
    let rd = match slice_reader_open(path, 2, max_span, 2) {
      Ok(r) => r
      Err(e) => return Err(Unsupported("muse slice reader: " + storage_error_string(e)))
    }
    reader_opt = Some(rd)
  }
  let resident_bufs : Array[UInt64] = []
  for layer in 0..<resident {
    let sp = spans[layer]
    let buf = match muse_alloc(sp.bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    match muse_upload_range(path, sp.file_off, sp.bytes, buf, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    resident_bufs.push(buf)
    alloc = alloc + sp.bytes.to_int64()
  }
  let streamed_layers = layers - resident
  println("MUSE BUILD: layers=" + layers.to_string() +
          " resident=" + resident.to_string() +
          " streamed=" + streamed_layers.to_string() +
          " layer_span_mb=" + (max_span.to_double() / 1000000.0).to_string() +
          " dim=" + dim.to_string() + " heads=" + n_heads.to_string() +
          "/" + n_kv.to_string() + "x" + head_dim.to_string() +
          " ffn=" + ffn.to_string() + " vocab=" + vocab.to_string() +
          " seq_cap=" + seq_cap.to_string() +
          " free_gb=" + (free_before.to_double() / 1000000000.0).to_string() +
          " alloc_gb=" + (alloc.to_double() / 1000000000.0).to_string())
  Ok({
    m, path, dim, ffn, n_heads, n_kv, head_dim, layers, vocab, eps, post_eps,
    window, swa, seq_cap, pos: 0, token_embd, lm_head, output_norm, lm_head_t,
    resident_layers: resident, streamed_layers, layer_span: max_span,
    spans, rels, types, resident_bufs, stream_buf, lm_head_dev,
    output_norm_dev, ones_dev, sk, sc, hidden_a, hidden_b, kv_k, kv_v,
    cos_tab, sin_tab, stream, reader: reader_opt, alloc_bytes: alloc,
    streamed_reads: 0, bytes_read: 0L, resident_hits: 0, freed: false,
  })
}

fn muse_embed_upload(f : MuseDev, tok : Int) -> Result[Unit, TransportError] {
  if tok < 0 || tok >= f.vocab {
    return Err(Unsupported("muse token out of range: " + tok.to_string()))
  }
  let t = f.token_embd
  let row_bytes = muse_row_bytes(t.ggml_type, f.dim)
  if row_bytes <= 0 { return Err(Unsupported("muse token_embd row bytes invalid")) }
  let off = tensor_file_offset(f.m, t) + tok.to_int64() * row_bytes.to_int64()
  let buf = FixedArray::make(f.dim, (0.0 : Float))
  let pb = gg_path_bytes(f.path)
  let got = @ffi.moonku_gguf_dequant(pb, f.path.length(), off,
                                     t.ggml_type, buf, f.dim)
  if got != f.dim {
    return Err(Unsupported("muse embedding row dequant failed rc=" + got.to_string()))
  }
  if h2d_async(f.hidden_a, buf, (f.dim * 4).to_int64(), f.stream) != 0 {
    return Err(Unsupported("muse embedding H2D failed"))
  }
  if stream_sync(f.stream) != 0 {
    return Err(Unsupported("muse embedding H2D sync failed"))
  }
  Ok(())
}

fn muse_gemv(f : MuseDev, w_dev : UInt64, t : Int, x_dev : UInt64,
             y_dev : UInt64, m : Int, k : Int) -> Result[Unit, TransportError] {
  let kh = match muse_kernel_for(f.sk, t) {
    Ok(h) => h
    Err(e) => return Err(e)
  }
  launch_fused_gemv(kh, w_dev, x_dev, y_dev, m, k, f.stream)
}

fn muse_layer_dev(f : MuseDev, base : UInt64, layer : Int,
                  h_in : UInt64, h_out : UInt64, pos : Int, seq : Int)
  -> Result[Unit, TransportError] {
  let r = f.rels[layer]
  let tp = f.types[layer]
  let sc = f.sc
  let dim = f.dim
  let ffn = f.ffn
  let q_dim = f.n_heads * f.head_dim
  let nkv_dim = f.n_kv * f.head_dim
  let group = f.n_heads / f.n_kv
  let half = f.head_dim / 2
  let stream = f.stream
  let block = 256
  let w_norm = muse_ptr_add(base, r[0])
  let w_gate = muse_ptr_add(base, r[1])
  let w_q = muse_ptr_add(base, r[2])
  let w_k = muse_ptr_add(base, r[3])
  let w_v = muse_ptr_add(base, r[4])
  let w_qn = muse_ptr_add(base, r[5])
  let w_kn = muse_ptr_add(base, r[6])
  let w_o = muse_ptr_add(base, r[7])
  let w_pan = muse_ptr_add(base, r[8])
  let w_fn = muse_ptr_add(base, r[9])
  let w_fg = muse_ptr_add(base, r[10])
  let w_fu = muse_ptr_add(base, r[11])
  let w_fd = muse_ptr_add(base, r[12])
  let w_pfn = muse_ptr_add(base, r[13])
  // 1) pre-attention RMSNorm
  guard launch(f.sk.rms, [h_in, w_norm, sc.xnorm, dim.to_uint64(), f32p(f.eps)],
               1U, 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse attn norm failed"))
  }
  // 2) Q/K/V + attention output gate projections
  match muse_gemv(f, w_q, tp[2], sc.xnorm, sc.q, q_dim, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  match muse_gemv(f, w_k, tp[3], sc.xnorm, sc.k, nkv_dim, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  match muse_gemv(f, w_v, tp[4], sc.xnorm, sc.v, nkv_dim, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  match muse_gemv(f, w_gate, tp[1], sc.xnorm, sc.gate, q_dim, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  // 3) per-head Q/K RMSNorm (q_norm carries qk_scale_factor 3.87)
  guard launch(f.sk.rms, [sc.q, w_qn, sc.q, f.head_dim.to_uint64(), f32p(f.eps)],
               f.n_heads.reinterpret_as_uint(), 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse q norm failed"))
  }
  guard launch(f.sk.rms, [sc.k, w_kn, sc.k, f.head_dim.to_uint64(), f32p(f.eps)],
               f.n_kv.reinterpret_as_uint(), 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse k norm failed"))
  }
  // 4) RoPE on SWA layers only (full layers are NoPE)
  if f.swa[layer] {
    guard launch(f.sk.rope,
      [sc.q, sc.q, f.cos_tab, f.sin_tab, pos.to_uint64(),
       f.head_dim.to_uint64(), half.to_uint64()],
      f.n_heads.reinterpret_as_uint(), half.reinterpret_as_uint(), stream) is Ok(_) else {
      return Err(Unsupported("muse q rope failed"))
    }
    guard launch(f.sk.rope,
      [sc.k, sc.k, f.cos_tab, f.sin_tab, pos.to_uint64(),
       f.head_dim.to_uint64(), half.to_uint64()],
      f.n_kv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream) is Ok(_) else {
      return Err(Unsupported("muse k rope failed"))
    }
  }
  // 5) KV write + attention
  guard launch(f.sk.kvwrite,
    [sc.k, sc.v, f.kv_k[layer], f.kv_v[layer], pos.to_uint64(),
     f.seq_cap.to_uint64(), f.head_dim.to_uint64()],
    f.n_kv.reinterpret_as_uint(), f.head_dim.reinterpret_as_uint(), stream) is Ok(_) else {
    return Err(Unsupported("muse kv write failed"))
  }
  let start = if f.swa[layer] && seq > f.window { seq - f.window } else { 0 }
  let inv_sqrt : Float = (1.0 : Float) /
    @math.powf(Float::from_int(f.head_dim), (0.5 : Float))
  guard launch(f.sk.attn,
    [sc.q, f.kv_k[layer], f.kv_v[layer], sc.attn, sc.scores, sc.probs,
     seq.to_uint64(), f.seq_cap.to_uint64(), f.head_dim.to_uint64(),
     group.to_uint64(), start.to_uint64(), f32p(inv_sqrt)],
    f.n_heads.reinterpret_as_uint(), 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse attention failed"))
  }
  // 6) sigmoid attention output gate
  guard launch(f.sk.gate_mul,
    [sc.attn, sc.gate, sc.gated, q_dim.to_uint64()],
    grid_for(q_dim, block), block.reinterpret_as_uint(), stream) is Ok(_) else {
    return Err(Unsupported("muse attention gate failed"))
  }
  // 7) output projection + post-attention RMSNorm (eps 1e-8)
  match muse_gemv(f, w_o, tp[7], sc.gated, sc.proj, dim, q_dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  guard launch(f.sk.rms, [sc.proj, w_pan, sc.postn, dim.to_uint64(), f32p(f.post_eps)],
               1U, 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse post_attn norm failed"))
  }
  // 8) residual in = postn + h_in
  guard launch(f.sk.add, [sc.postn, h_in, sc.ffn_inp, dim.to_uint64()],
               grid_for(dim, block), block.reinterpret_as_uint(), stream) is Ok(_) else {
    return Err(Unsupported("muse attn residual failed"))
  }
  // 9) pre-FFN RMSNorm + dense SwiGLU FFN
  guard launch(f.sk.rms, [sc.ffn_inp, w_fn, sc.hn, dim.to_uint64(), f32p(f.eps)],
               1U, 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse ffn norm failed"))
  }
  match muse_gemv(f, w_fg, tp[10], sc.hn, sc.fg, ffn, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  match muse_gemv(f, w_fu, tp[11], sc.hn, sc.fu, ffn, dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  guard launch(f.sk.silu_mul, [sc.fg, sc.fu, sc.fact, ffn.to_uint64()],
               grid_for(ffn, block), block.reinterpret_as_uint(), stream) is Ok(_) else {
    return Err(Unsupported("muse silu_mul failed"))
  }
  match muse_gemv(f, w_fd, tp[12], sc.fact, sc.fdown, dim, ffn) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  guard launch(f.sk.rms, [sc.fdown, w_pfn, sc.fpost, dim.to_uint64(), f32p(f.post_eps)],
               1U, 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse post_ffw norm failed"))
  }
  guard launch(f.sk.add, [sc.fpost, sc.ffn_inp, h_out, dim.to_uint64()],
               grid_for(dim, block), block.reinterpret_as_uint(), stream) is Ok(_) else {
    return Err(Unsupported("muse ffn residual failed"))
  }
  Ok(())
}

fn muse_lmhead_argmax(f : MuseDev, hidden_dev : UInt64) -> Result[Int, TransportError] {
  let stream = f.stream
  let sc = f.sc
  guard launch(f.sk.rms,
    [hidden_dev, f.output_norm_dev, sc.outnorm, f.dim.to_uint64(), f32p(f.eps)],
    1U, 32U, stream) is Ok(_) else {
    return Err(Unsupported("muse final norm failed"))
  }
  match muse_gemv(f, f.lm_head_dev, f.lm_head_t, sc.outnorm, sc.logits, f.vocab, f.dim) {
    Ok(_) => (); Err(e) => return Err(e)
  }
  let vocab = f.vocab
  let nb = ((vocab + 255) / 256).reinterpret_as_uint()
  guard launch(f.sk.a1, [sc.logits, sc.v1, sc.i1, vocab.to_uint64()], nb, 256U, stream) is Ok(_) else {
    return Err(Unsupported("muse argmax stage1 failed"))
  }
  guard launch(f.sk.a2, [sc.v1, sc.i1, sc.v2, sc.i2, vocab.to_uint64()], 1U, 1024U, stream) is Ok(_) else {
    return Err(Unsupported("muse argmax stage2 failed"))
  }
  guard launch(f.sk.a3, [sc.v2, sc.i2, sc.result, 1024UL], 1U, 1U, stream) is Ok(_) else {
    return Err(Unsupported("muse argmax stage3 failed"))
  }
  if stream_sync(stream) != 0 {
    return Err(Unsupported("muse argmax sync failed"))
  }
  let buf = FixedArray::make(4, (0 : Byte))
  if dev_read_bytes(sc.result, buf, 4L) != 0 {
    return Err(Unsupported("muse token id readback failed"))
  }
  Ok((buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
     ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24))
}

fn muse_forward_token(f : MuseDev, tok : Int) -> Result[Int, TransportError] {
  if f.pos >= f.seq_cap {
    return Err(Unsupported("muse sequence capacity reached"))
  }
  match muse_embed_upload(f, tok) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // initial embedding RMSNorm without weight (ones); layer 0 starts from it
  guard launch(f.sk.rms,
    [f.hidden_a, f.ones_dev, f.hidden_b, f.dim.to_uint64(), f32p(f.eps)],
    1U, 32U, f.stream) is Ok(_) else {
    return Err(Unsupported("muse embedding norm failed"))
  }
  let pos = f.pos
  let seq = pos + 1
  let streamed = f.layers - f.resident_layers
  let mut next_si = 0
  let mut slot = -1
  if streamed > 0 {
    match f.reader {
      Some(rd) => {
        let sp = f.spans[f.resident_layers]
        match slice_reader_post(rd, sp.file_off, sp.bytes) {
          Some(s) => {
            slot = s
            next_si = 1
          }
          None => return Err(Unsupported("muse prefetch post failed"))
        }
      }
      None => return Err(Unsupported("muse missing slice reader for streamed layers"))
    }
  }
  let mut h_in = f.hidden_b
  let mut h_out = f.hidden_a
  for layer in 0..<f.layers {
    let mut base = 0UL
    if layer < f.resident_layers {
      base = f.resident_bufs[layer]
      f.resident_hits += 1
    } else {
      match f.reader {
        Some(rd) => {
          if slot < 0 { return Err(Unsupported("muse missing prefetched slot")) }
          let wait = slice_reader_wait(rd, slot, 60000)
          if wait != 2 {
            return Err(Unsupported("muse reader wait failed rc=" + wait.to_string()))
          }
          let sp = f.spans[layer]
          if pinned_h2d_async(slice_reader_ptr(rd, slot), f.stream_buf,
                              sp.bytes.to_int64(), f.stream) != 0 {
            return Err(Unsupported("muse streamed H2D failed"))
          }
          if stream_sync(f.stream) != 0 {
            return Err(Unsupported("muse streamed H2D sync failed"))
          }
          ignore(slice_reader_done(rd, slot))
          f.streamed_reads += 1
          f.bytes_read = f.bytes_read + sp.bytes.to_int64()
          if next_si < streamed {
            let nlayer = f.resident_layers + next_si
            let nsp = f.spans[nlayer]
            match slice_reader_post(rd, nsp.file_off, nsp.bytes) {
              Some(s) => {
                slot = s
                next_si += 1
              }
              None => return Err(Unsupported("muse prefetch post failed"))
            }
          } else {
            slot = -1
          }
        }
        None => return Err(Unsupported("muse missing slice reader"))
      }
      base = f.stream_buf
    }
    match muse_layer_dev(f, base, layer, h_in, h_out, pos, seq) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    let tmp = h_in
    h_in = h_out
    h_out = tmp
  }
  let nt = match muse_lmhead_argmax(f, h_in) {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  f.pos = pos + 1
  Ok(nt)
}

///| Greedy generate `max_new` tokens from `prompt`.
pub fn muse_dev_generate(f : MuseDev, prompt : Array[Int], max_new : Int)
  -> Result[Array[Int], TransportError] {
  if max_new <= 0 || prompt.length() == 0 { return Ok([]) }
  if prompt.length() + max_new - 1 > f.seq_cap {
    return Err(Unsupported("muse prompt+max_new exceeds seq_cap"))
  }
  muse_dev_reset(f)
  let mut tok = -1
  for t in prompt {
    match muse_forward_token(f, t) {
      Ok(id) => tok = id
      Err(e) => return Err(e)
    }
  }
  let out : Array[Int] = []
  out.push(tok)
  for _ in 1..<max_new {
    match muse_forward_token(f, tok) {
      Ok(id) => {
        tok = id
        out.push(tok)
      }
      Err(e) => return Err(e)
    }
  }
  Ok(out)
}

pub fn muse_dev_reset(f : MuseDev) -> Unit {
  let kv_dim = f.n_kv * f.head_dim
  let kv_bytes = kv_dim * f.seq_cap * 4
  for i in 0..<f.kv_k.length() {
    muse_zero(f.kv_k[i], kv_bytes)
    muse_zero(f.kv_v[i], kv_bytes)
  }
  f.pos = 0
}

pub fn muse_dev_info(f : MuseDev) -> String {
  "resident=" + f.resident_layers.to_string() + "/" + f.layers.to_string() +
  " streamed=" + f.streamed_layers.to_string() +
  " layer_span=" + f.layer_span.to_string() +
  " alloc_bytes=" + f.alloc_bytes.to_string() +
  " streamed_reads=" + f.streamed_reads.to_string() +
  " bytes_read=" + f.bytes_read.to_string() +
  " resident_hits=" + f.resident_hits.to_string()
}

pub fn muse_dev_free(f : MuseDev) -> Unit {
  if f.freed { return }
  f.freed = true
  for p in f.resident_bufs { ignore(dev_free(p)) }
  if f.stream_buf != 0UL { ignore(dev_free(f.stream_buf)) }
  ignore(dev_free(f.lm_head_dev))
  ignore(dev_free(f.output_norm_dev))
  ignore(dev_free(f.ones_dev))
  ignore(dev_free(f.hidden_a))
  ignore(dev_free(f.hidden_b))
  ignore(dev_free(f.cos_tab))
  ignore(dev_free(f.sin_tab))
  for p in f.kv_k { ignore(dev_free(p)) }
  for p in f.kv_v { ignore(dev_free(p)) }
  let sc = f.sc
  ignore(dev_free(sc.xnorm)); ignore(dev_free(sc.q)); ignore(dev_free(sc.k))
  ignore(dev_free(sc.v)); ignore(dev_free(sc.gate)); ignore(dev_free(sc.gated))
  ignore(dev_free(sc.attn)); ignore(dev_free(sc.scores)); ignore(dev_free(sc.probs))
  ignore(dev_free(sc.proj)); ignore(dev_free(sc.postn)); ignore(dev_free(sc.ffn_inp))
  ignore(dev_free(sc.hn)); ignore(dev_free(sc.fg)); ignore(dev_free(sc.fu))
  ignore(dev_free(sc.fact)); ignore(dev_free(sc.fdown)); ignore(dev_free(sc.fpost))
  ignore(dev_free(sc.outnorm)); ignore(dev_free(sc.logits)); ignore(dev_free(sc.v1))
  ignore(dev_free(sc.i1)); ignore(dev_free(sc.v2)); ignore(dev_free(sc.i2))
  ignore(dev_free(sc.result))
  match f.reader {
    Some(r) => slice_reader_close(r)
    None => ()
  }
  ignore(stream_destroy(f.stream))
}
