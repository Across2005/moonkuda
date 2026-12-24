///| L44: Nanbeige4.3-3B device forward (Q8_0 GGUF + looped schedule).
///|
///| First GPU vertical slice for the looped dense architecture:
///|   - weights come from the same GGUF that GIDX indexes (Q8_0 matrices,
///|     F32 norms); fused Q8 GEMV consumes the quantized bytes directly;
///|   - a layer span is a contiguous byte range of the GGUF; resident layers
///|     are uploaded once, streamed layers are read asynchronously through
///|     SliceReader pinned slots and H2D-copied into one reusable device slot;
///|   - the FFN half reuses `ffn_dev`, the LM head reuses `lmhead_argmax_dev`.
///|
///| Only Q8_0 weight matrices and F32 norms are accepted in this slice.

pub struct NbLayerSpan {
  file_off : Int64
  bytes : Int
}

pub struct NbDev {
  m : GgufMeta
  path : String
  dim : Int
  ffn : Int
  head_dim : Int
  n_heads : Int
  n_kv : Int
  layers : Int
  loops : Int
  vocab : Int
  eps : Float
  rope_theta : Float
  seq_cap : Int
  mut pos : Int
  token_embd : GgufTensor
  lm_head : GgufTensor
  output_norm : GgufTensor
  resident_layers : Int
  streamed_layers : Int
  layer_span : Int
  spans : Array[NbLayerSpan]
  rels : Array[Array[Int]]
  resident_bufs : Array[UInt64]
  stream_buf : UInt64
  lm_head_dev : UInt64
  output_norm_dev : UInt64
  ak : AttnKernels
  fk : FfnKernels
  lk : LmHeadKernels
  fq8 : KernelHandle
  k_nbsm : KernelHandle
  k_nbws : KernelHandle
  asc : AttnScratch
  ffn_sc : FfnScratch
  lm_sc : LmHeadScratch
  hidden : UInt64
  kv_k : Array[UInt64]
  kv_v : Array[UInt64]
  cos64 : UInt64
  sin64 : UInt64
  stream : UInt64
  reader : SliceReader?
  alloc_bytes : Int64
  mut streamed_reads : Int
  mut bytes_read : Int64
  mut resident_hits : Int
  mut freed : Bool
}

fn nb_ptr_add(base : UInt64, off : Int) -> UInt64 {
  base + off.to_int64().reinterpret_as_uint64()
}

fn nb_alloc(bytes : Int64) -> Result[UInt64, TransportError] {
  let out = FixedArray::make(1, 0UL)
  if dev_alloc(bytes, out) != 0 {
    return Err(Unsupported("nanbeige device alloc failed (" + bytes.to_string() + " B)"))
  }
  Ok(out[0])
}

fn nb_zero(ptr : UInt64, bytes : Int) -> Unit {
  ignore(@ffi.moonku_cu_memset(ptr, 0L, (0 : Byte), bytes.to_int64()))
}

fn nb_upload_range(path : String, file_off : Int64, nbytes : Int,
                   dev_dst : UInt64, stream : UInt64)
  -> Result[Unit, TransportError] {
  if nbytes <= 0 { return Ok(()) }
  let pb = gg_path_bytes(path)
  let chunk = if nbytes < 8 * 1024 * 1024 { nbytes } else { 8 * 1024 * 1024 }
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
      return Err(Unsupported("nanbeige read range failed at " + off.to_string()))
    }
    if pinned_write(pinned, buf, n.to_int64()) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("nanbeige pinned_write failed"))
    }
    let dst = dev_dst + off.to_int64().reinterpret_as_uint64()
    if pinned_h2d_async(pinned, dst, n.to_int64(), stream) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("nanbeige H2D failed"))
    }
    if stream_sync(stream) != 0 {
      ignore(pinned_release(pinned))
      return Err(Unsupported("nanbeige H2D sync failed"))
    }
    off = off + n
  }
  ignore(pinned_release(pinned))
  Ok(())
}

fn nb_upload_rope(cos_dev : UInt64, sin_dev : UInt64, seq_cap : Int,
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
  let bytes = (seq_cap * half * 4).to_int64()
  let ph = FixedArray::make(1, 0UL)
  let host = match pinned_alloc(bytes, 0U, ph) {
    Ok(p) => p
    Err(e) => return Err(e)
  }
  if pinned_write_f32(host, cosb, bytes) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige cos table write failed"))
  }
  if pinned_h2d_async(host, cos_dev, bytes, stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige cos table H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige cos table sync failed"))
  }
  if pinned_write_f32(host, sinb, bytes) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige sin table write failed"))
  }
  if pinned_h2d_async(host, sin_dev, bytes, stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige sin table H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("nanbeige sin table sync failed"))
  }
  ignore(pinned_release(host))
  Ok(())
}

///| Plain GQA attention layer used by Nanbeige: no QK norm, no output gate,
///| full-head NeoX RoPE, residual sum lands in `s.y`.
fn nb_attn_plain_dev(
  ak : AttnKernels,
  fq8 : KernelHandle,
  k_sm : KernelHandle,
  k_ws : KernelHandle,
  w : AttnWeightsDev,
  s : AttnScratch,
  hidden_dev : UInt64,
  kv_k : UInt64,
  kv_v : UInt64,
  cos_dev : UInt64,
  sin_dev : UInt64,
  dim : Int,
  n_heads : Int,
  n_kv_heads : Int,
  head_dim : Int,
  seq_cap : Int,
  seq : Int,
  pos : Int,
  eps : Float,
  stream : UInt64,
) -> Result[Unit, TransportError] {
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv_heads * head_dim
  let group = n_heads / n_kv_heads
  let half = head_dim / 2
  let block = 256
  let r1 = launch(ak.rms, [hidden_dev, w.attn_norm, s.x,
                            dim.to_uint64(), f32p(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("nb attn norm failed")) }
  let gq = launch_fused_gemv(fq8, w.attn_q, s.x, s.q, q_dim, dim, stream)
  let gk = launch_fused_gemv(fq8, w.attn_k, s.x, s.k, kv_dim, dim, stream)
  let gv = launch_fused_gemv(fq8, w.attn_v, s.x, s.v, kv_dim, dim, stream)
  guard gq is Ok(_) && gk is Ok(_) && gv is Ok(_) else {
    return Err(Unsupported("nb attn qkv gemv failed"))
  }
  let rq = launch(ak.rope, [s.q, s.qr, cos_dev, sin_dev, pos.to_uint64(),
                             head_dim.to_uint64(), half.to_uint64()],
                   n_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  let rk = launch(ak.rope, [s.k, s.kr, cos_dev, sin_dev, pos.to_uint64(),
                             head_dim.to_uint64(), half.to_uint64()],
                   n_kv_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard rq is Ok(_) && rk is Ok(_) else { return Err(Unsupported("nb rope failed")) }
  // KV cache uses the fixed capacity as stride so earlier positions never move.
  let kw = launch(ak.kvwrite, [kv_k, kv_v, s.kr, s.v, pos.to_uint64(),
                               seq_cap.to_uint64(), head_dim.to_uint64()],
                    n_kv_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard kw is Ok(_) else { return Err(Unsupported("nb kv write failed")) }
  let inv_sqrt : Float = (1.0 : Float) /
    @math.powf(Float::from_int(head_dim), (0.5 : Float))
  // Two fused launches per layer (one block per head) replace the
  // per-head scores/scale/softmax/weighted-sum loop (48*4 launches).
  let sm = launch(k_sm,
    [s.qr, kv_k, s.scores, s.probs, seq.to_uint64(), seq_cap.to_uint64(),
     head_dim.to_uint64(), group.to_uint64(), f32p(inv_sqrt)],
    n_heads.reinterpret_as_uint(), 32U, stream)
  guard sm is Ok(_) else { return Err(Unsupported("nb scores/softmax failed")) }
  let ws = launch(k_ws,
    [s.attn, kv_v, s.probs, seq.to_uint64(), seq_cap.to_uint64(),
     head_dim.to_uint64(), group.to_uint64()],
    n_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard ws is Ok(_) else { return Err(Unsupported("nb weighted sum failed")) }
  let ores = launch_fused_gemv(fq8, w.attn_output, s.attn, s.proj,
                                  dim, q_dim, stream)
  guard ores is Ok(_) else { return Err(Unsupported("nb attn output gemv failed")) }
  let add = launch(ak.add, [hidden_dev, s.proj, s.y, dim.to_uint64()],
                     grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard add is Ok(_) else { return Err(Unsupported("nb attention residual add failed")) }
  Ok(())
}

fn nb_role_names() -> Array[String] {
  [
    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "post_attention_norm.weight", "ffn_gate.weight",
    "ffn_up.weight", "ffn_down.weight",
  ]
}

priv struct NbBuildTrack {
  mut stream : UInt64
  mut reader : SliceReader?
  mut asc : AttnScratch?
  mut ffn_sc : FfnScratch?
  mut lm_sc : LmHeadScratch?
  devs : Array[UInt64]
}

fn nb_build_track_free(t : NbBuildTrack) -> Unit {
  for d in t.devs { ignore(dev_free(d)) }
  match t.asc { Some(s) => attn_scratch_free(s); None => () }
  match t.ffn_sc { Some(s) => ffn_scratch_free(s); None => () }
  match t.lm_sc { Some(s) => lmhead_scratch_free(s); None => () }
  match t.reader { Some(r) => slice_reader_close(r); None => () }
  if t.stream != 0UL { ignore(stream_destroy(t.stream)) }
}

///| Build the Nanbeige device runner from a Q8_0 GGUF.
///| `resident_override`: -1 = auto from free VRAM; >=0 forces that many
///| resident physical layers (and streams the rest through NVMe).
pub fn nb_dev_build(
  path : String,
  dim : Int,
  ffn : Int,
  head_dim : Int,
  n_heads : Int,
  n_kv : Int,
  layers : Int,
  loops : Int,
  vocab : Int,
  eps : Float,
  rope_theta : Float,
  seq_cap : Int,
  resident_override : Int,
) -> Result[NbDev, TransportError] {
  let tr : NbBuildTrack = {
    stream: 0UL, reader: None, asc: None, ffn_sc: None, lm_sc: None, devs: [],
  }
  match nb_dev_build_inner(path, dim, ffn, head_dim, n_heads, n_kv, layers,
                           loops, vocab, eps, rope_theta, seq_cap,
                           resident_override, tr) {
    Ok(v) => Ok(v)
    Err(e) => { nb_build_track_free(tr); Err(e) }
  }
}

fn nb_dev_build_inner(
  path : String,
  dim : Int,
  ffn : Int,
  head_dim : Int,
  n_heads : Int,
  n_kv : Int,
  layers : Int,
  loops : Int,
  vocab : Int,
  eps : Float,
  rope_theta : Float,
  seq_cap : Int,
  resident_override : Int,
  tr : NbBuildTrack,
) -> Result[NbDev, TransportError] {
  if seq_cap <= 0 || layers <= 0 || loops <= 0 {
    return Err(Unsupported("nanbeige invalid geometry"))
  }
  match transport_init() {
    Err(e) => return Err(e)
    Ok(_) => ()
  }
  let base_nb_alloc = nb_alloc
  let nb_alloc = fn(bytes : Int64) -> Result[UInt64, TransportError] {
    match base_nb_alloc(bytes) {
      Ok(p) => { tr.devs.push(p); Ok(p) }
      Err(e) => Err(e)
    }
  }
  let st = FixedArray::make(1, 0UL)
  let stream = match stream_create(st) {
    Ok(s) => s
    Err(e) => return Err(e)
  }
  tr.stream = stream
  let m = match read_gguf_meta(path, 16 * 1024 * 1024) {
    Some(m) => m
    None => return Err(Unsupported("nanbeige cannot read GGUF metadata"))
  }
  let token_embd = match gguf_tensor(m, "token_embd.weight") {
    Some(t) => t
    None => return Err(Unsupported("nanbeige missing token_embd.weight"))
  }
  let lm_head = match gguf_tensor(m, "lm_head.weight") {
    Some(t) => t
    None => return Err(Unsupported("nanbeige missing lm_head.weight"))
  }
  let output_norm = match gguf_tensor(m, "output_norm.weight") {
    Some(t) => t
    None => return Err(Unsupported("nanbeige missing output_norm.weight"))
  }
  if tensor_ggml_type(token_embd) != 8 || tensor_ggml_type(lm_head) != 8 {
    return Err(Unsupported("nanbeige GPU slice requires Q8_0 token_embd/lm_head"))
  }
  // Layer spans and per-tensor relative offsets.
  let roles = nb_role_names()
  let spans : Array[NbLayerSpan] = []
  let rels : Array[Array[Int]] = []
  let mut max_span = 0
  for layer in 0..<layers {
    let pre = "blk." + layer.to_string() + "."
    let offs : Array[Int64] = []
    let mut min_off = 0L
    let mut max_end = 0L
    let mut first = true
    for suffix in roles {
      let t = match gguf_tensor(m, pre + suffix) {
        Some(t) => t
        None => {
          return Err(Unsupported("nanbeige missing " + pre + suffix))
        }
      }
      let off = tensor_file_offset(m, t)
      let sz = tensor_bytes(t)
      if sz <= 0 {
        return Err(Unsupported("nanbeige unsupported tensor type at " + pre + suffix))
      }
      if first || off < min_off { min_off = off }
      if first || off + sz.to_int64() > max_end { max_end = off + sz.to_int64() }
      first = false
      offs.push(off)
    }
    let span_bytes = (max_end - min_off).to_int()
    if span_bytes <= 0 { return Err(Unsupported("nanbeige empty layer span")) }
    if span_bytes > max_span { max_span = span_bytes }
    spans.push({ file_off: min_off, bytes: span_bytes })
    let rel : Array[Int] = []
    for i in 0..<offs.length() {
      rel.push((offs[i] - min_off).to_int())
    }
    rels.push(rel)
  }
  // Kernels.
  let ak = match load_attn_kernels() { Ok(k) => k; Err(e) => return Err(e) }
  let fk = match load_ffn_kernels() { Ok(k) => k; Err(e) => return Err(e) }
  let lk = match load_lmhead_kernels() { Ok(k) => k; Err(e) => return Err(e) }
  let fq8 = match load_fused_q8() { Ok(k) => k; Err(e) => return Err(e) }
  let k_nbsm = match load_kernel(PTX_NB_SCORES_SOFTMAX, "nb_scores_softmax") {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let k_nbws = match load_kernel(PTX_NB_WEIGHTED_SUM, "nb_weighted_sum") {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  // Scratch and fixed states.
  let asc = match attn_scratch_alloc(dim, q_dim, kv_dim, seq_cap, n_heads, seq_cap) {
    Ok(s) => s; Err(e) => return Err(e)
  }
  tr.asc = Some(asc)
  let ffn_sc = match ffn_scratch_alloc(dim, ffn) { Ok(s) => s; Err(e) => return Err(e) }
  tr.ffn_sc = Some(ffn_sc)
  let lm_sc = match lmhead_scratch_alloc_dim(vocab, dim) {
    Ok(s) => s; Err(e) => return Err(e)
  }
  tr.lm_sc = Some(lm_sc)
  let mut alloc : Int64 = 0L
  alloc = alloc + asc.bytes.to_int64() + ffn_sc.bytes.to_int64() + lm_sc.bytes.to_int64()
  // scores/probs start zero: softmax writes only 0..seq, weighted sum reads
  // the full seq_cap stride with zero padding.
  nb_zero(asc.scores, seq_cap * n_heads * 4)
  nb_zero(asc.probs, seq_cap * n_heads * 4)
  let hidden = match nb_alloc((dim * 4).to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + (dim * 4).to_int64()
  let cos64 = match nb_alloc((seq_cap * (head_dim / 2) * 4).to_int64()) {
    Ok(p) => p; Err(e) => return Err(e)
  }
  let sin64 = match nb_alloc((seq_cap * (head_dim / 2) * 4).to_int64()) {
    Ok(p) => p; Err(e) => return Err(e)
  }
  alloc = alloc + (seq_cap * (head_dim / 2) * 8).to_int64()
  match nb_upload_rope(cos64, sin64, seq_cap, head_dim / 2, rope_theta, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // KV cache: one K and one V buffer per (loop, layer), fixed seq_cap stride.
  let total_slots = loops * layers
  let kv_bytes = kv_dim * seq_cap * 4
  let kv_k : Array[UInt64] = []
  let kv_v : Array[UInt64] = []
  for _ in 0..<total_slots {
    let k = match nb_alloc(kv_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    let v = match nb_alloc(kv_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    nb_zero(k, kv_bytes)
    nb_zero(v, kv_bytes)
    kv_k.push(k)
    kv_v.push(v)
    alloc = alloc + kv_bytes.to_int64() * 2L
  }
  // LM head and output norm are always resident (used every token).
  let lm_bytes = tensor_bytes(lm_head)
  let lm_head_dev = match nb_alloc(lm_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + lm_bytes.to_int64()
  match nb_upload_range(path, tensor_file_offset(m, lm_head), lm_bytes, lm_head_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let norm_bytes = tensor_bytes(output_norm)
  if norm_bytes != dim * 4 {
    return Err(Unsupported("nanbeige output_norm must be F32 [dim]"))
  }
  let output_norm_dev = match nb_alloc(norm_bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
  alloc = alloc + norm_bytes.to_int64()
  match nb_upload_range(path, tensor_file_offset(m, output_norm), norm_bytes, output_norm_dev, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  // Residency planning from measured free VRAM after fixed allocations.
  let gf = FixedArray::make(1, 0UL)
  let gt = FixedArray::make(1, 0UL)
  let span64 = max_span.to_int64()
  let mut resident = 0
  let mut need_stream = false
  let mut free_before = 0L
  if resident_override >= 0 {
    resident = if resident_override > layers { layers } else { resident_override }
    if resident < layers { need_stream = true }
  } else {
    let rc = mem_get_info(gf, gt)
    if rc != 0 { return Err(Unsupported("nanbeige mem_get_info failed")) }
    free_before = gf[0].reinterpret_as_int64()
    let free = free_before
    let reserve = 128L * 1024L * 1024L
    let avail = free - reserve
    if avail < 0L { return Err(Unsupported("nanbeige VRAM too low")) }
    if avail >= layers.to_int64() * span64 {
      resident = layers
    } else {
      if avail < span64 { return Err(Unsupported("nanbeige VRAM too low for stream slot")) }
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
    stream_buf = match nb_alloc(span64) { Ok(p) => p; Err(e) => return Err(e) }
    alloc = alloc + span64
    let rd = match slice_reader_open(path, 2, max_span, 2) {
      Ok(r) => r
      Err(e) => return Err(Unsupported("nanbeige slice reader: " + storage_error_string(e)))
    }
    reader_opt = Some(rd)
    tr.reader = Some(rd)
  }
  let resident_bufs : Array[UInt64] = []
  for layer in 0..<resident {
    let sp = spans[layer]
    let buf = match nb_alloc(sp.bytes.to_int64()) { Ok(p) => p; Err(e) => return Err(e) }
    match nb_upload_range(path, sp.file_off, sp.bytes, buf, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    resident_bufs.push(buf)
    alloc = alloc + sp.bytes.to_int64()
  }
  let streamed_layers = layers - resident
  println("NBGPU: build layers=" + layers.to_string() +
          " resident=" + resident.to_string() +
          " streamed=" + streamed_layers.to_string() +
          " layer_span_mb=" + (max_span.to_double() / 1000000.0).to_string() +
          " seq_cap=" + seq_cap.to_string() +
          " free_after_fixed_gb=" + (free_before.to_double() / 1000000000.0).to_string() +
          " alloc_gb=" + (alloc.to_double() / 1000000000.0).to_string())
  Ok({
    m, path, dim, ffn, head_dim, n_heads, n_kv, layers, loops, vocab, eps,
    rope_theta, seq_cap, pos: 0, token_embd, lm_head, output_norm,
    resident_layers: resident, streamed_layers, layer_span: max_span,
    spans, rels, resident_bufs, stream_buf, lm_head_dev, output_norm_dev,
    ak, fk, lk, fq8, k_nbsm, k_nbws, asc, ffn_sc, lm_sc, hidden, kv_k, kv_v, cos64, sin64,
    stream, reader: reader_opt, alloc_bytes: alloc, streamed_reads: 0,
    bytes_read: 0L, resident_hits: 0, freed: false,
  })
}

fn nb_embed_upload(f : NbDev, tok : Int) -> Result[Unit, TransportError] {
  if tok < 0 || tok >= f.vocab {
    return Err(Unsupported("nanbeige token out of range: " + tok.to_string()))
  }
  let t = f.token_embd
  let row_bytes = (f.dim / 32) * 34
  let off = tensor_file_offset(f.m, t) + tok.to_int64() * row_bytes.to_int64()
  let buf = FixedArray::make(f.dim, (0.0 : Float))
  let pb = gg_path_bytes(f.path)
  let got = @ffi.moonku_gguf_dequant(pb, f.path.length(), off,
                                     t.ggml_type, buf, f.dim)
  if got != f.dim {
    return Err(Unsupported("nanbeige embedding row dequant failed"))
  }
  if h2d_async(f.hidden, buf, (f.dim * 4).to_int64(), f.stream) != 0 {
    return Err(Unsupported("nanbeige embedding H2D failed"))
  }
  Ok(())
}

fn nb_forward_token(f : NbDev, tok : Int) -> Result[Int, TransportError] {
  if f.pos >= f.seq_cap {
    return Err(Unsupported("nanbeige sequence capacity reached"))
  }
  match nb_embed_upload(f, tok) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let pos = f.pos
  let seq = pos + 1
  let streamed_per_loop = f.layers - f.resident_layers
  let total_stream_seq = f.loops * streamed_per_loop
  // Async prefetch state (one read ahead through two pinned reader slots).
  let mut next_si = 0
  let mut slot = -1
  if total_stream_seq > 0 {
    match f.reader {
      Some(rd) => {
        let first_layer = f.resident_layers
        let sp = f.spans[first_layer]
        match slice_reader_post(rd, sp.file_off, sp.bytes) {
          Some(s) => {
            slot = s
            next_si = 1
          }
          None => return Err(Unsupported("nanbeige prefetch post failed"))
        }
      }
      None => return Err(Unsupported("nanbeige missing slice reader for streamed layers"))
    }
  }
  let mut h = f.hidden
  for loop_idx in 0..<f.loops {
    for layer in 0..<f.layers {
      let mut base = 0UL
      if layer < f.resident_layers {
        base = f.resident_bufs[layer]
        f.resident_hits += 1
      } else {
        match f.reader {
          Some(rd) => {
            if slot < 0 { return Err(Unsupported("nanbeige missing prefetched slot")) }
            let wait = slice_reader_wait(rd, slot, 60000)
            if wait != 2 {
              return Err(Unsupported("nanbeige reader wait failed rc=" + wait.to_string()))
            }
            let sp = f.spans[layer]
            if pinned_h2d_async(slice_reader_ptr(rd, slot), f.stream_buf,
                                sp.bytes.to_int64(), f.stream) != 0 {
              return Err(Unsupported("nanbeige streamed H2D failed"))
            }
            if stream_sync(f.stream) != 0 {
              return Err(Unsupported("nanbeige streamed H2D sync failed"))
            }
            ignore(slice_reader_done(rd, slot))
            f.streamed_reads += 1
            f.bytes_read = f.bytes_read + sp.bytes.to_int64()
            if next_si < total_stream_seq {
              let nlayer = f.resident_layers + (next_si % streamed_per_loop)
              let nsp = f.spans[nlayer]
              match slice_reader_post(rd, nsp.file_off, nsp.bytes) {
                Some(s) => {
                  slot = s
                  next_si += 1
                }
                None => return Err(Unsupported("nanbeige prefetch post failed"))
              }
            } else {
              slot = -1
            }
          }
          None => return Err(Unsupported("nanbeige missing slice reader"))
        }
        base = f.stream_buf
      }
      let r = f.rels[layer]
      let aw = attn_weights_new(nb_ptr_add(base, r[0]), nb_ptr_add(base, r[1]),
                                nb_ptr_add(base, r[2]), nb_ptr_add(base, r[3]),
                                nb_ptr_add(base, r[4]), 0UL, 0UL)
      let fw = ffn_weights_new(nb_ptr_add(base, r[5]), nb_ptr_add(base, r[6]),
                               nb_ptr_add(base, r[7]), nb_ptr_add(base, r[8]))
      let slot_kv = loop_idx * f.layers + layer
      match nb_attn_plain_dev(
        f.ak, f.fq8, f.k_nbsm, f.k_nbws, aw, f.asc, h, f.kv_k[slot_kv], f.kv_v[slot_kv],
        f.cos64, f.sin64, f.dim, f.n_heads, f.n_kv, f.head_dim,
        f.seq_cap, seq, pos, f.eps, f.stream
      ) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      match ffn_dev(f.fk, fw, f.ffn_sc, f.asc.y, f.dim, f.ffn,
                    f.eps, f.stream) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      h = f.ffn_sc.out
    }
    if loop_idx + 1 < f.loops {
      // Shared output norm after every loop except the last; the LM head
      // applies the final norm itself.
      let rn = launch(f.ak.rms, [h, f.output_norm_dev, f.hidden,
                                   f.dim.to_uint64(), f32p(f.eps)],
                       1U, 32U, f.stream)
      match rn {
        Ok(_) => ()
        Err(_) => return Err(Unsupported("nanbeige loop norm failed"))
      }
      h = f.hidden
    }
  }
  let lw = lmhead_weights_new(f.lm_head_dev, f.output_norm_dev)
  let next_tok = match lmhead_argmax_dev(
    f.lk, lw, f.lm_sc, h, f.dim, f.vocab, f.eps, f.stream
  ) {
    Ok(t) => t
    Err(e) => return Err(e)
  }
  f.pos = pos + 1
  Ok(next_tok)
}

///| Greedy generate `max_new` tokens from `prompt`.
pub fn nb_dev_generate(f : NbDev, prompt : Array[Int], max_new : Int)
  -> Result[Array[Int], TransportError] {
  if max_new <= 0 || prompt.length() == 0 { return Ok([]) }
  if prompt.length() + max_new - 1 > f.seq_cap {
    return Err(Unsupported("nanbeige prompt+max_new exceeds seq_cap"))
  }
  nb_dev_reset(f)
  let mut tok = -1
  for t in prompt {
    match nb_forward_token(f, t) {
      Ok(id) => tok = id
      Err(e) => return Err(e)
    }
  }
  let out : Array[Int] = []
  out.push(tok)
  for _ in 1..<max_new {
    match nb_forward_token(f, tok) {
      Ok(id) => {
        tok = id
        out.push(tok)
      }
      Err(e) => return Err(e)
    }
  }
  Ok(out)
}

pub fn nb_dev_reset(f : NbDev) -> Unit {
  let kv_dim = f.n_kv * f.head_dim
  let kv_bytes = kv_dim * f.seq_cap * 4
  for i in 0..<f.kv_k.length() {
    nb_zero(f.kv_k[i], kv_bytes)
    nb_zero(f.kv_v[i], kv_bytes)
  }
  nb_zero(f.asc.scores, f.seq_cap * f.n_heads * 4)
  nb_zero(f.asc.probs, f.seq_cap * f.n_heads * 4)
  f.pos = 0
}

pub fn nb_dev_info(f : NbDev) -> String {
  "resident=" + f.resident_layers.to_string() + "/" + f.layers.to_string() +
  " streamed=" + f.streamed_layers.to_string() +
  " layer_span=" + f.layer_span.to_string() +
  " alloc_bytes=" + f.alloc_bytes.to_string() +
  " streamed_reads=" + f.streamed_reads.to_string() +
  " bytes_read=" + f.bytes_read.to_string() +
  " resident_hits=" + f.resident_hits.to_string()
}

pub fn nb_dev_free(f : NbDev) -> Unit {
  if f.freed { return }
  f.freed = true
  for p in f.resident_bufs { ignore(dev_free(p)) }
  if f.stream_buf != 0UL { ignore(dev_free(f.stream_buf)) }
  ignore(dev_free(f.lm_head_dev))
  ignore(dev_free(f.output_norm_dev))
  ignore(dev_free(f.hidden))
  ignore(dev_free(f.cos64))
  ignore(dev_free(f.sin64))
  for p in f.kv_k { ignore(dev_free(p)) }
  for p in f.kv_v { ignore(dev_free(p)) }
  attn_scratch_free(f.asc)
  ffn_scratch_free(f.ffn_sc)
  lmhead_scratch_free(f.lm_sc)
  match f.reader {
    Some(r) => slice_reader_close(r)
    None => ()
  }
  ignore(stream_destroy(f.stream))
}
