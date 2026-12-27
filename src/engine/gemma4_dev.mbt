///| Gemma4 GPU device runner (26B-A4B MoE and the dense fallback path).
///|
///| Architecture (Gemma 4 26B A4B QAT Q4_0):
///|   30 layers, all MoE (128 experts / top-8, ffn_exp=704, shared FFN 2112),
///|   GQA n_head=16, per-layer geometry driven by sliding_window_pattern:
///|   25 SWA layers (head_dim 256, n_kv 8, window 1024, standard NeoX RoPE
///|   theta=10000) and 5 full layers (head_dim 512, n_kv 2, proportional
///|   NeoX RoPE theta=1e6 with rope_freqs factors).
///|   Attention uses scale 1.0, per-head Q/K RMSNorm with learned weights,
///|   plain RMSNorm on V, post_attention_norm before the residual add.
///|   Router operates on the raw attn_out (plain RMSNorm * 1/sqrt(dim) *
///|   ffn_gate_inp.scale) and normalises the top-8 softmax weights.
///|   Each expert's down output is multiplied by ffn_down_exps.scale[e].
///|   Layer output is scaled by layer_output_scale before the next layer.
///|
///| Tier 0 residency: all attention/shared/router/norm tensors, token_embd
///| (Q6_K, tied LM head), KV caches (per-layer geometry), RoPE tables, scratch.
///| Routed expert slices stream through WeightPlane with background reader
///| prefetch (gate_up as one 2816x1408 slice, down as 704x2816 slice).
///| Token embedding rows are dequantized on host and scaled by sqrt(dim)
///| before upload, matching llama.cpp build_inp_embd(tok_embd, sqrtf(n_embd)).

struct G4Kernels {
  km : MoEKernels
  q4_0 : KernelHandle
  q5_0 : KernelHandle
  q8_0 : KernelHandle
  gelu_mul : KernelHandle
  rope : KernelHandle
  attn : KernelHandle
  attn_flash : KernelHandle
  kvwrite_paged : KernelHandle
  attn_paged_d : KernelHandle
  attn_paged_f : KernelHandle
  a1 : KernelHandle
  a2 : KernelHandle
  a3 : KernelHandle
  q4_0_b : KernelHandle
  q5_0_b : KernelHandle
  q8_0_b : KernelHandle
  q4k_b : KernelHandle
  q6k_b : KernelHandle
  bf16_b : KernelHandle
  f32_b : KernelHandle
  gelu_rows : KernelHandle
  vec_mul_rows : KernelHandle
  rope_b : KernelHandle
  kvwrite_b : KernelHandle
  gather_rows : KernelHandle
  scatter_acc : KernelHandle
  q4_0_b32 : KernelHandle
  q5_0_b32 : KernelHandle
  q8_0_b32 : KernelHandle
  q4k_b32 : KernelHandle
  f32_b32 : KernelHandle
}

priv struct G4Geom {
  n_head : Int
  n_kv : Int
  hd : Int
  is_swa : Bool
  q_dim : Int
  kv_dim : Int
  half : Int
}

struct G4LayerDev {
  is_moe : Bool
  is_swa : Bool
  n_head : Int
  n_kv : Int
  hd : Int
  q_dim : Int
  kv_dim : Int
  half : Int
  window : Int
  attn_norm : UInt64
  post_attn_norm : UInt64
  attn_q : UInt64
  attn_k : UInt64
  attn_v : UInt64
  attn_o : UInt64
  attn_q_norm : UInt64
  attn_k_norm : UInt64
  q_t : Int
  k_t : Int
  v_t : Int
  o_t : Int
  ffn_norm : UInt64
  ffn_gate : UInt64
  ffn_up : UInt64
  ffn_down : UInt64
  post_ffw_norm : UInt64
  post_ffw_norm_1 : UInt64
  post_ffw_norm_2 : UInt64
  pre_ffw_norm_2 : UInt64
  router : UInt64
  router_scale : UInt64
  gate_t : Int
  up_t : Int
  down_t : Int
  layer_out_scale : Float
  gate_up_exps : MoeExpertTensor
  down_exps : MoeExpertTensor
  down_scales : FixedArray[Float]
  layer : Int
}

struct G4Scratch {
  sx : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  attn : UInt64
  proj : UInt64
  scores : UInt64
  probs : UInt64
  sh_x : UInt64
  sh_gate : UInt64
  sh_up : UInt64
  sh_act : UInt64
  sh_out : UInt64
  r_x : UInt64
  r_tmp : UInt64
  r_logits : UInt64
  r_acc : UInt64
  r_n : UInt64
  e_gu : UInt64
  e_act : UInt64
  e_out : UInt64
  shared_n : UInt64
  combined : UInt64
  mixed : UInt64
}

///| A built Gemma4 GPU target context.
pub struct G4TargetDev {
  m : GgufMeta
  path : String
  kn : G4Kernels
  plane : WeightPlane
  sc : G4Scratch
  layers : Array[G4LayerDev]
  kvks : Array[UInt64]
  kvvs : Array[UInt64]
  kv_paged : Bool
  kv_pager : G4KvPager
  hA : UInt64
  hB : UInt64
  ones : UInt64
  cos_full : UInt64
  sin_full : UInt64
  cos_swa : UInt64
  sin_swa : UInt64
  token_embd : UInt64
  token_embd_t : Int
  output_norm : UInt64
  logits : UInt64
  hl_v1 : UInt64
  hl_i1 : UInt64
  hl_v2 : UInt64
  hl_i2 : UInt64
  hl_result : UInt64
  vocab : Int
  dim : Int
  n_layers : Int
  ff : Int
  fe : Int
  n_exp : Int
  topk : Int
  kv_cap : Int
  eps : Float
  embed_scale : Float
  stream : UInt64
  static_devs : Array[UInt64]
  scratch_devs : Array[UInt64]
  mut freed : Bool
}

fn g4_float_or(m : GgufMeta, key : String, dflt : Float) -> Float {
  let v = gguf_float(m, key)
  if v >= (0.0 : Float) { v } else { dflt }
}

fn g4_int_or(m : GgufMeta, key : String, dflt : Int) -> Int {
  let v = gguf_int(m, key)
  if v >= 0 { v } else { dflt }
}

fn g4_meta_layer_int(m : GgufMeta, key : String, idx : Int, dflt : Int) -> Int {
  let arr = gguf_int_array(m, key)
  if arr.length() > idx { return arr[idx] }
  let v = gguf_int(m, key)
  if v >= 0 { return v }
  dflt
}

fn g4_meta_layer_bool(m : GgufMeta, key : String, idx : Int, dflt : Bool) -> Bool {
  let ba = gguf_bool_array(m, key)
  if ba.length() > idx { return ba[idx] }
  let ia = gguf_int_array(m, key)
  if ia.length() > idx { return ia[idx] != 0 }
  let v = gguf_int(m, key)
  if v >= 0 { return v != 0 }
  dflt
}

fn g4_load_kernels() -> Result[G4Kernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let km = match load_moe_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      let q4_0 = match load_kernel(PTX_GEMV_Q4_0, "gemv_q4_0") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4_0"))
      }
      let q5_0 = match load_kernel(PTX_GEMV_Q5_0, "gemv_q5_0") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q5_0"))
      }
      let q8_0 = match load_kernel(PTX_GEMV_Q8_0, "gemv_q8_0") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q8_0"))
      }
      let gelu_mul = match load_kernel(PTX_GELU_MUL, "gelu_mul_k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gelu_mul_k"))
      }
      let rope = match load_kernel(PTX_ROPE_NEOX_FULL, "rope_neox_full") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rope_neox_full"))
      }
      let attn = match load_kernel(PTX_ATTN_G4_V, "attn_g4_v") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: attn_g4_v"))
      }
      let attn_flash = match load_kernel(PTX_ATTN_G4_FLASH, "attn_g4_flash") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: attn_g4_flash"))
      }
      let kvwrite_paged = match load_kernel(PTX_G4_KV_WRITE_PAGED, "kv_write_paged_g4") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: kv_write_paged_g4"))
      }
      let attn_paged_d = match load_kernel(PTX_G4_ATTN_PAGED_DECODE, "attn_g4_paged_decode") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: attn_g4_paged_decode"))
      }
      let attn_paged_f = match load_kernel(PTX_G4_ATTN_PAGED_FLASH, "attn_g4_paged_flash") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: attn_g4_paged_flash"))
      }
      let a1 = match load_kernel(PTX_ARGMAX_SCAN1, "argmax_scan1") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan1"))
      }
      let a2 = match load_kernel(PTX_ARGMAX_SCAN2, "argmax_scan2") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan2"))
      }
      let a3 = match load_kernel(PTX_ARGMAX_SCAN3, "argmax_scan3") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan3"))
      }
      let q4_0_b = match load_kernel(PTX_GEMV_Q4_0_BATCH, "gemv_q4_0_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4_0_batch"))
      }
      let q5_0_b = match load_kernel(PTX_GEMV_Q5_0_BATCH, "gemv_q5_0_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q5_0_batch"))
      }
      let q8_0_b = match load_kernel(PTX_GEMV_Q8_0_BATCH_TOK, "gemv_q8_0_tok") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q8_0_tok"))
      }
      let q4k_b = match load_kernel(PTX_GEMV_Q4K_BATCH, "gemv_q4k_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4k_batch"))
      }
      let q4_0_b32 = match load_kernel(ptx_gemv_q4_0_b32(), "gemv_q4_0_b32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4_0_b32"))
      }
      let q5_0_b32 = match load_kernel(ptx_gemv_q5_0_b32(), "gemv_q5_0_b32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q5_0_b32"))
      }
      let q8_0_b32 = match load_kernel(ptx_gemv_q8_0_b32(), "gemv_q8_0_b32_tok") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q8_0_b32_tok"))
      }
      let q4k_b32 = match load_kernel(ptx_gemv_q4k_b32(), "gemv_q4k_b32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4k_b32"))
      }
      let q6k_b = match load_kernel(PTX_GEMV_Q6K_BATCH, "gemv_q6k_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q6k_batch"))
      }
      let bf16_b = match load_kernel(PTX_GEMV_BF16_BATCH, "gemv_bf16_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_bf16_batch"))
      }
      let f32_b = match load_kernel(PTX_GEMV_F32_BATCH, "gemv_f32_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_f32_batch"))
      }
      let f32_b32 = match load_kernel(ptx_gemv_f32_b32(), "gemv_f32_b32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_f32_b32"))
      }
      let gelu_rows = match load_kernel(PTX_GELU_MUL_ROWS, "gelu_mul_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gelu_mul_rows"))
      }
      let vec_mul_rows = match load_kernel(PTX_VEC_MUL_ROWS, "vec_mul_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_mul_rows"))
      }
      let rope_b = match load_kernel(PTX_ROPE_NEOX_BATCH, "rope_neox_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rope_neox_batch"))
      }
      let kvwrite_b = match load_kernel(PTX_KV_WRITE_BATCH, "kv_write_batch") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: kv_write_batch"))
      }
      let gather_rows = match load_kernel(ptx_gather_rows32(), "gather_rows32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gather_rows32"))
      }
      let scatter_acc = match load_kernel(ptx_scatter_acc32(), "scatter_acc32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: scatter_acc32"))
      }
      Ok({ km: km, q4_0: q4_0, q5_0: q5_0, q8_0: q8_0,
           gelu_mul: gelu_mul, rope: rope, attn: attn,
           attn_flash: attn_flash, kvwrite_paged: kvwrite_paged,
           attn_paged_d: attn_paged_d, attn_paged_f: attn_paged_f,
           a1: a1, a2: a2, a3: a3, q4_0_b: q4_0_b, q5_0_b: q5_0_b,
           q8_0_b: q8_0_b, q4k_b: q4k_b, q6k_b: q6k_b, bf16_b: bf16_b,
           f32_b: f32_b, gelu_rows: gelu_rows, vec_mul_rows: vec_mul_rows,
           rope_b: rope_b, kvwrite_b: kvwrite_b, gather_rows: gather_rows,
           scatter_acc: scatter_acc, q4_0_b32: q4_0_b32,
           q5_0_b32: q5_0_b32, q8_0_b32: q8_0_b32, q4k_b32: q4k_b32,
           f32_b32: f32_b32 })
    }
  }
}

fn g4_kernel_for(kn : G4Kernels, t : Int) -> Result[KernelHandle, TransportError] {
  if t == 0 {
    Ok(kn.km.gemv_f32)
  } else if t == 2 {
    Ok(kn.q4_0)
  } else if t == 6 {
    Ok(kn.q5_0)
  } else if t == 8 {
    Ok(kn.q8_0)
  } else if t == 12 {
    Ok(kn.km.fq4k)
  } else if t == 14 {
    Ok(kn.km.fq6k)
  } else if t == 30 {
    Ok(kn.km.fbf16)
  } else {
    Err(Unsupported("gemma4 unsupported gemv type " + t.to_string()))
  }
}

fn g4_wide_kernel_for(kn : G4Kernels, t : Int) -> KernelHandle? {
  if t == 0 {
    Some(kn.f32_b32)
  } else if t == 2 {
    Some(kn.q4_0_b32)
  } else if t == 6 {
    Some(kn.q5_0_b32)
  } else if t == 8 {
    Some(kn.q8_0_b32)
  } else if t == 12 {
    Some(kn.q4k_b32)
  } else {
    None
  }
}

fn g4_batch_kernel_for(kn : G4Kernels, t : Int) -> Result[KernelHandle, TransportError] {
  if t == 0 {
    Ok(kn.f32_b)
  } else if t == 2 {
    Ok(kn.q4_0_b)
  } else if t == 6 {
    Ok(kn.q5_0_b)
  } else if t == 8 {
    Ok(kn.q8_0_b)
  } else if t == 12 {
    Ok(kn.q4k_b)
  } else if t == 14 {
    Ok(kn.q6k_b)
  } else if t == 30 {
    Ok(kn.bf16_b)
  } else {
    Err(Unsupported("gemma4 unsupported batch gemv type " + t.to_string()))
  }
}

fn g4_alloc_f32(n : Int, devs : Array[UInt64]) -> Result[UInt64, TransportError] {
  if n <= 0 { return Err(Unsupported("g4 invalid device buffer size")) }
  let out = FixedArray::make(1, 0UL)
  if dev_alloc((n.to_int64() * 4L), out) != 0 {
    Err(Unsupported("g4 device alloc failed"))
  } else {
    devs.push(out[0])
    Ok(out[0])
  }
}

fn g4_upload_f32(v : FixedArray[Float], stream : UInt64,
                 devs : Array[UInt64]) -> Result[UInt64, TransportError] {
  let n = v.length()
  if n <= 0 { return Err(Unsupported("g4 empty host upload")) }
  let out = FixedArray::make(1, 0UL)
  let bytes = (n * 4).to_int64()
  if dev_alloc(bytes, out) != 0 {
    return Err(Unsupported("g4 upload dev alloc failed"))
  }
  let hres = pinned_alloc(bytes, 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else {
    ignore(dev_free(out[0]))
    return Err(NoHostAlloc)
  }
  if pinned_write_f32(host, v, bytes) != 0 {
    ignore(pinned_release(host))
    ignore(dev_free(out[0]))
    return Err(Unsupported("g4 upload pinned write failed"))
  }
  if pinned_h2d_async(host, out[0], bytes, stream) != 0 {
    ignore(pinned_release(host))
    ignore(dev_free(out[0]))
    return Err(Unsupported("g4 upload H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host))
    ignore(dev_free(out[0]))
    return Err(Unsupported("g4 upload sync failed"))
  }
  ignore(pinned_release(host))
  devs.push(out[0])
  Ok(out[0])
}

fn g4_upload_rope_tables(cos_dev : UInt64, sin_dev : UInt64, base : Float,
                         factors : FixedArray[Float], half : Int,
                         tab_pos : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  if half <= 0 || tab_pos <= 0 { return Ok(()) }
  let scale = @math.powf(base, (-1.0 : Float) / Float::from_int(half))
  let n = tab_pos * half
  let cosb = FixedArray::make(n, (0.0 : Float))
  let sinb = FixedArray::make(n, (0.0 : Float))
  let nf = factors.length()
  for pos in 0..<tab_pos {
    let mut th = Float::from_int(pos)
    for p in 0..<half {
      let ff = if p < nf && factors[p] != (0.0 : Float) {
        factors[p]
      } else {
        (1.0 : Float)
      }
      let ang = th / ff
      cosb[pos * half + p] = @math.cosf(ang)
      sinb[pos * half + p] = @math.sinf(ang)
      th = th * scale
    }
  }
  let bytes = (n * 4).to_int64()
  let hres = pinned_alloc(bytes, 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return Err(NoHostAlloc) }
  if pinned_write_f32(host, cosb, bytes) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope cos write failed"))
  }
  if pinned_h2d_async(host, cos_dev, bytes, stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope cos H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope cos sync failed"))
  }
  if pinned_write_f32(host, sinb, bytes) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope sin write failed"))
  }
  if pinned_h2d_async(host, sin_dev, bytes, stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope sin H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host))
    return Err(Unsupported("g4 rope sin sync failed"))
  }
  ignore(pinned_release(host))
  Ok(())
}

fn g4_upload_named(m : GgufMeta, name : String, stream : UInt64,
                   staging : UInt64, staging_bytes : Int,
                   devs : Array[UInt64])
  -> Result[(UInt64, Int), TransportError] {
  match gguf_tensor(m, name) {
    None => Err(Unsupported("missing tensor: " + name))
    Some(_) => m5_upload(m, name, stream, staging, staging_bytes, devs)
  }
}

fn g4_upload_chunked(m : GgufMeta, t : GgufTensor, stream : UInt64,
                     staging : UInt64, staging_bytes : Int,
                     devs : Array[UInt64])
  -> Result[(UInt64, Int), TransportError] {
  let n = tensor_bytes(t)
  if n <= 0 { return Err(Unsupported("tensor has no bytes: " + t.name)) }
  let pb = gg_path_bytes(m.path)
  let file_off = tensor_file_offset(m, t)
  let devout = FixedArray::make(1, 0UL)
  if dev_alloc(n.to_int64(), devout) != 0 {
    return Err(Unsupported("chunked upload dev alloc failed: " + t.name))
  }
  let hostbuf = FixedArray::make(staging_bytes, (0 : Byte))
  let mut off = 0
  while off < n {
    let len = if staging_bytes < n - off { staging_bytes } else { n - off }
    let got = @ffi.moonku_read_file_at(pb, m.path.length(),
                                       file_off + off.to_int64(), hostbuf, len)
    if got != len {
      ignore(dev_free(devout[0]))
      return Err(Unsupported("chunked upload read failed: " + t.name))
    }
    if pinned_write(staging, hostbuf, len.to_int64()) != 0 {
      ignore(dev_free(devout[0]))
      return Err(Unsupported("chunked upload pinned write failed: " + t.name))
    }
    let dst = devout[0] + off.to_int64().reinterpret_as_uint64()
    if pinned_h2d_async(staging, dst, len.to_int64(), stream) != 0 {
      ignore(dev_free(devout[0]))
      return Err(Unsupported("chunked upload H2D failed: " + t.name))
    }
    if stream_sync(stream) != 0 {
      ignore(dev_free(devout[0]))
      return Err(Unsupported("chunked upload sync failed: " + t.name))
    }
    off = off + len
  }
  devs.push(devout[0])
  Ok((devout[0], tensor_ggml_type(t)))
}

fn g4_read_tensor_f32(m : GgufMeta, t : GgufTensor)
  -> Result[FixedArray[Float], TransportError] {
  let n = tensor_elems(t)
  if n <= 0 { return Err(Unsupported("tensor has no elements: " + t.name)) }
  let buf = FixedArray::make(n, (0.0 : Float))
  let pb = gg_path_bytes(m.path)
  let got = @ffi.moonku_gguf_dequant(pb, m.path.length(),
                                     tensor_file_offset(m, t),
                                     tensor_ggml_type(t), buf, n)
  if got != n {
    return Err(Unsupported("tensor dequant failed: " + t.name))
  }
  Ok(buf)
}

fn g4_embed_upload(m : GgufMeta, path : String, tok : Int, dst_dev : UInt64,
                   dim : Int, scale : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  if tok < 0 { return Err(Unsupported("negative token id")) }
  let t = match gguf_tensor(m, "token_embd.weight") {
    Some(x) => x
    None => return Err(Unsupported("missing token_embd.weight"))
  }
  let gt = tensor_ggml_type(t)
  let (be, bs) = block_geom(gt)
  if be <= 0 || dim % be != 0 {
    return Err(Unsupported("token_embd row geometry invalid"))
  }
  let row_bytes = (dim / be) * bs
  let off = tensor_file_offset(m, t) + tok.to_int64() * row_bytes.to_int64()
  let buf = FixedArray::make(dim, (0.0 : Float))
  let pb = gg_path_bytes(path)
  let got = @ffi.moonku_gguf_dequant(pb, path.length(), off, gt, buf, dim)
  if got != dim {
    return Err(Unsupported("token embedding row dequant failed"))
  }
  if scale != (1.0 : Float) {
    for i in 0..<dim { buf[i] = buf[i] * scale }
  }
  if h2d_async(dst_dev, buf, (dim * 4).to_int64(), stream) != 0 {
    return Err(Unsupported("token embedding H2D failed"))
  }
  Ok(())
}

fn g4_embed_batch_upload(m : GgufMeta, path : String, prompt : Array[Int],
                         base : Int, n : Int, dst_dev : UInt64,
                         dim : Int, scale : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  if n <= 0 { return Ok(()) }
  let t = match gguf_tensor(m, "token_embd.weight") {
    Some(x) => x
    None => return Err(Unsupported("missing token_embd.weight"))
  }
  let gt = tensor_ggml_type(t)
  let (be, bs) = block_geom(gt)
  if be <= 0 || dim % be != 0 {
    return Err(Unsupported("token_embd row geometry invalid"))
  }
  let row_bytes = (dim / be) * bs
  let file_off = tensor_file_offset(m, t)
  let pb = gg_path_bytes(path)
  let big = FixedArray::make(n * dim, (0.0 : Float))
  let row = FixedArray::make(dim, (0.0 : Float))
  for j in 0..<n {
    let tok = prompt[base + j]
    let off = file_off + tok.to_int64() * row_bytes.to_int64()
    let got = @ffi.moonku_gguf_dequant(pb, path.length(), off, gt, row, dim)
    if got != dim {
      return Err(Unsupported("token embedding row dequant failed"))
    }
    let dstoff = j * dim
    if scale != (1.0 : Float) {
      for i in 0..<dim { big[dstoff + i] = row[i] * scale }
    } else {
      for i in 0..<dim { big[dstoff + i] = row[i] }
    }
  }
  if h2d_async(dst_dev, big, (n * dim * 4).to_int64(), stream) != 0 {
    return Err(Unsupported("token embedding batch H2D failed"))
  }
  Ok(())
}

fn g4_scratch_alloc(dim : Int, ff : Int, fe : Int, n_exp : Int,
                    n_heads : Int, kv_cap : Int, q_dim : Int, kv_dim : Int,
                    devs : Array[UInt64])
  -> Result[G4Scratch, TransportError] {
  let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
    g4_alloc_f32(n, devs)
  }
  let sx = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let q = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let k = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let v = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let attn = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
  let proj = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let scores = match alloc(n_heads * kv_cap) {
    Ok(v) => v; Err(e) => return Err(e)
  }
  let probs = match alloc(n_heads * kv_cap) {
    Ok(v) => v; Err(e) => return Err(e)
  }
  let sh_x = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let sh_gate = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
  let sh_up = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
  let sh_act = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
  let sh_out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_x = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_tmp = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_logits = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
  let r_acc = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_n = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let e_gu = match alloc(2 * fe) { Ok(v) => v; Err(e) => return Err(e) }
  let e_act = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
  let e_out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let shared_n = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let combined = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  let mixed = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
  Ok({ sx: sx, q: q, k: k, v: v, attn: attn, proj: proj,
       scores: scores, probs: probs, sh_x: sh_x, sh_gate: sh_gate,
       sh_up: sh_up, sh_act: sh_act, sh_out: sh_out, r_x: r_x,
       r_tmp: r_tmp, r_logits: r_logits, r_acc: r_acc, r_n: r_n,
       e_gu: e_gu, e_act: e_act, e_out: e_out, shared_n: shared_n,
       combined: combined, mixed: mixed })
}

fn g4_softmax_host(logits : FixedArray[Float]) -> FixedArray[Float] {
  let n = logits.length()
  let out = FixedArray::make(n, (0.0 : Float))
  if n <= 0 { return out }
  let mut mx = logits[0]
  for i in 1..<n { if logits[i] > mx { mx = logits[i] } }
  let mut den : Float = 0.0
  for i in 0..<n {
    let e = @math.expf(logits[i] - mx)
    out[i] = e
    den = den + e
  }
  for i in 0..<n { out[i] = out[i] / den }
  out
}

fn g4_topk(probs : FixedArray[Float], k : Int) -> Array[Int] {
  let n = probs.length()
  let take = if k < n { k } else { n }
  let used = FixedArray::make(n, false)
  let idx : Array[Int] = []
  for _ in 0..<take {
    let mut best = -1
    let mut bv = (-1.0 : Float)
    for e in 0..<n {
      if !used[e] && probs[e] > bv {
        bv = probs[e]
        best = e
      }
    }
    if best < 0 { break }
    used[best] = true
    idx.push(best)
  }
  idx
}

fn g4_attn_dev(f : G4TargetDev, lw : G4LayerDev, cur_in : UInt64,
               kv_k : UInt64, kv_v : UInt64, pos : Int, stream : UInt64)
  -> Result[UInt64, TransportError] {
  let s = f.sc
  let km = f.kn.km
  let dim = f.dim
  let eps = f.eps
  let hd = lw.hd
  let nh = lw.n_head
  let nkv = lw.n_kv
  let qd = lw.q_dim
  let kvd = lw.kv_dim
  let half = lw.half
  let block = 256
  let r1 = launch(km.rms, [cur_in, lw.attn_norm, s.sx, dim.to_uint64(),
                              f32p(eps)], 1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("g4 attn norm failed")) }
  let kq = match g4_kernel_for(f.kn, lw.q_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let kk = match g4_kernel_for(f.kn, lw.k_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let kv_t = if lw.attn_v == 0UL { lw.k_t } else { lw.v_t }
  let kv_w = if lw.attn_v == 0UL { lw.attn_k } else { lw.attn_v }
  let kv = match g4_kernel_for(f.kn, kv_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let gq = launch_fused_gemv(kq, lw.attn_q, s.sx, s.q, qd, dim, stream)
  let gk = launch_fused_gemv(kk, lw.attn_k, s.sx, s.k, kvd, dim, stream)
  let gv = launch_fused_gemv(kv, kv_w, s.sx, s.v, kvd, dim, stream)
  guard gq is Ok(_) && gk is Ok(_) && gv is Ok(_) else {
    return Err(Unsupported("g4 qkv gemv failed"))
  }
  let nq = launch(km.rms, [s.q, lw.attn_q_norm, s.q, hd.to_uint64(),
                              f32p(eps)], nh.reinterpret_as_uint(), 32U, stream)
  let nk = launch(km.rms, [s.k, lw.attn_k_norm, s.k, hd.to_uint64(),
                              f32p(eps)], nkv.reinterpret_as_uint(), 32U, stream)
  let nv = launch(km.rms, [s.v, f.ones, s.v, hd.to_uint64(),
                              f32p(eps)], nkv.reinterpret_as_uint(), 32U, stream)
  guard nq is Ok(_) && nk is Ok(_) && nv is Ok(_) else {
    return Err(Unsupported("g4 qkv norm failed"))
  }
  let cos_tab = if lw.is_swa { f.cos_swa } else { f.cos_full }
  let sin_tab = if lw.is_swa { f.sin_swa } else { f.sin_full }
  let rq = launch(f.kn.rope, [s.q, s.q, cos_tab, sin_tab, pos.to_uint64(),
                                  hd.to_uint64(), half.to_uint64()],
                    nh.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  let rk = launch(f.kn.rope, [s.k, s.k, cos_tab, sin_tab, pos.to_uint64(),
                                  hd.to_uint64(), half.to_uint64()],
                    nkv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  guard rq is Ok(_) && rk is Ok(_) else {
    return Err(Unsupported("g4 rope failed"))
  }
  let seq = pos + 1
  let start = if lw.is_swa && seq > lw.window { seq - lw.window } else { 0 }
  let group = nh / nkv
  if f.kv_paged {
    let pg = f.kv_pager.pages[lw.layer]
    let plane = pg.plane_bytes.reinterpret_as_uint64()
    let kw = launch2(f.kn.kvwrite_paged,
      [pg.table_dev, s.k, s.v, pos.to_uint64(), pg.table_size.to_uint64(),
       plane, hd.to_uint64()],
      nkv.reinterpret_as_uint(), 1U, hd.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else { return Err(Unsupported("g4 paged kv write failed")) }
    let am = launch(f.kn.attn_paged_d,
      [s.q, s.attn, s.scores, s.probs, pg.table_dev,
       seq.to_uint64(), f.kv_cap.to_uint64(), pg.table_size.to_uint64(),
       hd.to_uint64(), group.to_uint64(), start.to_uint64(), plane, f32p(1.0)],
      nh.reinterpret_as_uint(), 32U, stream)
    guard am is Ok(_) else {
      return Err(Unsupported("g4 paged attention failed"))
    }
  } else {
    let kw = launch2(f.kn.kvwrite_b, [kv_k, kv_v, s.k, s.v, pos.to_uint64(),
                                        f.kv_cap.to_uint64(), hd.to_uint64()],
                      nkv.reinterpret_as_uint(), 1U,
                      hd.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else { return Err(Unsupported("g4 kv write failed")) }
    let am = launch(f.kn.attn, [s.q, kv_k, kv_v, s.attn, s.scores, s.probs,
                                   seq.to_uint64(), f.kv_cap.to_uint64(),
                                   hd.to_uint64(), group.to_uint64(),
                                   start.to_uint64(), f32p(1.0)],
                      nh.reinterpret_as_uint(), 32U, stream)
    guard am is Ok(_) else { return Err(Unsupported("g4 attention failed")) }
  }
  let ko = match g4_kernel_for(f.kn, lw.o_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let go = launch_fused_gemv(ko, lw.attn_o, s.attn, s.proj, dim, qd, stream)
  guard go is Ok(_) else { return Err(Unsupported("g4 attn output gemv failed")) }
  let pn = launch(km.rms, [s.proj, lw.post_attn_norm, s.proj, dim.to_uint64(),
                              f32p(eps)], 1U, 32U, stream)
  guard pn is Ok(_) else { return Err(Unsupported("g4 post attn norm failed")) }
  let ad = launch(km.add, [cur_in, s.proj, s.sx, dim.to_uint64()],
                    grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("g4 attn residual failed")) }
  Ok(s.sx)
}

fn g4_ffn_dev(f : G4TargetDev, lw : G4LayerDev, attn_out : UInt64,
              out_dev : UInt64, stream : UInt64)
  -> Result[Unit, TransportError] {
  let s = f.sc
  let km = f.kn.km
  let dim = f.dim
  let ff = f.ff
  let fe = f.fe
  let eps = f.eps
  let block = 256
  let kg = match g4_kernel_for(f.kn, lw.gate_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let ku = match g4_kernel_for(f.kn, lw.up_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let kd = match g4_kernel_for(f.kn, lw.down_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  if lw.is_moe {
    let r1 = launch(km.rms, [attn_out, lw.ffn_norm, s.sh_x, dim.to_uint64(),
                                f32p(eps)], 1U, 32U, stream)
    guard r1 is Ok(_) else { return Err(Unsupported("g4 shared norm failed")) }
    let sg = launch_fused_gemv(kg, lw.ffn_gate, s.sh_x, s.sh_gate, ff, dim, stream)
    let su = launch_fused_gemv(ku, lw.ffn_up, s.sh_x, s.sh_up, ff, dim, stream)
    guard sg is Ok(_) && su is Ok(_) else {
      return Err(Unsupported("g4 shared gate/up gemv failed"))
    }
    let ga = launch(f.kn.gelu_mul, [s.sh_gate, s.sh_up, s.sh_act, ff.to_uint64()],
                      grid_for(ff, block), block.reinterpret_as_uint(), stream)
    guard ga is Ok(_) else { return Err(Unsupported("g4 shared gelu_mul failed")) }
    let sd = launch_fused_gemv(kd, lw.ffn_down, s.sh_act, s.sh_out, dim, ff, stream)
    guard sd is Ok(_) else { return Err(Unsupported("g4 shared down gemv failed")) }
    let p1 = launch(km.rms, [s.sh_out, lw.post_ffw_norm_1, s.shared_n,
                                dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
    guard p1 is Ok(_) else { return Err(Unsupported("g4 shared post norm failed")) }
    let r2 = launch(km.rms, [attn_out, lw.pre_ffw_norm_2, s.r_x,
                                dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
    guard r2 is Ok(_) else { return Err(Unsupported("g4 routed norm failed")) }
    let r3 = launch(km.rms, [attn_out, f.ones, s.r_tmp, dim.to_uint64(),
                                f32p(eps)], 1U, 32U, stream)
    guard r3 is Ok(_) else { return Err(Unsupported("g4 router norm failed")) }
    let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(dim), (0.5 : Float))
    let sc1 = launch(km.scale, [s.r_tmp, s.r_tmp, dim.to_uint64(), f32p(inv_sqrt)],
                       grid_for(dim, block), block.reinterpret_as_uint(), stream)
    guard sc1 is Ok(_) else { return Err(Unsupported("g4 router scale failed")) }
    let mu1 = launch(km.mul, [s.r_tmp, lw.router_scale, s.r_tmp, dim.to_uint64()],
                       grid_for(dim, block), block.reinterpret_as_uint(), stream)
    guard mu1 is Ok(_) else { return Err(Unsupported("g4 router mul failed")) }
    let rg = launch(km.gemv_f32, [lw.router, s.r_tmp, s.r_logits, dim.to_uint64()],
                      f.n_exp.reinterpret_as_uint(), 32U, stream)
    guard rg is Ok(_) else { return Err(Unsupported("g4 router gemv failed")) }
    let router_sync_rc = stream_sync(stream)
    if router_sync_rc != 0 {
      return Err(Unsupported("g4 router sync failed rc=" +
        router_sync_rc.to_string()))
    }
    let logits = read_f32_dev(s.r_logits, f.n_exp)
    let probs = g4_softmax_host(logits)
    let picked = g4_topk(probs, f.topk)
    let mut sum : Float = 0.0
    for e in picked { sum = sum + probs[e] }
    let experts : Array[Int] = []
    let weights : Array[Float] = []
    for e in picked {
      let ds = if e < lw.down_scales.length() {
        lw.down_scales[e]
      } else {
        (1.0 : Float)
      }
      let p = if sum != (0.0 : Float) { probs[e] / sum } else { (0.0 : Float) }
      experts.push(e)
      weights.push(p * ds)
    }
    for i in 1..<experts.length() {
      let ce = experts[i]
      let cw = weights[i]
      let mut j = i - 1
      while j >= 0 && experts[j] > ce {
        experts[j + 1] = experts[j]
        weights[j + 1] = weights[j]
        j = j - 1
      }
      experts[j + 1] = ce
      weights[j + 1] = cw
    }
    plane_reader_reclaim(f.plane)
    for i in 0..<experts.length() {
      let e = experts[i]
      let lp = "L" + lw.layer.to_string() + ".e" + e.to_string()
      plane_prefetch_expert(f.plane, lp + ".gu",
        lw.gate_up_exps.file_off +
        (e * lw.gate_up_exps.slice_bytes).to_int64(),
        lw.gate_up_exps.slice_bytes)
      plane_prefetch_expert(f.plane, lp + ".down",
        lw.down_exps.file_off +
        (e * lw.down_exps.slice_bytes).to_int64(),
        lw.down_exps.slice_bytes)
    }
    let kgu = match g4_kernel_for(f.kn, lw.gate_up_exps.ggml_type) {
      Ok(k) => k; Err(e) => return Err(e)
    }
    let kde = match g4_kernel_for(f.kn, lw.down_exps.ggml_type) {
      Ok(k) => k; Err(e) => return Err(e)
    }
    for i in 0..<experts.length() {
      let e = experts[i]
      let wj = weights[i]
      let lp = "L" + lw.layer.to_string() + ".e" + e.to_string()
      let fg = plane_fetch_expert(f.plane, f.path, lp + ".gu",
          lw.gate_up_exps.file_off +
          (e * lw.gate_up_exps.slice_bytes).to_int64(),
          lw.gate_up_exps.slice_bytes, stream)
      let a_gu = match fg {
        Ok(a) => a
        Err(er) => return Err(Unsupported(
          "g4 expert gu fetch failed: " + transport_error_string(er)))
      }
      let fd = plane_fetch_expert(f.plane, f.path, lp + ".down",
          lw.down_exps.file_off +
          (e * lw.down_exps.slice_bytes).to_int64(),
          lw.down_exps.slice_bytes, stream)
      let a_down = match fd {
        Ok(a) => a
        Err(er) => return Err(Unsupported(
          "g4 expert down fetch failed: " + transport_error_string(er)))
      }
      let gu = launch_fused_gemv(kgu, a_gu, s.r_x, s.e_gu, 2 * fe, dim, stream)
      match gu {
        Ok(_) => ()
        Err(e) => return Err(Unsupported("g4 expert gu gemv failed " + lp +
          ": " + transport_error_string(e)))
      }
      let ep = launch(f.kn.gelu_mul, [s.e_gu, ptr_off(s.e_gu, fe), s.e_act,
                                         fe.to_uint64()],
                        grid_for(fe, block), block.reinterpret_as_uint(), stream)
      guard ep is Ok(_) else { return Err(Unsupported("g4 expert gelu_mul failed")) }
      let dn = launch_fused_gemv(kde, a_down, s.e_act, s.e_out, dim, fe, stream)
      guard dn is Ok(_) else { return Err(Unsupported("g4 expert down gemv failed")) }
      if i == 0 {
        let sc0 = launch(km.scale, [s.e_out, s.r_acc, dim.to_uint64(), f32p(wj)],
                           grid_for(dim, block), block.reinterpret_as_uint(), stream)
        guard sc0 is Ok(_) else {
          return Err(Unsupported("g4 expert scale failed"))
        }
      } else {
        let adj = launch(km.scale_add, [s.e_out, s.r_acc, f32p(wj),
                                           dim.to_uint64()],
                           grid_for(dim, block), block.reinterpret_as_uint(), stream)
        guard adj is Ok(_) else {
          return Err(Unsupported("g4 expert scale_add failed"))
        }
      }
    }
    let p2 = launch(km.rms, [s.r_acc, lw.post_ffw_norm_2, s.r_n,
                                dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
    guard p2 is Ok(_) else { return Err(Unsupported("g4 routed post norm failed")) }
    let cb1 = launch(km.add, [s.shared_n, s.r_n, s.combined, dim.to_uint64()],
                       grid_for(dim, block), block.reinterpret_as_uint(), stream)
    guard cb1 is Ok(_) else { return Err(Unsupported("g4 moe combine failed")) }
    let fnorm = launch(km.rms, [s.combined, lw.post_ffw_norm, s.mixed,
                                   dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
    guard fnorm is Ok(_) else {
      return Err(Unsupported("g4 moe post ffn norm failed"))
    }
  } else {
    let r1 = launch(km.rms, [attn_out, lw.ffn_norm, s.sh_x, dim.to_uint64(),
                                f32p(eps)], 1U, 32U, stream)
    guard r1 is Ok(_) else { return Err(Unsupported("g4 dense norm failed")) }
    let sg = launch_fused_gemv(kg, lw.ffn_gate, s.sh_x, s.sh_gate, ff, dim, stream)
    let su = launch_fused_gemv(ku, lw.ffn_up, s.sh_x, s.sh_up, ff, dim, stream)
    guard sg is Ok(_) && su is Ok(_) else {
      return Err(Unsupported("g4 dense gate/up gemv failed"))
    }
    let ga = launch(f.kn.gelu_mul, [s.sh_gate, s.sh_up, s.sh_act, ff.to_uint64()],
                      grid_for(ff, block), block.reinterpret_as_uint(), stream)
    guard ga is Ok(_) else { return Err(Unsupported("g4 dense gelu_mul failed")) }
    let sd = launch_fused_gemv(kd, lw.ffn_down, s.sh_act, s.sh_out, dim, ff, stream)
    guard sd is Ok(_) else { return Err(Unsupported("g4 dense down gemv failed")) }
    let fnorm = launch(km.rms, [s.sh_out, lw.post_ffw_norm, s.mixed,
                                   dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
    guard fnorm is Ok(_) else {
      return Err(Unsupported("g4 dense post ffn norm failed"))
    }
  }
  let rad = launch(km.add, [s.mixed, attn_out, out_dev, dim.to_uint64()],
                     grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard rad is Ok(_) else {
    return Err(Unsupported("g4 ffn residual add failed"))
  }
  if lw.layer_out_scale != (1.0 : Float) {
    let os = launch(km.scale, [out_dev, out_dev, dim.to_uint64(),
                                  f32p(lw.layer_out_scale)],
                      grid_for(dim, block), block.reinterpret_as_uint(), stream)
    guard os is Ok(_) else {
      return Err(Unsupported("g4 layer output scale failed"))
    }
  }
  Ok(())
}

fn g4_layer_dev(f : G4TargetDev, lw : G4LayerDev, cur_in : UInt64,
                out_dev : UInt64, pos : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  let kv_k = if f.kv_paged { 0UL } else { f.kvks[lw.layer] }
  let kv_v = if f.kv_paged { 0UL } else { f.kvvs[lw.layer] }
  let ao = match g4_attn_dev(f, lw, cur_in, kv_k, kv_v, pos, stream) {
    Ok(a) => a
    Err(e) => return Err(e)
  }
  g4_ffn_dev(f, lw, ao, out_dev, stream)
}

///| Build a Gemma4 GPU context from a GGUF path.
priv struct G4BuildTrack {
  mut stream : UInt64
  mut staging : UInt64
  mut plane : WeightPlane?
  scratch_devs : Array[UInt64]
  static_devs : Array[UInt64]
}

fn g4_build_track_free(t : G4BuildTrack) -> Unit {
  for d in t.scratch_devs { ignore(dev_free(d)) }
  for d in t.static_devs { ignore(dev_free(d)) }
  match t.plane { Some(p) => plane_free(p); None => () }
  if t.staging != 0UL { ignore(pinned_release(t.staging)) }
  if t.stream != 0UL { ignore(stream_destroy(t.stream)) }
}

pub fn g4_target_gpu_build(gguf_path : String, kv_cap : Int)
  -> Result[G4TargetDev, TransportError] {
  let tr : G4BuildTrack = {
    stream: 0UL, staging: 0UL, plane: None, scratch_devs: [], static_devs: [],
  }
  match g4_target_gpu_build_inner(gguf_path, kv_cap, tr) {
    Ok(v) => Ok(v)
    Err(e) => { g4_build_track_free(tr); Err(e) }
  }
}

fn g4_target_gpu_build_inner(gguf_path : String, kv_cap : Int,
                             tr : G4BuildTrack)
  -> Result[G4TargetDev, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      if kv_cap <= 0 { return Err(Unsupported("g4 invalid kv_cap")) }
      let m = match read_gguf_meta(gguf_path, 16 * 1024 * 1024) {
        Some(x) => x
        None => return Err(Unsupported("cannot read gemma4 GGUF meta"))
      }
      let pfx = m.arch + "."
      let dim = gguf_int(m, pfx + "embedding_length")
      let n_layers = gguf_int(m, pfx + "block_count")
      let ff = gguf_int(m, pfx + "feed_forward_length")
      let n_exp_raw = gguf_int(m, pfx + "expert_count")
      let topk_raw = gguf_int(m, pfx + "expert_used_count")
      let fe_raw = gguf_int(m, pfx + "expert_feed_forward_length")
      let eps = g4_float_or(m, pfx + "attention.layer_norm_rms_epsilon",
                            (0.000001 : Float))
      let ple_dim = g4_int_or(m, pfx + "embedding_length_per_layer_input", 0)
      let shared_kv = g4_int_or(m, pfx + "attention.shared_kv_layers", 0)
      if ple_dim > 0 {
        return Err(Unsupported("gemma4 per-layer embeddings are not supported"))
      }
      if shared_kv > 0 {
        return Err(Unsupported("gemma4 shared-KV layers are not supported"))
      }
      if dim <= 0 || n_layers <= 0 || ff <= 0 {
        return Err(Unsupported("invalid gemma4 target metadata"))
      }
      let nh_scalar = gguf_int(m, pfx + "attention.head_count")
      let nkv_scalar = gguf_int(m, pfx + "attention.head_count_kv")
      let nkv_dflt = if nkv_scalar > 0 { nkv_scalar } else { 1 }
      let key_full = g4_int_or(m, pfx + "attention.key_length", 0)
      let key_swa_raw = gguf_int(m, pfx + "attention.key_length_swa")
      let key_swa = if key_swa_raw > 0 { key_swa_raw } else { key_full }
      if key_full <= 0 { return Err(Unsupported("gemma4 missing key_length")) }
      let fe = if fe_raw > 0 { fe_raw } else { ff }
      let n_exp = if n_exp_raw > 0 { n_exp_raw } else { 1 }
      let topk = if topk_raw > 0 { topk_raw } else { 1 }
      let window = g4_int_or(m, pfx + "attention.sliding_window", 1024)
      let kv_paged = match @env.get_env_var("G4_KV_PAGED") {
        Some(v) => !(v == "0" || v == "false" || v == "off")
        None => true
      }
      let base_full = g4_float_or(m, pfx + "rope.freq_base", 1000000.0)
      let base_swa = g4_float_or(m, pfx + "rope.freq_base_swa", 10000.0)
      // per-layer geometry (SWA and full layers have different hd / nkv)
      let geoms : Array[G4Geom] = []
      let mut max_hd_full = 0
      let mut max_hd_swa = 0
      let mut q_dim_max = 0
      let mut kv_dim_max = 0
      let mut nh_max = 0
      for li in 0..<n_layers {
        let is_swa = g4_meta_layer_bool(m, pfx + "attention.sliding_window_pattern",
                                        li, false)
        let nhead = g4_meta_layer_int(m, pfx + "attention.head_count", li,
                                      nh_scalar)
        let nkv = g4_meta_layer_int(m, pfx + "attention.head_count_kv", li,
                                    nkv_dflt)
        let hd = if is_swa { key_swa } else { key_full }
        if nhead <= 0 || nkv <= 0 || hd <= 0 {
          return Err(Unsupported("invalid gemma4 layer geometry at " +
                                  li.to_string()))
        }
        let qd = nhead * hd
        let kvd = nkv * hd
        geoms.push({ n_head: nhead, n_kv: nkv, hd: hd, is_swa: is_swa,
                     q_dim: qd, kv_dim: kvd, half: hd / 2 })
        if is_swa {
          if hd > max_hd_swa { max_hd_swa = hd }
        } else {
          if hd > max_hd_full { max_hd_full = hd }
        }
        if qd > q_dim_max { q_dim_max = qd }
        if kvd > kv_dim_max { kv_dim_max = kvd }
        if nhead > nh_max { nh_max = nhead }
      }
      let has_full = max_hd_full > 0
      let has_swa = max_hd_swa > 0
      let half_full = max_hd_full / 2
      let half_swa = max_hd_swa / 2
      let token_t = match gguf_tensor(m, "token_embd.weight") {
        Some(t) => t
        None => return Err(Unsupported("missing token_embd.weight"))
      }
      let tdims = tensor_dims(token_t)
      if tdims.length() < 2 || tdims[0] != dim {
        return Err(Unsupported("token_embd shape mismatch"))
      }
      let vocab = tdims[1]
      if vocab <= 0 { return Err(Unsupported("invalid token_embd vocab")) }
      let rope_factors = match gguf_tensor(m, "rope_freqs.weight") {
        Some(t) => match g4_read_tensor_f32(m, t) {
          Ok(v) => v
          Err(e) => return Err(e)
        }
        None => FixedArray::make(1, (1.0 : Float))
      }
      let stream = match stream_create(FixedArray::make(1, 0UL)) {
        Ok(s) => s; Err(e) => return Err(e)
      }
      tr.stream = stream
      let kn = match g4_load_kernels() { Ok(k) => k; Err(e) => return Err(e) }
      let staging_bytes = 33554432 // 32 MiB
      let staging = match pinned_alloc(staging_bytes.to_int64(), 0U,
                                        FixedArray::make(1, 0UL)) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      tr.staging = staging
      let scratch_devs = tr.scratch_devs
      let sc = match g4_scratch_alloc(dim, ff, fe, n_exp, nh_max, kv_cap,
                                        q_dim_max, kv_dim_max, scratch_devs) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let hA = match g4_alloc_f32(dim, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hB = match g4_alloc_f32(dim, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let ones = match g4_upload_f32(FixedArray::make(dim, (1.0 : Float)),
                                       stream, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let tab_full_n = if has_full { kv_cap * half_full } else { 1 }
      let tab_swa_n = if has_swa { kv_cap * half_swa } else { 1 }
      let cos_full = match g4_alloc_f32(tab_full_n, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let sin_full = match g4_alloc_f32(tab_full_n, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let cos_swa = match g4_alloc_f32(tab_swa_n, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let sin_swa = match g4_alloc_f32(tab_swa_n, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      if has_full {
        match g4_upload_rope_tables(cos_full, sin_full, base_full,
                                      rope_factors, half_full, kv_cap, stream) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
      }
      if has_swa {
        match g4_upload_rope_tables(cos_swa, sin_swa, base_swa,
                                      FixedArray::make(1, (1.0 : Float)),
                                      half_swa, kv_cap, stream) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
      }
      let kvks : Array[UInt64] = []
      let kvvs : Array[UInt64] = []
      let kv_pages : Array[G4KvPageLayer] = []
      if kv_paged {
        let cap_blocks = (kv_cap + G4_KV_PAGE_TOKENS - 1) /
          G4_KV_PAGE_TOKENS
        for g in geoms {
          let plane = (g.n_kv * G4_KV_PAGE_TOKENS * g.hd * 4).to_int64()
          let pair_b = plane * 2L
          // Page-table sizes are powers of two so the paged kernels index
          // them with a bit mask instead of a runtime division.
          let raw_tsz = if g.is_swa {
            (window + G4_KV_PAGED_CHUNK + G4_KV_PAGE_TOKENS - 1) /
            G4_KV_PAGE_TOKENS + 1
          } else {
            (kv_cap + G4_KV_PAGE_TOKENS - 1) / G4_KV_PAGE_TOKENS
          }
          let mut tsize = 1
          while tsize < raw_tsz { tsize = tsize * 2 }
          let capacity = if g.is_swa && tsize < cap_blocks {
            tsize
          } else {
            cap_blocks
          }
          // One contiguous per-layer page buffer: worst-case capacity is
          // deducted from the Tier1 budget below; page-table entries stay 0
          // until tokens actually touch the page.
          let buf = FixedArray::make(1, 0UL)
          let bytes = pair_b * capacity.to_int64()
          if bytes > 0L {
            if dev_alloc(bytes, buf) != 0 {
              return Err(Unsupported("g4 paged KV buffer alloc failed"))
            }
          }
          scratch_devs.push(buf[0])
          let thost = FixedArray::make(tsize, 0UL)
          let tdev = match g4_alloc_f32(2 * tsize, scratch_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          kv_pages.push({
            is_swa: g.is_swa, plane_bytes: plane, pair_bytes: pair_b,
            table_size: tsize, capacity_pages: capacity, base_dev: buf[0],
            table_host: thost, table_dev: tdev, allocated_blocks: 0,
          })
        }
      } else {
        for g in geoms {
          let kvsz = g.n_kv * kv_cap * g.hd
          let kk = match g4_alloc_f32(kvsz, scratch_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let vv = match g4_alloc_f32(kvsz, scratch_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          kvks.push(kk)
          kvvs.push(vv)
        }
      }
      let kv_pager : G4KvPager = { pages: kv_pages }
      let logits = match g4_alloc_f32(vocab, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hl_v1 = match g4_alloc_f32(vocab, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hl_i1 = match g4_alloc_f32(vocab, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hl_v2 = match g4_alloc_f32(1024, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hl_i2 = match g4_alloc_f32(1024, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let hl_result = match g4_alloc_f32(1, scratch_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      // Tier 0 static weights
      let static_devs = tr.static_devs
      let (token_embd, token_embd_t) = match g4_upload_chunked(
          m, token_t, stream, staging, staging_bytes, static_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let output_norm_pair = match g4_upload_named(m, "output_norm.weight",
          stream, staging, staging_bytes, static_devs) {
        Ok(v) => v; Err(e) => return Err(e)
      }
      let output_norm = output_norm_pair.0
      let layers : Array[G4LayerDev] = []
      let mut max_slice = 0
      for li in 0..<n_layers {
        let g = geoms[li]
        let pre = "blk." + li.to_string() + "."
        let an = match g4_upload_named(m, pre + "attn_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let pan = match g4_upload_named(m, pre + "post_attention_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let aq = match g4_upload_named(m, pre + "attn_q.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let ak = match g4_upload_named(m, pre + "attn_k.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let av = match gguf_tensor(m, pre + "attn_v.weight") {
          Some(_) => match g4_upload_named(m, pre + "attn_v.weight",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          None => (0UL, 0)
        }
        let ao = match g4_upload_named(m, pre + "attn_output.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let aqn = match g4_upload_named(m, pre + "attn_q_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let akn = match g4_upload_named(m, pre + "attn_k_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let fnw = match g4_upload_named(m, pre + "ffn_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let fg = match g4_upload_named(m, pre + "ffn_gate.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let fu = match g4_upload_named(m, pre + "ffn_up.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let fd = match g4_upload_named(m, pre + "ffn_down.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let pfw = match g4_upload_named(m, pre + "post_ffw_norm.weight",
            stream, staging, staging_bytes, static_devs) {
          Ok(v) => v; Err(e) => return Err(e)
        }
        let los = match gguf_tensor(m, pre + "layer_output_scale.weight") {
          Some(t) => match g4_read_tensor_f32(m, t) {
            Ok(v) => if v.length() > 0 { v[0] } else { (1.0 : Float) }
            Err(e) => return Err(e)
          }
          None => (1.0 : Float)
        }
        let is_moe = gguf_tensor(m, pre + "ffn_gate_inp.weight") is Some(_)
        if is_moe {
          if n_exp_raw <= 0 {
            return Err(Unsupported("gemma4 MoE layer without expert_count"))
          }
          let p1 = match g4_upload_named(m, pre + "post_ffw_norm_1.weight",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let p2 = match g4_upload_named(m, pre + "post_ffw_norm_2.weight",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let pre2 = match g4_upload_named(m, pre + "pre_ffw_norm_2.weight",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let router = match g4_upload_named(m, pre + "ffn_gate_inp.weight",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let rs = match g4_upload_named(m, pre + "ffn_gate_inp.scale",
              stream, staging, staging_bytes, static_devs) {
            Ok(v) => v; Err(e) => return Err(e)
          }
          let gut = match gguf_tensor(m, pre + "ffn_gate_up_exps.weight") {
            Some(t) => t
            None => return Err(Unsupported("missing tensor: " +
              pre + "ffn_gate_up_exps.weight"))
          }
          let det = match gguf_tensor(m, pre + "ffn_down_exps.weight") {
            Some(t) => t
            None => return Err(Unsupported("missing tensor: " +
              pre + "ffn_down_exps.weight"))
          }
          let gu_total = tensor_bytes(gut)
          let de_total = tensor_bytes(det)
          if gu_total <= 0 || gu_total % n_exp_raw != 0 {
            return Err(Unsupported("bad expert tensor bytes: " +
              pre + "ffn_gate_up_exps.weight"))
          }
          if de_total <= 0 || de_total % n_exp_raw != 0 {
            return Err(Unsupported("bad expert tensor bytes: " +
              pre + "ffn_down_exps.weight"))
          }
          let gu_slice = gu_total / n_exp_raw
          let de_slice = de_total / n_exp_raw
          if gu_slice > max_slice { max_slice = gu_slice }
          if de_slice > max_slice { max_slice = de_slice }
          let dsi = match gguf_tensor(m, pre + "ffn_down_exps.scale") {
            Some(t) => match g4_read_tensor_f32(m, t) {
              Ok(v) => v
              Err(e) => return Err(e)
            }
            None => FixedArray::make(n_exp_raw, (1.0 : Float))
          }
          if dsi.length() < n_exp_raw {
            return Err(Unsupported("bad ffn_down_exps.scale length: " +
              pre))
          }
          layers.push({
            is_moe: true,
            is_swa: g.is_swa,
            n_head: g.n_head,
            n_kv: g.n_kv,
            hd: g.hd,
            q_dim: g.q_dim,
            kv_dim: g.kv_dim,
            half: g.half,
            window: window,
            attn_norm: an.0,
            post_attn_norm: pan.0,
            attn_q: aq.0,
            attn_k: ak.0,
            attn_v: av.0,
            attn_o: ao.0,
            attn_q_norm: aqn.0,
            attn_k_norm: akn.0,
            q_t: aq.1,
            k_t: ak.1,
            v_t: av.1,
            o_t: ao.1,
            ffn_norm: fnw.0,
            ffn_gate: fg.0,
            ffn_up: fu.0,
            ffn_down: fd.0,
            post_ffw_norm: pfw.0,
            post_ffw_norm_1: p1.0,
            post_ffw_norm_2: p2.0,
            pre_ffw_norm_2: pre2.0,
            router: router.0,
            router_scale: rs.0,
            gate_t: fg.1,
            up_t: fu.1,
            down_t: fd.1,
            layer_out_scale: los,
            gate_up_exps: moe_expert_tensor_new(tensor_file_offset(m, gut),
                                                gu_slice, tensor_ggml_type(gut)),
            down_exps: moe_expert_tensor_new(tensor_file_offset(m, det),
                                             de_slice, tensor_ggml_type(det)),
            down_scales: dsi,
            layer: li,
          })
        } else {
          layers.push({
            is_moe: false,
            is_swa: g.is_swa,
            n_head: g.n_head,
            n_kv: g.n_kv,
            hd: g.hd,
            q_dim: g.q_dim,
            kv_dim: g.kv_dim,
            half: g.half,
            window: window,
            attn_norm: an.0,
            post_attn_norm: pan.0,
            attn_q: aq.0,
            attn_k: ak.0,
            attn_v: av.0,
            attn_o: ao.0,
            attn_q_norm: aqn.0,
            attn_k_norm: akn.0,
            q_t: aq.1,
            k_t: ak.1,
            v_t: av.1,
            o_t: ao.1,
            ffn_norm: fnw.0,
            ffn_gate: fg.0,
            ffn_up: fu.0,
            ffn_down: fd.0,
            post_ffw_norm: pfw.0,
            post_ffw_norm_1: 0UL,
            post_ffw_norm_2: 0UL,
            pre_ffw_norm_2: 0UL,
            router: 0UL,
            router_scale: 0UL,
            gate_t: fg.1,
            up_t: fu.1,
            down_t: fd.1,
            layer_out_scale: los,
            gate_up_exps: moe_expert_tensor_new(0L, 1, 0),
            down_exps: moe_expert_tensor_new(0L, 1, 0),
            down_scales: FixedArray::make(1, (1.0 : Float)),
            layer: li,
          })
        }
      }
      ignore(pinned_release(staging))
      tr.staging = 0UL
      let slot_b0 = (max_slice + 65535) / 65536 * 65536
      let slot_b = if slot_b0 < 131072 { 131072 } else { slot_b0 }
      let plane = plane_new64(1900000000L, 300000000L)
      tr.plane = Some(plane)
      ignore(plane_attach_reader_n(plane, gguf_path, 64, slot_b, 4))
      let gf = FixedArray::make(1, 0UL)
      let gt = FixedArray::make(1, 0UL)
      let grc = mem_get_info(gf, gt)
      let pool = if grc == 0 {
        let free64 = gf[0].reinterpret_as_int64()
        // Both flat and paged KV buffers are allocated before this query, so
        // the 768 MiB reserve only covers WDDM/scratch headroom.
        let reserve = 805306368L
        let avail = if free64 > reserve {
          free64 - reserve
        } else {
          0L
        }
        if avail > 5600000000L { 5600000000L } else { avail }
      } else {
        1200000000L
      }
      plane_set_tier1_budget(plane, pool)
      let embed_scale = @math.powf(Float::from_int(dim), (0.5 : Float))
      let kv_mode = if kv_paged { "paged" } else { "flat" }
      println("G4GPU BUILD: dim=\{dim} layers=\{n_layers} vocab=\{vocab} " +
              "experts=\{n_exp}/\{topk} fe=\{fe} kv_cap=\{kv_cap} " +
              "max_slice=\{max_slice} slot=\{slot_b} tier1=\{pool} kv=\{kv_mode}")
      Ok({
        m: m,
        path: gguf_path,
        kn: kn,
        plane: plane,
        sc: sc,
        layers: layers,
        kvks: kvks,
        kvvs: kvvs,
        kv_paged: kv_paged,
        kv_pager: kv_pager,
        hA: hA,
        hB: hB,
        ones: ones,
        cos_full: cos_full,
        sin_full: sin_full,
        cos_swa: cos_swa,
        sin_swa: sin_swa,
        token_embd: token_embd,
        token_embd_t: token_embd_t,
        output_norm: output_norm,
        logits: logits,
        hl_v1: hl_v1,
        hl_i1: hl_i1,
        hl_v2: hl_v2,
        hl_i2: hl_i2,
        hl_result: hl_result,
        vocab: vocab,
        dim: dim,
        n_layers: n_layers,
        ff: ff,
        fe: fe,
        n_exp: n_exp,
        topk: topk,
        kv_cap: kv_cap,
        eps: eps,
        embed_scale: embed_scale,
        stream: stream,
        static_devs: static_devs,
        scratch_devs: scratch_devs,
        freed: false,
      })
    }
  }
}

fn g4_target_forward(f : G4TargetDev, tok : Int, pos : Int)
  -> Result[Unit, TransportError] {
  if tok < 0 || tok >= f.vocab {
    return Err(Unsupported("g4 token id out of range"))
  }
  if pos < 0 || pos >= f.kv_cap {
    return Err(Unsupported("g4 position exceeds kv_cap"))
  }
  let stream = f.stream
  if f.kv_paged {
    match g4_kv_pager_ensure(f, pos + 1) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
  }
  match g4_embed_upload(f.m, f.path, tok, f.hA, f.dim, f.embed_scale, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let mut cur = f.hA
  let mut other = f.hB
  for li in 0..<f.n_layers {
    match g4_layer_dev(f, f.layers[li], cur, other, pos, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    let tmp = cur
    cur = other
    other = tmp
  }
  if cur != f.hA {
    if d2d_async(f.hA, cur, (f.dim * 4).to_int64(), stream) != 0 {
      return Err(Unsupported("g4 final hidden copy failed"))
    }
  }
  Ok(())
}

fn g4_argmax_dev(f : G4TargetDev) -> Result[Int, TransportError] {
  let stream = f.stream
  let nb = ((f.vocab + 255) / 256).reinterpret_as_uint()
  let s1 = launch(f.kn.a1, [f.logits, f.hl_v1, f.hl_i1, f.vocab.to_uint64()],
                    nb, 256U, stream)
  guard s1 is Ok(_) else { return Err(Unsupported("g4 argmax stage1 failed")) }
  let s2 = launch(f.kn.a2, [f.hl_v1, f.hl_i1, f.hl_v2, f.hl_i2,
                                f.vocab.to_uint64()], 1U, 1024U, stream)
  guard s2 is Ok(_) else { return Err(Unsupported("g4 argmax stage2 failed")) }
  let s3 = launch(f.kn.a3, [f.hl_v2, f.hl_i2, f.hl_result, 1024UL],
                    1U, 1U, stream)
  guard s3 is Ok(_) else { return Err(Unsupported("g4 argmax stage3 failed")) }
  if stream_sync(stream) != 0 {
    return Err(Unsupported("g4 argmax sync failed"))
  }
  let buf = FixedArray::make(4, (0 : Byte))
  if dev_read_bytes(f.hl_result, buf, 4L) != 0 {
    return Err(Unsupported("g4 token id readback failed"))
  }
  Ok((buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
     ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24))
}

///| Final norm + tied Q6_K token_embd LM head + device argmax.
///| The reference applies 30*tanh(logits/30); softcapping is monotonic so
///| the argmax token id is unchanged.
fn g4_lmhead_argmax(f : G4TargetDev) -> Result[Int, TransportError] {
  let stream = f.stream
  let r1 = launch(f.kn.km.rms, [f.hA, f.output_norm, f.sc.sx,
                                   f.dim.to_uint64(), f32p(f.eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("g4 final norm failed")) }
  let ko = match g4_kernel_for(f.kn, f.token_embd_t) {
    Ok(k) => k; Err(e) => return Err(e)
  }
  let g1 = launch_fused_gemv(ko, f.token_embd, f.sc.sx, f.logits,
                                f.vocab, f.dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("g4 lm head gemv failed")) }
  g4_argmax_dev(f)
}

///| Greedy GPU generation for Gemma4: prompt tokens then max_new outputs.
pub fn g4_target_gpu_generate(f : G4TargetDev, prompt : Array[Int],
                              max_new : Int) -> Result[Array[Int], TransportError] {
  let out : Array[Int] = []
  if prompt.length() == 0 || max_new <= 0 { return Ok(out) }
  if prompt.length() + max_new > f.kv_cap {
    return Err(Unsupported("prompt+max_new exceeds kv_cap"))
  }
  let mut pos = 0
  if prompt.length() >= 2 {
    match g4_target_gpu_prefill(f, prompt) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    pos = prompt.length()
  } else {
    for t in prompt {
      match g4_target_forward(f, t, pos) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      pos += 1
    }
  }
  let t0 = match g4_lmhead_argmax(f) { Ok(x) => x; Err(e) => return Err(e) }
  out.push(t0)
  let mut tok = t0
  while out.length() < max_new {
    match g4_target_forward(f, tok, pos) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    pos += 1
    let nt = match g4_lmhead_argmax(f) { Ok(x) => x; Err(e) => return Err(e) }
    out.push(nt)
    tok = nt
  }
  let trimmed : Array[Int] = []
  for i in 0..<max_new { if i < out.length() { trimmed.push(out[i]) } }
  Ok(trimmed)
}

///| WeightPlane residency/reuse counters for the Gemma4 context.
pub fn g4_target_plane_stats(f : G4TargetDev) -> String {
  plane_stats(f.plane)
}

///| Free the Gemma4 context (idempotent).
pub fn g4_target_free(f : G4TargetDev) -> Unit {

  if f.freed { return }
  f.freed = true
  for d in f.static_devs { ignore(dev_free(d)) }
  for d in f.scratch_devs { ignore(dev_free(d)) }
  plane_free(f.plane)
  ignore(stream_destroy(f.stream))
}

fn g4_type_label(t : Int) -> String {
  match t {
    0 => "F32"
    1 => "F16"
    2 => "Q4_0"
    6 => "Q5_0"
    8 => "Q8_0"
    12 => "Q4_K"
    13 => "Q5_K"
    14 => "Q6_K"
    30 => "BF16"
    _ => "T" + t.to_string()
  }
}

///| Identify which Gemma4-family checkpoint/quant mix is loaded so the
///| Gemma 4 QAT Q4_0 and MedGemma 2 26B-A4B Q4_K_M paths stay distinct.
pub fn g4_target_variant(f : G4TargetDev) -> String {
  let mut gu = 0
  let mut de = 0
  let mut sh = 0
  let mut found = false
  for lw in f.layers {
    if lw.is_moe && !found {
      gu = lw.gate_up_exps.ggml_type
      de = lw.down_exps.ggml_type
      sh = lw.gate_t
      found = true
    }
  }
  let fam = if f.token_embd_t == 14 && gu == 2 && de == 2 && sh == 2 {
    "gemma4-qat-q4_0"
  } else if f.token_embd_t == 8 && gu == 12 && de == 6 && sh == 8 {
    "medgemma-2-26b-a4b-q4_k_m"
  } else {
    "gemma4-mixed"
  }
  fam + " (token_embd=" + g4_type_label(f.token_embd_t) +
    ", shared_ffn=" + g4_type_label(sh) +
    ", expert_gate_up=" + g4_type_label(gu) +
    ", expert_down=" + g4_type_label(de) + ")"
}

fn g4_linear_batch_dev(f : G4TargetDev, t : Int, a_dev : UInt64,
                       x_dev : UInt64, y_dev : UInt64, m : Int, k : Int,
                       n : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  if n <= 0 || m <= 0 || k <= 0 { return Ok(()) }
  let kb = match g4_batch_kernel_for(f.kn, t) {
    Ok(h) => h
    Err(e) => return Err(e)
  }
  let align = if t == 12 || t == 14 {
    256
  } else if t == 0 || t == 30 {
    1
  } else {
    32
  }
  if k % align != 0 {
    let ks = match g4_kernel_for(f.kn, t) {
      Ok(h) => h
      Err(e) => return Err(e)
    }
    for b in 0..<n {
      let r = launch_fused_gemv(ks, a_dev, ptr_off(x_dev, b * k),
                                 ptr_off(y_dev, b * m), m, k, stream)
      match r {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
    }
    return Ok(())
  }
  let wide_opt = g4_wide_kernel_for(f.kn, t)
  let mut base = 0
  while base < n {
    let rem = n - base
    let mut cnt = if rem > 8 { 8 } else { rem }
    let mut kh = kb
    match wide_opt {
      Some(kw) => if rem >= 16 {
        cnt = if rem > 32 { 32 } else { rem }
        kh = kw
      }
      None => ()
    }
    let r = launch_gemv_batch(kh, a_dev, ptr_off(x_dev, base * k),
                               ptr_off(y_dev, base * m), m, k, cnt, stream)
    match r {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    base = base + cnt
  }
  Ok(())
}

priv struct G4PrefillBufs {
  attn : UInt64
  shared : UInt64
  rx : UInt64
  acc : UInt64
  sx : UInt64
  proj : UInt64
  r_tmp : UInt64
  r_n : UInt64
  combined : UInt64
  mixed : UInt64
  gate : UInt64
  up : UInt64
  act : UInt64
  logits : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  aout : UInt64
  e_in : UInt64
  e_gu : UInt64
  e_act : UInt64
  e_down : UInt64
}

fn g4_prefill_bufs_alloc(f : G4TargetDev, n : Int)
  -> Result[G4PrefillBufs, TransportError] {
  let devs = f.scratch_devs
  let dim = f.dim
  let ff = f.ff
  let fe = f.fe
  let mut qmax = 1
  let mut kvmax = 1
  for lw in f.layers {
    if lw.q_dim > qmax { qmax = lw.q_dim }
    if lw.kv_dim > kvmax { kvmax = lw.kv_dim }
  }
  let alloc = fn(k : Int) -> Result[UInt64, TransportError] {
    g4_alloc_f32(k, devs)
  }
  let attn = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let shared = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let rx = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let acc = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let sx = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let proj = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_tmp = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let r_n = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let combined = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let mixed = match alloc(n * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let gate = match alloc(n * ff) { Ok(v) => v; Err(e) => return Err(e) }
  let up = match alloc(n * ff) { Ok(v) => v; Err(e) => return Err(e) }
  let act = match alloc(n * ff) { Ok(v) => v; Err(e) => return Err(e) }
  let logits = match alloc(n * f.n_exp) { Ok(v) => v; Err(e) => return Err(e) }
  let q = match alloc(n * qmax) { Ok(v) => v; Err(e) => return Err(e) }
  let k = match alloc(n * kvmax) { Ok(v) => v; Err(e) => return Err(e) }
  let v = match alloc(n * kvmax) { Ok(v) => v; Err(e) => return Err(e) }
  let aout = match alloc(n * qmax) { Ok(v) => v; Err(e) => return Err(e) }
  let e_in = match alloc(32 * dim) { Ok(v) => v; Err(e) => return Err(e) }
  let e_gu = match alloc(32 * 2 * fe) { Ok(v) => v; Err(e) => return Err(e) }
  let e_act = match alloc(32 * fe) { Ok(v) => v; Err(e) => return Err(e) }
  let e_down = match alloc(32 * dim) { Ok(v) => v; Err(e) => return Err(e) }
  Ok({ attn: attn, shared: shared, rx: rx, acc: acc, sx: sx, proj: proj,
       r_tmp: r_tmp, r_n: r_n, combined: combined, mixed: mixed, gate: gate,
       up: up, act: act, logits: logits, q: q, k: k, v: v, aout: aout,
       e_in: e_in, e_gu: e_gu, e_act: e_act, e_down: e_down })
}

fn g4_prefill_gather_launch(kh : KernelHandle, src : UInt64, dst : UInt64,
                            dim : Int, toks : Array[Int], stream : UInt64)
  -> Result[Unit, TransportError] {
  let cnt = toks.length()
  if cnt <= 0 { return Ok(()) }
  let p = FixedArray::make(35, 0UL)
  p[0] = src
  p[1] = dst
  p[2] = dim.to_uint64()
  for i in 0..<cnt {
    if i < 32 { p[3 + i] = toks[i].to_uint64() }
  }
  launch2(kh, p, grid_for(dim, 256), cnt.reinterpret_as_uint(), 256U, stream)
}

fn g4_prefill_scatter_launch(kh : KernelHandle, y : UInt64, acc : UInt64,
                             dim : Int, toks : Array[Int],
                             ws : Array[Float], firsts : Array[Bool],
                             stream : UInt64) -> Result[Unit, TransportError] {
  let cnt = toks.length()
  if cnt <= 0 { return Ok(()) }
  let p = FixedArray::make(99, 0UL)
  p[0] = y
  p[1] = acc
  p[2] = dim.to_uint64()
  for i in 0..<cnt {
    if i < 32 {
      p[3 + i] = toks[i].to_uint64()
      p[35 + i] = f32p(ws[i])
      p[67 + i] = if firsts[i] { 1UL } else { 0UL }
    }
  }
  launch2(kh, p, grid_for(dim, 256), cnt.reinterpret_as_uint(), 256U, stream)
}

fn g4_prefill_layer_dev(f : G4TargetDev, bufs : G4PrefillBufs,
                        lw : G4LayerDev, h_in : UInt64, h_out : UInt64,
                        base_pos : Int, n_tok : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  let km = f.kn.km
  let dim = f.dim
  let ff = f.ff
  let fe = f.fe
  let eps = f.eps
  let block = 256
  let n_dim = n_tok * dim
  let n_tok_u = n_tok.reinterpret_as_uint()
  let hd = lw.hd
  let nh = lw.n_head
  let nkv = lw.n_kv
  let qd = lw.q_dim
  let kvd = lw.kv_dim
  let half = lw.half

  // 1) Batched attention projections/norms/rope/KV write; per-token causal
  //    attention reads only positions <= base_pos+t.
  let r0 = launch(km.rms, [h_in, lw.attn_norm, bufs.sx, dim.to_uint64(),
                              f32p(eps)], n_tok_u, 32U, stream)
  guard r0 is Ok(_) else { return Err(Unsupported("g4 prefill attn norm failed")) }
  match g4_linear_batch_dev(f, lw.q_t, lw.attn_q, bufs.sx, bufs.q,
                             qd, dim, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  match g4_linear_batch_dev(f, lw.k_t, lw.attn_k, bufs.sx, bufs.k,
                             kvd, dim, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let kv_t = if lw.attn_v == 0UL { lw.k_t } else { lw.v_t }
  let kv_w = if lw.attn_v == 0UL { lw.attn_k } else { lw.attn_v }
  match g4_linear_batch_dev(f, kv_t, kv_w, bufs.sx, bufs.v,
                             kvd, dim, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let nq = launch(km.rms, [bufs.q, lw.attn_q_norm, bufs.q, hd.to_uint64(),
                              f32p(eps)],
                    (n_tok * nh).reinterpret_as_uint(), 32U, stream)
  guard nq is Ok(_) else { return Err(Unsupported("g4 prefill q norm failed")) }
  let nk = launch(km.rms, [bufs.k, lw.attn_k_norm, bufs.k, hd.to_uint64(),
                              f32p(eps)],
                    (n_tok * nkv).reinterpret_as_uint(), 32U, stream)
  guard nk is Ok(_) else { return Err(Unsupported("g4 prefill k norm failed")) }
  let nv = launch(km.rms, [bufs.v, f.ones, bufs.v, hd.to_uint64(), f32p(eps)],
                    (n_tok * nkv).reinterpret_as_uint(), 32U, stream)
  guard nv is Ok(_) else { return Err(Unsupported("g4 prefill v norm failed")) }
  let cos_tab = if lw.is_swa { f.cos_swa } else { f.cos_full }
  let sin_tab = if lw.is_swa { f.sin_swa } else { f.sin_full }
  let rq = launch2(f.kn.rope_b, [bufs.q, bufs.q, cos_tab, sin_tab,
                                   base_pos.to_uint64(), hd.to_uint64(),
                                   half.to_uint64(), nh.to_uint64()],
                     nh.reinterpret_as_uint(), n_tok_u,
                     half.reinterpret_as_uint(), stream)
  guard rq is Ok(_) else { return Err(Unsupported("g4 prefill q rope failed")) }
  let rk = launch2(f.kn.rope_b, [bufs.k, bufs.k, cos_tab, sin_tab,
                                   base_pos.to_uint64(), hd.to_uint64(),
                                   half.to_uint64(), nkv.to_uint64()],
                     nkv.reinterpret_as_uint(), n_tok_u,
                     half.reinterpret_as_uint(), stream)
  guard rk is Ok(_) else { return Err(Unsupported("g4 prefill k rope failed")) }
  let group = nh / nkv
  let is_swa_u : UInt64 = if lw.is_swa { 1UL } else { 0UL }
  if f.kv_paged {
    let pg = f.kv_pager.pages[lw.layer]
    let plane = pg.plane_bytes.reinterpret_as_uint64()
    let kw = launch2(f.kn.kvwrite_paged,
      [pg.table_dev, bufs.k, bufs.v, base_pos.to_uint64(),
       pg.table_size.to_uint64(), plane, hd.to_uint64()],
      nkv.reinterpret_as_uint(), n_tok_u, hd.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else {
      return Err(Unsupported("g4 prefill paged kv write failed"))
    }
    let am = launch2(f.kn.attn_paged_f,
      [bufs.q, bufs.aout, pg.table_dev, base_pos.to_uint64(),
       pg.table_size.to_uint64(), hd.to_uint64(), group.to_uint64(),
       nh.to_uint64(), is_swa_u, lw.window.to_uint64(), plane, f32p(1.0)],
      nh.reinterpret_as_uint(), n_tok_u, hd.reinterpret_as_uint(), stream)
    guard am is Ok(_) else {
      return Err(Unsupported("g4 prefill paged flash attention failed"))
    }
  } else {
    let kw = launch2(f.kn.kvwrite_b, [f.kvks[lw.layer], f.kvvs[lw.layer],
                                        bufs.k, bufs.v, base_pos.to_uint64(),
                                        f.kv_cap.to_uint64(), hd.to_uint64()],
                       nkv.reinterpret_as_uint(), n_tok_u,
                       hd.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else { return Err(Unsupported("g4 prefill kv write failed")) }
    let am = launch2(f.kn.attn_flash,
      [bufs.q, f.kvks[lw.layer], f.kvvs[lw.layer], bufs.aout,
       base_pos.to_uint64(), f.kv_cap.to_uint64(), hd.to_uint64(),
       group.to_uint64(), nh.to_uint64(), is_swa_u,
       lw.window.to_uint64(), f32p(1.0)],
      nh.reinterpret_as_uint(), n_tok_u, hd.reinterpret_as_uint(), stream)
    guard am is Ok(_) else {
      return Err(Unsupported("g4 prefill flash attention failed"))
    }
  }
  match g4_linear_batch_dev(f, lw.o_t, lw.attn_o, bufs.aout, bufs.proj,
                             dim, qd, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let pn = launch(km.rms, [bufs.proj, lw.post_attn_norm, bufs.proj,
                              dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
  guard pn is Ok(_) else {
    return Err(Unsupported("g4 prefill post attn norm failed"))
  }
  let ad = launch(km.add, [h_in, bufs.proj, bufs.attn, n_dim.to_uint64()],
                    grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else {
    return Err(Unsupported("g4 prefill attn residual failed"))
  }

  // 2) Shared FFN (batched across the token chunk).
  let sn = launch(km.rms, [bufs.attn, lw.ffn_norm, bufs.sx, dim.to_uint64(),
                              f32p(eps)], n_tok_u, 32U, stream)
  guard sn is Ok(_) else {
    return Err(Unsupported("g4 prefill shared norm failed"))
  }
  match g4_linear_batch_dev(f, lw.gate_t, lw.ffn_gate, bufs.sx, bufs.gate,
                             ff, dim, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  match g4_linear_batch_dev(f, lw.up_t, lw.ffn_up, bufs.sx, bufs.up,
                             ff, dim, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let n_ff = n_tok * ff
  let ga = launch(f.kn.gelu_mul, [bufs.gate, bufs.up, bufs.act,
                                     n_ff.to_uint64()],
                    grid_for(n_ff, block), block.reinterpret_as_uint(), stream)
  guard ga is Ok(_) else {
    return Err(Unsupported("g4 prefill shared gelu_mul failed"))
  }
  match g4_linear_batch_dev(f, lw.down_t, lw.ffn_down, bufs.act, bufs.shared,
                             dim, ff, n_tok, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }

  if lw.is_moe {
    let p1 = launch(km.rms, [bufs.shared, lw.post_ffw_norm_1, bufs.shared,
                                dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard p1 is Ok(_) else {
      return Err(Unsupported("g4 prefill shared post norm failed"))
    }
    let r2 = launch(km.rms, [bufs.attn, lw.pre_ffw_norm_2, bufs.rx,
                                dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard r2 is Ok(_) else {
      return Err(Unsupported("g4 prefill routed norm failed"))
    }
    let r3 = launch(km.rms, [bufs.attn, f.ones, bufs.r_tmp,
                                dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard r3 is Ok(_) else {
      return Err(Unsupported("g4 prefill router norm failed"))
    }
    let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(dim), (0.5 : Float))
    let sc1 = launch(km.scale, [bufs.r_tmp, bufs.r_tmp, n_dim.to_uint64(),
                                   f32p(inv_sqrt)],
                       grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
    guard sc1 is Ok(_) else {
      return Err(Unsupported("g4 prefill router scale failed"))
    }
    let mu1 = launch(f.kn.vec_mul_rows, [bufs.r_tmp, lw.router_scale,
                                            bufs.r_tmp, dim.to_uint64(),
                                            n_tok.to_uint64()],
                       n_tok_u, 32U, stream)
    guard mu1 is Ok(_) else {
      return Err(Unsupported("g4 prefill router mul failed"))
    }
    match g4_linear_batch_dev(f, 0, lw.router, bufs.r_tmp, bufs.logits,
                               f.n_exp, dim, n_tok, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    let router_sync_rc = stream_sync(stream)
    if router_sync_rc != 0 {
      return Err(Unsupported("g4 prefill router sync failed rc=" +
        router_sync_rc.to_string()))
    }
    let groups : Array[Array[(Int, Float)]] = []
    for _ in 0..<f.n_exp {
      let empty : Array[(Int, Float)] = []
      groups.push(empty)
    }
    let all_logits = read_f32_dev(bufs.logits, n_tok * f.n_exp)
    for t in 0..<n_tok {
      let logits = FixedArray::make(f.n_exp, (0.0 : Float))
      for i in 0..<f.n_exp {
        logits[i] = all_logits[t * f.n_exp + i]
      }
      let probs = g4_softmax_host(logits)
      let picked = g4_topk(probs, f.topk)
      let mut sum : Float = 0.0
      for e in picked { sum = sum + probs[e] }
      for e in picked {
        let ds = if e < lw.down_scales.length() {
          lw.down_scales[e]
        } else {
          (1.0 : Float)
        }
        let p = if sum != (0.0 : Float) { probs[e] / sum } else { (0.0 : Float) }
        groups[e].push((t, p * ds))
      }
    }
    plane_reader_reclaim(f.plane)
    for e in 0..<f.n_exp {
      if groups[e].length() > 0 {
        let lp = "L" + lw.layer.to_string() + ".e" + e.to_string()
        plane_prefetch_expert(f.plane, lp + ".gu",
          lw.gate_up_exps.file_off +
          (e * lw.gate_up_exps.slice_bytes).to_int64(),
          lw.gate_up_exps.slice_bytes)
        plane_prefetch_expert(f.plane, lp + ".down",
          lw.down_exps.file_off +
          (e * lw.down_exps.slice_bytes).to_int64(),
          lw.down_exps.slice_bytes)
      }
    }
    let first_tok = FixedArray::make(n_tok, false)
    for e in 0..<f.n_exp {
      let g = groups[e]
      if g.length() == 0 { continue }
      let lp = "L" + lw.layer.to_string() + ".e" + e.to_string()
      let fg = plane_fetch_expert(f.plane, f.path, lp + ".gu",
          lw.gate_up_exps.file_off +
          (e * lw.gate_up_exps.slice_bytes).to_int64(),
          lw.gate_up_exps.slice_bytes, stream)
      let a_gu = match fg {
        Ok(a) => a
        Err(er) => return Err(Unsupported(
          "g4 prefill expert gu fetch failed: " + transport_error_string(er)))
      }
      let fd = plane_fetch_expert(f.plane, f.path, lp + ".down",
          lw.down_exps.file_off +
          (e * lw.down_exps.slice_bytes).to_int64(),
          lw.down_exps.slice_bytes, stream)
      let a_down = match fd {
        Ok(a) => a
        Err(er) => return Err(Unsupported(
          "g4 prefill expert down fetch failed: " + transport_error_string(er)))
      }
      let mut j0 = 0
      while j0 < g.length() {
        let rem = g.length() - j0
        let cnt = if rem > 32 { 32 } else { rem }
        let gtoks : Array[Int] = []
        let gws : Array[Float] = []
        let gflags : Array[Bool] = []
        for j in 0..<cnt {
          let (t, wj) = g[j0 + j]
          gtoks.push(t)
          gws.push(wj)
          let is_first = !first_tok[t]
          gflags.push(is_first)
          if is_first { first_tok[t] = true }
        }
        let gath = g4_prefill_gather_launch(f.kn.gather_rows, bufs.rx,
                                              bufs.e_in, dim, gtoks, stream)
        match gath {
          Ok(_) => ()
          Err(er) => return Err(er)
        }
        match g4_linear_batch_dev(f, lw.gate_up_exps.ggml_type, a_gu,
                                   bufs.e_in, bufs.e_gu, 2 * fe, dim, cnt,
                                   stream) {
          Ok(_) => ()
          Err(er) => return Err(er)
        }
        let ep = launch(f.kn.gelu_rows, [bufs.e_gu, bufs.e_act,
                                           cnt.to_uint64(), fe.to_uint64()],
                          grid_for(cnt * fe, block),
                          block.reinterpret_as_uint(), stream)
        guard ep is Ok(_) else {
          return Err(Unsupported("g4 prefill expert gelu_mul failed " + lp))
        }
        match g4_linear_batch_dev(f, lw.down_exps.ggml_type, a_down,
                                   bufs.e_act, bufs.e_down, dim, fe, cnt,
                                   stream) {
          Ok(_) => ()
          Err(er) => return Err(er)
        }
        let sct = g4_prefill_scatter_launch(f.kn.scatter_acc, bufs.e_down,
                                              bufs.acc, dim, gtoks, gws,
                                              gflags, stream)
        match sct {
          Ok(_) => ()
          Err(er) => return Err(er)
        }
        j0 = j0 + cnt
      }
    }
    let p2 = launch(km.rms, [bufs.acc, lw.post_ffw_norm_2, bufs.r_n,
                                dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard p2 is Ok(_) else {
      return Err(Unsupported("g4 prefill routed post norm failed"))
    }
    let cb1 = launch(km.add, [bufs.shared, bufs.r_n, bufs.combined,
                                 n_dim.to_uint64()],
                       grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
    guard cb1 is Ok(_) else {
      return Err(Unsupported("g4 prefill moe combine failed"))
    }
    let fnorm = launch(km.rms, [bufs.combined, lw.post_ffw_norm, bufs.mixed,
                                   dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard fnorm is Ok(_) else {
      return Err(Unsupported("g4 prefill moe post ffn norm failed"))
    }
    let rad = launch(km.add, [bufs.mixed, bufs.attn, h_out, n_dim.to_uint64()],
                       grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
    guard rad is Ok(_) else {
      return Err(Unsupported("g4 prefill ffn residual add failed"))
    }
  } else {
    let fnorm = launch(km.rms, [bufs.shared, lw.post_ffw_norm, bufs.mixed,
                                   dim.to_uint64(), f32p(eps)], n_tok_u, 32U, stream)
    guard fnorm is Ok(_) else {
      return Err(Unsupported("g4 prefill dense post ffn norm failed"))
    }
    let rad = launch(km.add, [bufs.mixed, bufs.attn, h_out, n_dim.to_uint64()],
                       grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
    guard rad is Ok(_) else {
      return Err(Unsupported("g4 prefill dense residual add failed"))
    }
  }
  if lw.layer_out_scale != (1.0 : Float) {
    let os = launch(km.scale, [h_out, h_out, n_dim.to_uint64(),
                                  f32p(lw.layer_out_scale)],
                      grid_for(n_dim, block), block.reinterpret_as_uint(), stream)
    guard os is Ok(_) else {
      return Err(Unsupported("g4 prefill layer output scale failed"))
    }
  }
  Ok(())
}

///| Batch prompt prefill: token-major batch GEMV/norm/rope/kv over chunks of
///| up to 512 tokens. Prompt KV is appended starting at position 0; the final
///| token hidden is copied into f.hA for the LM head / decode continuation.
pub fn g4_target_gpu_prefill(f : G4TargetDev, prompt : Array[Int])
  -> Result[Unit, TransportError] {
  let n_prompt = prompt.length()
  if n_prompt <= 0 { return Ok(()) }
  if n_prompt > f.kv_cap {
    return Err(Unsupported("g4 prefill exceeds kv_cap"))
  }
  for tok in prompt {
    if tok < 0 || tok >= f.vocab {
      return Err(Unsupported("g4 token id out of range"))
    }
  }
  let stream = f.stream
  let chunk_cap = if f.kv_paged {
    if n_prompt < G4_KV_PAGED_CHUNK { n_prompt } else { G4_KV_PAGED_CHUNK }
  } else if n_prompt < 512 { n_prompt } else { 512 }
  let total = chunk_cap * f.dim
  let h0 = match g4_alloc_f32(total, f.scratch_devs) { Ok(v)=>v; Err(e)=>return Err(e) }
  let h1 = match g4_alloc_f32(total, f.scratch_devs) { Ok(v)=>v; Err(e)=>return Err(e) }
  let bufs = match g4_prefill_bufs_alloc(f, chunk_cap) {
    Ok(b) => b
    Err(e) => return Err(e)
  }
  let mut base = 0
  while base < n_prompt {
    let n = if n_prompt - base < chunk_cap { n_prompt - base } else { chunk_cap }
    if f.kv_paged {
      match g4_kv_pager_ensure(f, base + n) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
    }
    match g4_embed_batch_upload(f.m, f.path, prompt, base, n, h0,
                                  f.dim, f.embed_scale, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    let mut cur = h0
    let mut other = h1
    for li in 0..<f.n_layers {
      match g4_prefill_layer_dev(f, bufs, f.layers[li], cur, other,
                                   base, n, stream) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      let tmp = cur
      cur = other
      other = tmp
    }
    if base + n >= n_prompt {
      if d2d_async(f.hA, ptr_off(cur, (n - 1) * f.dim),
                   (f.dim * 4).to_int64(), stream) != 0 {
        return Err(Unsupported("g4 prefill final hidden copy failed"))
      }
    }
    base = base + n
  }
  Ok(())
}
