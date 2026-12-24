///| Device-side full-attention layer forward (Q0-1).
///|
///| Composition of device kernels implementing one full-attention layer of
///| the qwen35 architecture with all data resident on the device:
///|   rmsnorm -> fused q/k/v GEMV (raw quantized weights) -> q/gate split
///|   -> per-head RMS norm -> NeoX rope over the first n_rot dims
///|   -> KV write -> per-head scores/softmax/weighted sum (F32 gemv over the
///|   device KV cache) -> sigmoid gate -> output GEMV -> residual add.
///|
///| The KV cache layout is K [kh][t][d] and V [kh][d][t] (transposed V so
///| the weighted sum is a row-major GEMV). No tensor crosses back to the
///| host inside the layer; the caller reads only the final hidden state.

///| Loaded kernel handles for the attention layer.
pub struct AttnKernels {
  rms : KernelHandle
  sigmoid : KernelHandle
  split : KernelHandle
  softmax : KernelHandle
  rope : KernelHandle
  kvwrite : KernelHandle
  gemv_f32 : KernelHandle
  add : KernelHandle
  mul : KernelHandle
  scale : KernelHandle
}

///| Load every attention kernel. Fails loudly on the first failure.
pub fn load_attn_kernels() -> Result[AttnKernels, TransportError] {
  let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
  }
  let sigmoid = match load_kernel(PTX_SIGMOID, "sigmoid_k") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: sigmoid_k"))
  }
  let split = match load_kernel(PTX_QGATE_SPLIT, "qgate_split") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: qgate_split"))
  }
  let softmax = match load_kernel(PTX_SOFTMAX_ROWS, "softmax_rows") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: softmax_rows"))
  }
  let rope = match load_kernel(PTX_ROPE_HEADS, "rope_heads") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rope_heads"))
  }
  let kvwrite = match load_kernel(PTX_KV_WRITE, "kv_write") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: kv_write"))
  }
  let gemv_f32 = match load_kernel(PTX_GEMV_F32, "gemv_f32") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_f32"))
  }
  let add = match load_kernel(PTX_VEC_ADD, "vec_add") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_add"))
  }
  let mul = match load_kernel(PTX_VEC_MUL, "vec_mul") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_mul"))
  }
  let scale = match load_kernel(PTX_VEC_SCALE, "vec_scale") {
    Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_scale"))
  }
  Ok({ rms: rms, sigmoid: sigmoid, split: split, softmax: softmax,
       rope: rope, kvwrite: kvwrite, gemv_f32: gemv_f32,
       add: add, mul: mul, scale: scale })
}

///| Load the Q8_0 fused GEMV kernel (the query/k/v/output weights of the
///| 0.8B attention layers are all Q8_0).
pub fn load_fused_q8() -> Result[KernelHandle, TransportError] {
  load_kernel(ptx_for_fused(Q8_0), name_for_fused(Q8_0))
}

///| F32 bits of a Float packed into a u64 param slot.
pub fn f32p(v : Float) -> UInt64 {
  v.reinterpret_as_uint().to_uint64()
}

///| Generic launch: grid blocks of `block` threads, scalar params.
pub fn launch(kh : KernelHandle, params : FixedArray[UInt64], grid : UInt,
               block : UInt, stream : UInt64) -> Result[Unit, TransportError] {
  let rc = @ffi.moonku_cu_launch(kh.func, grid, 1U, 1U, block, 1U, 1U, 0U,
                                  stream, params, params.length())
  if rc != 0 { return Err(Unsupported("kernel launch failed rc=" + rc.to_string())) }
  Ok(())
}

///| Grid size for an elementwise kernel with `block` threads.
pub fn grid_for(n : Int, block : Int) -> UInt {
  ((n + block - 1) / block).reinterpret_as_uint()
}

///| F32 bits of a Float packed into a u64 param slot.
fn f32_param(v : Float) -> UInt64 {
  v.reinterpret_as_uint().to_uint64()
}

///| The weights of one full-attention layer, resident on the device as raw
///| quantized bytes (fused GEMV dequantizes on the fly). Constructed by the
///| caller from the residency table (see weights_dev.mbt) before the forward.
pub struct AttnWeightsDev {
  ///| Raw bytes of attn_norm.weight (F32).
  attn_norm : UInt64
  ///| Raw bytes of attn_q.weight [dim, 2*hd*n_heads] (Q8_0).
  attn_q : UInt64
  ///| Raw bytes of attn_k.weight [dim, hd*n_kv] (Q8_0).
  attn_k : UInt64
  ///| Raw bytes of attn_v.weight [dim, hd*n_kv] (Q8_0).
  attn_v : UInt64
  ///| Raw bytes of attn_output.weight [hd*n_heads, dim] (Q8_0).
  attn_output : UInt64
  ///| Raw bytes of attn_q_norm.weight [head_dim] (F32).
  q_norm : UInt64
  ///| Raw bytes of attn_k_norm.weight [head_dim] (F32).
  k_norm : UInt64
}

///| Build the attention weights from the residency table (P1-2 upload).
///| Returns None when any of the seven tensors is not resident.
pub fn attn_weights_from_resident(w : ResidentWeights, layer : Int) -> AttnWeightsDev? {
  let g = fn(name : String) -> UInt64? {
    match resident_get(w, name) {
      Some(t) => Some(t.dev)
      None => None
    }
  }
  let pre = "blk." + layer.to_string() + "."
  let a = g(pre + "attn_norm.weight")
  let q = g(pre + "attn_q.weight")
  let kk = g(pre + "attn_k.weight")
  let v = g(pre + "attn_v.weight")
  let o = g(pre + "attn_output.weight")
  let qn = g(pre + "attn_q_norm.weight")
  let kn = g(pre + "attn_k_norm.weight")
  match (a, q, kk, v, o, qn, kn) {
    (Some(a), Some(q), Some(kk), Some(v), Some(o), Some(qn), Some(kn)) =>
      Some({ attn_norm: a, attn_q: q, attn_k: kk, attn_v: v, attn_output: o,
             q_norm: qn, k_norm: kn })
    _ => None
  }
}

///| Explicit constructor: external packages cannot build the struct literal.
pub fn attn_weights_new(attn_norm : UInt64, attn_q : UInt64, attn_k : UInt64,
                          attn_v : UInt64, attn_output : UInt64,
                          q_norm : UInt64, k_norm : UInt64) -> AttnWeightsDev {
  { attn_norm: attn_norm, attn_q: attn_q, attn_k: attn_k, attn_v: attn_v,
    attn_output: attn_output, q_norm: q_norm, k_norm: k_norm }
}

///| Temporary device buffers for one attention forward.
pub struct AttnScratch {
  x : UInt64
  qf : UInt64
  k : UInt64
  v : UInt64
  q : UInt64
  g : UInt64
  qr : UInt64
  kr : UInt64
  scores : UInt64
  probs : UInt64
  sigmoided : UInt64
  attn : UInt64
  proj : UInt64
  y : UInt64
  cos_tab : UInt64
  sin_tab : UInt64
  ///| cos/sin table rows (positions).
  tab_pos : Int
  ///| All scratch allocated bytes (for the residency report).
  bytes : Int
}

///| Allocate the scratch buffers for one attention forward.
pub fn attn_scratch_alloc(dim : Int, q_dim : Int, kv_dim : Int, seq : Int,
                           n_heads : Int, tab_pos : Int) -> Result[AttnScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let f32b : Int64 = 4L
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * f32b), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let x = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      // the fused q gemv writes 2*head_dim per head (q half + gate half),
      // so this buffer is twice the q_dim size — a q_dim allocation here
      // overflows into the neighbouring buffers and corrupts k/v
      let qf = match alloc(q_dim * 2) { Ok(v) => v; Err(e) => return Err(e) }
      let k = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let v = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let q = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let g = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let qr = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let kr = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      // per-head slices: head h uses [h*seq, (h+1)*seq), so a readback can
      // attribute each head's scores/probs without head-overwriting
      let scores = match alloc(seq * n_heads) { Ok(v) => v; Err(e) => return Err(e) }
      let probs = match alloc(seq * n_heads) { Ok(v) => v; Err(e) => return Err(e) }
      let sigmoided = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let attn = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let proj = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let y = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let cos_tab = match alloc(tab_pos * 32) { Ok(v) => v; Err(e) => return Err(e) }
      let sin_tab = match alloc(tab_pos * 32) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({
        x: x, qf: qf, k: k, v: v, q: q, g: g, qr: qr, kr: kr,
        scores: scores, probs: probs, sigmoided: sigmoided, attn: attn,
        proj: proj, y: y, cos_tab: cos_tab, sin_tab: sin_tab,
        tab_pos: tab_pos, bytes: bytes,
      })
    }
  }
}

///| Free the scratch buffers.
pub fn attn_scratch_free(s : AttnScratch) -> Unit {
  ignore(dev_free(s.x)); ignore(dev_free(s.qf)); ignore(dev_free(s.k))
  ignore(dev_free(s.v)); ignore(dev_free(s.q)); ignore(dev_free(s.g))
  ignore(dev_free(s.qr)); ignore(dev_free(s.kr)); ignore(dev_free(s.scores))
  ignore(dev_free(s.probs)); ignore(dev_free(s.sigmoided))
  ignore(dev_free(s.attn)); ignore(dev_free(s.proj)); ignore(dev_free(s.y))
  ignore(dev_free(s.cos_tab)); ignore(dev_free(s.sin_tab))
}

///| Upload the per-position cos/sin table (standard NeoX angles: the text
///| case of the sectioned rope equals NeoX, pinned by host tests).
///| `base` is the rope frequency base, `n_rot_half` the pair count (32).
pub fn upload_rope_tables(s : AttnScratch, base : Float, n_rot_half : Int,
                            stream : UInt64) -> Result[Unit, TransportError] {
  let scale = @math.powf(base, (-2.0 : Float) / Float::from_int(n_rot_half * 2))
  let cosb = FixedArray::make(s.tab_pos * n_rot_half, (0.0 : Float))
  let sinb = FixedArray::make(s.tab_pos * n_rot_half, (0.0 : Float))
  for pos in 0..<s.tab_pos {
    let mut th = Float::from_int(pos)
    for p in 0..<n_rot_half {
      cosb[pos * n_rot_half + p] = @math.cosf(th)
      sinb[pos * n_rot_half + p] = @math.sinf(th)
      th = th * scale
    }
  }
  let hres = pinned_alloc((s.tab_pos * n_rot_half * 4).to_int64(), 0U,
                            FixedArray::make(1, 0UL))
  // pinned_alloc returns Result[UInt64, _]; use a two-step to keep it simple
  match hres {
    Err(e) => Err(e)
    Ok(host) => {
      if pinned_write_f32(host, cosb, (s.tab_pos * n_rot_half * 4).to_int64()) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("cos table write failed"))
      }
      if pinned_h2d_async(host, s.cos_tab, (s.tab_pos * n_rot_half * 4).to_int64(), stream) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("cos table H2D failed"))
      }
      // the pinned buffer is rewritten with the sin table below, so this copy
      // must complete first (same staging-reuse hazard as the P1-2 upload)
      if stream_sync(stream) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("cos table sync failed"))
      }
      if pinned_write_f32(host, sinb, (s.tab_pos * n_rot_half * 4).to_int64()) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("sin table write failed"))
      }
      if pinned_h2d_async(host, s.sin_tab, (s.tab_pos * n_rot_half * 4).to_int64(), stream) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("sin table H2D failed"))
      }
      if stream_sync(stream) != 0 {
        ignore(pinned_release(host))
        return Err(Unsupported("table sync failed"))
      }
      ignore(pinned_release(host))
      Ok(())
    }
  }
}

///| Write F32 values into a pinned buffer byte-wise.
pub fn pinned_write_f32(host : UInt64, src : FixedArray[Float], bytes : Int64) -> Int {
  let b = FixedArray::make(src.length() * 4, (0 : Byte))
  for i in 0..<src.length() {
    let bits = src[i].reinterpret_as_uint()
    b[i * 4] = (bits & 0xFFU).to_byte()
    b[i * 4 + 1] = ((bits >> 8) & 0xFFU).to_byte()
    b[i * 4 + 2] = ((bits >> 16) & 0xFFU).to_byte()
    b[i * 4 + 3] = ((bits >> 24) & 0xFFU).to_byte()
  }
  @ffi.moonku_cu_host_write(host, b, bytes)
}