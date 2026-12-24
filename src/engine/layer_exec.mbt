///| Unified device layer execution (P1-7).
///|
///| One decoder layer of the qwen35 architecture, entirely on the device:
///|   {attention | SSM} -> residual sum -> post_attention_norm -> SwiGLU
///|   FFN -> residual sum.
///| The attention half is the P1-4 layer (writes the residual sum into its
///| scratch), the SSM half is the P1-5 step (same contract), and the FFN half
///| is composed here from kernels that are already proven: rmsnorm_rows, the
///| fused Q8_0 GEMV, sigmoid, vec_mul and vec_add.
///|
///| The host reference for this structure is src/stack.mbt (fused interleaved
///| q/gate projection, sigmoid output gate, post_attention_norm applied to
///| the residual sum, SwiGLU FFN) plus src/ssm.mbt for the recurrent layers.

///| Loaded kernels for the FFN half of a layer.
pub struct FfnKernels {
  rms : KernelHandle
  fq8 : KernelHandle
  sigmoid : KernelHandle
  mul : KernelHandle
  add : KernelHandle
}

///| Load the FFN kernels. Fails loudly on the first failure.
pub fn load_ffn_kernels() -> Result[FfnKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
      }
      let fq8 = match load_fused_q8() {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: fused q8 gemv"))
      }
      let sigmoid = match load_kernel(PTX_SIGMOID, "sigmoid_k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: sigmoid_k"))
      }
      let mul = match load_kernel(PTX_VEC_MUL, "vec_mul") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_mul"))
      }
      let add = match load_kernel(PTX_VEC_ADD, "vec_add") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_add"))
      }
      Ok({ rms: rms, fq8: fq8, sigmoid: sigmoid, mul: mul, add: add })
    }
  }
}

///| The FFN weights of one layer, resident on the device.
pub struct FfnWeightsDev {
  ///| post_attention_norm.weight raw F32 bytes (dim).
  post_norm : UInt64
  ///| ffn_gate.weight raw Q8_0 bytes ([dim, ffn]).
  gate : UInt64
  ///| ffn_up.weight raw Q8_0 bytes ([dim, ffn]).
  up : UInt64
  ///| ffn_down.weight raw Q8_0 bytes ([ffn, dim]).
  down : UInt64
}

///| Explicit constructor: external packages cannot build the struct literal.
pub fn ffn_weights_new(post_norm : UInt64, gate : UInt64, up : UInt64,
                         down : UInt64) -> FfnWeightsDev {
  { post_norm: post_norm, gate: gate, up: up, down: down }
}

///| Scratch buffers for the FFN half of one layer.
pub struct FfnScratch {
  hn : UInt64
  g : UInt64
  u : UInt64
  sg : UInt64
  ///| SwiGLU output (sigmoid(g) * u), kept apart from the raw gate so
  ///| that a mismatch can be attributed to a stage.
  silu : UInt64
  fo : UInt64
  out : UInt64
  ///| All scratch allocated bytes.
  bytes : Int
}

///| Allocate the FFN scratch buffers.
pub fn ffn_scratch_alloc(dim : Int, ffn : Int) -> Result[FfnScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("ffn scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let hn = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let g = match alloc(ffn) { Ok(v) => v; Err(e) => return Err(e) }
      let u = match alloc(ffn) { Ok(v) => v; Err(e) => return Err(e) }
      let sg = match alloc(ffn) { Ok(v) => v; Err(e) => return Err(e) }
      let silu = match alloc(ffn) { Ok(v) => v; Err(e) => return Err(e) }
      let fo = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ hn: hn, g: g, u: u, sg: sg, silu: silu, fo: fo, out: out, bytes: bytes })
    }
  }
}

///| Free the FFN scratch buffers.
pub fn ffn_scratch_free(s : FfnScratch) -> Unit {
  ignore(dev_free(s.hn)); ignore(dev_free(s.g)); ignore(dev_free(s.u))
  ignore(dev_free(s.sg)); ignore(dev_free(s.silu)); ignore(dev_free(s.fo))
  ignore(dev_free(s.out))
}

///| The FFN half of one layer: res is the residual sum produced by the
///| attention or SSM half; the result (res + ffn_out) lands in s.out.
pub fn ffn_dev(kn : FfnKernels, w : FfnWeightsDev, s : FfnScratch,
               res : UInt64, dim : Int, ffn : Int, eps : Float,
               stream : UInt64) -> Result[Unit, TransportError] {
  let block = 256
  // 1. post-attention norm on the residual sum
  let r1 = launch(kn.rms, [res, w.post_norm, s.hn, dim.to_uint64(),
                            f32_param(eps)],
                   1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("ffn norm failed")) }
  // 2. gate and up projections
  let g1 = launch_fused_gemv(kn.fq8, w.gate, s.hn, s.g, ffn, dim, stream)
  let g2 = launch_fused_gemv(kn.fq8, w.up, s.hn, s.u, ffn, dim, stream)
  guard g1 is Ok(_) && g2 is Ok(_) else {
    return Err(Unsupported("ffn gate/up gemv failed"))
  }
  // 3. SwiGLU: silu(gate) = gate * sigmoid(gate), then silu * up.
  //    The host reference is g[i] * sigmoid(g[i]) * u[i] (src/stack.mbt),
  //    so the gate factor must be applied as well.
  let sg = launch(kn.sigmoid, [s.g, s.sg, ffn.to_uint64()],
                   grid_for(ffn, block), block.reinterpret_as_uint(), stream)
  guard sg is Ok(_) else { return Err(Unsupported("ffn sigmoid failed")) }
  let ml = launch(kn.mul, [s.g, s.sg, s.silu, ffn.to_uint64()],
                   grid_for(ffn, block), block.reinterpret_as_uint(), stream)
  guard ml is Ok(_) else { return Err(Unsupported("ffn silu failed")) }
  let ml2 = launch(kn.mul, [s.silu, s.u, s.sg, ffn.to_uint64()],
                    grid_for(ffn, block), block.reinterpret_as_uint(), stream)
  guard ml2 is Ok(_) else { return Err(Unsupported("ffn swiglu failed")) }
  // 4. down projection and the second residual sum
  let g3 = launch_fused_gemv(kn.fq8, w.down, s.sg, s.fo, dim, ffn, stream)
  guard g3 is Ok(_) else { return Err(Unsupported("ffn down gemv failed")) }
  let ad = launch(kn.add, [res, s.fo, s.out, dim.to_uint64()],
                   grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("ffn residual add failed")) }
  Ok(())
}

///| Layer kind: 0 = full attention, 1 = recurrent (SSM).
pub const LAYER_FULL_ATTENTION : Int = 0
pub const LAYER_RECURRENT : Int = 1

///| The device-resident weights of one decoder layer. Tensors that the layer
///| kind does not use stay zero.
pub struct LayerWeightsDev {
  kind : Int
  ///| The layer id (block index) these weights belong to.
  layer_id : Int
  attn_norm : UInt64
  attn_q : UInt64
  attn_k : UInt64
  attn_v : UInt64
  attn_output : UInt64
  q_norm : UInt64
  k_norm : UInt64
  qkv_gate : UInt64
  beta_alpha : UInt64
  conv1d : UInt64
  ssm_a : UInt64
  dt_bias : UInt64
  ssm_norm : UInt64
  ssm_out : UInt64
  ffn : FfnWeightsDev
}

///| Find the first resident tensor among the role candidates.
fn pick_resident(res : ResidentWeights, names : Array[String]) -> UInt64? {
  for n in names {
    match resident_get(res, n) {
      Some(t) => return Some(t.dev)
      None => ()
    }
  }
  None
}

///| Build one layer's weights from the residency table (P1-2 upload).
///| Returns None when a tensor of this layer is missing or when the model
///| uses a split variant that this engine does not implement (the fused
///| attn_qkv_gate and ssm_beta_alpha forms are the ones implemented).
pub fn layer_weights_build(res : ResidentWeights, a : ArchSpec, layer : Int)
                            -> LayerWeightsDev? {
  if layer < 0 || layer >= arch_layer_count(a) { return None }
  let lid = a.layer_ids[layer]
  let kind = match a.layers[layer] {
    FullAttention => LAYER_FULL_ATTENTION
    Recurrent => LAYER_RECURRENT
  }
  let attn_norm = match pick_resident(res, role_candidates(AttnNorm, lid)) {
    Some(x) => x; None => return None
  }
  let post_norm = match pick_resident(res, role_candidates(PostAttnNorm, lid)) {
    Some(x) => x; None => return None
  }
  let ffn_gate = match pick_resident(res, role_candidates(FfnGate, lid)) {
    Some(x) => x; None => return None
  }
  let ffn_up = match pick_resident(res, role_candidates(FfnUp, lid)) {
    Some(x) => x; None => return None
  }
  let ffn_down = match pick_resident(res, role_candidates(FfnDown, lid)) {
    Some(x) => x; None => return None
  }
  let ffn = ffn_weights_new(post_norm, ffn_gate, ffn_up, ffn_down)
  let mut w = layer_weights_new(lid, kind, attn_norm, 0UL, 0UL, 0UL, 0UL, 0UL,
                                 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, ffn)
  match kind {
    LAYER_FULL_ATTENTION => {
      let q = match pick_resident(res, role_candidates(AttnQ, lid)) {
        Some(x) => x; None => return None
      }
      let k = match pick_resident(res, role_candidates(AttnK, lid)) {
        Some(x) => x; None => return None
      }
      let v = match pick_resident(res, role_candidates(AttnV, lid)) {
        Some(x) => x; None => return None
      }
      let o = match pick_resident(res, role_candidates(AttnOutput, lid)) {
        Some(x) => x; None => return None
      }
      let qn = match pick_resident(res, role_candidates(AttnQNorm, lid)) {
        Some(x) => x; None => return None
      }
      let kn = match pick_resident(res, role_candidates(AttnKNorm, lid)) {
        Some(x) => x; None => return None
      }
      w = layer_weights_new(lid, kind, attn_norm, q, k, v, o, qn, kn,
                            0UL, 0UL, 0UL, 0UL, 0UL, 0UL, 0UL, ffn)
    }
    LAYER_RECURRENT => {
      // the fused forms only: attn_qkv_gate and ssm_beta_alpha
      let qg = match pick_resident(res, role_candidates(AttnQkvGate, lid)) {
        Some(x) => x; None => return None
      }
      let ba = match pick_resident(res, role_candidates(SsmBetaAlpha, lid)) {
        Some(x) => x; None => return None
      }
      let cv = match pick_resident(res, role_candidates(SsmConv1d, lid)) {
        Some(x) => x; None => return None
      }
      let sa = match pick_resident(res, role_candidates(SsmA, lid)) {
        Some(x) => x; None => return None
      }
      let dt = match pick_resident(res, role_candidates(SsmDtBias, lid)) {
        Some(x) => x; None => return None
      }
      let sn = match pick_resident(res, role_candidates(SsmNorm, lid)) {
        Some(x) => x; None => return None
      }
      let so = match pick_resident(res, role_candidates(SsmOut, lid)) {
        Some(x) => x; None => return None
      }
      w = layer_weights_new(lid, kind, attn_norm, 0UL, 0UL, 0UL, 0UL, 0UL,
                            0UL, qg, ba, cv, sa, dt, sn, so, ffn)
    }
    _ => return None
  }
  Some(w)
}

///| Explicit constructor: external packages cannot build the struct literal.
pub fn layer_weights_new(layer_id : Int, kind : Int, attn_norm : UInt64, attn_q : UInt64,
                          attn_k : UInt64, attn_v : UInt64,
                          attn_output : UInt64, q_norm : UInt64,
                          k_norm : UInt64, qkv_gate : UInt64,
                          beta_alpha : UInt64, conv1d : UInt64,
                          ssm_a : UInt64, dt_bias : UInt64,
                          ssm_norm : UInt64, ssm_out : UInt64,
                          ffn : FfnWeightsDev) -> LayerWeightsDev {
  { kind: kind, layer_id: layer_id, attn_norm: attn_norm, attn_q: attn_q, attn_k: attn_k,
    attn_v: attn_v, attn_output: attn_output, q_norm: q_norm,
    k_norm: k_norm, qkv_gate: qkv_gate, beta_alpha: beta_alpha,
    conv1d: conv1d, ssm_a: ssm_a, dt_bias: dt_bias, ssm_norm: ssm_norm,
    ssm_out: ssm_out, ffn: ffn }
}

///| Every kernel the layer stack needs.
pub struct LayerKernels {
  attn : AttnKernels
  ssm : SsmKernels
  ffn : FfnKernels
  embed : KernelHandle
}

///| Load every layer kernel. Fails loudly on the first failure.
pub fn load_layer_kernels() -> Result[LayerKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let attn = match load_attn_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      let ssm = match load_ssm_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      let ffn = match load_ffn_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      let embed = match load_kernel(PTX_EMBED_Q8_0_ROW, "embed_q8_0_row") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: embed_q8_0_row"))
      }
      Ok({ attn: attn, ssm: ssm, ffn: ffn, embed: embed })
    }
  }
}

///| Scratch buffers for one layer stack (reused by every layer).
pub struct LayerScratch {
  attn : AttnScratch
  ssm : SsmScratch
  ffn : FfnScratch
  ///| Embedding output buffer (dim).
  embed_out : UInt64
  ///| All scratch allocated bytes.
  bytes : Int
}

///| Allocate the layer scratch buffers.
pub fn layer_scratch_alloc(dim : Int, q_dim : Int, kv_dim : Int, conv_dim : Int,
                            inner : Int, hk : Int, hv : Int, ss : Int,
                            seq : Int, n_heads : Int, tab_pos : Int)
                            -> Result[LayerScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let attn = match attn_scratch_alloc(dim, q_dim, kv_dim, seq, n_heads, tab_pos) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let ssm = match ssm_scratch_alloc(dim, conv_dim, inner, hk, hv, ss) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let ffn = match ffn_scratch_alloc(dim, 3584) { Ok(x) => x; Err(e) => return Err(e) }
      let out = FixedArray::make(1, 0UL)
      if dev_alloc((dim.to_int64() * 4L), out) != 0 {
        return Err(Unsupported("layer scratch alloc failed"))
      }
      Ok({ attn: attn, ssm: ssm, ffn: ffn, embed_out: out[0],
           bytes: attn.bytes + ssm.bytes + ffn.bytes + dim * 4 })
    }
  }
}

///| Free the layer scratch buffers.
pub fn layer_scratch_free(s : LayerScratch) -> Unit {
  attn_scratch_free(s.attn)
  ssm_scratch_free(s.ssm)
  ffn_scratch_free(s.ffn)
  ignore(dev_free(s.embed_out))
}

///| Write one token embedding into the device buffer (Q8_0 row dequant).
pub fn embed_dev(kn : LayerKernels, emb_dev : UInt64, out : UInt64,
                  tok : Int, dim : Int) -> Result[Unit, TransportError] {
  // row stride: (dim / 32) * 34 bytes per Q8_0 row
  let stride = (dim / 32) * 34
  let row = (tok * stride).to_uint64()
  let r = launch(kn.embed, [emb_dev, out, row], 1U, 32U, 0UL)
  guard r is Ok(_) else { return Err(Unsupported("embed kernel failed")) }
  Ok(())
}

///| Find the slot of a layer id inside a device-state plane.
fn state_slot(ids : Array[Int], lid : Int) -> Int {
  for i in 0..<ids.length() {
    if ids[i] == lid { return i }
  }
  -1
}

///| Run the whole layer stack for one token, entirely on the device.
///|
///| hidden is the input hidden state (dim F32, usually the embedding); the
///| output lands in the FFN scratch (s.ffn.out) and is returned as a pointer.
///| pos is the token position (the KV cache slot and the attention sequence
///| length); ring_pos holds the per-layer convolution ring position of the
///| recurrent layers and is advanced by one for every recurrent layer.
pub fn layer_exec_dev(kn : LayerKernels, lw : Array[LayerWeightsDev],
                       st : DeviceStates, sc : LayerScratch, hidden : UInt64,
                       pos : Int, ring_pos : Array[Int], dim : Int, ffn : Int,
                       n_heads : Int, n_kv : Int, head_dim : Int,
                       eps : Float, stream : UInt64) -> Result[UInt64, TransportError] {
  let mut cur = hidden
  for li in 0..<lw.length() {
    let w = lw[li]
    let lid = layer_id_of(w)
    match w.kind {
      LAYER_FULL_ATTENTION => {
        let slot = state_slot(st.kv_layers, lid)
        if slot < 0 { return Err(Unsupported("kv state slot missing")) }
        let aw = attn_weights_new(w.attn_norm, w.attn_q, w.attn_k, w.attn_v,
                                  w.attn_output, w.q_norm, w.k_norm)
        let seq = pos + 1
        // the KV state of one layer is one buffer: K at offset 0 and V
        // after it, both sized for the whole cache capacity
        let kv_dim = n_kv * head_dim
        let kv_v = st.kv_dev[slot] + (kv_dim * st.kv_capacity * 4).to_uint64()
        let r = attn_forward_dev(kn.attn, aw, sc.attn, cur,
                                 st.kv_dev[slot], kv_v,
                                 dim, n_heads, n_kv, head_dim, seq, pos, eps,
                                 stream)
        guard r is Ok(_) else { return Err(Unsupported("attention layer failed")) }
        let f = ffn_dev(kn.ffn, w.ffn, sc.ffn, sc.attn.y, dim, ffn, eps, stream)
        guard f is Ok(_) else { return Err(Unsupported("ffn failed")) }
        cur = sc.ffn.out
      }
      LAYER_RECURRENT => {
        let cs = state_slot(st.conv_layers, lid)
        let ds = state_slot(st.delta_layers, lid)
        if cs < 0 || ds < 0 { return Err(Unsupported("ssm state slot missing")) }
        let sw = ssm_weights_new(w.attn_norm, w.qkv_gate, w.beta_alpha,
                                 w.conv1d, w.ssm_a, w.dt_bias, w.ssm_norm,
                                 w.ssm_out)
        let rp = ring_pos[li]
        let r = ssm_step_dev(kn.ssm, sw, sc.ssm, cur, st.conv_dev[cs],
                             st.delta_dev[ds], dim, 6144, 2048, 16, 16, 128,
                             4, rp, eps, stream)
        guard r is Ok(_) else { return Err(Unsupported("ssm layer failed")) }
        ring_pos[li] = (rp + 1) % 4
        let f = ffn_dev(kn.ffn, w.ffn, sc.ffn, sc.ssm.y, dim, ffn, eps, stream)
        guard f is Ok(_) else { return Err(Unsupported("ffn failed")) }
        cur = sc.ffn.out
      }
      _ => return Err(Unsupported("unknown layer kind"))
    }
  }
  Ok(cur)
}

///| The layer id a weight set belongs to (stored by the builder).
pub fn layer_id_of(w : LayerWeightsDev) -> Int {
  w.layer_id
}
