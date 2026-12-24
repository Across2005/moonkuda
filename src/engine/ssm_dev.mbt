///| Device-side SSM step composition (P1-5).
///|
///| One recurrent-layer step for a single token, entirely on the device:
///|   rmsnorm -> fused qkvz GEMV (Q8_0 raw weights) -> causal conv + silu
///|   (ring updated in place) -> q/k l2norm per key-head segment -> fused
///|   beta/alpha GEMV (Q8_0) -> gate scalars (beta, decay) -> gated delta
///|   rule step on the resident delta state -> per-head gated RMS norm ->
///|   ssm_out GEMV (Q8_0) -> residual add.
///| 10 kernel launches per layer per token; no tensor crosses back to the
///| host inside the step; the conv ring and delta state live in the
///| DeviceStates buffers from P1-3 and are advanced in place.

///| Loaded kernel handles for the SSM step.
pub struct SsmKernels {
  rms : KernelHandle
  conv : KernelHandle
  l2norm : KernelHandle
  gate : KernelHandle
  delta : KernelHandle
  gnorm : KernelHandle
  fq8 : KernelHandle
  add : KernelHandle
}

///| Load every SSM kernel. Fails loudly on the first failure.
pub fn load_ssm_kernels() -> Result[SsmKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
      }
      let conv = match load_kernel(PTX_SSM_CONV_STEP, "ssm_conv_step") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: ssm_conv_step"))
      }
      let l2norm = match load_kernel(PTX_SSM_L2NORM_SEG, "ssm_l2norm_seg") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: ssm_l2norm_seg"))
      }
      let gate = match load_kernel(PTX_SSM_GATE, "ssm_gate") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: ssm_gate"))
      }
      let delta = match load_kernel(PTX_SSM_DELTA_STEP, "ssm_delta_step") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: ssm_delta_step"))
      }
      let gnorm = match load_kernel(PTX_SSM_GATED_NORM, "ssm_gated_norm") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: ssm_gated_norm"))
      }
      let fq8 = match load_fused_q8() {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: fused q8 gemv"))
      }
      let add = match load_kernel(PTX_VEC_ADD, "vec_add") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_add"))
      }
      Ok({ rms: rms, conv: conv, l2norm: l2norm, gate: gate,
           delta: delta, gnorm: gnorm, fq8: fq8, add: add })
    }
  }
}

///| The weights of one recurrent layer, resident on the device.
///| F32 tensors (conv1d / a / dt.bias / norm) hold their raw F32 bytes;
///| Q8_0 tensors (qkv_gate / beta_alpha / out) hold raw quantized bytes
///| that the fused GEMV dequantizes on the fly.
pub struct SsmWeightsDev {
  attn_norm : UInt64
  qkv_gate : UInt64
  beta_alpha : UInt64
  conv1d : UInt64
  ssm_a : UInt64
  dt_bias : UInt64
  ssm_norm : UInt64
  ssm_out : UInt64
}

///| Build the SSM weights from the residency table (P1-2 upload).
///| Returns None when any of the eight tensors is not resident.
pub fn ssm_weights_from_resident(w : ResidentWeights, layer : Int) -> SsmWeightsDev? {
  let g = fn(name : String) -> UInt64? {
    match resident_get(w, name) {
      Some(t) => Some(t.dev)
      None => None
    }
  }
  let pre = "blk." + layer.to_string() + "."
  let an = g(pre + "attn_norm.weight")
  let qg = g(pre + "attn_qkv_gate.weight")
  let ba = g(pre + "ssm_beta_alpha.weight")
  let cv = g(pre + "ssm_conv1d.weight")
  let sa = g(pre + "ssm_a")
  let dt = g(pre + "ssm_dt.bias")
  let sn = g(pre + "ssm_norm.weight")
  let so = g(pre + "ssm_out.weight")
  match (an, qg, ba, cv, sa, dt, sn, so) {
    (Some(an), Some(qg), Some(ba), Some(cv), Some(sa), Some(dt), Some(sn), Some(so)) =>
      Some(ssm_weights_new(an, qg, ba, cv, sa, dt, sn, so))
    _ => None
  }
}

///| Explicit constructor: external packages cannot build the struct literal.
pub fn ssm_weights_new(attn_norm : UInt64, qkv_gate : UInt64, beta_alpha : UInt64,
                         conv1d : UInt64, ssm_a : UInt64, dt_bias : UInt64,
                         ssm_norm : UInt64, ssm_out : UInt64) -> SsmWeightsDev {
  { attn_norm: attn_norm, qkv_gate: qkv_gate, beta_alpha: beta_alpha,
    conv1d: conv1d, ssm_a: ssm_a, dt_bias: dt_bias, ssm_norm: ssm_norm,
    ssm_out: ssm_out }
}

///| Temporary device buffers for one SSM step.
pub struct SsmScratch {
  x : UInt64
  qkvz : UInt64
  conv_out : UInt64
  q : UInt64
  k : UInt64
  ba : UInt64
  beta : UInt64
  decay : UInt64
  out : UInt64
  out_pre : UInt64
  proj : UInt64
  y : UInt64
  ///| All scratch allocated bytes.
  bytes : Int
}

///| Allocate the scratch buffers for one SSM step.
///| dim = hidden size, conv_dim = 2*group*state + dt_rank*state,
///| inner = SSM inner size, hk = key groups, hv = value heads,
///| ss = state size.
pub fn ssm_scratch_alloc(dim : Int, conv_dim : Int, inner : Int,
                           hk : Int, hv : Int, ss : Int)
                           -> Result[SsmScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("ssm scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let x = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let qkvz = match alloc(conv_dim + inner) { Ok(v) => v; Err(e) => return Err(e) }
      let conv_out = match alloc(conv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let q = match alloc(hk * ss) { Ok(v) => v; Err(e) => return Err(e) }
      let k = match alloc(hk * ss) { Ok(v) => v; Err(e) => return Err(e) }
      let ba = match alloc(2 * hv) { Ok(v) => v; Err(e) => return Err(e) }
      let beta = match alloc(hv) { Ok(v) => v; Err(e) => return Err(e) }
      let decay = match alloc(hv) { Ok(v) => v; Err(e) => return Err(e) }
      let out = match alloc(inner) { Ok(v) => v; Err(e) => return Err(e) }
      let out_pre = match alloc(inner) { Ok(v) => v; Err(e) => return Err(e) }
      let proj = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let y = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ x: x, qkvz: qkvz, conv_out: conv_out, q: q, k: k, ba: ba,
           beta: beta, decay: decay, out: out, out_pre: out_pre, proj: proj, y: y,
           bytes: bytes })
    }
  }
}

///| Free the scratch buffers.
pub fn ssm_scratch_free(s : SsmScratch) -> Unit {
  ignore(dev_free(s.x)); ignore(dev_free(s.qkvz)); ignore(dev_free(s.conv_out))
  ignore(dev_free(s.q)); ignore(dev_free(s.k)); ignore(dev_free(s.ba))
  ignore(dev_free(s.beta)); ignore(dev_free(s.decay)); ignore(dev_free(s.out))
  ignore(dev_free(s.out_pre))
  ignore(dev_free(s.proj)); ignore(dev_free(s.y))
}

///| One recurrent-layer step for a single token, entirely on the device.
///| `hidden_dev` holds the input hidden state (dim F32), unmodified;
///| the output lands in `s.y`. `ring_dev`/`delta_dev` are the P1-3 state
///| buffers of this layer and are advanced in place; `pos` is the ring
///| position counter (host-owned control value, starting at 0).
pub fn ssm_step_dev(kn : SsmKernels, w : SsmWeightsDev, s : SsmScratch,
                      hidden_dev : UInt64, ring_dev : UInt64, delta_dev : UInt64,
                      dim : Int, conv_dim : Int, inner : Int,
                      hk : Int, hv : Int, ss : Int, kernel : Int,
                      pos : Int, eps : Float, stream : UInt64)
                      -> Result[Unit, TransportError] {
  let block = 256
  // 1. input rmsnorm (rows=1)
  let r1 = launch(kn.rms, [hidden_dev, w.attn_norm, s.x,
                             dim.to_uint64(), f32_param(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return r1 }
  // 2. fused qkvz gemv: attn_qkv_gate [dim, conv_dim + inner]
  let g1 = launch_fused_gemv(kn.fq8, w.qkv_gate, s.x, s.qkvz,
                               conv_dim + inner, dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("qkvz gemv failed")) }
  // 3. causal conv + silu, ring updated in place at slot pos
  let c1 = launch(kn.conv, [ring_dev, w.conv1d, s.qkvz, s.conv_out,
                              pos.to_uint64(), conv_dim.to_uint64(),
                              kernel.to_uint64()],
                    grid_for(conv_dim, 128), 128U, stream)
  guard c1 is Ok(_) else { return Err(Unsupported("conv step failed")) }
  // 4. l2norm q segments [0, hk*ss) and k segments [hk*ss, 2*hk*ss)
  let lq = launch(kn.l2norm, [s.conv_out, s.q, ss.to_uint64(), f32_param(eps)],
                    hk.reinterpret_as_uint(), 32U, stream)
  let lk = launch(kn.l2norm, [ptr_off(s.conv_out, hk * ss), s.k,
                                ss.to_uint64(), f32_param(eps)],
                    hk.reinterpret_as_uint(), 32U, stream)
  guard lq is Ok(_) && lk is Ok(_) else { return Err(Unsupported("l2norm failed")) }
  // 5. fused beta/alpha gemv [dim, 2*hv]
  let g2 = launch_fused_gemv(kn.fq8, w.beta_alpha, s.x, s.ba, 2 * hv, dim, stream)
  guard g2 is Ok(_) else { return Err(Unsupported("beta alpha gemv failed")) }
  // 6. gate scalars: beta = sigmoid(ba[i]), decay = exp(softplus(ba[hv+i]+dt)*a)
  let gt = launch(kn.gate, [s.ba, w.dt_bias, w.ssm_a, s.beta, s.decay,
                              hv.to_uint64()],
                    1U, 32U, stream)
  guard gt is Ok(_) else { return Err(Unsupported("gate failed")) }
  // 7. gated delta rule on the resident state; v = conv_out[2*hk*ss, ...)
  let scale : Float = (1.0 : Float) / @math.powf(Float::from_int(ss), (0.5 : Float))
  let ds = launch(kn.delta, [delta_dev, s.q, s.k,
                               ptr_off(s.conv_out, 2 * hk * ss), s.beta, s.decay,
                               s.out_pre, ss.to_uint64(), hk.to_uint64(),
                               f32_param(scale)],
                    hv.reinterpret_as_uint(), ss.reinterpret_as_uint(), stream)
  guard ds is Ok(_) else { return Err(Unsupported("delta step failed")) }
  // 8. per-head gated rms norm with z = qkvz[conv_dim, ...)
  let gn = launch(kn.gnorm, [s.out_pre, ptr_off(s.qkvz, conv_dim), w.ssm_norm,
                               s.out, ss.to_uint64(), f32_param(eps)],
                    hv.reinterpret_as_uint(), 32U, stream)
  guard gn is Ok(_) else { return Err(Unsupported("gated norm failed")) }
  // 9. ssm_out gemv [inner, dim]
  let g3 = launch_fused_gemv(kn.fq8, w.ssm_out, s.out, s.proj, dim, inner, stream)
  guard g3 is Ok(_) else { return Err(Unsupported("ssm out gemv failed")) }
  // 10. residual add
  let ad = launch(kn.add, [hidden_dev, s.proj, s.y, dim.to_uint64()],
                    grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("residual add failed")) }
  Ok(())
}
