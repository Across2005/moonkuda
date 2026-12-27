///| Device-side MoE FFN block (P2-4).
///|
///| One hy-mt3 MoE FFN block, entirely on the device except the top-k
///| selection (which L14 section 1.3 explicitly assigns to the host as
///| control logic):
///|   ffn_norm -> router GEMV (F32) -> sigmoid -> +exp_probs_b (selection
///|   only) -> read back probs+sel (1 KB) -> host top-8 + weight
///|   normalisation -> shared expert (BF16 SiLU-FFN) + 8 routed experts
///|   (Q4_K gate/up, Q6_K down, SiLU-FFN) fetched through the weight plane
///|   in ASCENDING expert id order (upload == compute == accumulate,
///|   single stream, no atomics) -> weighted accumulation -> shared+acc.
///|
///| The router semantics replicate src/hy_v3.mbt hv_route line by line:
///| sigmoid FIRST, the bias feeds ONLY the top-k choice, and the expert
///| weights gather the UNBIASED probs, sum-normalised, times the
///| expert_weights_scale (2.826 for hy-mt3).
///|
///| The output is the MoE FFN block result (ffn_norm included, the layer
///| residual is NOT added here; that belongs to the P2-5 full layer).

///| Loaded kernels for the MoE block (all previously proven; no new GEMV).
pub struct MoEKernels {
  rms : KernelHandle
  gemv_f32 : KernelHandle
  sigmoid : KernelHandle
  add : KernelHandle
  mul : KernelHandle
  scale : KernelHandle
  fq4k : KernelHandle
  fq6k : KernelHandle
  fq3k : KernelHandle
  fbf16 : KernelHandle
  silu_mul : KernelHandle
  scale_add : KernelHandle
}

///| Load every MoE kernel. Fails loudly on the first failure.
pub fn load_moe_kernels() -> Result[MoEKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
      }
      let gemv_f32 = match load_kernel(PTX_GEMV_F32, "gemv_f32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_f32"))
      }
      let sigmoid = match load_kernel(PTX_SIGMOID, "sigmoid_k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: sigmoid_k"))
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
      let fq4k = match load_kernel(ptx_for_fused(Q4K), name_for_fused(Q4K)) {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q4k"))
      }
      let fq6k = match load_kernel(ptx_for_fused(Q6K), name_for_fused(Q6K)) {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q6k"))
      }
      let fq3k = match load_kernel(PTX_GEMV_Q3K, "gemv_q3k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q3k"))
      }
      let fbf16 = match load_kernel(ptx_for_fused(BF16), name_for_fused(BF16)) {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_bf16"))
      }
      let silu_mul = match load_kernel(PTX_SILU_MUL, "silu_mul_k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: silu_mul_k"))
      }
      let scale_add = match load_kernel(PTX_SCALE_ADD, "scale_add_k") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: scale_add_k"))
      }
      Ok({ rms: rms, gemv_f32: gemv_f32, sigmoid: sigmoid, add: add,
           mul: mul, scale: scale, fq4k: fq4k, fq6k: fq6k, fq3k: fq3k,
           fbf16: fbf16, silu_mul: silu_mul, scale_add: scale_add })
    }
  }
}

///| One 3D expert tensor: the slice of expert e is the contiguous byte
///| range at file_off + e * slice_bytes (ggml ne2 is the expert axis).
pub struct MoeExpertTensor {
  file_off : Int64
  slice_bytes : Int
  ///| Byte stride between consecutive experts; equals slice_bytes for
  ///| standard per-family 3D tensors and expert_stride for LCO packed
  ///| expert-major tensors (gate+up+down contiguous per expert).
  stride_bytes : Int
  ggml_type : Int
}

///| Explicit constructor (standard per-family tensor: stride == slice_bytes).
pub fn moe_expert_tensor_new(file_off : Int64, slice_bytes : Int,
                              ggml_type : Int) -> MoeExpertTensor {
  { file_off: file_off, slice_bytes: slice_bytes,
    stride_bytes: slice_bytes, ggml_type: ggml_type }
}

///| Expert-major packed tensor view (LCO/LES layout): each expert's family
///| slice is slice_bytes at file_off + e*stride_bytes.
pub fn moe_expert_tensor_packed(file_off : Int64, slice_bytes : Int,
                                  stride_bytes : Int, ggml_type : Int)
  -> MoeExpertTensor {
  { file_off: file_off, slice_bytes: slice_bytes,
    stride_bytes: stride_bytes, ggml_type: ggml_type }
}

///| File offset of expert e in this tensor view.
pub fn moe_expert_off(t : MoeExpertTensor, e : Int) -> Int64 {
  t.file_off + e.to_int64() * t.stride_bytes.to_int64()
}

///| The MoE block weights of one layer. The F32/BF16 tensors are device
///| resident (Tier 0); the three expert tensors are described by their
///| file location and fetched per expert through the plane.
pub struct MoeWeightsDev {
  ffn_norm : UInt64
  router : UInt64
  bias : UInt64
  sh_gate : UInt64
  sh_up : UInt64
  sh_down : UInt64
  gate_exps : MoeExpertTensor
  up_exps : MoeExpertTensor
  down_exps : MoeExpertTensor
  ///| GGUF path for the plane's file fallback.
  path : String
  ///| Layer id, scopes the expert cache keys (cross-layer same-id experts
  ///| are different weights and must not share a cache entry).
  layer : Int
}

///| Explicit constructor.
pub fn moe_weights_new(ffn_norm : UInt64, router : UInt64, bias : UInt64,
                        sh_gate : UInt64, sh_up : UInt64, sh_down : UInt64,
                        gate_exps : MoeExpertTensor, up_exps : MoeExpertTensor,
                        down_exps : MoeExpertTensor, path : String,
                        layer : Int) -> MoeWeightsDev {
  { ffn_norm: ffn_norm, router: router, bias: bias, sh_gate: sh_gate,
    sh_up: sh_up, sh_down: sh_down, gate_exps: gate_exps, up_exps: up_exps,
    down_exps: down_exps, path: path, layer: layer }
}

///| Scratch buffers of the MoE block.
pub struct MoeScratch {
  xn : UInt64
  logits : UInt64
  probs : UInt64
  sel : UInt64
  sh_gate : UInt64
  sh_up : UInt64
  sh_sig : UInt64
  sh_act : UInt64
  sh_out : UInt64
  e_gate : UInt64
  e_up : UInt64
  e_sig : UInt64
  e_act : UInt64
  e_out : UInt64
  acc : UInt64
  scaled : UInt64
  pred_l1 : UInt64
  pred_l2 : UInt64
  pred_probs : UInt64
  pred_sel : UInt64
  bytes : Int
}

///| Allocate the MoE scratch buffers.
pub fn moe_scratch_alloc(dim : Int, fe : Int, n_exp : Int)
                          -> Result[MoeScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("moe scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let xn = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let logits = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let probs = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let sel = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let sh_gate = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let sh_up = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let sh_sig = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let sh_act = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let sh_out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let e_gate = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let e_up = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let e_sig = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let e_act = match alloc(fe) { Ok(v) => v; Err(e) => return Err(e) }
      let e_out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let acc = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let scaled = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let pred_l1 = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let pred_l2 = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let pred_probs = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      let pred_sel = match alloc(n_exp) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ xn: xn, logits: logits, probs: probs, sel: sel, sh_gate: sh_gate,
           sh_up: sh_up, sh_sig: sh_sig, sh_act: sh_act, sh_out: sh_out,
           e_gate: e_gate, e_up: e_up, e_sig: e_sig, e_act: e_act,
           e_out: e_out, acc: acc, scaled: scaled, pred_l1: pred_l1,
           pred_l2: pred_l2, pred_probs: pred_probs, pred_sel: pred_sel,
           bytes: bytes })
    }
  }
}

///| Free the MoE scratch buffers.
pub fn moe_scratch_free(s : MoeScratch) -> Unit {
  for d in [s.xn, s.logits, s.probs, s.sel, s.sh_gate, s.sh_up, s.sh_sig,
            s.sh_act, s.sh_out, s.e_gate, s.e_up, s.e_sig, s.e_act,
            s.e_out, s.acc, s.scaled, s.pred_l1, s.pred_l2, s.pred_probs,
            s.pred_sel] {
    ignore(dev_free(d))
  }
}

///| The routing decision returned to the caller (for assertions/report).
pub struct MoeRoute {
  ///| Selected expert ids in ASCENDING order (execution order).
  experts : Array[Int]
  ///| Weights aligned with experts.
  weights : Array[Float]
}

///| (device F32 readback unified into engine read_f32_dev — P2-8 slimming)

///| Top-k indices by descending value, stable for ties (same rule as the
///| host hv_topk): insertion sort that moves only on a strict comparison.
fn moe_topk(sel : FixedArray[Float], k : Int) -> Array[Int] {
  let idx : Array[Int] = []
  for i in 0..<sel.length() { idx.push(i) }
  for i in 1..<idx.length() {
    let cur = idx[i]
    let mut j = i - 1
    while j >= 0 && sel[idx[j]] < sel[cur] {
      idx[j + 1] = idx[j]
      j = j - 1
    }
    idx[j + 1] = cur
  }
  let out : Array[Int] = []
  for i in 0..<k { out.push(idx[i]) }
  out
}

///| The MoE FFN block for one token. Returns the routing decision; the
///| block output (shared + weighted experts, no layer residual) lands in
///| out_dev.
pub fn moe_ffn_dev(kn : MoEKernels, p : WeightPlane, w : MoeWeightsDev,
                    s : MoeScratch, x_dev : UInt64, out_dev : UInt64,
                    dim : Int, fe : Int, n_exp : Int, topk : Int,
                    scale : Float, eps : Float, stream : UInt64)
                    -> Result[MoeRoute, TransportError] {
  let block = 256
  // 1. ffn_norm
  let r1 = launch(kn.rms, [x_dev, w.ffn_norm, s.xn, dim.to_uint64(),
                            f32_param(eps)], 1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("moe norm failed")) }
  // 2. router logits (F32 GEMV, m=n_exp, k=dim)
  let r2 = launch(kn.gemv_f32, [w.router, s.xn, s.logits, dim.to_uint64()],
                    n_exp.reinterpret_as_uint(), 32U, stream)
  guard r2 is Ok(_) else { return Err(Unsupported("router gemv failed")) }
  // 3. probs = sigmoid(logits); sel = probs + bias (selection only)
  let r3 = launch(kn.sigmoid, [s.logits, s.probs, n_exp.to_uint64()],
                    grid_for(n_exp, block), block.reinterpret_as_uint(), stream)
  guard r3 is Ok(_) else { return Err(Unsupported("router sigmoid failed")) }
  let r4 = launch(kn.add, [s.probs, w.bias, s.sel, n_exp.to_uint64()],
                    grid_for(n_exp, block), block.reinterpret_as_uint(), stream)
  guard r4 is Ok(_) else { return Err(Unsupported("router bias add failed")) }
  // 4. the only readback: probs + sel (1 KB); host does top-k + weights
  if stream_sync(stream) != 0 { return Err(Unsupported("router sync failed")) }
  let probs = read_f32_dev(s.probs, n_exp)
  let sel = read_f32_dev(s.sel, n_exp)
  let picked = moe_topk(sel, topk)
  let mut sum : Float = 0.0
  for e in picked { sum = sum + probs[e] }
  // execution order: ascending expert id (R3-02), weights follow
  let experts : Array[Int] = []
  let weights : Array[Float] = []
  for e in picked {
    experts.push(e)
    weights.push(probs[e] / sum * scale)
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
  // 4.5 L25-Y: with the routing set fixed, queue all expert slices now
  // (the only enqueue point, Z-7). The background threads fill slots while
  // the shared expert computes; reclaim frees the previous layer's sent
  // slots (the router readback just synced the stream).
  plane_reader_reclaim(p)
  for j in 0..<experts.length() {
    let e = experts[j]
    let lp = "L" + w.layer.to_string() + ".e" + e.to_string()
    plane_prefetch_expert(p, lp + ".gate", moe_expert_off(w.gate_exps, e),
                          w.gate_exps.slice_bytes)
    plane_prefetch_expert(p, lp + ".up", moe_expert_off(w.up_exps, e),
                          w.up_exps.slice_bytes)
    plane_prefetch_expert(p, lp + ".down", moe_expert_off(w.down_exps, e),
                          w.down_exps.slice_bytes)
  }
  // 5. shared expert (BF16 SiLU-FFN, always on)
  let sg1 = launch_fused_gemv(kn.fbf16, w.sh_gate, s.xn, s.sh_gate, fe, dim, stream)
  let sg2 = launch_fused_gemv(kn.fbf16, w.sh_up, s.xn, s.sh_up, fe, dim, stream)
  guard sg1 is Ok(_) && sg2 is Ok(_) else {
    return Err(Unsupported("shared gate/up gemv failed"))
  }
  let ss = launch(kn.sigmoid, [s.sh_gate, s.sh_sig, fe.to_uint64()],
                    grid_for(fe, block), block.reinterpret_as_uint(), stream)
  guard ss is Ok(_) else { return Err(Unsupported("shared sigmoid failed")) }
  let sm1 = launch(kn.mul, [s.sh_gate, s.sh_sig, s.sh_act, fe.to_uint64()],
                     grid_for(fe, block), block.reinterpret_as_uint(), stream)
  let sm2 = launch(kn.mul, [s.sh_act, s.sh_up, s.sh_act, fe.to_uint64()],
                     grid_for(fe, block), block.reinterpret_as_uint(), stream)
  guard sm1 is Ok(_) && sm2 is Ok(_) else {
    return Err(Unsupported("shared silu failed"))
  }
  let sd = launch_fused_gemv(kn.fbf16, w.sh_down, s.sh_act, s.sh_out, dim, fe, stream)
  guard sd is Ok(_) else { return Err(Unsupported("shared down gemv failed")) }
  // 6. routed experts in ascending id order: fetch (upload) -> compute ->
  //    accumulate, single stream, no atomics
  for j in 0..<experts.length() {
    let e = experts[j]
    let wj = weights[j]
    let lp = "L" + w.layer.to_string() + ".e" + e.to_string()
    let key_g = lp + ".gate"
    let key_u = lp + ".up"
    let key_d = lp + ".down"
    let fg = plane_fetch_expert(p, w.path, key_g,
                                 moe_expert_off(w.gate_exps, e),
                                 w.gate_exps.slice_bytes, stream)
    let a_gate = match fg {
      Ok(a) => a
      Err(er) => return Err(Unsupported("expert gate fetch failed: " + transport_error_string(er)))
    }
    let fu = plane_fetch_expert(p, w.path, key_u,
                                 moe_expert_off(w.up_exps, e),
                                 w.up_exps.slice_bytes, stream)
    guard fu is Ok(a_up) else { return Err(Unsupported("expert up fetch failed")) }
    let fd = plane_fetch_expert(p, w.path, key_d,
                                 moe_expert_off(w.down_exps, e),
                                 w.down_exps.slice_bytes, stream)
    guard fd is Ok(a_down) else { return Err(Unsupported("expert down fetch failed")) }
    let eg = launch_fused_gemv(kn.fq4k, a_gate, s.xn, s.e_gate, fe, dim, stream)
    let eu = launch_fused_gemv(kn.fq4k, a_up, s.xn, s.e_up, fe, dim, stream)
    guard eg is Ok(_) && eu is Ok(_) else {
      return Err(Unsupported("expert gate/up gemv failed"))
    }
    let es = launch(kn.sigmoid, [s.e_gate, s.e_sig, fe.to_uint64()],
                      grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard es is Ok(_) else { return Err(Unsupported("expert sigmoid failed")) }
    let em1 = launch(kn.mul, [s.e_gate, s.e_sig, s.e_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    let em2 = launch(kn.mul, [s.e_act, s.e_up, s.e_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard em1 is Ok(_) && em2 is Ok(_) else {
      return Err(Unsupported("expert silu failed"))
    }
    let down_k = if w.down_exps.ggml_type == 12 { kn.fq4k } else { kn.fq6k }
    let ed = launch_fused_gemv(down_k, a_down, s.e_act, s.e_out, dim, fe, stream)
    guard ed is Ok(_) else { return Err(Unsupported("expert down gemv failed")) }
    if j == 0 {
      let sc0 = launch(kn.scale, [s.e_out, s.acc, dim.to_uint64(), f32_param(wj)],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard sc0 is Ok(_) else { return Err(Unsupported("expert scale failed")) }
    } else {
      let scj = launch(kn.scale, [s.e_out, s.scaled, dim.to_uint64(), f32_param(wj)],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard scj is Ok(_) else { return Err(Unsupported("expert scale failed")) }
      let adj = launch(kn.add, [s.acc, s.scaled, s.acc, dim.to_uint64()],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard adj is Ok(_) else { return Err(Unsupported("expert accumulate failed")) }
    }
  }
  // 7. shared + accumulated experts -> out_dev (no layer residual here)
  let fin = launch(kn.add, [s.sh_out, s.acc, out_dev, dim.to_uint64()],
                     grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard fin is Ok(_) else { return Err(Unsupported("moe final add failed")) }
  Ok({ experts: experts, weights: weights })
}
