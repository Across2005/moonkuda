///| hy-mt3 full decoder layer assembly (P2-5).
///|
///| Full layer = attention half (residual 1: ao = h + attn_proj) followed by
///| the FFN half (residual 2: h_next = ao + ffn_out). The FFN half is the
///| P2-4 MoE block for layers 1..47 and a dense BF16 SiLU-FFN for layer 0.
///| Also provides the BF16 embedding row lookup (token_embd is BF16 for
///| hy-mt3, unlike the Q8_0 0.8B table).

///| BF16 embedding row lookup: dequantize row p_row of a BF16 [dim, vocab]
///| table (ne0 = dim fastest) into dim F32 values. blockDim = 256.
pub const PTX_BF16_EMBED_ROW : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry bf16_embed_row(.param .u64 p_emb,.param .u64 p_out," +
  ".param .u32 p_row,.param .u32 p_dim){\n" +
  " .reg .pred %p; .reg .u32 %i,%dim,%bo,%eo,%off,%row; " +
  ".reg .u64 %pe,%po,%ro,%pa; .reg .b16 %b; .reg .f32 %v;\n" +
  " ld.param.u64 %pe,[p_emb]; ld.param.u64 %po,[p_out];\n" +
  " ld.param.u32 %row,[p_row]; ld.param.u32 %dim,[p_dim];\n" +
  " mov.u32 %i,%tid.x;\n" +
  " mul.lo.u32 %bo,%row,%dim; mul.lo.u32 %bo,%bo,2;\n" +
  "LP: setp.ge.u32 %p,%i,%dim; @%p bra DONE;\n" +
  " mul.lo.u32 %eo,%i,2; add.u32 %eo,%eo,%bo; cvt.u64.u32 %ro,%eo; add.u64 %pa,%pe,%ro;\n" +
  " ld.global.b16 %b,[%pa]; cvt.f32.bf16 %v,%b;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%po,%ro; st.global.f32 [%pa],%v;\n" +
  " add.u32 %i,%i,256; bra LP;\n" +
  "DONE: ret;\n}"

///| Write one token embedding (BF16 row) into out_dev. The kernel handle
///| comes from HyAttnKernels.embed (loaded once at build, L21 S-2).
pub fn hy_embed_dev(kn : KernelHandle, emb_dev : UInt64, out_dev : UInt64,
                     tok : Int, dim : Int,
                     stream : UInt64) -> Result[Unit, TransportError] {
  let r = launch(kn, [emb_dev, out_dev, tok.to_uint64(), dim.to_uint64()], 1U, 256U, stream)
  guard r is Ok(_) else { return Err(Unsupported("bf16 embed failed")) }
  Ok(())
}

///| Scratch for the dense BF16 SiLU-FFN (layer 0, ff = 6912).
pub struct HyDenseScratch {
  gate : UInt64
  up : UInt64
  sig : UInt64
  act : UInt64
  out : UInt64
  bytes : Int
}

///| Allocate the dense FFN scratch.
pub fn hy_dense_scratch_alloc(dim : Int, ff : Int) -> Result[HyDenseScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("dense scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let gate = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
      let up = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
      let sig = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
      let act = match alloc(ff) { Ok(v) => v; Err(e) => return Err(e) }
      let out = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ gate: gate, up: up, sig: sig, act: act, out: out, bytes: bytes })
    }
  }
}

///| Free the dense FFN scratch.
pub fn hy_dense_scratch_free(s : HyDenseScratch) -> Unit {
  for d in [s.gate, s.up, s.sig, s.act, s.out] { ignore(dev_free(d)) }
}

///| Dense BF16 SiLU-FFN (layer 0): norm is applied by the caller (ao already
///| normed? No — the caller passes the residual sum ao; this function applies
///| ffn_norm first). gate/up = BF16 gemv (m=ff,k=dim); act = silu(gate)*up;
///| out = BF16 gemv down (m=dim,k=ff). Writes the FFN result (no residual).
pub fn hy_dense_ffn_dev(kn : MoEKernels, ffn_norm : UInt64, gate_w : UInt64,
                         up_w : UInt64, down_w : UInt64, s : HyDenseScratch,
                         ao_dev : UInt64, out_dev : UInt64, dim : Int, ff : Int,
                         eps : Float, stream : UInt64) -> Result[Unit, TransportError] {
  let block = 256
  // ffn_norm on ao -> reuse s.act as the normed input temporarily? need a
  // dim-sized normed buffer; use s.out (dim) as normed, then overwrite later.
  let r1 = launch(kn.rms, [ao_dev, ffn_norm, s.out, dim.to_uint64(), f32_param(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("dense norm failed")) }
  let g1 = launch_fused_gemv(kn.fbf16, gate_w, s.out, s.gate, ff, dim, stream)
  let g2 = launch_fused_gemv(kn.fbf16, up_w, s.out, s.up, ff, dim, stream)
  guard g1 is Ok(_) && g2 is Ok(_) else { return Err(Unsupported("dense gate/up failed")) }
  let sg = launch(kn.sigmoid, [s.gate, s.sig, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  guard sg is Ok(_) else { return Err(Unsupported("dense sigmoid failed")) }
  let m1 = launch(kn.mul, [s.gate, s.sig, s.act, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  let m2 = launch(kn.mul, [s.act, s.up, s.act, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  guard m1 is Ok(_) && m2 is Ok(_) else { return Err(Unsupported("dense silu failed")) }
  let gd = launch_fused_gemv(kn.fbf16, down_w, s.act, out_dev, dim, ff, stream)
  guard gd is Ok(_) else { return Err(Unsupported("dense down failed")) }
  Ok(())
}

///| Per-layer weights: attention half + FFN half (MoE or dense).
pub struct HyLayerWeights {
  attn : HyAttnWeightsDev
  ///| MoE weights (layers 1..47); meaningless when is_dense.
  moe : MoeWeightsDev
  ///| True for the dense layer 0.
  is_dense : Bool
  ///| Dense FFN weights (layer 0): ffn_norm + gate/up/down (BF16).
  dense_norm : UInt64
  dense_gate : UInt64
  dense_up : UInt64
  dense_down : UInt64
}

///| Explicit constructor.
pub fn hy_layer_weights_new(attn : HyAttnWeightsDev, moe : MoeWeightsDev,
                             is_dense : Bool, dense_norm : UInt64,
                             dense_gate : UInt64, dense_up : UInt64,
                             dense_down : UInt64) -> HyLayerWeights {
  { attn: attn, moe: moe, is_dense: is_dense, dense_norm: dense_norm,
    dense_gate: dense_gate, dense_up: dense_up, dense_down: dense_down }
}

///| One full hy-mt3 decoder layer. h_dev is the layer input; the result
///| h_next = ao + ffn_out lands in out_dev. ao = h + attn_proj (residual 1)
///| is produced in attn_sc.y; the FFN result in ffn_buf; residual 2 adds them.
pub fn hy_layer_dev(ka : HyAttnKernels, km : MoEKernels, lw : HyLayerWeights,
                     asc : HyAttnScratch, msc : MoeScratch, dsc : HyDenseScratch,
                     plane : WeightPlane, h_dev : UInt64, kv_k : UInt64,
                     kv_v : UInt64, ffn_buf : UInt64, out_dev : UInt64,
                     dim : Int, nh : Int, nkv : Int, hd : Int, fe : Int, ff : Int,
                     n_exp : Int, topk : Int, pos : Int, kv_cap : Int,
                     scale : Float, eps : Float, stream : UInt64)
                     -> Result[Unit, TransportError] {
  let block = 256
  let ra = hy_attn_dev(ka, lw.attn, asc, h_dev, kv_k, kv_v, dim, nh, nkv, hd,
                         pos, kv_cap, eps, stream)
  guard ra is Ok(_) else { return Err(Unsupported("hy layer attn failed")) }
  if lw.is_dense {
    let rd = hy_dense_ffn_dev(km, lw.dense_norm, lw.dense_gate, lw.dense_up,
                               lw.dense_down, dsc, asc.y, ffn_buf, dim, ff, eps, stream)
    guard rd is Ok(_) else { return Err(Unsupported("hy layer dense failed")) }
  } else {
    let rm = moe_ffn_dev(km, plane, lw.moe, msc, asc.y, ffn_buf, dim, fe,
                          n_exp, topk, scale, eps, stream)
    match rm {
      Ok(_) => ()
      Err(e) => return Err(Unsupported("hy layer moe failed: " + transport_error_string(e)))
    }
  }
  // residual 2: h_next = ao + ffn_out
  let ad = launch(ka.add, [asc.y, ffn_buf, out_dev, dim.to_uint64()],
                    grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("hy layer residual2 failed")) }
  Ok(())
}


///| Upload one tensor's raw bytes to the device through a shared staging
///| buffer (local helper; staging must be >= the tensor bytes).
fn hy_upload_tensor(m : GgufMeta, name : String, stream : UInt64,
                     staging : UInt64, staging_bytes : Int,
                     plane : WeightPlane) -> Result[UInt64, TransportError] {
  // Idempotent: a tensor already Tier 0 resident is returned as is. Without
  // this, building a second forward context over the same plane would
  // re-upload every tensor and overwrite the plane entry, orphaning the
  // old device buffers (VRAM blow-up across tests in one process).
  match plane_tier0(plane, name) {
    Some(dev) => return Ok(dev)
    None => ()
  }
  let t = match gguf_tensor(m, name) {
    Some(x) => x; None => return Err(Unsupported("missing tensor: " + name))
  }
  let rt = match upload_tensor(m, t, stream, staging, staging_bytes) {
    Ok(x) => x; Err(e) => return Err(e)
  }
  // upload_tensor enqueues an async H2D from the shared staging buffer and
  // does NOT sync; the caller must sync before the next pinned_write reuses
  // the staging (same discipline as upload_all), or payloads are corrupted.
  if stream_sync(stream) != 0 {
    ignore(dev_free(rt.dev))
    return Err(Unsupported("tier0 upload sync failed: " + name))
  }
  plane_put_tier0(plane, name, rt.dev, rt.bytes)
  Ok(rt.dev)
}

///| Build one hy-mt3 layer's weights from the GGUF, uploading the token
///| independent tensors to the device (Tier 0). MoE layers (1..47) get the
///| P2-4 MoE weights; the dense layer 0 gets BF16 ffn_gate/up/down.
///| staging must be large enough for the biggest tensor (dense BF16 ~28 MiB).
pub fn hy_layer_weights_build(m : GgufMeta, layer : Int, stream : UInt64,
                               staging : UInt64, staging_bytes : Int,
                               path : String, plane : WeightPlane) -> Result[HyLayerWeights, TransportError] {
  let pre = "blk." + layer.to_string() + "."
  let up = fn(name : String) -> Result[UInt64, TransportError] {
    hy_upload_tensor(m, pre + name, stream, staging, staging_bytes, plane)
  }
  let an = match up("attn_norm.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let aq = match up("attn_q.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let ak = match up("attn_k.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let av = match up("attn_v.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let ao = match up("attn_output.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let aqn = match up("attn_q_norm.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let akn = match up("attn_k_norm.weight") { Ok(x) => x; Err(e) => return Err(e) }
  let ty = fn(name : String) -> Int {
    match gguf_tensor(m, pre + name) { Some(t) => t.ggml_type; None => 14 }
  }
  let attn = hy_attn_weights_new(an, aq, ak, av, ao, aqn, akn,
                                  ty("attn_q.weight"), ty("attn_k.weight"),
                                  ty("attn_v.weight"), ty("attn_output.weight"))
  let is_dense = gguf_tensor(m, pre + "ffn_gate_inp.weight") is None
  if is_dense {
    let dn = match up("ffn_norm.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let dg = match up("ffn_gate.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let du = match up("ffn_up.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let dd = match up("ffn_down.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let dummy_moe = moe_weights_new(0UL, 0UL, 0UL, 0UL, 0UL, 0UL,
                                     moe_expert_tensor_new(0L, 0, 0),
                                     moe_expert_tensor_new(0L, 0, 0),
                                     moe_expert_tensor_new(0L, 0, 0), path, layer)
    Ok(hy_layer_weights_new(attn, dummy_moe, true, dn, dg, du, dd))
  } else {
    let fnorm = match up("ffn_norm.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let router = match up("ffn_gate_inp.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let bias = match up("exp_probs_b") { Ok(x) => x; Err(e) => return Err(e) }
    let shg = match up("ffn_gate_shexp.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let shu = match up("ffn_up_shexp.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let shd = match up("ffn_down_shexp.weight") { Ok(x) => x; Err(e) => return Err(e) }
    let tg = match gguf_tensor(m, pre + "ffn_gate_exps.weight") {
      Some(x) => x; None => return Err(Unsupported("missing gate_exps"))
    }
    let tu = match gguf_tensor(m, pre + "ffn_up_exps.weight") {
      Some(x) => x; None => return Err(Unsupported("missing up_exps"))
    }
    let td = match gguf_tensor(m, pre + "ffn_down_exps.weight") {
      Some(x) => x; None => return Err(Unsupported("missing down_exps"))
    }
    let valid_exps = fn(t : GgufTensor) -> Bool {
      t.dims.length() >= 3 && t.dims[2] > 0 && tensor_bytes(t) > 0 &&
        tensor_bytes(t) % t.dims[2] == 0
    }
    if !valid_exps(tg) || !valid_exps(tu) || !valid_exps(td) {
      return Err(Unsupported("invalid expert tensor shape at layer " + layer.to_string()))
    }
    let ge = moe_expert_tensor_new(tensor_file_offset(m, tg), tensor_bytes(tg) / tg.dims[2], tg.ggml_type)
    let ue = moe_expert_tensor_new(tensor_file_offset(m, tu), tensor_bytes(tu) / tu.dims[2], tu.ggml_type)
    let de = moe_expert_tensor_new(tensor_file_offset(m, td), tensor_bytes(td) / td.dims[2], td.ggml_type)
    let moe = moe_weights_new(fnorm, router, bias, shg, shu, shd, ge, ue, de, path, layer)
    Ok(hy_layer_weights_new(attn, moe, false, 0UL, 0UL, 0UL, 0UL))
  }
}
