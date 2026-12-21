///| MiniCPM5-15B-A2.5B GPU device runner (target model).
///|
///| Architecture: 28 layers, layer 0 dense SwiGLU, layers 1..27 MoE
///| (160 experts / top-16, ffn_exp=512, shared expert, sigmoid router +
///| exp_probs_b.bias, weights_norm, scale=3.66), GQA 32/2 x 128, full-head
///| NeoX RoPE theta=5e6, no QK norm, attention gate:
///|   sigmoid(attn_gate @ attn_norm(h)) * attn_out before output projection.
///|
///| Tier 0 residency: attention, norms, dense layer-0 FFN, MoE router/bias/
///| shared expert, output norm + untied Q6_K LM head, KV cache and scratch.
///| Routed expert slices stream through WeightPlane with background reader
///| prefetch (same pattern as hy_v3 GPU). Token embedding row is dequantized
///| from GGUF on host (Q4_K row 1152 B) and uploaded per token.

priv struct M5AttnW {
  attn_norm : UInt64
  attn_gate : UInt64
  attn_q : UInt64
  attn_k : UInt64
  attn_v : UInt64
  attn_output : UInt64
  gate_t : Int
  q_t : Int
  k_t : Int
  v_t : Int
  o_t : Int
}

priv struct M5MoeW {
  ffn_norm : UInt64
  router : UInt64
  bias : UInt64
  sh_gate : UInt64
  sh_up : UInt64
  sh_down : UInt64
  sh_gate_t : Int
  sh_up_t : Int
  sh_down_t : Int
  gate_exps : MoeExpertTensor
  up_exps : MoeExpertTensor
  down_exps : MoeExpertTensor
  layer : Int
}

struct M5LayerDev {
  attn : M5AttnW
  is_dense : Bool
  dense_norm : UInt64
  dense_gate : UInt64
  dense_up : UInt64
  dense_down : UInt64
  dense_gate_t : Int
  dense_up_t : Int
  dense_down_t : Int
  moe : M5MoeW
}

struct M5Kernels {
  km : MoEKernels
  rope : KernelHandle
  kvwrite : KernelHandle
  softmaxz : KernelHandle
  embed_bf16 : KernelHandle
  a1 : KernelHandle
  a2 : KernelHandle
  a3 : KernelHandle
}

struct M5AttnScratch {
  x : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  qr : UInt64
  kr : UInt64
  gate : UInt64
  scores : UInt64
  probs : UInt64
  attn : UInt64
  proj : UInt64
  y : UInt64
  cos_tab : UInt64
  sin_tab : UInt64
}

const M5_BATCH_MAX : Int = 16

///| The target MiniCPM5 GPU context.
pub struct M5TargetDev {
  m : GgufMeta
  path : String
  kn : M5Kernels
  plane : WeightPlane
  asc : M5AttnScratch
  msc : MoeScratch
  dsc : HyDenseScratch
  layers : Array[M5LayerDev]
  kvks : Array[UInt64]
  kvvs : Array[UInt64]
  hA : UInt64
  hB : UInt64
  ffn_buf : UInt64
  normed : UInt64
  batch_hA : UInt64
  batch_hB : UInt64
  batch_a : UInt64
  batch_ffn : UInt64
  batch_xn : UInt64
  batch_normed : UInt64
  batch_probs : UInt64
  batch_sel : UInt64
  batch_logits : UInt64
  max_batch : Int
  output_w : UInt64
  output_t : Int
  output_norm : UInt64
  logits : UInt64
  hl_v1 : UInt64
  hl_i1 : UInt64
  hl_v2 : UInt64
  hl_i2 : UInt64
  hl_result : UInt64
  vocab : Int
  dim : Int
  nh : Int
  nkv : Int
  hd : Int
  ff : Int
  fe : Int
  n_exp : Int
  topk : Int
  kv_cap : Int
  n_layers : Int
  capture_layers : Array[Int]
  scale : Float
  eps : Float
  stream : UInt64
  static_devs : Array[UInt64]
  mut freed : Bool
}

fn m5_load_kernels() -> Result[M5Kernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let km = match load_moe_kernels() {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let rope = match load_kernel(PTX_ROPE_NEOX_FULL, "rope_neox_full") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rope_neox_full"))
      }
      let kvwrite = match load_kernel(PTX_KV_WRITE, "kv_write") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: kv_write"))
      }
      let softmaxz = match load_kernel(PTX_SOFTMAX_Z, "softmax_rows_z") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: softmax_rows_z"))
      }
      let embed_bf16 = match load_kernel(PTX_BF16_EMBED_ROW, "bf16_embed_row") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: bf16_embed_row"))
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
      Ok({ km: km, rope: rope, kvwrite: kvwrite, softmaxz: softmaxz,
           embed_bf16: embed_bf16, a1: a1, a2: a2, a3: a3 })
    }
  }
}

fn m5_kernel_for(km : MoEKernels, t : Int) -> Result[KernelHandle, TransportError] {
  if t == 12 {
    Ok(km.fq4k)
  } else if t == 14 {
    Ok(km.fq6k)
  } else if t == 30 {
    Ok(km.fbf16)
  } else {
    Err(Unsupported("unsupported fused gemv type " + t.to_string()))
  }
}

fn m5_upload(m : GgufMeta, name : String, stream : UInt64, staging : UInt64,
             staging_bytes : Int, devs : Array[UInt64])
  -> Result[(UInt64, Int), TransportError] {
  let t = match gguf_tensor(m, name) {
    Some(x) => x
    None => return Err(Unsupported("missing tensor: " + name))
  }
  let rt = match upload_tensor(m, t, stream, staging, staging_bytes) {
    Ok(x) => x
    Err(e) => return Err(e)
  }
  if stream_sync(stream) != 0 {
    return Err(Unsupported("tier0 upload sync failed: " + name))
  }
  devs.push(rt.dev)
  Ok((rt.dev, tensor_ggml_type(t)))
}

fn m5_alloc_zero(n : Int, stream : UInt64) -> Result[UInt64, TransportError] {
  upload_f32_zeros(FixedArray::make(n, (0.0 : Float)), stream)
}

fn m5_attn_scratch_alloc(dim : Int, q_dim : Int, kv_dim : Int, n_heads : Int,
                         seq_cap : Int, half : Int)
  -> Result[M5AttnScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          Err(Unsupported("m5 attn scratch alloc failed"))
        } else { Ok(out[0]) }
      }
      let x = match alloc(dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let q = match alloc(q_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let k = match alloc(kv_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let v = match alloc(kv_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let qr = match alloc(q_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let kr = match alloc(kv_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let gate = match alloc(q_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let scores = match alloc(n_heads * seq_cap) { Ok(v)=>v; Err(e)=>return Err(e) }
      let probs = match alloc(n_heads * seq_cap) { Ok(v)=>v; Err(e)=>return Err(e) }
      let attn = match alloc(q_dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let proj = match alloc(dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let y = match alloc(dim) { Ok(v)=>v; Err(e)=>return Err(e) }
      let cos_tab = match alloc(seq_cap * half) { Ok(v)=>v; Err(e)=>return Err(e) }
      let sin_tab = match alloc(seq_cap * half) { Ok(v)=>v; Err(e)=>return Err(e) }
      Ok({ x: x, q: q, k: k, v: v, qr: qr, kr: kr, gate: gate,
           scores: scores, probs: probs, attn: attn, proj: proj, y: y,
           cos_tab: cos_tab, sin_tab: sin_tab })
    }
  }
}

fn m5_attn_scratch_free(s : M5AttnScratch) -> Unit {
  for d in [s.x, s.q, s.k, s.v, s.qr, s.kr, s.gate, s.scores, s.probs,
            s.attn, s.proj, s.y, s.cos_tab, s.sin_tab] {
    ignore(dev_free(d))
  }
}

fn m5_embed_upload(m : GgufMeta, path : String, tok : Int, dst_dev : UInt64,
                   dim : Int, stream : UInt64) -> Result[Unit, TransportError] {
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
  if h2d_async(dst_dev, buf, (dim * 4).to_int64(), stream) != 0 {
    return Err(Unsupported("token embedding H2D failed"))
  }
  Ok(())
}

///| Attention half of one MiniCPM5 layer (GQA + sigmoid gate).
fn m5_attn_dev(kn : M5Kernels, w : M5AttnW, s : M5AttnScratch,
               h_dev : UInt64, kv_k : UInt64, kv_v : UInt64,
               dim : Int, n_heads : Int, n_kv : Int, hd : Int,
               pos : Int, kv_cap : Int, eps : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  let q_dim = n_heads * hd
  let kv_dim = n_kv * hd
  let half = hd / 2
  let group = n_heads / n_kv
  let seq = pos + 1
  let block = 256
  let km = kn.km
  let r1 = launch(km.rms, [h_dev, w.attn_norm, s.x, dim.to_uint64(), f32p(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("m5 attn norm failed")) }
  let kg = match m5_kernel_for(km, w.gate_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kq = match m5_kernel_for(km, w.q_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kk = match m5_kernel_for(km, w.k_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kv = match m5_kernel_for(km, w.v_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ko = match m5_kernel_for(km, w.o_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let g1 = launch_fused_gemv(kg, w.attn_gate, s.x, s.gate, q_dim, dim, stream)
  let gq = launch_fused_gemv(kq, w.attn_q, s.x, s.q, q_dim, dim, stream)
  let gk = launch_fused_gemv(kk, w.attn_k, s.x, s.k, kv_dim, dim, stream)
  let gv = launch_fused_gemv(kv, w.attn_v, s.x, s.v, kv_dim, dim, stream)
  guard g1 is Ok(_) && gq is Ok(_) && gk is Ok(_) && gv is Ok(_) else {
    return Err(Unsupported("m5 qkv/gate gemv failed"))
  }
  let rq = launch(kn.rope, [s.q, s.qr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                              hd.to_uint64(), half.to_uint64()],
                    n_heads.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  let rk = launch(kn.rope, [s.k, s.kr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                              hd.to_uint64(), half.to_uint64()],
                    n_kv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  guard rq is Ok(_) && rk is Ok(_) else {
    return Err(Unsupported("m5 rope failed"))
  }
  let kw = launch(kn.kvwrite, [kv_k, kv_v, s.kr, s.v, pos.to_uint64(),
                                 kv_cap.to_uint64(), hd.to_uint64()],
                    n_kv.reinterpret_as_uint(), hd.reinterpret_as_uint(), stream)
  guard kw is Ok(_) else { return Err(Unsupported("m5 kv write failed")) }
  let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(hd), (0.5 : Float))
  for h in 0..<n_heads {
    let kh = h / group
    let qh = ptr_off(s.qr, h * hd)
    let kptr = ptr_off(kv_k, kh * kv_cap * hd)
    let sc = launch(km.gemv_f32, [kptr, qh, ptr_off(s.scores, h * kv_cap),
                                    hd.to_uint64()],
                      seq.reinterpret_as_uint(), 32U, stream)
    guard sc is Ok(_) else { return Err(Unsupported("m5 scores gemv failed")) }
    let sm = launch(kn.softmaxz, [ptr_off(s.scores, h * kv_cap),
                                    ptr_off(s.probs, h * kv_cap),
                                    seq.to_uint64(), kv_cap.to_uint64(),
                                    f32p(inv_sqrt)], 1U, 32U, stream)
    guard sm is Ok(_) else { return Err(Unsupported("m5 softmax failed")) }
    let vv = ptr_off(kv_v, kh * hd * kv_cap)
    let ws = launch(km.gemv_f32, [vv, ptr_off(s.probs, h * kv_cap),
                                    ptr_off(s.attn, h * hd),
                                    kv_cap.to_uint64()],
                      hd.reinterpret_as_uint(), 32U, stream)
    guard ws is Ok(_) else { return Err(Unsupported("m5 weighted sum failed")) }
  }
  // attention gate: sigmoid(gate) * attn_out before o_proj
  let sg = launch(km.sigmoid, [s.gate, s.gate, q_dim.to_uint64()],
                    grid_for(q_dim, block), block.reinterpret_as_uint(), stream)
  guard sg is Ok(_) else { return Err(Unsupported("m5 attn gate sigmoid failed")) }
  let gm = launch(km.mul, [s.attn, s.gate, s.attn, q_dim.to_uint64()],
                    grid_for(q_dim, block), block.reinterpret_as_uint(), stream)
  guard gm is Ok(_) else { return Err(Unsupported("m5 attn gate mul failed")) }
  let go = launch_fused_gemv(ko, w.attn_output, s.attn, s.proj, dim, q_dim, stream)
  guard go is Ok(_) else { return Err(Unsupported("m5 output gemv failed")) }
  let ad = launch(km.add, [h_dev, s.proj, s.y, dim.to_uint64()],
                    grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("m5 residual add failed")) }
  Ok(())
}

///| Dense FFN (layer 0): types selected per tensor.
fn m5_dense_ffn_dev(kn : M5Kernels, lw : M5LayerDev, dsc : HyDenseScratch,
                    ao_dev : UInt64, out_dev : UInt64, dim : Int, ff : Int,
                    eps : Float, stream : UInt64) -> Result[Unit, TransportError] {
  let km = kn.km
  let block = 256
  let r1 = launch(km.rms, [ao_dev, lw.dense_norm, dsc.out,
                             dim.to_uint64(), f32p(eps)], 1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("m5 dense norm failed")) }
  let kg = match m5_kernel_for(km, lw.dense_gate_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ku = match m5_kernel_for(km, lw.dense_up_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kd = match m5_kernel_for(km, lw.dense_down_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let g1 = launch_fused_gemv(kg, lw.dense_gate, dsc.out, dsc.gate, ff, dim, stream)
  let g2 = launch_fused_gemv(ku, lw.dense_up, dsc.out, dsc.up, ff, dim, stream)
  guard g1 is Ok(_) && g2 is Ok(_) else {
    return Err(Unsupported("m5 dense gate/up failed"))
  }
  let sg = launch(km.sigmoid, [dsc.gate, dsc.sig, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  guard sg is Ok(_) else { return Err(Unsupported("m5 dense sigmoid failed")) }
  let m1 = launch(km.mul, [dsc.gate, dsc.sig, dsc.act, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  let m2 = launch(km.mul, [dsc.act, dsc.up, dsc.act, ff.to_uint64()],
                    grid_for(ff, block), block.reinterpret_as_uint(), stream)
  guard m1 is Ok(_) && m2 is Ok(_) else {
    return Err(Unsupported("m5 dense silu failed"))
  }
  let gd = launch_fused_gemv(kd, lw.dense_down, dsc.act, out_dev, dim, ff, stream)
  guard gd is Ok(_) else { return Err(Unsupported("m5 dense down failed")) }
  Ok(())
}

///| MoE FFN block (layers 1..27): sigmoid router + bias, top-16, norm/scale,
///| shared expert (Q4_K/Q6_K), routed experts streamed via WeightPlane.
fn m5_moe_ffn_dev(kn : M5Kernels, plane : WeightPlane, path : String,
                  w : M5MoeW, s : MoeScratch, x_dev : UInt64, out_dev : UInt64,
                  dim : Int, fe : Int, n_exp : Int, topk : Int,
                  scale : Float, eps : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  let km = kn.km
  let block = 256
  let r1 = launch(km.rms, [x_dev, w.ffn_norm, s.xn, dim.to_uint64(), f32p(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("m5 moe norm failed")) }
  let r2 = launch(km.gemv_f32, [w.router, s.xn, s.logits, dim.to_uint64()],
                    n_exp.reinterpret_as_uint(), 32U, stream)
  guard r2 is Ok(_) else { return Err(Unsupported("m5 router gemv failed")) }
  let r3 = launch(km.sigmoid, [s.logits, s.probs, n_exp.to_uint64()],
                    grid_for(n_exp, block), block.reinterpret_as_uint(), stream)
  guard r3 is Ok(_) else { return Err(Unsupported("m5 router sigmoid failed")) }
  let r4 = launch(km.add, [s.probs, w.bias, s.sel, n_exp.to_uint64()],
                    grid_for(n_exp, block), block.reinterpret_as_uint(), stream)
  guard r4 is Ok(_) else { return Err(Unsupported("m5 router bias failed")) }
  if stream_sync(stream) != 0 { return Err(Unsupported("m5 router sync failed")) }
  let probs = read_f32_dev(s.probs, n_exp)
  let sel = read_f32_dev(s.sel, n_exp)
  let picked = moe_topk(sel, topk)
  let mut sum : Float = 0.0
  for e in picked { sum = sum + probs[e] }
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
  plane_reader_reclaim(plane)
  for j in 0..<experts.length() {
    let e = experts[j]
    plane_prefetch(plane, w.gate_exps.file_off + (e * w.gate_exps.slice_bytes).to_int64(),
                   w.gate_exps.slice_bytes)
    plane_prefetch(plane, w.up_exps.file_off + (e * w.up_exps.slice_bytes).to_int64(),
                   w.up_exps.slice_bytes)
    plane_prefetch(plane, w.down_exps.file_off + (e * w.down_exps.slice_bytes).to_int64(),
                   w.down_exps.slice_bytes)
  }
  // shared expert
  let ksg = match m5_kernel_for(km, w.sh_gate_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ksu = match m5_kernel_for(km, w.sh_up_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ksd = match m5_kernel_for(km, w.sh_down_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let sg1 = launch_fused_gemv(ksg, w.sh_gate, s.xn, s.sh_gate, fe, dim, stream)
  let sg2 = launch_fused_gemv(ksu, w.sh_up, s.xn, s.sh_up, fe, dim, stream)
  guard sg1 is Ok(_) && sg2 is Ok(_) else {
    return Err(Unsupported("m5 shared gate/up failed"))
  }
  let ss = launch(km.sigmoid, [s.sh_gate, s.sh_sig, fe.to_uint64()],
                    grid_for(fe, block), block.reinterpret_as_uint(), stream)
  guard ss is Ok(_) else { return Err(Unsupported("m5 shared sigmoid failed")) }
  let sm1 = launch(km.mul, [s.sh_gate, s.sh_sig, s.sh_act, fe.to_uint64()],
                     grid_for(fe, block), block.reinterpret_as_uint(), stream)
  let sm2 = launch(km.mul, [s.sh_act, s.sh_up, s.sh_act, fe.to_uint64()],
                     grid_for(fe, block), block.reinterpret_as_uint(), stream)
  guard sm1 is Ok(_) && sm2 is Ok(_) else {
    return Err(Unsupported("m5 shared silu failed"))
  }
  let sd = launch_fused_gemv(ksd, w.sh_down, s.sh_act, s.sh_out, dim, fe, stream)
  guard sd is Ok(_) else { return Err(Unsupported("m5 shared down failed")) }
  // routed experts ascending id
  for j in 0..<experts.length() {
    let e = experts[j]
    let wj = weights[j]
    let lp = "L" + w.layer.to_string() + ".e" + e.to_string()
    let fg = plane_fetch_expert(plane, path, lp + ".gate",
        w.gate_exps.file_off + (e * w.gate_exps.slice_bytes).to_int64(),
        w.gate_exps.slice_bytes, stream)
    guard fg is Ok(a_gate) else { return Err(Unsupported("m5 expert gate fetch failed")) }
    let fu = plane_fetch_expert(plane, path, lp + ".up",
        w.up_exps.file_off + (e * w.up_exps.slice_bytes).to_int64(),
        w.up_exps.slice_bytes, stream)
    guard fu is Ok(a_up) else { return Err(Unsupported("m5 expert up fetch failed")) }
    let fd = plane_fetch_expert(plane, path, lp + ".down",
        w.down_exps.file_off + (e * w.down_exps.slice_bytes).to_int64(),
        w.down_exps.slice_bytes, stream)
    guard fd is Ok(a_down) else { return Err(Unsupported("m5 expert down fetch failed")) }
    let kge = match m5_kernel_for(km, w.gate_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
    let kue = match m5_kernel_for(km, w.up_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
    let kde = match m5_kernel_for(km, w.down_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
    let eg = launch_fused_gemv(kge, a_gate, s.xn, s.e_gate, fe, dim, stream)
    let eu = launch_fused_gemv(kue, a_up, s.xn, s.e_up, fe, dim, stream)
    guard eg is Ok(_) && eu is Ok(_) else {
      return Err(Unsupported("m5 expert gate/up failed"))
    }
    let es = launch(km.sigmoid, [s.e_gate, s.e_sig, fe.to_uint64()],
                      grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard es is Ok(_) else { return Err(Unsupported("m5 expert sigmoid failed")) }
    let em1 = launch(km.mul, [s.e_gate, s.e_sig, s.e_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    let em2 = launch(km.mul, [s.e_act, s.e_up, s.e_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard em1 is Ok(_) && em2 is Ok(_) else {
      return Err(Unsupported("m5 expert silu failed"))
    }
    let ed = launch_fused_gemv(kde, a_down, s.e_act, s.e_out, dim, fe, stream)
    guard ed is Ok(_) else { return Err(Unsupported("m5 expert down failed")) }
    if j == 0 {
      let sc0 = launch(km.scale, [s.e_out, s.acc, dim.to_uint64(), f32p(wj)],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard sc0 is Ok(_) else { return Err(Unsupported("m5 expert scale failed")) }
    } else {
      let scj = launch(km.scale, [s.e_out, s.scaled, dim.to_uint64(), f32p(wj)],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard scj is Ok(_) else { return Err(Unsupported("m5 expert scale failed")) }
      let adj = launch(km.add, [s.acc, s.scaled, s.acc, dim.to_uint64()],
                         grid_for(dim, block), block.reinterpret_as_uint(), stream)
      guard adj is Ok(_) else { return Err(Unsupported("m5 expert accumulate failed")) }
    }
  }
  let fin = launch(km.add, [s.sh_out, s.acc, out_dev, dim.to_uint64()],
                     grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard fin is Ok(_) else { return Err(Unsupported("m5 moe final add failed")) }
  Ok(())
}

fn m5_layer_dev(f : M5TargetDev, lw : M5LayerDev, h_dev : UInt64,
                kv_k : UInt64, kv_v : UInt64, out_dev : UInt64,
                pos : Int, stream : UInt64) -> Result[Unit, TransportError] {
  let ra = m5_attn_dev(f.kn, lw.attn, f.asc, h_dev, kv_k, kv_v,
                       f.dim, f.nh, f.nkv, f.hd, pos, f.kv_cap, f.eps, stream)
  guard ra is Ok(_) else { return Err(Unsupported("m5 layer attn failed")) }
  if lw.is_dense {
    match m5_dense_ffn_dev(f.kn, lw, f.dsc, f.asc.y, f.ffn_buf,
                           f.dim, f.ff, f.eps, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
  } else {
    match m5_moe_ffn_dev(f.kn, f.plane, f.path, lw.moe, f.msc, f.asc.y, f.ffn_buf,
                         f.dim, f.fe, f.n_exp, f.topk, f.scale, f.eps, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
  }
  let ad = launch(f.kn.km.add, [f.asc.y, f.ffn_buf, out_dev, f.dim.to_uint64()],
                    grid_for(f.dim, 256), 256U, stream)
  guard ad is Ok(_) else { return Err(Unsupported("m5 layer residual2 failed")) }
  Ok(())
}

///| Build the MiniCPM5 GPU target context from GGUF metadata/path.
pub fn m5_target_gpu_build(gguf_path : String, kv_cap : Int,
                           capture_layers : Array[Int])
  -> Result[M5TargetDev, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let m = match read_gguf_meta(gguf_path, 16 * 1024 * 1024) {
        Some(x) => x
        None => return Err(Unsupported("cannot read target GGUF meta"))
      }
      let pfx = m.arch + "."
      let dim = gguf_int(m, pfx + "embedding_length")
      let n_layers = gguf_int(m, pfx + "block_count")
      let nh = gguf_int(m, pfx + "attention.head_count")
      let nkv = gguf_int(m, pfx + "attention.head_count_kv")
      let hd = gguf_int(m, pfx + "attention.key_length")
      let ff = gguf_int(m, pfx + "feed_forward_length")
      let n_exp = gguf_int(m, pfx + "expert_count")
      let topk = gguf_int(m, pfx + "expert_used_count")
      let fe = gguf_int(m, pfx + "expert_feed_forward_length")
      let eps = gguf_float(m, pfx + "attention.layer_norm_rms_epsilon")
      let scale = gguf_float(m, pfx + "expert_weights_scale")
      let theta = gguf_float(m, pfx + "rope.freq_base")
      if dim <= 0 || n_layers <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 ||
         ff <= 0 || n_exp <= 0 || topk <= 0 || fe <= 0 {
        return Err(Unsupported("invalid MiniCPM5 target metadata"))
      }
      let vocab = match gguf_tensor(m, "token_embd.weight") {
        Some(t) => {
          let ds = tensor_dims(t)
          if ds.length() >= 2 { ds[1] } else { return Err(Unsupported("token_embd dims")) }
        }
        None => return Err(Unsupported("missing token_embd.weight"))
      }
      let stream = match stream_create(FixedArray::make(1, 0UL)) {
        Ok(s) => s
        Err(e) => return Err(e)
      }
      let kn = match m5_load_kernels() { Ok(x)=>x; Err(e)=>return Err(e) }
      let q_dim = nh * hd
      let kv_dim = nkv * hd
      let half = hd / 2
      let staging_bytes = 268435456 // 256 MiB > output.weight 209 MiB
      let staging = match pinned_alloc(staging_bytes.to_int64(), 0U,
                                       FixedArray::make(1, 0UL)) {
        Ok(x) => x
        Err(e) => return Err(e)
      }
      let asc = match m5_attn_scratch_alloc(dim, q_dim, kv_dim, nh, kv_cap, half) {
        Ok(x)=>x; Err(e)=>return Err(e)
      }
      match hy_upload_rope_tables(asc.cos_tab, asc.sin_tab, theta, half, kv_cap, stream) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      let msc = match moe_scratch_alloc(dim, fe, n_exp) { Ok(x)=>x; Err(e)=>return Err(e) }
      let dsc = match hy_dense_scratch_alloc(dim, ff) { Ok(x)=>x; Err(e)=>return Err(e) }
      let plane = plane_new64(1900000000L, 300000000L)
      let static_devs : Array[UInt64] = []
      let output = match m5_upload(m, "output.weight", stream, staging,
                                   staging_bytes, static_devs) {
        Ok(x)=>x; Err(e)=>return Err(e)
      }
      let output_norm = match m5_upload(m, "output_norm.weight", stream, staging,
                                        staging_bytes, static_devs) {
        Ok(x)=>x; Err(e)=>return Err(e)
      }
      let layers : Array[M5LayerDev] = []
      let kvks : Array[UInt64] = []
      let kvvs : Array[UInt64] = []
      let mut max_slice = 0
      for li in 0..<n_layers {
        let pre = "blk." + li.to_string() + "."
        let an = match m5_upload(m, pre + "attn_norm.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let ag = match m5_upload(m, pre + "attn_gate.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let aq = match m5_upload(m, pre + "attn_q.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let ak = match m5_upload(m, pre + "attn_k.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let av = match m5_upload(m, pre + "attn_v.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let ao = match m5_upload(m, pre + "attn_output.weight", stream, staging,
                                 staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
        let attn : M5AttnW = {
          attn_norm: an.0, attn_gate: ag.0, attn_q: aq.0, attn_k: ak.0,
          attn_v: av.0, attn_output: ao.0,
          gate_t: ag.1, q_t: aq.1, k_t: ak.1, v_t: av.1, o_t: ao.1,
        }
        if li == 0 {
          let dn = match m5_upload(m, pre + "ffn_norm.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let dg = match m5_upload(m, pre + "ffn_gate.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let du = match m5_upload(m, pre + "ffn_up.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let dd = match m5_upload(m, pre + "ffn_down.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let moe : M5MoeW = {
            ffn_norm: dn.0, router: dn.0, bias: dn.0,
            sh_gate: dn.0, sh_up: dn.0, sh_down: dn.0,
            sh_gate_t: 12, sh_up_t: 12, sh_down_t: 14,
            gate_exps: moe_expert_tensor_new(0L, 1, 12),
            up_exps: moe_expert_tensor_new(0L, 1, 12),
            down_exps: moe_expert_tensor_new(0L, 1, 14), layer: li,
          }
          layers.push({ attn: attn, is_dense: true, dense_norm: dn.0,
                        dense_gate: dg.0, dense_up: du.0, dense_down: dd.0,
                        dense_gate_t: dg.1, dense_up_t: du.1,
                        dense_down_t: dd.1, moe: moe })
        } else {
          let fnw = match m5_upload(m, pre + "ffn_norm.weight", stream, staging,
                                    staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let router = match m5_upload(m, pre + "ffn_gate_inp.weight", stream, staging,
                                       staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let bias = match m5_upload(m, pre + "exp_probs_b.bias", stream, staging,
                                     staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let sg = match m5_upload(m, pre + "ffn_gate_shexp.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let su = match m5_upload(m, pre + "ffn_up_shexp.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let sd = match m5_upload(m, pre + "ffn_down_shexp.weight", stream, staging,
                                   staging_bytes, static_devs) { Ok(x)=>x; Err(e)=>return Err(e) }
          let make_expert = fn(name : String) -> Result[MoeExpertTensor, TransportError] {
            let t = match gguf_tensor(m, pre + name) {
              Some(x)=>x; None=>return Err(Unsupported("missing tensor: " + pre + name))
            }
            let total = tensor_bytes(t)
            if total <= 0 || total % n_exp != 0 {
              return Err(Unsupported("bad expert tensor bytes: " + pre + name))
            }
            let slice = total / n_exp
            max_slice = if slice > max_slice { slice } else { max_slice }
            Ok(moe_expert_tensor_new(tensor_file_offset(m, t), slice,
                                     tensor_ggml_type(t)))
          }
          let ge = match make_expert("ffn_gate_exps.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
          let ue = match make_expert("ffn_up_exps.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
          let de = match make_expert("ffn_down_exps.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
          let moe : M5MoeW = {
            ffn_norm: fnw.0, router: router.0, bias: bias.0,
            sh_gate: sg.0, sh_up: su.0, sh_down: sd.0,
            sh_gate_t: sg.1, sh_up_t: su.1, sh_down_t: sd.1,
            gate_exps: ge, up_exps: ue, down_exps: de, layer: li,
          }
          layers.push({ attn: attn, is_dense: false, dense_norm: 0UL,
                        dense_gate: 0UL, dense_up: 0UL, dense_down: 0UL,
                        dense_gate_t: 12, dense_up_t: 12, dense_down_t: 14,
                        moe: moe })
        }
        let kvsz = nkv * kv_cap * hd
        let kk = match m5_alloc_zero(kvsz, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
        let vv = match m5_alloc_zero(kvsz, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
        kvks.push(kk)
        kvvs.push(vv)
      }
      // attach background reader sized for max expert slice (aligned 64K)
      let slot_b = ((max_slice + 65535) / 65536 * 65536)
      let slot_b = if slot_b < 131072 { 131072 } else { slot_b }
      ignore(plane_attach_reader(plane, gguf_path, 64, slot_b))
      let hA = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hB = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let ffn_buf = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let normed = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let max_batch = M5_BATCH_MAX
      let batch_hA = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_hB = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_a = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_ffn = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_xn = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_normed = match m5_alloc_zero(max_batch * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_probs = match m5_alloc_zero(max_batch * n_exp, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_sel = match m5_alloc_zero(max_batch * n_exp, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let batch_logits = match m5_alloc_zero(max_batch * n_exp, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          Err(Unsupported("m5 lmhead scratch alloc failed"))
        } else { Ok(out[0]) }
      }
      let logits = match hl_alloc(vocab) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_v1 = match hl_alloc(vocab) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_i1 = match hl_alloc(vocab) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_v2 = match hl_alloc(1024) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_i2 = match hl_alloc(1024) { Ok(x)=>x; Err(e)=>return Err(e) }
      let hl_result = match hl_alloc(1) { Ok(x)=>x; Err(e)=>return Err(e) }
      ignore(pinned_release(staging))
      // dynamic expert cache budget from real free VRAM
      let gf = FixedArray::make(1, 0UL)
      let gt = FixedArray::make(1, 0UL)
      let grc = mem_get_info(gf, gt)
      let pool =
        if grc == 0 {
          let free64 = gf[0].reinterpret_as_int64()
          let avail = if free64 > 536870912L { free64 - 536870912L } else { 0L }
          if avail > 4200000000L { 4200000000L } else { avail }
        } else { 1200000000L }
      plane_set_tier1_budget(plane, pool)
      Ok({ m: m, path: gguf_path, kn: kn, plane: plane, asc: asc, msc: msc,
           dsc: dsc, layers: layers, kvks: kvks, kvvs: kvvs, hA: hA, hB: hB,
           ffn_buf: ffn_buf, normed: normed, batch_hA: batch_hA,
           batch_hB: batch_hB, batch_a: batch_a, batch_ffn: batch_ffn,
           batch_xn: batch_xn, batch_normed: batch_normed,
           batch_probs: batch_probs, batch_sel: batch_sel,
           batch_logits: batch_logits, max_batch: max_batch, output_w: output.0,
           output_t: output.1, output_norm: output_norm.0, logits: logits,
           hl_v1: hl_v1, hl_i1: hl_i1, hl_v2: hl_v2, hl_i2: hl_i2,
           hl_result: hl_result, vocab: vocab, dim: dim, nh: nh, nkv: nkv,
           hd: hd, ff: ff, fe: fe, n_exp: n_exp, topk: topk, kv_cap: kv_cap,
           n_layers: n_layers, capture_layers: capture_layers, scale: scale,
           eps: eps, stream: stream, static_devs: static_devs, freed: false })
    }
  }
}

///| One target forward at position pos; optional captured hidden layers are
///| copied to feat_dst + slot*dim*4. Final hidden stays in hA.
pub fn m5_target_forward(f : M5TargetDev, tok : Int, pos : Int,
                         feat_dst : UInt64) -> Result[Unit, TransportError] {
  let stream = f.stream
  match m5_embed_upload(f.m, f.path, tok, f.hA, f.dim, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let mut cur = f.hA
  let mut other = f.hB
  for li in 0..<f.n_layers {
    match m5_layer_dev(f, f.layers[li], cur, f.kvks[li], f.kvvs[li],
                       other, pos, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
    let mut cap_idx = -1
    for ci, cl in f.capture_layers {
      if cl == li { cap_idx = ci }
    }
    if cap_idx >= 0 && feat_dst != 0UL {
      let dst = ptr_off(feat_dst, cap_idx * f.dim)
      if d2d_async(dst, other, (f.dim * 4).to_int64(), stream) != 0 {
        return Err(Unsupported("target feature d2d copy failed"))
      }
    }
    let tmp = cur; cur = other; other = tmp
  }
  // 28 layers (even): final hidden is in hA
  Ok(())
}

fn m5_argmax_dev(f : M5TargetDev, logits_dev : UInt64)
  -> Result[Int, TransportError] {
  let stream = f.stream
  let nb = ((f.vocab + 255) / 256).reinterpret_as_uint()
  let s1 = launch(f.kn.a1, [logits_dev, f.hl_v1, f.hl_i1, f.vocab.to_uint64()],
                    nb, 256U, stream)
  guard s1 is Ok(_) else { return Err(Unsupported("m5 argmax stage1 failed")) }
  let s2 = launch(f.kn.a2, [f.hl_v1, f.hl_i1, f.hl_v2, f.hl_i2, f.vocab.to_uint64()],
                    1U, 1024U, stream)
  guard s2 is Ok(_) else { return Err(Unsupported("m5 argmax stage2 failed")) }
  let s3 = launch(f.kn.a3, [f.hl_v2, f.hl_i2, f.hl_result, 1024UL], 1U, 1U, stream)
  guard s3 is Ok(_) else { return Err(Unsupported("m5 argmax stage3 failed")) }
  if stream_sync(stream) != 0 { return Err(Unsupported("m5 argmax sync failed")) }
  let buf = FixedArray::make(4, (0 : Byte))
  if dev_read_bytes(f.hl_result, buf, 4L) != 0 {
    return Err(Unsupported("m5 token id readback failed"))
  }
  Ok((buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
     ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24))
}

///| Final norm + untied LM head + argmax for the current hA hidden.
pub fn m5_target_lmhead_argmax(f : M5TargetDev)
  -> Result[Int, TransportError] {
  let stream = f.stream
  let r1 = launch(f.kn.km.rms, [f.hA, f.output_norm, f.normed,
                                  f.dim.to_uint64(), f32p(f.eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("m5 final norm failed")) }
  let ko = match m5_kernel_for(f.kn.km, f.output_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let g1 = launch_fused_gemv(ko, f.output_w, f.normed, f.logits,
                               f.vocab, f.dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("m5 lmhead gemv failed")) }
  m5_argmax_dev(f, f.logits)
}

///| Target-only GPU greedy generation (for smoke/benchmark).
pub fn m5_target_gpu_generate(f : M5TargetDev, prompt : Array[Int], max_new : Int)
  -> Result[Array[Int], TransportError] {
  let out : Array[Int] = []
  if prompt.length() == 0 || max_new <= 0 { return Ok(out) }
  if prompt.length() + max_new > f.kv_cap {
    return Err(Unsupported("prompt+max_new exceeds kv_cap"))
  }
  let mut pos = 0
  for t in prompt {
    match m5_target_forward(f, t, pos, 0UL) { Ok(_)=>(); Err(e)=>return Err(e) }
    pos += 1
  }
  let t0 = match m5_target_lmhead_argmax(f) { Ok(x)=>x; Err(e)=>return Err(e) }
  out.push(t0)
  let mut tok = t0
  while out.length() < max_new {
    match m5_target_forward(f, tok, pos, 0UL) { Ok(_)=>(); Err(e)=>return Err(e) }
    pos += 1
    let nt = match m5_target_lmhead_argmax(f) { Ok(x)=>x; Err(e)=>return Err(e) }
    out.push(nt)
    tok = nt
  }
  let trimmed : Array[Int] = []
  for i in 0..<max_new { if i < out.length() { trimmed.push(out[i]) } }
  Ok(trimmed)
}

///| Top-k indices at a row offset of a flat sel buffer (descending, stable).
fn m5_topk_at(sel : FixedArray[Float], base : Int, n_exp : Int, k : Int)
  -> Array[Int] {
  let idx : Array[Int] = []
  for i in 0..<n_exp { idx.push(i) }
  for i in 1..<idx.length() {
    let cur = idx[i]
    let cv = sel[base + cur]
    let mut j = i - 1
    while j >= 0 && sel[base + idx[j]] < cv {
      idx[j + 1] = idx[j]
      j = j - 1
    }
    idx[j + 1] = cur
  }
  let out : Array[Int] = []
  for i in 0..<k { out.push(idx[i]) }
  out
}

///| Batched MoE FFN: route all bsz tokens with one stream sync, prefetch and
///| fetch each unique expert slice once per layer, then reuse the device copy
///| for every token in the batch that selected it.
fn m5_moe_ffn_batch_dev(f : M5TargetDev, lw : M5LayerDev,
                        x_batch : UInt64, out_batch : UInt64, bsz : Int,
                        stream : UInt64) -> Result[Unit, TransportError] {
  let km = f.kn.km
  let s = f.msc
  let w = lw.moe
  let plane = f.plane
  let path = f.path
  let dim = f.dim
  let fe = f.fe
  let n_exp = f.n_exp
  let topk = f.topk
  let scale = f.scale
  let eps = f.eps
  let block = 256
  let r1 = launch(km.rms, [x_batch, w.ffn_norm, f.batch_xn,
                              dim.to_uint64(), f32p(eps)],
                    bsz.reinterpret_as_uint(), 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("m5 batch moe norm failed")) }
  for b in 0..<bsz {
    let r2 = launch(km.gemv_f32, [w.router, ptr_off(f.batch_xn, b * dim),
                                    ptr_off(f.batch_logits, b * n_exp),
                                    dim.to_uint64()],
                      n_exp.reinterpret_as_uint(), 32U, stream)
    guard r2 is Ok(_) else { return Err(Unsupported("m5 batch router gemv failed")) }
  }
  let total_exp = bsz * n_exp
  let r3 = launch(km.sigmoid, [f.batch_logits, f.batch_probs,
                                 total_exp.to_uint64()],
                    grid_for(total_exp, block), block.reinterpret_as_uint(), stream)
  guard r3 is Ok(_) else { return Err(Unsupported("m5 batch router sigmoid failed")) }
  for b in 0..<bsz {
    let r4 = launch(km.add, [ptr_off(f.batch_probs, b * n_exp), w.bias,
                               ptr_off(f.batch_sel, b * n_exp),
                               n_exp.to_uint64()],
                      grid_for(n_exp, block), block.reinterpret_as_uint(), stream)
    guard r4 is Ok(_) else { return Err(Unsupported("m5 batch router bias failed")) }
  }
  if stream_sync(stream) != 0 {
    return Err(Unsupported("m5 batch router sync failed"))
  }
  let probs = read_f32_dev(f.batch_probs, total_exp)
  let sel = read_f32_dev(f.batch_sel, total_exp)
  let tok_experts : Array[Array[Int]] = []
  let tok_weights : Array[Array[Float]] = []
  let seen : Map[Int, Bool] = Map([])
  for b in 0..<bsz {
    let base = b * n_exp
    let picked = m5_topk_at(sel, base, n_exp, topk)
    let mut sum : Float = 0.0
    for e in picked { sum = sum + probs[base + e] }
    let exps : Array[Int] = []
    let ws : Array[Float] = []
    for e in picked {
      exps.push(e)
      ws.push(probs[base + e] / sum * scale)
    }
    for i in 1..<exps.length() {
      let ce = exps[i]
      let cw = ws[i]
      let mut j = i - 1
      while j >= 0 && exps[j] > ce {
        exps[j + 1] = exps[j]
        ws[j + 1] = ws[j]
        j = j - 1
      }
      exps[j + 1] = ce
      ws[j + 1] = cw
    }
    for e in exps { seen.set(e, true) }
    tok_experts.push(exps)
    tok_weights.push(ws)
  }
  let union : Array[Int] = []
  for (e, _) in seen { union.push(e) }
  for i in 1..<union.length() {
    let ce = union[i]
    let mut j = i - 1
    while j >= 0 && union[j] > ce {
      union[j + 1] = union[j]
      j = j - 1
    }
    union[j + 1] = ce
  }
  plane_reader_reclaim(plane)
  for e in union {
    plane_prefetch(plane, w.gate_exps.file_off +
                   (e * w.gate_exps.slice_bytes).to_int64(),
                   w.gate_exps.slice_bytes)
    plane_prefetch(plane, w.up_exps.file_off +
                   (e * w.up_exps.slice_bytes).to_int64(),
                   w.up_exps.slice_bytes)
    plane_prefetch(plane, w.down_exps.file_off +
                   (e * w.down_exps.slice_bytes).to_int64(),
                   w.down_exps.slice_bytes)
  }
  let ksg = match m5_kernel_for(km, w.sh_gate_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ksu = match m5_kernel_for(km, w.sh_up_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let ksd = match m5_kernel_for(km, w.sh_down_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  for b in 0..<bsz {
    let xb = ptr_off(f.batch_xn, b * dim)
    let ob = ptr_off(out_batch, b * dim)
    let sg1 = launch_fused_gemv(ksg, w.sh_gate, xb, s.sh_gate, fe, dim, stream)
    let sg2 = launch_fused_gemv(ksu, w.sh_up, xb, s.sh_up, fe, dim, stream)
    guard sg1 is Ok(_) && sg2 is Ok(_) else {
      return Err(Unsupported("m5 batch shared gate/up failed"))
    }
    let ss = launch(km.sigmoid, [s.sh_gate, s.sh_sig, fe.to_uint64()],
                      grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard ss is Ok(_) else { return Err(Unsupported("m5 batch shared sigmoid failed")) }
    let sm1 = launch(km.mul, [s.sh_gate, s.sh_sig, s.sh_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    let sm2 = launch(km.mul, [s.sh_act, s.sh_up, s.sh_act, fe.to_uint64()],
                       grid_for(fe, block), block.reinterpret_as_uint(), stream)
    guard sm1 is Ok(_) && sm2 is Ok(_) else {
      return Err(Unsupported("m5 batch shared silu failed"))
    }
    let sd = launch_fused_gemv(ksd, w.sh_down, s.sh_act, ob, dim, fe, stream)
    guard sd is Ok(_) else { return Err(Unsupported("m5 batch shared down failed")) }
  }
  let kge = match m5_kernel_for(km, w.gate_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kue = match m5_kernel_for(km, w.up_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
  let kde = match m5_kernel_for(km, w.down_exps.ggml_type) { Ok(k)=>k; Err(e)=>return Err(e) }
  for e in union {
    let lp = "L" + w.layer.to_string() + ".e" + e.to_string()
    let fg = plane_fetch_expert(plane, path, lp + ".gate",
        w.gate_exps.file_off + (e * w.gate_exps.slice_bytes).to_int64(),
        w.gate_exps.slice_bytes, stream)
    guard fg is Ok(a_gate) else {
      return Err(Unsupported("m5 batch expert gate fetch failed"))
    }
    let fu = plane_fetch_expert(plane, path, lp + ".up",
        w.up_exps.file_off + (e * w.up_exps.slice_bytes).to_int64(),
        w.up_exps.slice_bytes, stream)
    guard fu is Ok(a_up) else {
      return Err(Unsupported("m5 batch expert up fetch failed"))
    }
    let fd = plane_fetch_expert(plane, path, lp + ".down",
        w.down_exps.file_off + (e * w.down_exps.slice_bytes).to_int64(),
        w.down_exps.slice_bytes, stream)
    guard fd is Ok(a_down) else {
      return Err(Unsupported("m5 batch expert down fetch failed"))
    }
    for b in 0..<bsz {
      let mut wj : Float = 0.0
      let mut selected = false
      for j in 0..<tok_experts[b].length() {
        if tok_experts[b][j] == e {
          wj = tok_weights[b][j]
          selected = true
        }
      }
      if selected {
        let xb = ptr_off(f.batch_xn, b * dim)
        let ob = ptr_off(out_batch, b * dim)
        let eg = launch_fused_gemv(kge, a_gate, xb, s.e_gate, fe, dim, stream)
        let eu = launch_fused_gemv(kue, a_up, xb, s.e_up, fe, dim, stream)
        guard eg is Ok(_) && eu is Ok(_) else {
          return Err(Unsupported("m5 batch expert gate/up failed"))
        }
        let es = launch(km.sigmoid, [s.e_gate, s.e_sig, fe.to_uint64()],
                          grid_for(fe, block), block.reinterpret_as_uint(), stream)
        guard es is Ok(_) else {
          return Err(Unsupported("m5 batch expert sigmoid failed"))
        }
        let em1 = launch(km.mul, [s.e_gate, s.e_sig, s.e_act, fe.to_uint64()],
                           grid_for(fe, block), block.reinterpret_as_uint(), stream)
        let em2 = launch(km.mul, [s.e_act, s.e_up, s.e_act, fe.to_uint64()],
                           grid_for(fe, block), block.reinterpret_as_uint(), stream)
        guard em1 is Ok(_) && em2 is Ok(_) else {
          return Err(Unsupported("m5 batch expert silu failed"))
        }
        let ed = launch_fused_gemv(kde, a_down, s.e_act, s.e_out, dim, fe, stream)
        guard ed is Ok(_) else { return Err(Unsupported("m5 batch expert down failed")) }
        let sc = launch(km.scale, [s.e_out, s.scaled, dim.to_uint64(), f32p(wj)],
                          grid_for(dim, block), block.reinterpret_as_uint(), stream)
        guard sc is Ok(_) else {
          return Err(Unsupported("m5 batch expert scale failed"))
        }
        let ad = launch(km.add, [ob, s.scaled, ob, dim.to_uint64()],
                          grid_for(dim, block), block.reinterpret_as_uint(), stream)
        guard ad is Ok(_) else {
          return Err(Unsupported("m5 batch expert accumulate failed"))
        }
      }
    }
  }
  Ok(())
}

///| Batched target forward for consecutive positions start_pos..start_pos+bsz-1.
///| Returns target argmax token after each position; captured hidden layers are
///| written to feat_dst + b*feat_dim + ci*dim.
pub fn m5_target_forward_batch(f : M5TargetDev, toks : Array[Int],
                               start_pos : Int, feat_dst : UInt64)
  -> Result[Array[Int], TransportError] {
  let bsz = toks.length()
  let out : Array[Int] = []
  if bsz <= 0 { return Ok(out) }
  if bsz > f.max_batch {
    return Err(Unsupported("m5 batch size exceeds max_batch"))
  }
  if start_pos + bsz > f.kv_cap {
    return Err(Unsupported("m5 batch exceeds kv_cap"))
  }
  let stream = f.stream
  for b in 0..<bsz {
    match m5_embed_upload(f.m, f.path, toks[b],
                          ptr_off(f.batch_hA, b * f.dim), f.dim, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
  }
  let mut cur = f.batch_hA
  let mut other = f.batch_hB
  let feat_dim = f.capture_layers.length() * f.dim
  for li in 0..<f.n_layers {
    let lw = f.layers[li]
    for b in 0..<bsz {
      let hb = ptr_off(cur, b * f.dim)
      match m5_attn_dev(f.kn, lw.attn, f.asc, hb, f.kvks[li], f.kvvs[li],
                        f.dim, f.nh, f.nkv, f.hd, start_pos + b, f.kv_cap,
                        f.eps, stream) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      if d2d_async(ptr_off(f.batch_a, b * f.dim), f.asc.y,
                   (f.dim * 4).to_int64(), stream) != 0 {
        return Err(Unsupported("m5 batch attn copy failed"))
      }
    }
    if lw.is_dense {
      for b in 0..<bsz {
        match m5_dense_ffn_dev(f.kn, lw, f.dsc,
                               ptr_off(f.batch_a, b * f.dim),
                               ptr_off(f.batch_ffn, b * f.dim),
                               f.dim, f.ff, f.eps, stream) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
      }
    } else {
      match m5_moe_ffn_batch_dev(f, lw, f.batch_a, f.batch_ffn, bsz, stream) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
    }
    let total = bsz * f.dim
    let ad = launch(f.kn.km.add, [f.batch_a, f.batch_ffn, other,
                                    total.to_uint64()],
                      grid_for(total, 256), 256U, stream)
    guard ad is Ok(_) else { return Err(Unsupported("m5 batch residual add failed")) }
    let mut cap_idx = -1
    for ci, cl in f.capture_layers {
      if cl == li { cap_idx = ci }
    }
    if cap_idx >= 0 && feat_dst != 0UL {
      for b in 0..<bsz {
        let dst = ptr_off(feat_dst, b * feat_dim + cap_idx * f.dim)
        if d2d_async(dst, ptr_off(other, b * f.dim),
                     (f.dim * 4).to_int64(), stream) != 0 {
          return Err(Unsupported("m5 batch feature copy failed"))
        }
      }
    }
    let tmp = cur; cur = other; other = tmp
  }
  let rn = launch(f.kn.km.rms, [cur, f.output_norm, f.batch_normed,
                                  f.dim.to_uint64(), f32p(f.eps)],
                    bsz.reinterpret_as_uint(), 32U, stream)
  guard rn is Ok(_) else { return Err(Unsupported("m5 batch final norm failed")) }
  let ko = match m5_kernel_for(f.kn.km, f.output_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  for b in 0..<bsz {
    let gl = launch_fused_gemv(ko, f.output_w,
                               ptr_off(f.batch_normed, b * f.dim),
                               f.logits, f.vocab, f.dim, stream)
    guard gl is Ok(_) else { return Err(Unsupported("m5 batch lmhead gemv failed")) }
    let tok = match m5_argmax_dev(f, f.logits) { Ok(t)=>t; Err(e)=>return Err(e) }
    out.push(tok)
  }
  Ok(out)
}

///| Free target device buffers/plane/scratch.
pub fn m5_target_free(f : M5TargetDev) -> Unit {
  if f.freed { return }
  f.freed = true
  for d in f.static_devs { ignore(dev_free(d)) }
  for d in f.kvks { ignore(dev_free(d)) }
  for d in f.kvvs { ignore(dev_free(d)) }
  for d in [f.hA, f.hB, f.ffn_buf, f.normed, f.logits, f.hl_v1, f.hl_i1,
            f.hl_v2, f.hl_i2, f.hl_result, f.batch_hA, f.batch_hB, f.batch_a,
            f.batch_ffn, f.batch_xn, f.batch_normed, f.batch_probs,
            f.batch_sel, f.batch_logits] {
    ignore(dev_free(d))
  }
  m5_attn_scratch_free(f.asc)
  moe_scratch_free(f.msc)
  hy_dense_scratch_free(f.dsc)
  plane_free(f.plane)
}
