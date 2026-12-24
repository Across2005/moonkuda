///| MiniCPM5 + DSpark GPU speculative decoding.
///|
///| Target and draft both run on the device: target static weights + LM head
///| are Tier 0 resident and routed experts stream through WeightPlane; the
///| DSpark draft (5-layer Qwen3 BF16 backbone + fc + Markov/confidence heads)
///| is Tier 0 resident. KV caches, target hidden-layer capture and draft
///| proposal (7-token non-causal block + Markov chain + argmax) stay on device;
///| only 4-byte token ids and the 7x2048 hidden rows for confidence cross.

struct M5DraftLayerDev {
  attn_norm : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  o : UInt64
  q_norm : UInt64
  k_norm : UInt64
  ffn_norm : UInt64
  gate : UInt64
  up : UInt64
  down : UInt64
}

priv struct M5DraftPropDev {
  tokens : Array[Int]
}

pub struct M5DSparkGpuResult {
  tokens : Array[Int]
  proposals : Int
  accepted_draft : Int
  target_forwards : Int
  log : Array[String]
}

pub struct M5DSparkGpu {
  target : M5TargetDev
  draft_m : GgufMeta
  draft_path : String
  fc : UInt64
  enc_norm : UInt64
  out_norm : UInt64
  markov_w2 : UInt64
  markov_w1_off : Int64
  markov_w1_type : Int
  markov_w1_row_bytes : Int
  markov_rank : Int
  conf_w : FixedArray[Float]
  conf_b : Float
  has_conf : Bool
  dlayers : Array[M5DraftLayerDev]
  dkv_k : Array[UInt64]
  dkv_v : Array[UInt64]
  dasc : M5AttnScratch
  dhA : UInt64
  dhB : UInt64
  dhidden : UInt64
  qbuf : UInt64
  enc : UInt64
  enc2 : UInt64
  mbias : UInt64
  mcol : UInt64
  mvec : UInt64
  mvec_pin : UInt64
  vf : UInt64
  bxn : UInt64
  bk : UInt64
  bv : UInt64
  battn : UInt64
  bproj : UInt64
  bgate : UInt64
  bup : UInt64
  bact : UInt64
  dscore : UInt64
  dprob : UInt64
  block_size : Int
  mask_token_id : Int
  target_layers : Array[Int]
  draft_layers_n : Int
  dim : Int
  nh : Int
  nkv : Int
  hd : Int
  qdim : Int
  kvdim : Int
  ff : Int
  feat_dim : Int
  kv_cap : Int
  eps : Float
  draft_devs : Array[UInt64]
  mut freed : Bool
}

fn m5_sigmoid_f(x : Float) -> Float {
  Float::from_int(1) / (Float::from_int(1) + @math.expf(-x))
}

fn m5_host_dequant_row(path : String, file_off : Int64, ggml_type : Int,
                       row_index : Int, row_bytes : Int, row_len : Int)
  -> FixedArray[Float]? {
  let out = FixedArray::make(row_len, (0.0 : Float))
  let pb = gg_path_bytes(path)
  let off = file_off + row_index.to_int64() * row_bytes.to_int64()
  let got = @ffi.moonku_gguf_dequant(pb, path.length(), off, ggml_type, out, row_len)
  if got != row_len { return None }
  Some(out)
}

fn m5_dspark_host_conf(draft_path : String, off : Int64, ggml_type : Int,
                       n : Int) -> FixedArray[Float]? {
  let out = FixedArray::make(n, (0.0 : Float))
  let pb = gg_path_bytes(draft_path)
  let got = @ffi.moonku_gguf_dequant(pb, draft_path.length(), off, ggml_type, out, n)
  if got != n { return None }
  Some(out)
}

priv struct DSparkBuildTrack {
  mut target : M5TargetDev?
  mut staging : UInt64
  mut dasc : M5AttnScratch?
  mut mvec_pin : UInt64
  draft_devs : Array[UInt64]
  devs : Array[UInt64]
}

fn dspark_build_track_free(t : DSparkBuildTrack) -> Unit {
  for d in t.devs { ignore(dev_free(d)) }
  for d in t.draft_devs { ignore(dev_free(d)) }
  match t.dasc { Some(s) => m5_attn_scratch_free(s); None => () }
  if t.mvec_pin != 0UL { ignore(pinned_release(t.mvec_pin)) }
  if t.staging != 0UL { ignore(pinned_release(t.staging)) }
  match t.target { Some(tt) => m5_target_free(tt); None => () }
}

///| Build the combined GPU target + DSpark draft context.
pub fn m5_dspark_gpu_build(target_path : String, draft_path : String,
                           kv_cap : Int) -> Result[M5DSparkGpu, TransportError] {
  let tr : DSparkBuildTrack = {
    target: None, staging: 0UL, dasc: None, mvec_pin: 0UL,
    draft_devs: [], devs: [],
  }
  match m5_dspark_gpu_build_inner(target_path, draft_path, kv_cap, tr) {
    Ok(v) => Ok(v)
    Err(e) => { dspark_build_track_free(tr); Err(e) }
  }
}

fn m5_dspark_gpu_build_inner(target_path : String, draft_path : String,
                             kv_cap : Int, tr : DSparkBuildTrack)
                             -> Result[M5DSparkGpu, TransportError] {
  let draft_m = match read_gguf_meta(draft_path, 16 * 1024 * 1024) {
    Some(x) => x
    None => return Err(Unsupported("cannot read draft GGUF meta"))
  }
  let dpfx = draft_m.arch + "."
  let block_size = gguf_int(draft_m, dpfx + "block_size")
  if block_size <= 0 || block_size > 64 {
    return Err(Unsupported("invalid draft block_size"))
  }
  if block_size + 1 > M5_BATCH_MAX {
    return Err(Unsupported("draft block_size exceeds batch capacity"))
  }
  if block_size > 8 {
    return Err(Unsupported("draft block_size exceeds batched gemv capacity"))
  }
  let mut mask_token_id = gguf_int(draft_m, "tokenizer.ggml.mask_token_id")
  if mask_token_id < 0 { mask_token_id = 5 }
  let raw_layers = gguf_int_array(draft_m, dpfx + "target_layers")
  if raw_layers.length() == 0 {
    return Err(Unsupported("draft missing target_layers"))
  }
  let target_layers : Array[Int] = []
  for l in raw_layers {
    let out_layer = l - 1
    if out_layer < 0 { return Err(Unsupported("bad draft target layer")) }
    target_layers.push(out_layer)
  }
  let target = match m5_target_gpu_build(target_path, kv_cap, target_layers) {
    Ok(x) => x
    Err(e) => return Err(e)
  }
  tr.target = Some(target)
  let stream = target.stream
  let dim = gguf_int(draft_m, dpfx + "embedding_length")
  let nh = gguf_int(draft_m, dpfx + "attention.head_count")
  let nkv = gguf_int(draft_m, dpfx + "attention.head_count_kv")
  let hd = gguf_int(draft_m, dpfx + "attention.key_length")
  let ff = gguf_int(draft_m, dpfx + "feed_forward_length")
  let dl = gguf_int(draft_m, dpfx + "block_count")
  let eps = gguf_float(draft_m, dpfx + "attention.layer_norm_rms_epsilon")
  let theta = gguf_float(draft_m, dpfx + "rope.freq_base")
  if dim != target.dim || nh <= 0 || nkv <= 0 || hd <= 0 || ff <= 0 || dl <= 0 {
    return Err(Unsupported("invalid draft geometry"))
  }
  let feat_dim = target_layers.length() * target.dim
  // upload draft tensors (all Tier 0 resident)
  let staging_bytes = 75497472 // 72 MiB > largest uploaded draft tensor 66.8 MB
  let staging = match pinned_alloc(staging_bytes.to_int64(), 0U,
                                   FixedArray::make(1, 0UL)) {
    Ok(x) => x
    Err(e) => return Err(e)
  }
  tr.staging = staging
  let draft_devs = tr.draft_devs
  let up = fn(m : GgufMeta, name : String) -> Result[(UInt64, Int), TransportError] {
    m5_upload(m, name, stream, staging, staging_bytes, draft_devs)
  }
  let fcu = match up(draft_m, "fc.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
  let enc_norm = match up(draft_m, "enc.output_norm.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
  let out_norm = match up(draft_m, "output_norm.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
  // markov_w1 stays on disk: only one 256-value row (512 B BF16) is needed
  // per proposal slot, dequantized on the host and copied into f.mvec.
  let mw2 = match up(draft_m, "markov_w2.weight") { Ok(x)=>x; Err(e)=>return Err(e) }
  let mw1_t = match gguf_tensor(draft_m, "markov_w1.weight") {
    Some(t) => t
    None => return Err(Unsupported("missing markov_w1.weight"))
  }
  let mw1_dims = tensor_dims(mw1_t)
  if mw1_dims.length() < 2 { return Err(Unsupported("bad markov_w1 dims")) }
  let markov_rank = mw1_dims[0]
  let (mbe, mbs) = block_geom(tensor_ggml_type(mw1_t))
  if mbe <= 0 || markov_rank % mbe != 0 {
    return Err(Unsupported("bad markov_w1 geometry"))
  }
  let mw1_row_bytes = (markov_rank / mbe) * mbs
  let has_conf = gguf_tensor(draft_m, "conf_proj.weight") is Some(_)
  let conf_w : FixedArray[Float] = if has_conf {
    let t = match gguf_tensor(draft_m, "conf_proj.weight") {
      Some(x) => x
      None => return Err(Unsupported("missing conf_proj.weight"))
    }
    let n = dim + markov_rank
    let off = tensor_file_offset(draft_m, t)
    match m5_dspark_host_conf(draft_path, off, tensor_ggml_type(t), n) {
      Some(x) => x
      None => return Err(Unsupported("conf_proj weight read failed"))
    }
  } else {
    FixedArray::make(1, (0.0 : Float))
  }
  let conf_b : Float = if has_conf {
    let t = match gguf_tensor(draft_m, "conf_proj.bias") {
      Some(x) => x
      None => return Err(Unsupported("missing conf_proj.bias"))
    }
    let off = tensor_file_offset(draft_m, t)
    match m5_dspark_host_conf(draft_path, off, tensor_ggml_type(t), 1) {
      Some(x) => if x.length() > 0 { x[0] } else { 0.0 }
      None => return Err(Unsupported("conf_proj bias read failed"))
    }
  } else { 0.0 }
  let dlayers : Array[M5DraftLayerDev] = []
  for li in 0..<dl {
    let pre = "blk." + li.to_string() + "."
    let an = match up(draft_m, pre + "attn_norm.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let q = match up(draft_m, pre + "attn_q.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let k = match up(draft_m, pre + "attn_k.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let v = match up(draft_m, pre + "attn_v.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let o = match up(draft_m, pre + "attn_output.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let qn = match up(draft_m, pre + "attn_q_norm.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let knw = match up(draft_m, pre + "attn_k_norm.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let fnw = match up(draft_m, pre + "ffn_norm.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let gate = match up(draft_m, pre + "ffn_gate.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let upw = match up(draft_m, pre + "ffn_up.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    let down = match up(draft_m, pre + "ffn_down.weight") { Ok(x)=>x.0; Err(e)=>return Err(e) }
    dlayers.push({
      attn_norm: an, q: q, k: k, v: v, o: o, q_norm: qn, k_norm: knw,
      ffn_norm: fnw, gate: gate, up: upw, down: down,
    })
  }
  ignore(pinned_release(staging))
  tr.staging = 0UL
  let qdim = nh * hd
  let kvdim = nkv * hd
  let half = hd / 2
  let dasc = match m5_attn_scratch_alloc(dim, qdim, kvdim, nh, kv_cap, half) {
    Ok(x)=>x; Err(e)=>return Err(e)
  }
  tr.dasc = Some(dasc)
  match hy_upload_rope_tables(dasc.cos_tab, dasc.sin_tab, theta, half, kv_cap, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let base_alloc_zero = m5_alloc_zero
  let m5_alloc_zero = fn(n : Int, s : UInt64) -> Result[UInt64, TransportError] {
    match base_alloc_zero(n, s) {
      Ok(p) => { tr.devs.push(p); Ok(p) }
      Err(e) => Err(e)
    }
  }
  let dkv_k : Array[UInt64] = []
  let dkv_v : Array[UInt64] = []
  for _ in 0..<dl {
    let kz = nkv * kv_cap * hd
    let kk = match m5_alloc_zero(kz, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
    let vv = match m5_alloc_zero(kz, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
    dkv_k.push(kk)
    dkv_v.push(vv)
  }
  let dhA = match m5_alloc_zero(block_size * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let dhB = match m5_alloc_zero(block_size * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let dhidden = match m5_alloc_zero(block_size * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let qbuf = match m5_alloc_zero(block_size * qdim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let enc = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let enc2 = match m5_alloc_zero(dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let mbias = match m5_alloc_zero(target.vocab, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let mcol = match m5_alloc_zero(target.vocab, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let mvec = match m5_alloc_zero(markov_rank, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let mvec_pin = match pinned_alloc((markov_rank * 4).to_int64(), 0U,
                                    FixedArray::make(1, 0UL)) {
    Ok(x)=>x; Err(e)=>return Err(e)
  }
  tr.mvec_pin = mvec_pin
  let vf = match m5_alloc_zero((block_size + 1) * feat_dim, stream) {
    Ok(x)=>x; Err(e)=>return Err(e)
  }
  let bxn = match m5_alloc_zero(block_size * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bk = match m5_alloc_zero(block_size * kvdim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bv = match m5_alloc_zero(block_size * kvdim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let battn = match m5_alloc_zero(block_size * qdim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bproj = match m5_alloc_zero(block_size * dim, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bgate = match m5_alloc_zero(block_size * ff, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bup = match m5_alloc_zero(block_size * ff, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let bact = match m5_alloc_zero(block_size * ff, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let dscore = match m5_alloc_zero(block_size * nh * kv_cap, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  let dprob = match m5_alloc_zero(block_size * nh * kv_cap, stream) { Ok(x)=>x; Err(e)=>return Err(e) }
  // Draft weights are Tier-0 resident (~858 MB). Recompute the target expert
  // cache budget from the free VRAM left after draft + draft scratch uploads
  // so the target tier-1 cache never overcommits the 8 GB device.
  let gf = FixedArray::make(1, 0UL)
  let gt = FixedArray::make(1, 0UL)
  if mem_get_info(gf, gt) == 0 {
    let free64 = gf[0].reinterpret_as_int64()
    // Keep 768 MiB of headroom for the desktop/WDDM and use the rest of the
    // free VRAM for the target expert cache (was capped at 4.2 GB).
    let avail = if free64 > 805306368L { free64 - 805306368L } else { 0L }
    let pool = if avail > 5600000000L { 5600000000L } else { avail }
    plane_set_tier1_budget(target.plane, pool)
  }
  Ok({
    target: target, draft_m: draft_m, draft_path: draft_path,
    fc: fcu.0, enc_norm: enc_norm.0, out_norm: out_norm.0,
    markov_w2: mw2.0,
    markov_w1_off: tensor_file_offset(draft_m, mw1_t),
    markov_w1_type: tensor_ggml_type(mw1_t),
    markov_w1_row_bytes: mw1_row_bytes, markov_rank: markov_rank,
    conf_w: conf_w, conf_b: conf_b, has_conf: has_conf, dlayers: dlayers,
    dkv_k: dkv_k, dkv_v: dkv_v, dasc: dasc,
    dhA: dhA, dhB: dhB, dhidden: dhidden, qbuf: qbuf, enc: enc, enc2: enc2,
    mbias: mbias, mcol: mcol, mvec: mvec, mvec_pin: mvec_pin, vf: vf,
    bxn: bxn, bk: bk, bv: bv, battn: battn, bproj: bproj,
    bgate: bgate, bup: bup, bact: bact, dscore: dscore, dprob: dprob,
    block_size: block_size, mask_token_id: mask_token_id,
    target_layers: target_layers, draft_layers_n: dl, dim: dim, nh: nh,
    nkv: nkv, hd: hd, qdim: qdim, kvdim: kvdim, ff: ff, feat_dim: feat_dim,
    kv_cap: kv_cap, eps: eps, draft_devs: draft_devs, freed: false,
  })
}

///| Encode the feature vector currently at f.vf and inject into draft KV at pos.
fn m5_draft_encode_inject_at(f : M5DSparkGpu, feat_dev : UInt64, pos : Int)
  -> Result[Unit, TransportError] {
  let stream = f.target.stream
  let km = f.target.kn.km
  let g1 = launch_fused_gemv(km.fbf16, f.fc, feat_dev, f.enc,
                               f.dim, f.feat_dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("draft fc gemv failed")) }
  let r1 = launch(km.rms, [f.enc, f.enc_norm, f.enc2,
                             f.dim.to_uint64(), f32p(f.eps)], 1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("draft enc norm failed")) }
  let half = f.hd / 2
  let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(f.hd), (0.5 : Float))
  ignore(inv_sqrt)
  for li in 0..<f.draft_layers_n {
    let lw = f.dlayers[li]
    let gk = launch_fused_gemv(km.fbf16, lw.k, f.enc2, f.dasc.k,
                                 f.kvdim, f.dim, stream)
    guard gk is Ok(_) else { return Err(Unsupported("draft k_proj failed")) }
    let rk = launch(km.rms, [f.dasc.k, lw.k_norm, f.dasc.k,
                               f.hd.to_uint64(), f32p(f.eps)],
                      f.nkv.reinterpret_as_uint(), 32U, stream)
    guard rk is Ok(_) else { return Err(Unsupported("draft k_norm failed")) }
    let rope = launch(f.target.kn.rope,
      [f.dasc.k, f.dasc.kr, f.dasc.cos_tab, f.dasc.sin_tab, pos.to_uint64(),
       f.hd.to_uint64(), half.to_uint64()],
      f.nkv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
    guard rope is Ok(_) else { return Err(Unsupported("draft k rope failed")) }
    let gv = launch_fused_gemv(km.fbf16, lw.v, f.enc2, f.dasc.v,
                                 f.kvdim, f.dim, stream)
    guard gv is Ok(_) else { return Err(Unsupported("draft v_proj failed")) }
    let kw = launch(f.target.kn.kvwrite,
      [f.dkv_k[li], f.dkv_v[li], f.dasc.kr, f.dasc.v, pos.to_uint64(),
       f.kv_cap.to_uint64(), f.hd.to_uint64()],
      f.nkv.reinterpret_as_uint(), f.hd.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else { return Err(Unsupported("draft kv write failed")) }
  }
  Ok(())
}

///| Draft 7-token block forward, writing final normed hidden into f.dhidden.
///| Batched across block tokens: one batched BF16 GEMV per projection loads
///| the draft weights once for all bsz tokens, norms cover all rows in one
///| launch, and non-causal attention is one fused multi-head kernel.
fn m5_draft_block_hidden(f : M5DSparkGpu, start_pos : Int, anchor_tok : Int)
  -> Result[Unit, TransportError] {
  let stream = f.target.stream
  let km = f.target.kn.km
  let bsz = f.block_size
  if bsz > 8 {
    return Err(Unsupported("draft block_size exceeds batched kernel capacity"))
  }
  let dim = f.dim
  let half = f.hd / 2
  let block = 256
  let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(f.hd), (0.5 : Float))
  for b in 0..<bsz {
    let tok = if b == 0 { anchor_tok } else { f.mask_token_id }
    match m5_embed_upload(f.target.m, f.target.path, tok,
                          ptr_off(f.dhA, b * dim), dim, stream) {
      Ok(_) => ()
      Err(e) => return Err(e)
    }
  }
  let mut cur = f.dhA
  let mut other = f.dhB
  let seq_total = start_pos + bsz
  if seq_total > f.kv_cap {
    return Err(Unsupported("draft block exceeds kv capacity"))
  }
  let kbf = f.target.kn.fbf16_batch
  let group = f.nh / f.nkv
  for li in 0..<f.draft_layers_n {
    let lw = f.dlayers[li]
    let r1 = launch(km.rms, [cur, lw.attn_norm, f.bxn,
                               dim.to_uint64(), f32p(f.eps)],
                      bsz.reinterpret_as_uint(), 32U, stream)
    guard r1 is Ok(_) else { return Err(Unsupported("draft attn norm failed")) }
    let gq = launch_gemv_bf16_batch(kbf, lw.q, f.bxn, f.qbuf,
                                      f.qdim, dim, bsz, stream)
    let gk = launch_gemv_bf16_batch(kbf, lw.k, f.bxn, f.bk,
                                      f.kvdim, dim, bsz, stream)
    let gv = launch_gemv_bf16_batch(kbf, lw.v, f.bxn, f.bv,
                                      f.kvdim, dim, bsz, stream)
    guard gq is Ok(_) && gk is Ok(_) && gv is Ok(_) else {
      return Err(Unsupported("draft qkv proj failed"))
    }
    let rq = launch(km.rms, [f.qbuf, lw.q_norm, f.qbuf,
                               f.hd.to_uint64(), f32p(f.eps)],
                      (bsz * f.nh).reinterpret_as_uint(), 32U, stream)
    let rk = launch(km.rms, [f.bk, lw.k_norm, f.bk,
                               f.hd.to_uint64(), f32p(f.eps)],
                      (bsz * f.nkv).reinterpret_as_uint(), 32U, stream)
    guard rq is Ok(_) && rk is Ok(_) else {
      return Err(Unsupported("draft qk norm failed"))
    }
    for b in 0..<bsz {
      let pos = start_pos + b
      let ropeq = launch(f.target.kn.rope,
        [ptr_off(f.qbuf, b * f.qdim), ptr_off(f.qbuf, b * f.qdim),
         f.dasc.cos_tab, f.dasc.sin_tab, pos.to_uint64(),
         f.hd.to_uint64(), half.to_uint64()],
        f.nh.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
      guard ropeq is Ok(_) else { return Err(Unsupported("draft q rope failed")) }
      let ropek = launch(f.target.kn.rope,
        [ptr_off(f.bk, b * f.kvdim), ptr_off(f.bk, b * f.kvdim),
         f.dasc.cos_tab, f.dasc.sin_tab, pos.to_uint64(),
         f.hd.to_uint64(), half.to_uint64()],
        f.nkv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
      guard ropek is Ok(_) else { return Err(Unsupported("draft k rope failed")) }
      let kw = launch(f.target.kn.kvwrite,
        [f.dkv_k[li], f.dkv_v[li], ptr_off(f.bk, b * f.kvdim),
         ptr_off(f.bv, b * f.kvdim), pos.to_uint64(),
         f.kv_cap.to_uint64(), f.hd.to_uint64()],
        f.nkv.reinterpret_as_uint(), f.hd.reinterpret_as_uint(), stream)
      guard kw is Ok(_) else { return Err(Unsupported("draft kv write failed")) }
    }
    let am = launch(f.target.kn.attn_blk,
      [f.qbuf, f.dkv_k[li], f.dkv_v[li], f.battn, f.dscore, f.dprob,
       seq_total.to_uint64(), f.kv_cap.to_uint64(), f.hd.to_uint64(),
       group.to_uint64(), f.nh.to_uint64(), f32p(inv_sqrt)],
      (bsz * f.nh).reinterpret_as_uint(), 32U, stream)
    guard am is Ok(_) else { return Err(Unsupported("draft block attn failed")) }
    let g_o = launch_gemv_bf16_batch(kbf, lw.o, f.battn, f.bproj,
                                       dim, f.qdim, bsz, stream)
    guard g_o is Ok(_) else { return Err(Unsupported("draft o_proj failed")) }
    let total = bsz * dim
    let a1 = launch(km.add, [cur, f.bproj, other, total.to_uint64()],
                      grid_for(total, block), block.reinterpret_as_uint(), stream)
    guard a1 is Ok(_) else { return Err(Unsupported("draft residual1 failed")) }
    let r2 = launch(km.rms, [other, lw.ffn_norm, f.bxn,
                               dim.to_uint64(), f32p(f.eps)],
                      bsz.reinterpret_as_uint(), 32U, stream)
    guard r2 is Ok(_) else { return Err(Unsupported("draft ffn norm failed")) }
    let gg = launch_gemv_bf16_batch(kbf, lw.gate, f.bxn, f.bgate,
                                      f.ff, dim, bsz, stream)
    let gu = launch_gemv_bf16_batch(kbf, lw.up, f.bxn, f.bup,
                                      f.ff, dim, bsz, stream)
    guard gg is Ok(_) && gu is Ok(_) else {
      return Err(Unsupported("draft ffn gate/up failed"))
    }
    let total_ff = bsz * f.ff
    let sg = launch(km.silu_mul, [f.bgate, f.bup, f.bact,
                                    total_ff.to_uint64()],
                      grid_for(total_ff, block), block.reinterpret_as_uint(),
                      stream)
    guard sg is Ok(_) else { return Err(Unsupported("draft ffn silu failed")) }
    let gd = launch_gemv_bf16_batch(kbf, lw.down, f.bact, f.bproj,
                                      dim, f.ff, bsz, stream)
    guard gd is Ok(_) else { return Err(Unsupported("draft ffn down failed")) }
    let a2 = launch(km.add, [other, f.bproj, other, total.to_uint64()],
                      grid_for(total, block), block.reinterpret_as_uint(), stream)
    guard a2 is Ok(_) else { return Err(Unsupported("draft residual2 failed")) }
    let tmp = cur; cur = other; other = tmp
  }
  // 5 layers (odd): cur holds the final hidden
  let rn = launch(km.rms, [cur, f.out_norm, f.dhidden,
                             dim.to_uint64(), f32p(f.eps)],
                    bsz.reinterpret_as_uint(), 32U, stream)
  guard rn is Ok(_) else { return Err(Unsupported("draft final norm failed")) }
  Ok(())
}

///| Draft proposal: block forward + Markov chain greedy + confidence head.
fn m5_dspark_gpu_propose(f : M5DSparkGpu, start_pos : Int, anchor : Int,
                         max_drafts : Int, p_min : Float)
  -> Result[M5DraftPropDev, TransportError] {
  match m5_draft_block_hidden(f, start_pos, anchor) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let stream = f.target.stream
  let km = f.target.kn.km
  let vocab = f.target.vocab
  let want = if max_drafts < f.block_size { max_drafts } else { f.block_size }
  let ko = match m5_kernel_for(km, f.target.output_t) { Ok(k)=>k; Err(e)=>return Err(e) }
  let tokens : Array[Int] = []
  let mut prev = anchor
  // Confidence head runs on host per slot (hidden_i + markov_w1[prev_i]).
  // Check it BEFORE the slot's LM head + argmax so an unconfident prefix
  // truncates the remaining proposals' LM-head GEMVs too.
  let use_conf = f.has_conf && p_min > (0.0 : Float)
  let hbuf = if use_conf { read_f32_dev(f.dhidden, want * f.dim) } else {
    FixedArray::make(1, (0.0 : Float))
  }
  for i in 0..<want {
    // One host dequant per slot feeds both the confidence head and (via a
    // 512 B pinned upload) the markov_w2 GEMV; the full 66.8 MB markov_w1
    // tensor is no longer uploaded to device memory.
    let mrow = match m5_host_dequant_row(f.draft_path, f.markov_w1_off,
                                          f.markov_w1_type, prev,
                                          f.markov_w1_row_bytes,
                                          f.markov_rank) {
      Some(x) => x
      None => return Err(Unsupported("markov_w1 host row failed"))
    }
    if use_conf {
      let mut dot : Float = f.conf_b
      for j in 0..<f.dim { dot = dot + hbuf[i * f.dim + j] * f.conf_w[j] }
      for j in 0..<f.markov_rank {
        dot = dot + mrow[j] * f.conf_w[f.dim + j]
      }
      if m5_sigmoid_f(dot) < p_min { break }
    }
    if pinned_write_f32(f.mvec_pin, mrow, (f.markov_rank * 4).to_int64()) != 0 {
      return Err(Unsupported("markov row pinned write failed"))
    }
    if pinned_h2d_async(f.mvec_pin, f.mvec,
                        (f.markov_rank * 4).to_int64(), stream) != 0 {
      return Err(Unsupported("markov row H2D failed"))
    }
    let hid = ptr_off(f.dhidden, i * f.dim)
    let gl = launch_fused_gemv(ko, f.target.output_w, hid, f.target.logits,
                                 vocab, f.dim, stream)
    guard gl is Ok(_) else { return Err(Unsupported("draft lmhead gemv failed")) }
    let gb = launch_fused_gemv(km.fbf16, f.markov_w2, f.mvec, f.mbias,
                                 vocab, f.markov_rank, stream)
    guard gb is Ok(_) else { return Err(Unsupported("draft markov w2 gemv failed")) }
    let ga = launch(km.add, [f.target.logits, f.mbias, f.mcol, vocab.to_uint64()],
                       grid_for(vocab, 256), 256U, stream)
    guard ga is Ok(_) else { return Err(Unsupported("draft markov bias add failed")) }
    let tok = match m5_argmax_dev(f.target, f.mcol) { Ok(t)=>t; Err(e)=>return Err(e) }
    tokens.push(tok)
    prev = tok
  }
  Ok({ tokens: tokens })
}

fn m5_dspark_cycle_log(cycle : Int, start : Int, draft : Array[Int],
                       accepted : Int, next_tok : Int) -> String {
  let mut ds = "["
  for i, t in draft {
    if i > 0 { ds = ds + "," }
    ds = ds + t.to_string()
  }
  ds = ds + "]"
  "CYCLE " + cycle.to_string() + " start=" + start.to_string() +
  " drafts=" + ds + " accepted=" + accepted.to_string() +
  " next=" + next_tok.to_string()
}

///| Internal implementation; `use_batch` selects batched layer-major target
///| verification (shared expert-slice loads) or sequential early-stop verify.
fn m5_dspark_gpu_generate_impl(f : M5DSparkGpu, prompt : Array[Int],
                               max_new : Int, p_min : Float, use_batch : Bool)
  -> Result[M5DSparkGpuResult, TransportError] {
  let out : Array[Int] = []
  let log : Array[String] = []
  let mut draft_ms : Int64 = 0L
  let mut verify_ms : Int64 = 0L
  let mut inject_ms : Int64 = 0L
  let t_start = @ffi.moonku_time_ms()
  if prompt.length() == 0 || max_new <= 0 {
    return Ok({ tokens: out, proposals: 0, accepted_draft: 0,
                target_forwards: 0, log: log })
  }
  if prompt.length() + max_new + f.block_size > f.kv_cap {
    return Err(Unsupported("prompt+max_new+block exceeds kv_cap"))
  }
  let target = f.target
  // Short generations: speculative verification overhead (draft block + extra
  // target positions + draft KV injections) outweighs acceptance when only a
  // few tokens are requested. Keep the batched prompt prefill (shared static
  // weights for long prompts) and continue with plain greedy target decoding.
  if use_batch && max_new <= 8 {
    let out2 : Array[Int] = []
    let mut pos = 0
    let mut anchor = 0
    let chunk_max = target.max_batch
    let mut forwards = 0
    while pos < prompt.length() {
      let left = prompt.length() - pos
      let c = if left < chunk_max { left } else { chunk_max }
      let chunk : Array[Int] = []
      for j in 0..<c { chunk.push(prompt[pos + j]) }
      let next_ids = match m5_target_forward_batch(target, chunk, pos, 0UL) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      forwards += c
      anchor = next_ids[c - 1]
      pos += c
    }
    out2.push(anchor)
    let mut cur = anchor
    let mut p = prompt.length()
    while out2.length() < max_new {
      match m5_target_forward(target, cur, p, 0UL) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      p += 1
      forwards += 1
      cur = match m5_target_lmhead_argmax(target) {
        Ok(t) => t
        Err(e) => return Err(e)
      }
      out2.push(cur)
    }
    log.push("SHORT max_new<=8: batched prompt prefill + greedy target (no draft)")
    return Ok({ tokens: out2, proposals: 0, accepted_draft: 0,
                target_forwards: forwards, log: log })
  }
  let mut target_forwards = 0
  let mut anchor0 = 0
  if use_batch {
    // Prompt prefill in chunks that fit the captured-feature slot buffer;
    // position capture rows are injected into the draft KV per chunk.
    let chunk_max = if f.block_size + 1 < target.max_batch {
      f.block_size + 1
    } else {
      target.max_batch
    }
    let mut p0 = 0
    while p0 < prompt.length() {
      let left = prompt.length() - p0
      let c = if left < chunk_max { left } else { chunk_max }
      let chunk : Array[Int] = []
      for j in 0..<c { chunk.push(prompt[p0 + j]) }
      let next_ids = match m5_target_forward_batch(target, chunk, p0, f.vf) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      target_forwards += c
      if p0 + c == prompt.length() { anchor0 = next_ids[c - 1] }
      for j in 0..<c {
        let fslot = ptr_off(f.vf, j * f.feat_dim)
        match m5_draft_encode_inject_at(f, fslot, p0 + j) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
      }
      p0 += c
    }
  } else {
    let mut pos = 0
    for t in prompt {
      match m5_target_forward(target, t, pos, f.vf) { Ok(_)=>(); Err(e)=>return Err(e) }
      match m5_draft_encode_inject_at(f, f.vf, pos) { Ok(_)=>(); Err(e)=>return Err(e) }
      target_forwards += 1
      pos += 1
    }
    anchor0 = match m5_target_lmhead_argmax(target) {
      Ok(x) => x
      Err(e) => return Err(e)
    }
  }
  out.push(anchor0)
  let mut anchor = anchor0
  let mut start = prompt.length()
  let mut proposals = 0
  let mut accepted_total = 0
  while out.length() < max_new {
    let remaining = max_new - out.length()
    // Last remaining token: no draft block; a single target forward suffices.
    if remaining == 1 {
      match m5_target_forward(target, anchor, start, f.vf) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
      target_forwards += 1
      let nt = match m5_target_lmhead_argmax(target) {
        Ok(t) => t
        Err(e) => return Err(e)
      }
      out.push(nt)
      break
    }
    // Reserve one slot for the target correction/reward token so a fully
    // accepted block cannot overshoot max_new.
    let budget = remaining - 1
    let max_drafts = if budget < f.block_size { budget } else { f.block_size }
    let td0 = @ffi.moonku_time_ms()
    let prop = match m5_dspark_gpu_propose(f, start, anchor, max_drafts, p_min) {
      Ok(p) => p
      Err(e) => return Err(e)
    }
    draft_ms += @ffi.moonku_time_ms() - td0
    let tv0 = @ffi.moonku_time_ms()
    let n_draft = prop.tokens.length()
    let mut k = 0
    let mut next_token = 0
    if use_batch {
      // Layer-major batched verification: all verify positions share static
      // weights and unique routed-expert slices; target KV/capture follow the
      // same position order as sequential verification.
      let verify_toks : Array[Int] = [anchor]
      for t in prop.tokens { verify_toks.push(t) }
      let next_ids = match
        m5_target_forward_batch(target, verify_toks, start, f.vf) {
        Ok(v) => v
        Err(e) => return Err(e)
      }
      target_forwards += verify_toks.length()
      while k < n_draft && next_ids[k] == prop.tokens[k] { k += 1 }
      next_token = next_ids[k]
    } else {
      // Early-stop verification: run target forwards until the first draft
      // mismatch. Only the matched prefix and the correction token position
      // are executed; rejected tails are never forwarded.
      let mut matched = true
      while k < n_draft && matched {
        let tok = if k == 0 { anchor } else { prop.tokens[k - 1] }
        let fslot = ptr_off(f.vf, k * f.feat_dim)
        match m5_target_forward(target, tok, start + k, fslot) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
        target_forwards += 1
        let nt = match m5_target_lmhead_argmax(target) {
          Ok(t) => t
          Err(e) => return Err(e)
        }
        if nt == prop.tokens[k] {
          k += 1
        } else {
          next_token = nt
          matched = false
        }
      }
      if matched {
        // All drafts accepted (or zero drafts): one bonus target forward yields
        // the next anchor token at position start + k.
        let bonus_tok = if k == 0 { anchor } else { prop.tokens[k - 1] }
        let fslot = ptr_off(f.vf, k * f.feat_dim)
        match m5_target_forward(target, bonus_tok, start + k, fslot) {
          Ok(_) => ()
          Err(e) => return Err(e)
        }
        target_forwards += 1
        next_token = match m5_target_lmhead_argmax(target) {
          Ok(t) => t
          Err(e) => return Err(e)
        }
      }
    }
    verify_ms += @ffi.moonku_time_ms() - tv0
    accepted_total += k
    for i in 0..<k { out.push(prop.tokens[i]) }
    out.push(next_token)
    proposals += 1
    log.push(m5_dspark_cycle_log(proposals, start, prop.tokens, k, next_token))
    // Features for positions start .. start+k were produced by the forwards
    // above (anchor + accepted drafts); inject them into the draft context KV.
    let ti0 = @ffi.moonku_time_ms()
    for i in 0..<=k {
      let fslot = ptr_off(f.vf, i * f.feat_dim)
      match m5_draft_encode_inject_at(f, fslot, start + i) {
        Ok(_) => ()
        Err(e) => return Err(e)
      }
    }
    inject_ms += @ffi.moonku_time_ms() - ti0
    start = start + k + 1
    anchor = next_token
  }
  let total_ms = @ffi.moonku_time_ms() - t_start
  let prompt_plus_tail = total_ms - draft_ms - verify_ms - inject_ms
  log.push(
    "PHASES total_ms=\{total_ms} draft_ms=\{draft_ms} verify_ms=\{verify_ms}" +
    " inject_ms=\{inject_ms} other_ms=\{prompt_plus_tail}",
  )
  let trimmed : Array[Int] = []
  for i in 0..<max_new { if i < out.length() { trimmed.push(out[i]) } }
  Ok({ tokens: trimmed, proposals: proposals,
       accepted_draft: accepted_total, target_forwards: target_forwards,
       log: log })
}

///| Native GPU DSpark greedy speculative decoding over MiniCPM5.
pub fn m5_dspark_gpu_generate(f : M5DSparkGpu, prompt : Array[Int],
                              max_new : Int, p_min : Float)
  -> Result[M5DSparkGpuResult, TransportError] {
  m5_dspark_gpu_generate_impl(f, prompt, max_new, p_min, false)
}

///| Same as `m5_dspark_gpu_generate` but using batched target verification.
pub fn m5_dspark_gpu_generate_batch(f : M5DSparkGpu, prompt : Array[Int],
                                    max_new : Int, p_min : Float)
  -> Result[M5DSparkGpuResult, TransportError] {
  m5_dspark_gpu_generate_impl(f, prompt, max_new, p_min, true)
}

///| WeightPlane residency/reuse counters for the combined context.
pub fn m5_dspark_gpu_plane_stats(f : M5DSparkGpu) -> String {
  plane_stats(f.target.plane)
}

///| Free GPU DSpark context (target + draft).
pub fn m5_dspark_gpu_free(f : M5DSparkGpu) -> Unit {
  if f.freed { return }
  f.freed = true
  m5_target_free(f.target)
  for d in f.draft_devs { ignore(dev_free(d)) }
  for d in f.dkv_k { ignore(dev_free(d)) }
  for d in f.dkv_v { ignore(dev_free(d)) }
  for d in [f.dhA, f.dhB, f.dhidden, f.qbuf, f.enc, f.enc2,
            f.mbias, f.mcol, f.mvec, f.vf, f.bxn, f.bk, f.bv, f.battn,
            f.bproj, f.bgate, f.bup, f.bact, f.dscore, f.dprob] {
    ignore(dev_free(d))
  }
  ignore(pinned_release(f.mvec_pin))
  m5_attn_scratch_free(f.dasc)
}
