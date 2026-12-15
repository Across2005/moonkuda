///| hy-mt3 48-layer end-to-end device forward (P2-5 v2).
///|
///| Embedding (BF16 row) -> 48 decoder layers (attention half + MoE/dense FFN
///| half + both residuals) -> final hidden + per-6-layer RMS norms. All
///| token independent weights are Tier 0 resident (attention, LM head,
///| embedding, shared experts, routers, dense layer-0 FFN); experts stream
///| through the weight plane slot ring. Anchored to the host composition
///| hv_attention_step + hv_ffn_forward (hyv3_forward semantics, pos = 0).

///| The 48-layer forward context.
pub struct HyForward {
  ka : HyAttnKernels
  km : MoEKernels
  plane : WeightPlane
  asc : HyAttnScratch
  msc : MoeScratch
  dsc : HyDenseScratch
  layers : Array[HyLayerWeights]
  kvks : Array[UInt64]
  kvvs : Array[UInt64]
  hA : UInt64
  hB : UInt64
  ffn_buf : UInt64
  embed_dev : UInt64
  staging : UInt64
  dim : Int
  nh : Int
  nkv : Int
  hd : Int
  fe : Int
  ff : Int
  n_exp : Int
  topk : Int
  kv_cap : Int
  n_layers : Int
  scale : Float
  eps : Float
}

///| Build the full forward: upload Tier 0, build every layer, allocate KV
///| and scratch. staging_bytes must cover the largest tensor (~28 MiB).
pub fn hy_forward_build(m : GgufMeta, path : String, n_layers : Int,
                         kv_cap : Int, staging_bytes : Int, stream : UInt64)
                         -> Result[HyForward, TransportError] {
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let half = 64
  let fe = 768
  let ff = 6912
  let n_exp = 128
  let topk = 8
  let q_dim = nh * hd
  let kv_dim = n_kv_dim(nkv, hd)
  let scale = gguf_float(m, "hy_v3.expert_weights_scale")
  let eps = gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let base : Float = 11158840.0
  let ka = match load_hy_attn_kernels() { Ok(x) => x; Err(e) => return Err(e) }
  let km = match load_moe_kernels() { Ok(x) => x; Err(e) => return Err(e) }
  let sres = pinned_alloc(staging_bytes.to_int64(), 0U, FixedArray::make(1, 0UL))
  guard sres is Ok(staging) else { return Err(Unsupported("forward staging alloc failed")) }
  let plane = plane_new(256 * 1024 * 1024, 256 * 1024 * 1024)
  let ring = match slot_ring_new(128, 2 * 1024 * 1024) { Ok(r) => r; Err(e) => return Err(e) }
  plane_attach_ring(plane, ring)
  let asc = match hy_attn_scratch_alloc(dim, q_dim, kv_dim, nh, kv_cap, half, kv_cap) {
    Ok(x) => x; Err(e) => return Err(e)
  }
  match hy_upload_rope_tables(asc.cos_tab, asc.sin_tab, base, half, kv_cap, stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let msc = match moe_scratch_alloc(dim, fe, n_exp) { Ok(x) => x; Err(e) => return Err(e) }
  let dsc = match hy_dense_scratch_alloc(dim, ff) { Ok(x) => x; Err(e) => return Err(e) }
  // Tier 0: embedding + LM head (token independent)
  let embed_dev = match hy_upload_tensor(m, "token_embd.weight", stream, staging, staging_bytes, plane) {
    Ok(x) => x; Err(e) => return Err(e)
  }
  match hy_upload_tensor(m, "output.weight", stream, staging, staging_bytes, plane) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  let layers : Array[HyLayerWeights] = []
  let kvks : Array[UInt64] = []
  let kvvs : Array[UInt64] = []
  for li in 0..<n_layers {
    let lw = match hy_layer_weights_build(m, li, stream, staging, staging_bytes, path, plane) {
      Ok(x) => x; Err(e) => return Err(e)
    }
    layers.push(lw)
    let kz = FixedArray::make(nkv * kv_cap * hd, (0.0 : Float))
    let kk = match upload_f32_zeros(kz, stream) { Ok(x) => x; Err(e) => return Err(e) }
    let vv = match upload_f32_zeros(kz, stream) { Ok(x) => x; Err(e) => return Err(e) }
    kvks.push(kk); kvvs.push(vv)
  }
  let hA = match upload_f32_zeros(FixedArray::make(dim, (0.0 : Float)), stream) { Ok(x) => x; Err(e) => return Err(e) }
  let hB = match upload_f32_zeros(FixedArray::make(dim, (0.0 : Float)), stream) { Ok(x) => x; Err(e) => return Err(e) }
  let ffn_buf = match upload_f32_zeros(FixedArray::make(dim, (0.0 : Float)), stream) { Ok(x) => x; Err(e) => return Err(e) }
  Ok({ ka: ka, km: km, plane: plane, asc: asc, msc: msc, dsc: dsc,
       layers: layers, kvks: kvks, kvvs: kvvs, hA: hA, hB: hB, ffn_buf: ffn_buf,
       embed_dev: embed_dev, staging: staging, dim: dim, nh: nh, nkv: nkv,
       hd: hd, fe: fe, ff: ff, n_exp: n_exp, topk: topk, kv_cap: kv_cap,
       n_layers: n_layers, scale: scale, eps: eps })
}

///| KV dim helper.
fn n_kv_dim(nkv : Int, hd : Int) -> Int {
  nkv * hd
}

///| Upload an F32 buffer (zero or otherwise) to a fresh device buffer.
fn upload_f32_zeros(v : FixedArray[Float], stream : UInt64) -> Result[UInt64, TransportError] {
  let n = v.length()
  let b = FixedArray::make(n * 4, (0 : Byte))
  for i in 0..<n {
    let bits = v[i].reinterpret_as_uint()
    b[i * 4] = (bits & 0xFFU).to_byte()
    b[i * 4 + 1] = ((bits >> 8) & 0xFFU).to_byte()
    b[i * 4 + 2] = ((bits >> 16) & 0xFFU).to_byte()
    b[i * 4 + 3] = ((bits >> 24) & 0xFFU).to_byte()
  }
  let hres = pinned_alloc((n * 4).to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return Err(Unsupported("zeros pinned alloc failed")) }
  if pinned_write(host, b, (n * 4).to_int64()) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("zeros pinned write failed"))
  }
  let out = FixedArray::make(1, 0UL)
  if dev_alloc((n * 4).to_int64(), out) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("zeros dev alloc failed"))
  }
  if pinned_h2d_async(host, out[0], (n * 4).to_int64(), stream) != 0 {
    ignore(pinned_release(host)); ignore(dev_free(out[0])); return Err(Unsupported("zeros H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host)); ignore(dev_free(out[0])); return Err(Unsupported("zeros sync failed"))
  }
  ignore(pinned_release(host))
  Ok(out[0])
}

///| Run the full forward for one token at position 0 (single-token anchor,
///| matching host hyv3_forward). Returns the final hidden and the RMS norms
///| recorded every 6 layers (and the last layer).
pub fn hy_forward_dev(f : HyForward, tok : Int, stream : UInt64)
                       -> Result[(FixedArray[Float], Array[Float]), TransportError] {
  let e = hy_embed_dev(f.embed_dev, f.hA, tok, f.dim, stream)
  guard e is Ok(_) else { return Err(Unsupported("forward embed failed")) }
  let mut cur = f.hA
  let mut other = f.hB
  let norms : Array[Float] = []
  for li in 0..<f.n_layers {
    let r = hy_layer_dev(f.ka, f.km, f.layers[li], f.asc, f.msc, f.dsc, f.plane,
                          cur, f.kvks[li], f.kvvs[li], f.ffn_buf, other, f.dim,
                          f.nh, f.nkv, f.hd, f.fe, f.ff, f.n_exp, f.topk, 0,
                          f.kv_cap, f.scale, f.eps, stream)
    match r {
      Ok(_) => ()
      Err(e) => return Err(Unsupported("forward layer " + li.to_string() + ": " + transport_error_string(e)))
    }
    if li % 6 == 0 || li == f.n_layers - 1 {
      if stream_sync(stream) != 0 { return Err(Unsupported("forward norm sync failed")) }
      let h = read_f32_dev(other, f.dim)
      let mut ss : Float = 0.0
      for i in 0..<f.dim { ss = ss + h[i] * h[i] }
      norms.push(@math.powf(ss / Float::from_int(f.dim), (0.5 : Float)))
    }
    let tmp = cur; cur = other; other = tmp
  }
  if stream_sync(stream) != 0 { return Err(Unsupported("forward final sync failed")) }
  let fin = read_f32_dev(cur, f.dim)
  Ok((fin, norms))
}

///| Read dim F32 values from a device buffer.
fn read_f32_dev(dev : UInt64, n : Int) -> FixedArray[Float] {
  let b = FixedArray::make(n * 4, (0 : Byte))
  ignore(dev_read_bytes(dev, b, (n * 4).to_int64()))
  let out = FixedArray::make(n, (0.0 : Float))
  for i in 0..<n {
    let bits = (b[i * 4].to_int() & 0xFF) | ((b[i * 4 + 1].to_int() & 0xFF) << 8) |
      ((b[i * 4 + 2].to_int() & 0xFF) << 16) | ((b[i * 4 + 3].to_int() & 0xFF) << 24)
    out[i] = Float::reinterpret_from_uint(bits.reinterpret_as_uint())
  }
  out
}

///| Free the whole forward context (Tier 0 + scratch + KV + ring + staging).
pub fn hy_forward_free(f : HyForward) -> Unit {
  hy_attn_scratch_free(f.asc)
  moe_scratch_free(f.msc)
  hy_dense_scratch_free(f.dsc)
  for d in f.kvks { ignore(dev_free(d)) }
  for d in f.kvvs { ignore(dev_free(d)) }
  ignore(dev_free(f.hA)); ignore(dev_free(f.hB)); ignore(dev_free(f.ffn_buf))
  plane_free_tier0(f.plane)
  plane_free(f.plane)
  ignore(pinned_release(f.staging))
}
