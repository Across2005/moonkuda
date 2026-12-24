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
  // LM head (P2-7): untied output.weight (Tier 0) + final norm weight +
  // argmax kernels + scratch. Only the 4-byte token id is read back.
  fout : UInt64
  onorm : UInt64
  a1 : KernelHandle
  a2 : KernelHandle
  a3 : KernelHandle
  hl_normed : UInt64
  hl_logits : UInt64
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
  fe : Int
  ff : Int
  n_exp : Int
  topk : Int
  kv_cap : Int
  n_layers : Int
  scale : Float
  eps : Float
  mut freed : Bool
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
  // L21 step 5: the forward context uses the plane in its L18-intended
  // shape — a multi-GB Tier 1 VRAM hot pool + 256 MiB Tier 2 pinned.
  // No slot ring here: the ring (R3-04 cap 256 MiB) is a zero-alloc
  // TRANSFER WINDOW, not the hot cache; as a hot pool it capped residency
  // at 42 experts per token set of 376 and forced 100% misses (1.6 tok/s).
  // The budget is dynamic: free VRAM is re-probed per build (L18 §5).
  // 1.9 GB tier1: MoonBit Int is 32-bit and the plane tier1 byte counter
  // is still Int, so this build stays below 2 GiB (structural Int64
  // widening of tier1/2 accounting is a separate L21 follow-up).
  // L27-S0(c): construction budget is the proven 1.9 GB FLOOR only; the
  // final Tier 1 size is computed at the end of this build from the real
  // free VRAM once Tier 0 + scratch are resident (see S0-BUDGET below).
  // This replaces the P6 hardcoded 3.3 GB whose alloc-failure paths were
  // the E/G crash surface. Target on this host stays ~3.3 GB (~3000
  // slices > the 1128-entry working set, the L14 ceiling precondition),
  // but now it degrades instead of faulting when the desktop squeezes.
  // Tier 2 stays 300 MB (the 1.45 GB RAM experiment proved capacity
  // there useless, hits2 69).
  let plane = plane_new64(1900000000L, 300000000L)
  // L25-Y: attach the background reader sized from the auto-derived profile
  // (hub rule: descriptors cross the FFI, bytes never touch the heap). A
  // missing profile or failed init leaves the plane reader-less (legacy
  // synchronous misses), never a partial state.
  let prof = match profile_from_gguf(m) {
    Ok(x) => x
    Err(_) => return Err(Unsupported("profile derivation failed for " + m.arch))
  }
  let slot_b = if prof.max_slice_bytes > 65536 {
    (prof.max_slice_bytes + 65535) / 65536 * 65536
  } else {
    131072
  }
  ignore(plane_attach_reader(plane, path, 48, slot_b))
  // L25-Z finding (2026-12-15): binary hist keep-warm measured WORSE than
  // plain LRU (hits 24.2% vs 39.3%). Every fetched key is hot, the 75%
  // allowance saturates, victims then leave in map-insertion order instead
  // of recency. Flag stays off; the hit ceiling here is pool capacity vs
  // the 1128-entry working set, not eviction order.
  // plane_enable_warm(plane) remains available for count-based policies.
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
  let fout = match hy_upload_tensor(m, "output.weight", stream, staging, staging_bytes, plane) {
    Ok(x) => x; Err(e) => return Err(e)
  }
  // P2-7: output_norm (final RMS before the untied head) + argmax kernels +
  // LM-head scratch (logits and planes stay on the device; host reads only
  // the 4-byte token id).
  let onorm = match hy_upload_tensor(m, "output_norm.weight", stream, staging, staging_bytes, plane) {
    Ok(x) => x; Err(e) => return Err(e)
  }
  let a1 = match load_kernel(PTX_ARGMAX_SCAN1, "argmax_scan1") {
    Ok(x) => x; Err(_) => return Err(Unsupported("load failed: argmax_scan1"))
  }
  let a2 = match load_kernel(PTX_ARGMAX_SCAN2, "argmax_scan2") {
    Ok(x) => x; Err(_) => return Err(Unsupported("load failed: argmax_scan2"))
  }
  let a3 = match load_kernel(PTX_ARGMAX_SCAN3, "argmax_scan3") {
    Ok(x) => x; Err(_) => return Err(Unsupported("load failed: argmax_scan3"))
  }
  let vocab = 120832
  let hl_alloc = fn(n : Int) -> Result[UInt64, TransportError] {
    let out = FixedArray::make(1, 0UL)
    if dev_alloc((n.to_int64() * 4L), out) != 0 {
      Err(Unsupported("lmhead scratch alloc failed"))
    } else { Ok(out[0]) }
  }
  let hl_normed = match hl_alloc(dim) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_logits = match hl_alloc(vocab) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_v1 = match hl_alloc(vocab) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_i1 = match hl_alloc(vocab) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_v2 = match hl_alloc(1024) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_i2 = match hl_alloc(1024) { Ok(x) => x; Err(e) => return Err(e) }
  let hl_result = match hl_alloc(1) { Ok(x) => x; Err(e) => return Err(e) }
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
  // Tier 0 is fully resident now: release the 512 MiB pinned staging (it is
  // referenced nowhere afterwards). The runtime-pinned working set of one
  // forward context is then ~3.5 GiB device + ring, which two concurrent
  // test contexts (8) fit on an 8 GB card.
  ignore(pinned_release(staging))
  // L27-S0(c): dynamic Tier 1 pool budget. Everything the engine holds
  // outside the pool is resident now (Tier 0 + scratch) and staging is
  // released, so the driver's free figure is the real headroom.
  // Rule: pool = min(4.2 GB, max(0, free - 512 MiB reserve)); the 4.2 GB cap
  // keeps >700 MiB for the desktop window + C-2 probe, and the budget never
  // exceeds measured headroom (a low-memory machine gets a smaller pool rather
  // than a budget larger than VRAM). GetInfo unavailable (-996/201): probe a
  // descending target list and pick the largest allocation that actually
  // succeeds, so the fallback budget is backed by a real allocation; all
  // failing leaves budget 0 (fail cleanly in the plane admission path).
  let gf = FixedArray::make(1, 0UL)
  let gt = FixedArray::make(1, 0UL)
  let grc = mem_get_info(gf, gt)
  let pool =
    if grc == 0 {
      let free64 = gf[0].reinterpret_as_int64()
      let avail = if free64 > 536870912L { free64 - 536870912L } else { 0L }
      if avail > 4200000000L { 4200000000L } else { avail }
    } else {
      let targets : Array[Int64] = [
        4200000000L, 3300000000L, 2800000000L, 2400000000L,
        1900000000L, 1200000000L,
      ]
      let pf = FixedArray::make(1, 0UL)
      let mut picked = 0L
      for target in targets {
        if dev_alloc(target, pf) == 0 {
          ignore(dev_free(pf[0]))
          picked = target
          break
        }
      }
      picked
    }
  plane_set_tier1_budget(plane, pool)
  eprintln("[S0-BUDGET] getinfo_rc=" + grc.to_string() + " free=" +
           gf[0].to_string() + " total=" + gt[0].to_string() +
           " pool=" + pool.to_string())
  Ok({ ka: ka, km: km, plane: plane, asc: asc, msc: msc, dsc: dsc,
       layers: layers, kvks: kvks, kvvs: kvvs, hA: hA, hB: hB, ffn_buf: ffn_buf,
       embed_dev: embed_dev, fout: fout, onorm: onorm,
       a1: a1, a2: a2, a3: a3, hl_normed: hl_normed, hl_logits: hl_logits,
       hl_v1: hl_v1, hl_i1: hl_i1, hl_v2: hl_v2, hl_i2: hl_i2,
       hl_result: hl_result, vocab: vocab,
       dim: dim, nh: nh, nkv: nkv,
       hd: hd, fe: fe, ff: ff, n_exp: n_exp, topk: topk, kv_cap: kv_cap,
       n_layers: n_layers, scale: scale, eps: eps, freed: false })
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
  if tok < 0 || tok >= f.vocab {
    return Err(Unsupported("hy token id out of range"))
  }
  let e = hy_embed_dev(f.ka.embed, f.embed_dev, f.hA, tok, f.dim, stream)
  guard e is Ok(_) else { return Err(Unsupported("forward embed failed")) }
  let norms : Array[Float] = []
  match hy_layers(f, f.hA, 0, Some(norms), "forward ", stream) {
    Ok(_) => ()
    Err(e) => return Err(e)
  }
  if stream_sync(stream) != 0 { return Err(Unsupported("forward final sync failed")) }
  // even layer count: the result lands back in hA
  let fin = read_f32_dev(f.hA, f.dim)
  Ok((fin, norms))
}

///| Shared 48-layer loop for one token (P2-7 slimming): input hidden in
///| in_dev, ping-pong through f.hB; with an even layer count the result is
///| back in in_dev. When norms is a non-empty-intent carrier the RMS is
///| recorded every 6 layers and the last (E anchor); generate passes None
///| via norms_opt and never syncs mid-loop (fully async stream).
fn hy_layers(f : HyForward, in_dev : UInt64, pos : Int,
              norms : Array[Float]?, tag : String, stream : UInt64)
              -> Result[Unit, TransportError] {
  let mut cur = in_dev
  let mut other = if in_dev == f.hA { f.hB } else { f.hA }
  for li in 0..<f.n_layers {
    let r = hy_layer_dev(f.ka, f.km, f.layers[li], f.asc, f.msc, f.dsc, f.plane,
                          cur, f.kvks[li], f.kvvs[li], f.ffn_buf, other, f.dim,
                          f.nh, f.nkv, f.hd, f.fe, f.ff, f.n_exp, f.topk, pos,
                          f.kv_cap, f.scale, f.eps, stream)
    match r {
      Ok(_) => ()
      Err(e) => return Err(Unsupported(tag + "layer " + li.to_string() + ": " + transport_error_string(e)))
    }
    match norms {
      Some(ns) => {
        if li % 6 == 0 || li == f.n_layers - 1 {
          if stream_sync(stream) != 0 { return Err(Unsupported(tag + "norm sync failed")) }
          let h = read_f32_dev(other, f.dim)
          let mut ss : Float = 0.0
          for i in 0..<f.dim { ss = ss + h[i] * h[i] }
          ns.push(@math.powf(ss / Float::from_int(f.dim), (0.5 : Float)))
        }
      }
      None => ()
    }
    let tmp = cur; cur = other; other = tmp
  }
  Ok(())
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

///| Final norm + untied BF16 LM head + three-stage device argmax. The only
///| host-visible value is the 4-byte token id (hidden_dev is left intact).
fn hy_lmhead_dev(f : HyForward, hidden_dev : UInt64, stream : UInt64)
                      -> Result[Int, TransportError] {
  let r1 = launch(f.km.rms, [hidden_dev, f.onorm, f.hl_normed,
                             f.dim.to_uint64(), f32_param(f.eps)], 1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("final norm failed")) }
  let g1 = launch_fused_gemv(f.km.fbf16, f.fout, f.hl_normed, f.hl_logits,
                               f.vocab, f.dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("lmhead gemv failed")) }
  let nb = ((f.vocab + 255) / 256).reinterpret_as_uint()
  let s1 = launch(f.a1, [f.hl_logits, f.hl_v1, f.hl_i1, f.vocab.to_uint64()], nb, 256U, stream)
  guard s1 is Ok(_) else { return Err(Unsupported("argmax stage1 failed")) }
  let s2 = launch(f.a2, [f.hl_v1, f.hl_i1, f.hl_v2, f.hl_i2, f.vocab.to_uint64()], 1U, 1024U, stream)
  guard s2 is Ok(_) else { return Err(Unsupported("argmax stage2 failed")) }
  let s3 = launch(f.a3, [f.hl_v2, f.hl_i2, f.hl_result, 1024UL], 1U, 1U, stream)
  guard s3 is Ok(_) else { return Err(Unsupported("argmax stage3 failed")) }
  if stream_sync(stream) != 0 { return Err(Unsupported("argmax sync failed")) }
  let buf = FixedArray::make(4, (0 : Byte))
  if dev_read_bytes(f.hl_result, buf, 4L) != 0 {
    return Err(Unsupported("token id readback failed"))
  }
  let id = (buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
    ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24)
  Ok(id)
}

///| Greedy generation on the device (P2-7): prompt tokens are consumed one
///| per step at positions 0..p-1, then each sampled token is fed back at the
///| next position. KV per layer carries across steps (never re-zeroed);
///| positions must stay within kv_cap. Only 4-byte ids cross the bus.
pub fn hy_generate_dev(f : HyForward, prompt : Array[Int], max_new : Int,
                        stream : UInt64) -> Result[Array[Int], TransportError] {
  let out : Array[Int] = []
  if prompt.length() == 0 || max_new <= 0 { return Ok(out) }
  for t in prompt {
    if t < 0 || t >= f.vocab {
      return Err(Unsupported("hy prompt token out of range"))
    }
  }
  let total = prompt.length() + max_new
  if total > f.kv_cap {
    return Err(Unsupported("generate exceeds kv capacity"))
  }
  let mut tok = prompt[0]
  for step in 0..<total {
    let e = hy_embed_dev(f.ka.embed, f.embed_dev, f.hA, tok, f.dim, stream)
    guard e is Ok(_) else { return Err(Unsupported("generate embed failed")) }
    match hy_layers(f, f.hA, step, None, "generate step " + step.to_string() + " ", stream) {
      Ok(_) => ()
      Err(er) => return Err(er)
    }
    // 48 layers (even) => result lands back in hA
    if step < prompt.length() - 1 {
      tok = prompt[step + 1]
    } else if step < total - 1 {
      let t = hy_lmhead_dev(f, f.hA, stream)
      guard t is Ok(v) else { return Err(Unsupported("generate lm head failed")) }
      out.push(v)
      tok = v
    }
    // the final step only completes the KV; its sample would be token
    // max_new + 1, so no LM head there (out holds exactly max_new ids)
  }
  Ok(out)
}

///| One decode step exposed for per-step timing (P2-8): embed the token
///| into hA, run all layers at pos; the hidden result is in hA afterwards.
pub fn hy_forward_step_dev(f : HyForward, tok : Int, pos : Int,
                            stream : UInt64) -> Result[Unit, TransportError] {
  if tok < 0 || tok >= f.vocab {
    return Err(Unsupported("hy token id out of range"))
  }
  if pos < 0 || pos >= f.kv_cap {
    return Err(Unsupported("hy position exceeds kv_cap"))
  }
  let e = hy_embed_dev(f.ka.embed, f.embed_dev, f.hA, tok, f.dim, stream)
  guard e is Ok(_) else { return Err(Unsupported("step embed failed")) }
  hy_layers(f, f.hA, pos, None, "step ", stream)
}

///| Read the current hA hidden after syncing (L22 T regression helper).
pub fn hy_read_hidden(f : HyForward, stream : UInt64) -> FixedArray[Float] {
  ignore(stream_sync(stream))
  read_f32_dev(f.hA, f.dim)
}

///| LM head top-1 on the current hA hidden (paired with hy_forward_step_dev).
pub fn hy_sample_dev(f : HyForward, stream : UInt64) -> Result[Int, TransportError] {
  hy_lmhead_dev(f, f.hA, stream)
}

///| Zero every per-layer KV buffer: start a fresh sequence in the same
///| resident context (P2-8 determinism rounds reuse the Tier 0 build).
pub fn hy_kv_reset(f : HyForward, stream : UInt64) -> Unit {
  let n = f.nkv * f.kv_cap * f.hd
  let zres = pinned_alloc((n * 4).to_int64(), 0U, FixedArray::make(1, 0UL))
  guard zres is Ok(zh) else { return }
  let zb = FixedArray::make(n * 4, (0 : Byte))
  if pinned_write(zh, zb, (n * 4).to_int64()) != 0 { ignore(pinned_release(zh)); return }
  for d in f.kvks { ignore(pinned_h2d_async(zh, d, (n * 4).to_int64(), stream)) }
  for d in f.kvvs { ignore(pinned_h2d_async(zh, d, (n * 4).to_int64(), stream)) }
  ignore(stream_sync(stream))
  ignore(pinned_release(zh))
}

///| Free the whole forward context (Tier 0 + scratch + KV + ring).
pub fn hy_forward_free(f : HyForward) -> Unit {
  if f.freed { return }
  f.freed = true
  hy_attn_scratch_free(f.asc)
  moe_scratch_free(f.msc)
  hy_dense_scratch_free(f.dsc)
  for d in f.kvks { ignore(dev_free(d)) }
  for d in f.kvvs { ignore(dev_free(d)) }
  ignore(dev_free(f.hA)); ignore(dev_free(f.hB)); ignore(dev_free(f.ffn_buf))
  for d in [f.hl_normed, f.hl_logits, f.hl_v1, f.hl_i1, f.hl_v2, f.hl_i2,
            f.hl_result] { ignore(dev_free(d)) }
  plane_free_tier0(f.plane)
  plane_free(f.plane)
}
