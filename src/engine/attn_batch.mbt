///| STATUS: NOT ENABLED (2026-12-14).
///|
///| This is the drafted batched attention layer of P1-8 step 2. It is kept
///| here as the starting point for the next round, but it is NOT wired into
///| any call site and has no test: the KV row stride convention is still open
///| (see docs/evidence/p1-8a-batch-gemv-2026-12-14.log), and the batched
///| path must use exactly the same convention as the single-token path in
///| attn_fwd.mbt, otherwise the cached K/V of the earlier tokens move.
///| Batched attention layer for the prefill path (P1-8 step 2).
///|
///| One attention layer over seq tokens at once:
///|   * the q / k / v projections run as one batched GEMV (the N tokens share
///|     the weight rows through the L2 cache, so the weights are fetched once),
///|   * everything that is inherently per token (the interleaved q/gate split,
///|     the per-head RMS norm, the rotary embedding, the KV write, the
///|     causal scores / softmax / weighted sum and the sigmoid gate) reuses
///|     the kernels already proven in P1-4, one token at a time,
///|   * the output projection runs as a batched GEMV as well.
///|
///| hidden_seq holds the seq input hidden states row-major over the token
///| dimension (row t at offset t*dim) and out_seq receives the seq outputs
///| in the same layout. kv_k / kv_v are the layer KV cache pointers
///| (K [kh][t][d], V [kh][d][t] over the whole kv_capacity slots) and the
///| tokens are appended at start_pos .. start_pos + seq - 1.
///|
///| The recurrent layers cannot be batched (their state is recursive in the
///| token), so they keep using the P1-5 single-token path.

///| Scratch buffers for the batched attention path (sized by the token count).
pub struct AttnBatchScratch {
  qf : UInt64
  k : UInt64
  v : UInt64
  attn : UInt64
  proj : UInt64
  scores : UInt64
  probs : UInt64
  ///| Per-token working buffers (one token at a time).
  q : UInt64
  g : UInt64
  qr : UInt64
  kr : UInt64
  sig : UInt64
  ///| All scratch allocated bytes.
  bytes : Int
}

///| Allocate the batched attention scratch.
pub fn attn_batch_scratch_alloc(seq : Int, dim : Int, q_dim : Int,
                                 kv_dim : Int, n_heads : Int,
                                 pos_max : Int) -> Result[AttnBatchScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("attn batch scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let qf = match alloc(seq * 2 * q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let k = match alloc(seq * kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let v = match alloc(seq * kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let attn = match alloc(seq * q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let proj = match alloc(seq * dim) { Ok(v) => v; Err(e) => return Err(e) }
      let scores = match alloc(n_heads * pos_max) { Ok(v) => v; Err(e) => return Err(e) }
      let probs = match alloc(n_heads * pos_max) { Ok(v) => v; Err(e) => return Err(e) }
      let q = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let g = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let qr = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let kr = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let sig = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ qf: qf, k: k, v: v, attn: attn, proj: proj, scores: scores,
           probs: probs, q: q, g: g, qr: qr, kr: kr, sig: sig, bytes: bytes })
    }
  }
}

///| Free the batched attention scratch.
pub fn attn_batch_scratch_free(s : AttnBatchScratch) -> Unit {
  ignore(dev_free(s.qf)); ignore(dev_free(s.k)); ignore(dev_free(s.v))
  ignore(dev_free(s.attn)); ignore(dev_free(s.proj))
  ignore(dev_free(s.scores)); ignore(dev_free(s.probs))
  ignore(dev_free(s.q)); ignore(dev_free(s.g)); ignore(dev_free(s.qr))
  ignore(dev_free(s.kr)); ignore(dev_free(s.sig))
}

///| Batched attention layer over seq tokens.
pub fn attn_forward_dev_batch(kn : AttnKernels, w : AttnWeightsDev,
                               s : AttnBatchScratch, s_tab : AttnScratch,
                               hidden_seq : UInt64, kv_k : UInt64,
                               kv_v : UInt64, out_seq : UInt64, dim : Int,
                               n_heads : Int, n_kv_heads : Int, head_dim : Int,
                               seq : Int, start_pos : Int, kv_capacity : Int,
                               eps : Float, stream : UInt64)
                               -> Result[Unit, TransportError] {
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv_heads * head_dim
  let group = n_heads / n_kv_heads
  let fq8b = match load_fused_q8_batch() {
    Ok(h) => h; Err(e) => return Err(e)
  }
  // 1. batched projections: qf [seq][2*q_dim], k [seq][kv_dim], v [seq][kv_dim]
  let gq = launch2(fq8b, [w.attn_q, hidden_seq, s.qf, dim.to_uint64(),
                           seq.to_uint64(), (2 * q_dim).to_uint64()],
                   (2 * q_dim).reinterpret_as_uint(), seq.reinterpret_as_uint(),
                   32U, stream)
  guard gq is Ok(_) else { return Err(Unsupported("batched q gemv failed")) }
  let gk = launch2(fq8b, [w.attn_k, hidden_seq, s.k, dim.to_uint64(),
                           seq.to_uint64(), kv_dim.to_uint64()],
                   kv_dim.reinterpret_as_uint(), seq.reinterpret_as_uint(),
                   32U, stream)
  guard gk is Ok(_) else { return Err(Unsupported("batched k gemv failed")) }
  let gv = launch2(fq8b, [w.attn_v, hidden_seq, s.v, dim.to_uint64(),
                           seq.to_uint64(), kv_dim.to_uint64()],
                   kv_dim.reinterpret_as_uint(), seq.reinterpret_as_uint(),
                   32U, stream)
  guard gv is Ok(_) else { return Err(Unsupported("batched v gemv failed")) }
  for t in 0..<seq {
    let pos = start_pos + t
    let npos = pos + 1
    let qf_t = ptr_off(s.qf, t * 2 * q_dim)
    let k_t = ptr_off(s.k, t * kv_dim)
    let v_t = ptr_off(s.v, t * kv_dim)
    // 2. the interleaved q/gate split (per token)
    let sp = launch(kn.split, [qf_t, s.q, s.g, head_dim.to_uint64(),
                                (head_dim * 2).to_uint64()],
                      n_heads.reinterpret_as_uint(),
                      head_dim.reinterpret_as_uint(), stream)
    guard sp is Ok(_) else { return Err(Unsupported("qgate split failed")) }
    // 3. per-head RMS norm on q and k
    let qn = launch(kn.rms, [s.q, w.q_norm, s.q, head_dim.to_uint64(),
                              f32_param(eps)],
                      n_heads.reinterpret_as_uint(), 32U, stream)
    let kn2 = launch(kn.rms, [k_t, w.k_norm, k_t, head_dim.to_uint64(),
                               f32_param(eps)],
                      n_kv_heads.reinterpret_as_uint(), 32U, stream)
    guard qn is Ok(_) && kn2 is Ok(_) else {
      return Err(Unsupported("qk norm failed"))
    }
    // 4. rope
    let half = 32
    let rq = launch(kn.rope, [s.q, s.qr, s_tab.cos_tab, s_tab.sin_tab,
                               pos.to_uint64(), head_dim.to_uint64(),
                               half.to_uint64()],
                      n_heads.reinterpret_as_uint(),
                      head_dim.reinterpret_as_uint(), stream)
    let rk = launch(kn.rope, [k_t, s.kr, s_tab.cos_tab, s_tab.sin_tab,
                               pos.to_uint64(), head_dim.to_uint64(),
                               half.to_uint64()],
                      n_kv_heads.reinterpret_as_uint(),
                      head_dim.reinterpret_as_uint(), stream)
    guard rq is Ok(_) && rk is Ok(_) else { return Err(Unsupported("rope failed")) }
    // 5. KV write at this position
    let kw = launch(kn.kvwrite, [kv_k, kv_v, s.kr, v_t, pos.to_uint64(),
                                  kv_capacity.to_uint64(), head_dim.to_uint64()],
                      n_kv_heads.reinterpret_as_uint(),
                      head_dim.reinterpret_as_uint(), stream)
    guard kw is Ok(_) else { return Err(Unsupported("kv write failed")) }
    // 6. causal attention over the positions written so far
    for h in 0..<n_heads {
      let kh = h / group
      let qh = ptr_off(s.qr, h * head_dim)
      let kk = ptr_off(kv_k, kh * kv_capacity * head_dim)
      let sc = launch(kn.gemv_f32, [kk, qh, ptr_off(s.scores, h * kv_capacity),
                                     head_dim.to_uint64()],
                        npos.reinterpret_as_uint(), 32U, stream)
      guard sc is Ok(_) else { return Err(Unsupported("scores gemv failed")) }
      let scl = launch(kn.scale, [ptr_off(s.scores, h * kv_capacity),
                                    ptr_off(s.scores, h * kv_capacity),
                                    npos.to_uint64(),
                                    f32_param(inv_sqrt(head_dim))],
                         1U, 32U, stream)
      guard scl is Ok(_) else { return Err(Unsupported("score scale failed")) }
      let sm = launch(kn.softmax, [ptr_off(s.scores, h * kv_capacity),
                                     ptr_off(s.probs, h * kv_capacity),
                                     npos.to_uint64()],
                        1U, 32U, stream)
      guard sm is Ok(_) else { return Err(Unsupported("softmax failed")) }
      let vv = ptr_off(kv_v, kh * head_dim * kv_capacity)
      let ws = launch(kn.gemv_f32, [vv, ptr_off(s.probs, h * kv_capacity),
                                     ptr_off(s.attn, t * q_dim + h * head_dim),
                                     npos.to_uint64()],
                        head_dim.reinterpret_as_uint(), 32U, stream)
      guard ws is Ok(_) else { return Err(Unsupported("weighted sum failed")) }
      let gh = ptr_off(s.g, h * head_dim)
      let sg = launch(kn.sigmoid, [gh, ptr_off(s.sig, h * head_dim),
                                     head_dim.to_uint64()],
                        grid_for(head_dim, 32), 32U, stream)
      guard sg is Ok(_) else { return Err(Unsupported("sigmoid failed")) }
      let ml = launch(kn.mul, [ptr_off(s.attn, t * q_dim + h * head_dim),
                                 ptr_off(s.sig, h * head_dim),
                                 ptr_off(s.attn, t * q_dim + h * head_dim),
                                 head_dim.to_uint64()],
                        grid_for(head_dim, 32), 32U, stream)
      guard ml is Ok(_) else { return Err(Unsupported("gate mul failed")) }
    }
  }
  // 7. batched output projection: attn [seq][q_dim] -> proj [seq][dim]
  let go = launch2(fq8b, [w.attn_output, s.attn, s.proj, q_dim.to_uint64(),
                           seq.to_uint64(), dim.to_uint64()],
                   dim.reinterpret_as_uint(), seq.reinterpret_as_uint(),
                   32U, stream)
  guard go is Ok(_) else { return Err(Unsupported("batched output gemv failed")) }
  // 8. residual add per token: hidden_seq[t] + proj[t] -> out_seq[t]
  for t in 0..<seq {
    let ad = launch(kn.add, [ptr_off(hidden_seq, t * dim),
                                ptr_off(s.proj, t * dim),
                                ptr_off(out_seq, t * dim), dim.to_uint64()],
                      grid_for(dim, 256), 256U, stream)
    guard ad is Ok(_) else { return Err(Unsupported("residual add failed")) }
  }
  Ok(())
}

///| 1 / sqrt(head_dim), the attention score scale.
pub fn inv_sqrt(head_dim : Int) -> Float {
  (1.0 : Float) / @math.powf(Float::from_int(head_dim), (0.5 : Float))
}
