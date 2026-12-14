///| One full-attention layer forward, entirely on the device.
///|
///| `hidden_dev` holds the input hidden state (dim F32) and is left
///| unmodified; the output lands in `s.y`. The KV cache is updated in place
///| at `pos`. `seq` is the number of populated cache slots (pos+1 for
///| incremental decoding).
pub fn attn_forward_dev(k : AttnKernels, w : AttnWeightsDev, s : AttnScratch,
                          hidden_dev : UInt64, kv_k : UInt64, kv_v : UInt64,
                          dim : Int, n_heads : Int, n_kv_heads : Int,
                          head_dim : Int, seq : Int, pos : Int, eps : Float,
                          stream : UInt64) -> Result[Unit, TransportError] {
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv_heads * head_dim
  let group = n_heads / n_kv_heads
  let block = 256

  // 1. input rmsnorm (rows=1): params (x, w, y, n, eps)
  let r1 = launch(k.rms, [hidden_dev, w.attn_norm, s.x,
                            dim.to_uint64(), f32_param(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return r1 }

  // 2. fused Q/K/V gemv over the raw quantized weights
  //    attn_q: [dim, 2*hd*n_heads] -> y[2*hd*n_heads], k = dim
  let fq8 = match load_fused_q8() { Ok(h) => h; Err(e) => return Err(e) }
  let qres = launch_fused_gemv(fq8, w.attn_q, s.x, s.qf,
                                 q_dim * 2, dim, stream)
  let kres = launch_fused_gemv(fq8, w.attn_k, s.x, s.k, kv_dim, dim, stream)
  let vres = launch_fused_gemv(fq8, w.attn_v, s.x, s.v, kv_dim, dim, stream)
  guard qres is Ok(_) && kres is Ok(_) && vres is Ok(_) else {
    return Err(Unsupported("fused qkv gemv failed"))
  }
  // 3. split q into q and gate
  let sp = launch(k.split, [s.qf, s.q, s.g, head_dim.to_uint64(),
                              (head_dim * 2).to_uint64()],
                    n_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard sp is Ok(_) else { return Err(Unsupported("qgate split failed")) }

  // 4. per-head RMS norm on q (n_heads rows) and k (n_kv_heads rows)
  let qn = launch(k.rms, [s.q, w.q_norm, s.q, head_dim.to_uint64(),
                            f32_param(eps)],
                    n_heads.reinterpret_as_uint(), 32U, stream)
  let kn = launch(k.rms, [s.k, w.k_norm, s.k, head_dim.to_uint64(),
                            f32_param(eps)],
                    n_kv_heads.reinterpret_as_uint(), 32U, stream)
  guard qn is Ok(_) && kn is Ok(_) else { return Err(Unsupported("qk norm failed")) }

  // 5. rope over the first n_rot dims of every head
  let half = 32
  let rq = launch(k.rope, [s.q, s.qr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                             head_dim.to_uint64(), half.to_uint64()],
                    n_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  let rk = launch(k.rope, [s.k, s.kr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                             head_dim.to_uint64(), half.to_uint64()],
                    n_kv_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard rq is Ok(_) && rk is Ok(_) else { return Err(Unsupported("rope failed")) }

  // 6. write K/V into the cache at pos
  let kw = launch(k.kvwrite, [kv_k, kv_v, s.kr, s.v, pos.to_uint64(),
                                 seq.to_uint64(), head_dim.to_uint64()],
                    n_kv_heads.reinterpret_as_uint(), head_dim.reinterpret_as_uint(), stream)
  guard kw is Ok(_) else { return Err(Unsupported("kv write failed")) }

  // 7. per q-head: scores -> scale -> softmax -> weighted sum -> gate
  let inv_sqrt : Float = (1.0 : Float) / @math.powf(Float::from_int(head_dim), (0.5 : Float))
  for h in 0..<n_heads {
    let kh = h / group
    // q head slice: q_r + h*head_dim
    let qh = ptr_off(s.qr, h * head_dim)
    // K cache slice for kh: [seq][head_dim] rows
    let kk = ptr_off(kv_k, kh * seq * head_dim)
    let sc = launch(k.gemv_f32, [kk, qh, ptr_off(s.scores, h * seq), head_dim.to_uint64()],
                      seq.reinterpret_as_uint(), 32U, stream)
    guard sc is Ok(_) else { return Err(Unsupported("scores gemv failed")) }
    let scl = launch(k.scale, [ptr_off(s.scores, h * seq), ptr_off(s.scores, h * seq), seq.to_uint64(),
                                  f32_param(inv_sqrt)],
                       1U, 32U, stream)
    guard scl is Ok(_) else { return Err(Unsupported("scale failed")) }
    let sm = launch(k.softmax, [ptr_off(s.scores, h * seq), ptr_off(s.probs, h * seq), seq.to_uint64()],
                      1U, 32U, stream)
    guard sm is Ok(_) else { return Err(Unsupported("softmax failed")) }
    // weighted sum: V cache [kh][d][t] rows of length seq; out = V^T . probs
    let vv = ptr_off(kv_v, kh * head_dim * seq)
    let ws = launch(k.gemv_f32, [vv, ptr_off(s.probs, h * seq), ptr_off(s.attn, h * head_dim),
                                    seq.to_uint64()],
                      head_dim.reinterpret_as_uint(), 32U, stream)
    guard ws is Ok(_) else { return Err(Unsupported("weighted sum failed")) }
    // sigmoid gate for this head
    let gh = ptr_off(s.g, h * head_dim)
    let sg = launch(k.sigmoid, [gh, ptr_off(s.sigmoided, h * head_dim),
                                   head_dim.to_uint64()],
                      grid_for(head_dim, 32), 32U, stream)
    guard sg is Ok(_) else { return Err(Unsupported("sigmoid failed")) }
  }
  // multiply the gate into the attention output (all heads at once)
  let gm = launch(k.mul, [s.attn, s.sigmoided, s.attn, q_dim.to_uint64()],
                    grid_for(q_dim, block), block.reinterpret_as_uint(), stream)
  guard gm is Ok(_) else { return Err(Unsupported("gate mul failed")) }

  // 8. output projection + residual
  let ores = launch_fused_gemv(fq8, w.attn_output, s.attn, s.proj,
                                  dim, q_dim, stream)
  guard ores is Ok(_) else { return Err(Unsupported("output gemv failed")) }
  let add = launch(k.add, [hidden_dev, s.proj, s.y, dim.to_uint64()],
                     grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard add is Ok(_) else { return Err(Unsupported("residual add failed")) }
  Ok(())
}

///| Device pointer offset by `n` F32 elements.
pub fn ptr_off(base : UInt64, n : Int) -> UInt64 {
  base + (n.to_int64() * 4L).reinterpret_as_uint64()
}

///| log2 of a power of two, as a u64 param slot.
pub fn log2_u(v : Int) -> UInt64 {
  let mut l = 0
  let mut x = v
  while x > 1 { x = x / 2; l = l + 1 }
  l.to_uint64()
}