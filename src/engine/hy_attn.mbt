///| hy-mt3 device attention half (P2-5).
///|
///| Unlike the qwen35 0.8B path, hy-mt3 attention has NO sigmoid gate
///| (plain q, qdim = nh*hd), uses Q6_K projections, GQA group = nh/nkv = 8,
///| per-head Q/K RMSNorm (hd=128) and FULL-dimension NeoX rope (half = hd/2
///| = 64, base 11158840). The host reference is src/hy_v3.mbt
///| hv_attention_step (rope pairs (i, i+hd/2), NOT GPT-J interleaved).

///| Full-dimension NeoX rope: one block per head, blockDim = half threads.
///| Thread i rotates the pair (i, i+half): y[i] = x0*c - x1*s,
///| y[i+half] = x0*s + x1*c. Because 2*half = head_dim, every dimension is
///| covered by a rotation and there is NO copy branch (the generic
///| rope_heads copy branch would clobber the rotated upper half when
///| half = head_dim/2, so hy-mt3 uses this dedicated kernel).
pub const PTX_ROPE_NEOX_FULL : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry rope_neox_full(.param .u64 p_x,.param .u64 p_y," +
  ".param .u64 p_cos,.param .u64 p_sin,.param .u32 p_pos," +
  ".param .u32 p_hd,.param .u32 p_half){\n" +
  " .reg .pred %p; .reg .u32 %h,%hd,%half,%pos,%i,%i0,%i1,%tab,%t; " +
  ".reg .u64 %px,%py,%pc,%ps,%ax0,%ax1,%ac,%px0,%px1,%py0,%py1; " +
  ".reg .f32 %x0,%x1,%c,%s,%y0,%y1;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u64 %pc,[p_cos];\n" +
  " ld.param.u64 %ps,[p_sin]; ld.param.u32 %pos,[p_pos]; ld.param.u32 %hd,[p_hd];\n" +
  " ld.param.u32 %half,[p_half];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %i,%tid.x;\n" +
  " setp.ge.u32 %p,%i,%half; @%p bra DONE;\n" +
  " mul.lo.u32 %i0,%h,%hd; add.u32 %i0,%i0,%i;\n" +
  " add.u32 %i1,%i0,%half;\n" +
  " mul.lo.u32 %t,%i0,4; cvt.u64.u32 %ax0,%t;\n" +
  " mul.lo.u32 %t,%i1,4; cvt.u64.u32 %ax1,%t;\n" +
  " mul.lo.u32 %tab,%pos,%half; add.u32 %tab,%tab,%i; mul.lo.u32 %t,%tab,4; cvt.u64.u32 %ac,%t;\n" +
  " add.u64 %px0,%px,%ax0; add.u64 %px1,%px,%ax1;\n" +
  " add.u64 %py0,%py,%ax0; add.u64 %py1,%py,%ax1;\n" +
  " add.u64 %pc,%pc,%ac; add.u64 %ps,%ps,%ac;\n" +
  " ld.global.f32 %x0,[%px0]; ld.global.f32 %x1,[%px1];\n" +
  " ld.global.f32 %c,[%pc]; ld.global.f32 %s,[%ps];\n" +
  " mul.f32 %y0,%x0,%c; mul.f32 %y1,%x1,%s; sub.f32 %y0,%y0,%y1;\n" +
  " mul.f32 %y1,%x1,%c; fma.rn.f32 %y1,%x0,%s,%y1;\n" +
  " st.global.f32 [%py0],%y0; st.global.f32 [%py1],%y1;\n" +
  "DONE: ret;\n}"

///| Build and upload the hy-mt3 cos/sin rope tables (NeoX angles, full hd).
///| cos[pos*half+p] = cos(pos * base^(-p/half)), matching hv_rope_freqs /
///| hv_rope_apply. The tables live in caller-provided device buffers sized
///| tab_pos*half each.
pub fn hy_upload_rope_tables(cos_dev : UInt64, sin_dev : UInt64, base : Float,
                              half : Int, tab_pos : Int, stream : UInt64)
                              -> Result[Unit, TransportError] {
  let scale = @math.powf(base, (-1.0 : Float) / Float::from_int(half))
  let n = tab_pos * half
  let cosb = FixedArray::make(n, (0.0 : Float))
  let sinb = FixedArray::make(n, (0.0 : Float))
  for pos in 0..<tab_pos {
    let mut th = Float::from_int(pos)
    for p in 0..<half {
      cosb[pos * half + p] = @math.cosf(th)
      sinb[pos * half + p] = @math.sinf(th)
      th = th * scale
    }
  }
  let hres = pinned_alloc((n * 4).to_int64(), 0U, FixedArray::make(1, 0UL))
  guard hres is Ok(host) else { return Err(Unsupported("hy rope pinned alloc failed")) }
  if pinned_write_f32(host, cosb, (n * 4).to_int64()) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy cos write failed"))
  }
  if pinned_h2d_async(host, cos_dev, (n * 4).to_int64(), stream) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy cos H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy cos sync failed"))
  }
  if pinned_write_f32(host, sinb, (n * 4).to_int64()) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy sin write failed"))
  }
  if pinned_h2d_async(host, sin_dev, (n * 4).to_int64(), stream) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy sin H2D failed"))
  }
  if stream_sync(stream) != 0 {
    ignore(pinned_release(host)); return Err(Unsupported("hy sin sync failed"))
  }
  ignore(pinned_release(host))
  Ok(())
}


///| L22 softmax_rows_z: softmax over [0,n) with the qk scale folded into
///| every load, plus deterministic zero fill of [n,cap) — the capacity-
///| strided weighted sum must never multiply stale probabilities by fresh
///| V. Bit-equivalent to the old scale-then-softmax composition: the same
///| mul.f32(raw,scale) value feeds max/sum/write passes. Single row per
///| block (grid=1, blockDim=32, cap<=8 => one lane-stride pass).
pub const PTX_SOFTMAX_Z : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry softmax_rows_z(.param .u64 p_x,.param .u64 p_y," +
  ".param .u32 p_n,.param .u32 p_cap,.param .f32 p_scale){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%cap,%lane,%off; " +
  ".reg .u64 %px,%py,%ro,%pa,%pax; " +
  ".reg .f32 %x,%xs,%mx,%t,%e,%sum,%rcp,%sc,%v;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n]; ld.param.u32 %cap,[p_cap]; ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %lane,%laneid; mov.f32 %mx,0fFF7FFFFF; mov.u32 %i,%lane;\n" +
  "MAXL: setp.ge.u32 %p,%i,%n; @%p bra MAXR;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " mul.f32 %xs,%x,%sc; max.f32 %mx,%mx,%xs; add.u32 %i,%i,32; bra MAXL;\n" +
  "MAXR:\n" +
  " shfl.sync.down.b32 %t,%mx,16,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,8,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,4,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,2,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,1,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.idx.b32 %mx,%mx,0,31,0xffffffff;\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %i,%lane;\n" +
  "SUML: setp.ge.u32 %p,%i,%n; @%p bra SUMR;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " mul.f32 %xs,%x,%sc; sub.f32 %e,%xs,%mx; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e; add.f32 %sum,%sum,%e;\n" +
  " add.u32 %i,%i,32; bra SUML;\n" +
  "SUMR:\n" +
  " shfl.sync.down.b32 %t,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " rcp.approx.f32 %rcp,%sum; mov.u32 %i,%lane;\n" +
  "WRL: setp.ge.u32 %p,%i,%cap; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%py,%ro;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra WRZ;\n" +
  " add.u64 %pax,%px,%ro; ld.global.f32 %x,[%pax];\n" +
  " mul.f32 %xs,%x,%sc; sub.f32 %e,%xs,%mx; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e; mul.f32 %v,%e,%rcp;\n" +
  " st.global.f32 [%pa],%v; bra WNX;\n" +
  "WRZ: mov.f32 %v,0f00000000; st.global.f32 [%pa],%v;\n" +
  "WNX: add.u32 %i,%i,32; bra WRL;\n" +
  "DONE: ret;\n}"

///| Loaded kernels for the hy-mt3 attention half (all reused; rope is the
///| dedicated full-dimension NeoX kernel).
pub struct HyAttnKernels {
  rms : KernelHandle
  fq6k : KernelHandle
  fq8 : KernelHandle
  rope : KernelHandle
  kvwrite : KernelHandle
  gemv_f32 : KernelHandle
  softmax : KernelHandle
  softmaxz : KernelHandle
  scale : KernelHandle
  add : KernelHandle
  embed : KernelHandle
}

///| Load the hy attention kernels.
pub fn load_hy_attn_kernels() -> Result[HyAttnKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
      }
      let fq6k = match load_kernel(ptx_for_fused(Q6K), name_for_fused(Q6K)) {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q6k"))
      }
      let fq8 = match load_kernel(ptx_for_fused(Q8_0), name_for_fused(Q8_0)) {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_q8_0"))
      }
      let rope = match load_kernel(PTX_ROPE_NEOX_FULL, "rope_neox_full") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rope_neox_full"))
      }
      let kvwrite = match load_kernel(PTX_KV_WRITE, "kv_write") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: kv_write"))
      }
      let gemv_f32 = match load_kernel(PTX_GEMV_F32, "gemv_f32") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: gemv_f32"))
      }
      let softmax = match load_kernel(PTX_SOFTMAX_ROWS, "softmax_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: softmax_rows"))
      }
      let softmaxz = match load_kernel(PTX_SOFTMAX_Z, "softmax_rows_z") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: softmax_rows_z"))
      }
      let scale = match load_kernel(PTX_VEC_SCALE, "vec_scale") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_scale"))
      }
      let add = match load_kernel(PTX_VEC_ADD, "vec_add") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: vec_add"))
      }
      let embed = match load_kernel(PTX_BF16_EMBED_ROW, "bf16_embed_row") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: bf16_embed_row"))
      }
      Ok({ rms: rms, fq6k: fq6k, fq8: fq8, rope: rope, kvwrite: kvwrite,
           gemv_f32: gemv_f32, softmax: softmax, softmaxz: softmaxz, scale: scale,
           add: add, embed: embed })
    }
  }
}

///| The hy-mt3 attention weights of one layer (Q6_K projections, F32 norms).
pub struct HyAttnWeightsDev {
  attn_norm : UInt64
  attn_q : UInt64
  attn_k : UInt64
  attn_v : UInt64
  attn_output : UInt64
  q_norm : UInt64
  k_norm : UInt64
  ///| ggml types of q/k/v/output (hy-mt3 mixes Q6_K q/output with Q8_0 k/v).
  q_t : Int
  k_t : Int
  v_t : Int
  o_t : Int
}

///| Explicit constructor.
pub fn hy_attn_weights_new(attn_norm : UInt64, attn_q : UInt64, attn_k : UInt64,
                            attn_v : UInt64, attn_output : UInt64,
                            q_norm : UInt64, k_norm : UInt64,
                            q_t : Int, k_t : Int, v_t : Int, o_t : Int) -> HyAttnWeightsDev {
  { attn_norm: attn_norm, attn_q: attn_q, attn_k: attn_k, attn_v: attn_v,
    attn_output: attn_output, q_norm: q_norm, k_norm: k_norm,
    q_t: q_t, k_t: k_t, v_t: v_t, o_t: o_t }
}

///| Pick the fused GEMV kernel for a ggml type (Q8_0 vs Q6_K).
fn hy_pick(kn : HyAttnKernels, ggml_type : Int) -> KernelHandle {
  if ggml_type == 8 { kn.fq8 } else { kn.fq6k }
}

///| Scratch for the hy attention half.
pub struct HyAttnScratch {
  x : UInt64
  q : UInt64
  k : UInt64
  v : UInt64
  qr : UInt64
  kr : UInt64
  scores : UInt64
  probs : UInt64
  attn : UInt64
  proj : UInt64
  y : UInt64
  cos_tab : UInt64
  sin_tab : UInt64
  tab_pos : Int
  bytes : Int
}

///| Allocate the hy attention scratch (rope tables sized tab_pos*half).
pub fn hy_attn_scratch_alloc(dim : Int, q_dim : Int, kv_dim : Int,
                              n_heads : Int, seq_cap : Int, half : Int,
                              tab_pos : Int) -> Result[HyAttnScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("hy attn scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let x = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let q = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let k = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let v = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let qr = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let kr = match alloc(kv_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let scores = match alloc(n_heads * seq_cap) { Ok(v) => v; Err(e) => return Err(e) }
      let probs = match alloc(n_heads * seq_cap) { Ok(v) => v; Err(e) => return Err(e) }
      let attn = match alloc(q_dim) { Ok(v) => v; Err(e) => return Err(e) }
      let proj = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let y = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let cos_tab = match alloc(tab_pos * half) { Ok(v) => v; Err(e) => return Err(e) }
      let sin_tab = match alloc(tab_pos * half) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ x: x, q: q, k: k, v: v, qr: qr, kr: kr, scores: scores, probs: probs,
           attn: attn, proj: proj, y: y, cos_tab: cos_tab, sin_tab: sin_tab,
           tab_pos: tab_pos, bytes: bytes })
    }
  }
}

///| Free the hy attention scratch.
pub fn hy_attn_scratch_free(s : HyAttnScratch) -> Unit {
  for d in [s.x, s.q, s.k, s.v, s.qr, s.kr, s.scores, s.probs, s.attn,
            s.proj, s.y, s.cos_tab, s.sin_tab] {
    ignore(dev_free(d))
  }
}

///| One hy-mt3 attention step for a single token. Writes ao = h + attn_proj
///| (residual 1 included) into s.y. No sigmoid gate (plain q). KV layout is
///| the device-internal K[kh][t][d] / V[kh][d][t] over kv_capacity slots.
pub fn hy_attn_dev(kn : HyAttnKernels, w : HyAttnWeightsDev, s : HyAttnScratch,
                    h_dev : UInt64, kv_k : UInt64, kv_v : UInt64,
                    dim : Int, n_heads : Int, n_kv : Int, hd : Int,
                    pos : Int, kv_capacity : Int, eps : Float, stream : UInt64)
                    -> Result[Unit, TransportError] {
  let q_dim = n_heads * hd
  let kv_dim = n_kv * hd
  let half = hd / 2
  let group = n_heads / n_kv
  let seq = pos + 1
  let block = 256
  // 1. attn_norm
  let r1 = launch(kn.rms, [h_dev, w.attn_norm, s.x, dim.to_uint64(), f32_param(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("hy attn norm failed")) }
  // 2. Q6_K q/k/v projections (no gate half)
  let gq = launch_fused_gemv(hy_pick(kn, w.q_t), w.attn_q, s.x, s.q, q_dim, dim, stream)
  let gk = launch_fused_gemv(hy_pick(kn, w.k_t), w.attn_k, s.x, s.k, kv_dim, dim, stream)
  let gv = launch_fused_gemv(hy_pick(kn, w.v_t), w.attn_v, s.x, s.v, kv_dim, dim, stream)
  guard gq is Ok(_) && gk is Ok(_) && gv is Ok(_) else {
    return Err(Unsupported("hy qkv gemv failed"))
  }
  // 3. per-head Q/K RMSNorm
  let qn = launch(kn.rms, [s.q, w.q_norm, s.q, hd.to_uint64(), f32_param(eps)],
                    n_heads.reinterpret_as_uint(), 32U, stream)
  let kn2 = launch(kn.rms, [s.k, w.k_norm, s.k, hd.to_uint64(), f32_param(eps)],
                     n_kv.reinterpret_as_uint(), 32U, stream)
  guard qn is Ok(_) && kn2 is Ok(_) else { return Err(Unsupported("hy qk norm failed")) }
  // 4. full-dimension NeoX rope
  let rq = launch(kn.rope, [s.q, s.qr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                             hd.to_uint64(), half.to_uint64()],
                    n_heads.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  let rk = launch(kn.rope, [s.k, s.kr, s.cos_tab, s.sin_tab, pos.to_uint64(),
                             hd.to_uint64(), half.to_uint64()],
                    n_kv.reinterpret_as_uint(), half.reinterpret_as_uint(), stream)
  guard rq is Ok(_) && rk is Ok(_) else { return Err(Unsupported("hy rope failed")) }
  // 5. KV write at pos (row stride = kv_capacity)
  let kw = launch(kn.kvwrite, [kv_k, kv_v, s.kr, s.v, pos.to_uint64(),
                                kv_capacity.to_uint64(), hd.to_uint64()],
                    n_kv.reinterpret_as_uint(), hd.reinterpret_as_uint(), stream)
  guard kw is Ok(_) else { return Err(Unsupported("hy kv write failed")) }
  // 6. GQA attention per q-head
  let inv_sqrt = (1.0 : Float) / @math.powf(Float::from_int(hd), (0.5 : Float))
  for h in 0..<n_heads {
    let kh = h / group
    let qh = ptr_off(s.qr, h * hd)
    let kk = ptr_off(kv_k, kh * kv_capacity * hd)
    let sc = launch(kn.gemv_f32, [kk, qh, ptr_off(s.scores, h * kv_capacity), hd.to_uint64()],
                      seq.reinterpret_as_uint(), 32U, stream)
    guard sc is Ok(_) else { return Err(Unsupported("hy scores gemv failed")) }
    // L22: scale folded into softmaxz; [seq,capacity) deterministically
    // zeroed by the kernel (the old separate scale launch + a memset shim
    // that turned out to be a silent no-op are both gone)
    let sm = launch(kn.softmaxz, [ptr_off(s.scores, h * kv_capacity),
                                    ptr_off(s.probs, h * kv_capacity),
                                    seq.to_uint64(), kv_capacity.to_uint64(),
                                    f32_param(inv_sqrt)], 1U, 32U, stream)
    guard sm is Ok(_) else { return Err(Unsupported("hy softmax_z failed")) }
    let vv = ptr_off(kv_v, kh * hd * kv_capacity)
    let ws = launch(kn.gemv_f32, [vv, ptr_off(s.probs, h * kv_capacity),
                                    ptr_off(s.attn, h * hd), kv_capacity.to_uint64()],
                      hd.reinterpret_as_uint(), 32U, stream)
    guard ws is Ok(_) else { return Err(Unsupported("hy weighted sum failed")) }
  }
  // 7. output projection (Q6_K, m=dim, k=q_dim)
  let go = launch_fused_gemv(hy_pick(kn, w.o_t), w.attn_output, s.attn, s.proj, dim, q_dim, stream)
  guard go is Ok(_) else { return Err(Unsupported("hy output gemv failed")) }
  // 8. residual 1: ao = h + proj
  let ad = launch(kn.add, [h_dev, s.proj, s.y, dim.to_uint64()],
                    grid_for(dim, block), block.reinterpret_as_uint(), stream)
  guard ad is Ok(_) else { return Err(Unsupported("hy residual add failed")) }
  Ok(())
}
