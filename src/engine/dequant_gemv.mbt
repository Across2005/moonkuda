///| Host-side oracle for the fused quantized GEMV kernels (R1-02).
///| CPU twin of the device kernels: same inputs, same arithmetic order, used as
///| the reference in A/B tests. NOT used by the production path (L0-02: no
///| CPU-equivalent math in the inference path).

///| ggml block geometry: (elements per block, bytes per block).
pub fn block_geom(ggml_type : Int) -> (Int, Int) {
  match ggml_type {
    2 => (32, 18)     // Q4_0
    6 => (32, 22)     // Q5_0
    11 => (256, 110)  // Q3_K
    12 => (256, 144)  // Q4_K
    14 => (256, 210)  // Q6_K
    30 => (1, 2)      // BF16
    8 => (32, 34)     // Q8_0
    _ => (0, 0)
  }
}

///| fp16 -> f32, matching ggml_fp16_to_fp32.
fn fp16_to_f32(h : UInt) -> Float {
  let s = (h >> 15) & 1U
  let e = (h >> 10) & 0x1FU
  let m = h & 0x3FFU
  if e == 0U {
    if m == 0U { return 0.0 }
    let v = Float::from_int(m.reinterpret_as_int()) / (1024.0 : Float) / (16384.0 : Float)
    return if s == 1U { (0.0 : Float) - v } else { v }
  }
  if e == 31U { return if s == 1U { (0.0 : Float) - (1.0 : Float) / (0.0 : Float) } else { (1.0 : Float) / (0.0 : Float) } }
  let bits = (s << 31) | (((e - 15U + 127U) & 0xFFU) << 23) | (m << 13)
  Float::reinterpret_from_uint(bits)
}
///| Read an unsigned byte at index i.
fn ub(w : FixedArray[Byte], i : Int) -> Int { w[i].to_int() }

///| Read an unsigned byte at index i as UInt (for bit packing).
fn ubu(w : FixedArray[Byte], i : Int) -> UInt { w[i].to_uint() }

///| Q6_K: dequantize element e of the block starting at byte `blk`.
///| Layout: ql[128] qh[64] scales[16] d@208. Element mapping follows ggml's
///| dequantize_row_q6_K: two 128-element sub-blocks; within a sub-block the
///| four groups of 32 pick low/high nibbles of ql[l] and ql[l+32] with the
///| matching 2 bits of qh.
fn q6k_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let sub = e / 128
  let r = e % 128
  let qlb = blk + 64 * sub
  let qhb = blk + 128 + 32 * sub
  let scb = blk + 192 + 8 * sub
  let l = r % 32
  let grp = r / 32
  // ql index: grp 0,2 -> l ; grp 1,3 -> l+32.  qh index is always l.
  let ql_i = if grp == 0 || grp == 2 { l } else { l + 32 }
  let qh_i = l
  let shift = grp * 2
  let qlo = ub(w, qlb + ql_i)
  let nib = if grp == 0 || grp == 1 { qlo & 0xF } else { (qlo >> 4) & 0xF }
  let qh = ub(w, qhb + qh_i)
  let q = nib | (((qh >> shift) & 3) << 4)
  let sc_i = (l / 16) + grp * 2
  let sc = ub(w, scb + sc_i)
  let s8 = if sc > 127 { sc - 256 } else { sc }
  let d = fp16_to_f32((ubu(w, blk + 208) & 0xFFU) | ((ubu(w, blk + 209) & 0xFFU) << 8))
  d * Float::from_int(s8) * Float::from_int(q - 32)
}
///| Q4_K: dequantize element e of the block starting at byte `blk`.
///| Layout: d fp16@0, dmin fp16@2, scales[12]@4, qs[128]@16. Each 64-value
///| group uses two (scale,min) pairs from get_scale_min_k4; value =
///| d*scale*q - dmin*min.
fn q4k_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let d = fp16_to_f32((ubu(w, blk) & 0xFFU) | ((ubu(w, blk + 1) & 0xFFU) << 8))
  let dmin = fp16_to_f32((ubu(w, blk + 2) & 0xFFU) | ((ubu(w, blk + 3) & 0xFFU) << 8))
  let scb = blk + 4
  let qsb = blk + 16
  let grp = e / 64
  let l = e % 64
  let half = l / 32
  let idx = l % 32
  let si = grp * 2 + half
  let (sc, mn) = q4k_scale_min(w, scb, si)
  let qb = ub(w, qsb + grp * 32 + idx)
  let q = if half == 0 { qb & 0xF } else { (qb >> 4) & 0xF }
  d * Float::from_int(sc) * Float::from_int(q) - dmin * Float::from_int(mn)
}

///| ggml get_scale_min_k4: 6-bit (scale,min) pairs packed in 12 bytes.
fn q4k_scale_min(w : FixedArray[Byte], scb : Int, j : Int) -> (Int, Int) {
  if j < 4 {
    let s = ub(w, scb + j) & 63
    let m = ub(w, scb + j + 4) & 63
    (s, m)
  } else {
    let s = ((ub(w, scb + j + 4) & 0xF) | ((ub(w, scb + j - 4) >> 6) << 4))
    let m = ((ub(w, scb + j + 4) >> 4) | ((ub(w, scb + j) >> 6) << 4))
    (s, m)
  }
}
///| Q3_K: hmask[32]@0, qs[64]@32, scales[12]@96, d fp16@108 (110 bytes).
///| Matches ggml dequantize_row_q3_K (verified against llama.cpp's reference
///| formula): element e in block -> t=(e/32)%8, lane=e%32,
///| si=2*t+(lane>=16), q=qs[32+(t/4)*32+lane]>>(2*(t%4)), hmask bit t of
///| byte lane; scale = (low4 | high2<<4) - 32; value = d*s*(q - (bit?0:4)).
fn q3k_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let d = fp16_to_f32((ubu(w, blk + 108) & 0xFFU) | ((ubu(w, blk + 109) & 0xFFU) << 8))
  let t = (e / 32) % 8
  let lane = e % 32
  let si = 2 * t + lane / 16
  let lowb = ub(w, blk + 96 + (si % 8))
  let low = if si < 8 { lowb & 15 } else { lowb >> 4 }
  let highb = ub(w, blk + 104 + (si % 4))
  let high = (highb >> (2 * (si / 4))) & 3
  let sc = low | (high << 4)
  let qb = ub(w, blk + 32 + (t / 4) * 32 + lane)
  let q = (qb >> (2 * (t % 4))) & 3
  let hm = ub(w, blk + lane)
  let hb = (hm >> t) & 1
  let qv = if hb != 0 { q } else { q - 4 }
  d * Float::from_int(sc - 32) * Float::from_int(qv)
}

///| Q5_0: fp16 scale at +0, qh[4] at +2 (bit e is the 5th bit of element e),
///| qs[16] at +6 (low nibble = element j, high nibble = element j+16).
fn q5_0_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let d = fp16_to_f32((ubu(w, blk) & 0xFFU) | ((ubu(w, blk + 1) & 0xFFU) << 8))
  let qh = (ubu(w, blk + 2) & 0xFFU) | ((ubu(w, blk + 3) & 0xFFU) << 8) |
           ((ubu(w, blk + 4) & 0xFFU) << 16) | ((ubu(w, blk + 5) & 0xFFU) << 24)
  let j = e % 16
  let qb = ub(w, blk + 6 + j)
  let nib = if e < 16 { qb & 0xF } else { (qb >> 4) & 0xF }
  let q = nib | (((qh >> e) & 1U).reinterpret_as_int() << 4)
  d * Float::from_int(q - 16)
}

///| BF16: f32 bits are the bf16 bits shifted left by 16.
fn bf16_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let bits = ((ubu(w, blk + e * 2) & 0xFFU) | ((ubu(w, blk + e * 2 + 1) & 0xFFU) << 8)) << 16
  Float::reinterpret_from_uint(bits)
}

///| Q8_0: fp16 scale at the block head, 32 int8 values.
fn q8_0_elem(w : FixedArray[Byte], blk : Int, e : Int) -> Float {
  let d = fp16_to_f32((ubu(w, blk) & 0xFFU) | ((ubu(w, blk + 1) & 0xFFU) << 8))
  let q = ub(w, blk + 2 + e)
  let s8 = if q > 127 { q - 256 } else { q }
  d * Float::from_int(s8)
}

///| Dispatch one element of a quantized block.
pub fn oracle_dequant_one(w : FixedArray[Byte], blk : Int, e : Int, ggml_type : Int) -> Float {
  match ggml_type {
    14 => q6k_elem(w, blk, e)
    12 => q4k_elem(w, blk, e)
    11 => q3k_elem(w, blk, e)
    6 => q5_0_elem(w, blk, e)
    30 => bf16_elem(w, blk, e)
    8 => q8_0_elem(w, blk, e)
    _ => 0.0
  }
}
///| CPU oracle: y[m] = sum_k dequant(W[m,k]) * x[k] over a ggml-style weight
///| matrix ([K, M], ne0 = K fastest). `w` holds the raw quantized bytes.
pub fn oracle_gemv_quantized(w : FixedArray[Byte], x : FixedArray[Float],
                              y : FixedArray[Float], m : Int, k : Int,
                              ggml_type : Int) -> Bool {
  let (be, bs) = block_geom(ggml_type)
  if be == 0 { return false }
  if k % be != 0 { return false }
  let nb = k / be
  if w.length() < m * nb * bs { return false }
  if x.length() < k || y.length() < m { return false }
  for row in 0..<m {
    let mut acc = (0.0 : Float)
    let row_base = row * nb * bs
    for b in 0..<nb {
      let blk = row_base + b * bs
      for e in 0..<be {
        let v = oracle_dequant_one(w, blk, e, ggml_type)
        acc = acc + v * x[b * be + e]
      }
    }
    y[row] = acc
  }
  true
}
