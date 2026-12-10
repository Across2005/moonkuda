///| qwen4exp hyper-connection (HC) mixers: P2-04b.
///| Reference: fork models/qwen4exp.cpp build_hc_mix / build_hc_combine.
///| Wide residual layout: hc streams of dim, stream c at [c*dim, (c+1)*dim).

///| Core mixer (no IO): wide [hc*dim] -> (block input [dim], inject [hc]).
///| w_norm: per-stream gamma, length hc*dim (converter folded 1+w).
///| w_down: GGML [hc_dim, low_rank] rows 0..low_rank-1; w_up: [low_rank, hc_dim];
///| w_inject: GGML [hc_dim, hc] stored as the tail low_rank..low_rank+hc of the
///| combined down_inject tensor (dims[1] = low_rank + hc) — caller slices it.
fn q4_hc_mix_core(x : Array[Float], norm_w : Array[Float],
                  down_w : Array[Float], up_w : Array[Float],
                  inject_w : Array[Float]?,
                  hc : Int, dim : Int, low_rank : Int,
                  eps : Float) -> (Array[Float], Array[Float])? {
  let hc_dim = hc * dim
  if x.length() != hc_dim || norm_w.length() != hc_dim { return None }
  if down_w.length() != hc_dim * low_rank || up_w.length() != low_rank * hc_dim { return None }
  match inject_w {
    Some(w) => if w.length() != hc_dim * hc { return None }
    None => ()
  }
  // grouped RMSNorm: reduce over one stream, scale by the [dim, hc] gamma
  let xn = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc {
    let base = c * dim
    let mut ss = (0.0 : Float)
    for d in 0..<dim { let v = x[base + d]; ss = ss + v * v }
    let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(dim) + eps, (0.5 : Float))
    for d in 0..<dim { xn[base + d] = x[base + d] * inv * norm_w[base + d] }
  }
  // lo = down @ xn ; silu(lo / hc)
  let lo = hv_zeros(low_rank)
  for o in 0..<low_rank {
    let mut acc = (0.0 : Float)
    let ob = o * hc_dim
    for i in 0..<hc_dim { acc = acc + xn[i] * down_w[ob + i] }
    lo[o] = hv_silu(acc / Float::from_int(hc))
  }
  // gate = up @ lo  -> [hc_dim]
  let gate = Array::make(hc_dim, (0.0 : Float))
  for o in 0..<hc_dim {
    let mut acc = (0.0 : Float)
    let ob = o * low_rank
    for i in 0..<low_rank { acc = acc + lo[i] * up_w[ob + i] }
    gate[o] = acc
  }
  // mixed = mean over streams of xn * sigmoid(gate)
  let mixed = Array::make(dim, (0.0 : Float))
  let inv_hc = Float::from_int(1) / Float::from_int(hc)
  for c in 0..<hc {
    let base = c * dim
    for d in 0..<dim {
      mixed[d] = mixed[d] + xn[base + d] * hv_sigmoid(gate[base + d]) * inv_hc
    }
  }
  // inject[c] = w_inject[:, c] . xn
  let inject : Array[Float] = []
  match inject_w {
    Some(w) => {
      for c in 0..<hc {
        let mut acc = (0.0 : Float)
        let ob = c * hc_dim
        for i in 0..<hc_dim { acc = acc + xn[i] * w[ob + i] }
        inject.push(acc)
      }
    }
    None => ()
  }
  Some((mixed, inject))
}

///| Core combine: each stream adds block_out scaled by 2*sigmoid(inject[c]/hc).
///| A zero inject gives weight 1 exactly — a plain residual add (fork comment).
fn q4_hc_combine_core(residual : Array[Float], block_out : Array[Float],
                      inject : Array[Float], hc : Int, dim : Int) -> Array[Float]? {
  let hc_dim = hc * dim
  if residual.length() != hc_dim || block_out.length() != dim || inject.length() != hc { return None }
  let out = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc {
    let w = (Float::from_int(2)) * hv_sigmoid(inject[c] / Float::from_int(hc))
    let base = c * dim
    for d in 0..<dim { out[base + d] = residual[base + d] + block_out[d] * w }
  }
  Some(out)
}

///| Split the combined [hc_dim, low_rank+hc] down_inject tensor into the
///| down rows (0..low_rank) and the inject tail rows (low_rank..low_rank+hc).
fn q4_split_down_inject(comb : Array[Float], hc_dim : Int, low_rank : Int, hc : Int)
                        -> (Array[Float], Array[Float])? {
  if comb.length() != hc_dim * (low_rank + hc) { return None }
  let down = Array::make(hc_dim * low_rank, (0.0 : Float))
  let inj = Array::make(hc_dim * hc, (0.0 : Float))
  for o in 0..<low_rank {
    let ob = o * hc_dim
    for i in 0..<hc_dim { down[ob + i] = comb[ob + i] }
  }
  for c in 0..<hc {
    let ob = (low_rank + c) * hc_dim
    let tb = c * hc_dim
    for i in 0..<hc_dim { inj[tb + i] = comb[ob + i] }
  }
  Some((down, inj))
}

///| Copy a FixedArray into a growable Array (lazy_tensor returns FixedArray).
fn q4_arr(fa : FixedArray[Float]) -> Array[Float] {
  let a : Array[Float] = []
  for i in 0..<fa.length() { a.push(fa[i]) }
  a
}

///| Production wrapper: load the named HC stem tensors from a snapshot.
///| stem e.g. "blk.0.hc_attn", "blk.0.hc_ffn", or "output_hc" for the final mixer.
///| The combined down_inject tensor holds [down (low_rank) | inject (hc)] columns.
pub fn q4_hc_mix(snap : LazySnapshot, stem : String, x : Array[Float])
              -> (Array[Float], Array[Float])? {
  let hc = snap.hc_count
  let dim = snap.dim
  let low_rank = snap.hc_low_rank
  let norm_w = match lazy_tensor(snap, stem + "_norm.weight") { Some(w) => w; None => return None }
  let down_inj = match lazy_tensor(snap, stem + "_down_inject.weight") { Some(w) => w; None => return None }
  let up_w = match lazy_tensor(snap, stem + "_up.weight") { Some(w) => w; None => return None }
  let hc_dim = hc * dim
  let sp = q4_split_down_inject(q4_arr(down_inj), hc_dim, low_rank, hc)
  guard sp is Some((down_w, inject_w)) else { return None }
  q4_hc_mix_core(x, q4_arr(norm_w), down_w, q4_arr(up_w), Some(inject_w),
                 hc, dim, low_rank, snap.eps)
}

// ---- P2-04b unit tests ----

test "hc_combine zero inject is a plain residual add (fork comment)" {
  let residual : Array[Float] = [(1.0 : Float), (2.0 : Float), (3.0 : Float), (4.0 : Float)]
  let block : Array[Float] = [(10.0 : Float), (20.0 : Float)]
  let inject : Array[Float] = [(0.0 : Float), (0.0 : Float)]
  let out = q4_hc_combine_core(residual, block, inject, 2, 2)
  guard out is Some(v) else { assert_eq(true, false); return }
  let expect : Array[Float] = [(11.0 : Float), (22.0 : Float), (13.0 : Float), (24.0 : Float)]
  for i in 0..<4 {
    assert_eq((v[i] - expect[i]).abs() < (0.000001 : Float), true)
  }
}

test "hc_combine non-zero inject scales by 2*sigmoid(inject/hc)" {
  // hc=2, inject[0]=2*ln3 -> w = 2*sigmoid(ln3) = 1.5 exactly
  let ln3 = (1.0986122886681098 : Float)
  let residual : Array[Float] = [(1.0 : Float), (1.0 : Float), (1.0 : Float), (1.0 : Float)]
  let block : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let inject : Array[Float] = [2.0 * ln3, (0.0 : Float)]
  let out = q4_hc_combine_core(residual, block, inject, 2, 2)
  guard out is Some(v) else { assert_eq(true, false); return }
  // stream0: w=1.5 -> [1+2*1.5, 1+4*1.5] = [4, 7]
  // stream1: w=1   -> [1+2*1,   1+4*1  ] = [3, 5]
  assert_eq((v[0] - (4.0 : Float)).abs() < (0.000001 : Float), true)
  assert_eq((v[1] - (7.0 : Float)).abs() < (0.000001 : Float), true)
  assert_eq((v[2] - (3.0 : Float)).abs() < (0.000001 : Float), true)
  assert_eq((v[3] - (5.0 : Float)).abs() < (0.000001 : Float), true)
}

test "hc_mix is invariant to positive scaling of the wide input (rmsnorm property)" {
  let eps = (0.0 : Float)
  let norm_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let down_w : Array[Float] = [(1.0 : Float), (2.0 : Float)]
  let up_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let inj_w : Array[Float] = [(1.0 : Float), (1.0 : Float), (1.0 : Float), (1.0 : Float)]
  let x : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let y : Array[Float] = [(20.0 : Float), (40.0 : Float)]
  let a = q4_hc_mix_core(x, norm_w, down_w, up_w, Some(inj_w), 2, 1, 1, eps)
  let b = q4_hc_mix_core(y, norm_w, down_w, up_w, Some(inj_w), 2, 1, 1, eps)
  guard a is Some((ma, ia)) else { assert_eq(true, false); return }
  guard b is Some((mb, ib)) else { assert_eq(true, false); return }
  assert_eq((ma[0] - mb[0]).abs() < (0.000001 : Float), true)
  for c in 0..<2 { assert_eq((ia[c] - ib[c]).abs() < (0.000001 : Float), true) }
}

test "hc_mix dim=1 eps=0 hand-computed values" {
  // x=[2,4] -> xn=[1,1] (inv=1/2,1/4); lo=silu((1*1+1*2)/2)=silu(1.5);
  // gate=[silu(1.5), silu(1.5)]; mixed = mean(1*sigmoid(gate)) = sigmoid(silu(1.5));
  // inject[c] = 1*1+1*1 = 2
  let eps = (0.0 : Float)
  let norm_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let down_w : Array[Float] = [(1.0 : Float), (2.0 : Float)]
  let up_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let inj_w : Array[Float] = [(1.0 : Float), (1.0 : Float), (1.0 : Float), (1.0 : Float)]
  let x : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let a = q4_hc_mix_core(x, norm_w, down_w, up_w, Some(inj_w), 2, 1, 1, eps)
  guard a is Some((mixed, inj)) else { assert_eq(true, false); return }
  let expect = hv_sigmoid(hv_silu((1.5 : Float)))
  assert_eq((mixed[0] - expect).abs() < (0.000001 : Float), true)
  assert_eq((inj[0] - (2.0 : Float)).abs() < (0.000001 : Float), true)
  assert_eq((inj[1] - (2.0 : Float)).abs() < (0.000001 : Float), true)
}

test "split down_inject: down rows first, inject tail rows" {
  // hc_dim=4, low_rank=2, hc=1 -> comb is [4, 3] row-major
  let comb : Array[Float] = []
  for i in 0..<12 { comb.push(Float::from_int(i)) }
  let sp = q4_split_down_inject(comb, 4, 2, 1)
  guard sp is Some((down, inj)) else { assert_eq(true, false); return }
  assert_eq(down.length(), 8)
  assert_eq(inj.length(), 4)
  // down rows 0..1 = comb[0..7] ; inject row = comb[8..11]
  for i in 0..<8 { assert_eq(down[i], comb[i]) }
  for i in 0..<4 { assert_eq(inj[i], comb[8 + i]) }
}
