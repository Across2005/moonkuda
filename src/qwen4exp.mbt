///| qwen4exp hyper-connection (HC) mixers: P2-04b.
///| Reference: fork models/qwen4exp.cpp build_hc_mix / build_hc_combine.
///| Wide residual layout: hc streams of dim, stream c at [c*dim, (c+1)*dim).

///| Core mixer (no IO): wide [hc*dim] -> (block input [dim], inject [hc]).
///| w_norm: per-stream gamma, length hc*dim (converter folded 1+w).
///| w_down: GGML [hc_dim, low_rank] rows 0..low_rank-1; w_up: [low_rank, hc_dim];
///| w_inject: GGML [hc_dim, hc] stored as the tail low_rank..low_rank+hc of the
///| combined down_inject tensor (dims[1] = low_rank + hc) — caller slices it.
fn q4_hc_mix_core(x : Array[Float], norm_w : FixedArray[Float],
                  comb : FixedArray[Float], up_w : FixedArray[Float],
                  hc : Int, dim : Int, low_rank : Int,
                  eps : Float) -> (Array[Float], Array[Float])? {
  let hc_dim = hc * dim
  if x.length() != hc_dim || norm_w.length() != hc_dim { return None }
  // comb is the combined [hc_dim, low_rank+hc] down_inject tensor:
  // rows 0..low_rank-1 = down, rows low_rank..low_rank+hc-1 = inject.
  if comb.length() != hc_dim * (low_rank + hc) { return None }
  if up_w.length() != low_rank * hc_dim { return None }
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
    for i in 0..<hc_dim { acc = acc + xn[i] * comb[ob + i] }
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
  // inject[c] = comb[:, low_rank+c] . xn
  let inject : Array[Float] = []
  for c in 0..<hc {
    let mut acc = (0.0 : Float)
    let ob = (low_rank + c) * hc_dim
    for i in 0..<hc_dim { acc = acc + xn[i] * comb[ob + i] }
    inject.push(acc)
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

///| Test helper: build a FixedArray from an Array (FixedArray elements are
///| assignable, so this is a straight copy with no aliasing surprises).
fn q4_fa(src : Array[Float]) -> FixedArray[Float] {
  let fa = FixedArray::make(src.length(), (0.0 : Float))
  for i in 0..<src.length() { fa[i] = src[i] }
  fa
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
  q4_hc_mix_core(x, norm_w, down_inj, up_w, hc, dim, low_rank, snap.eps)
}



// ---- PLE (per-layer input embedding): P2-04b ----

///| Per-stream grouped RMSNorm: reduce over one stream of dim, scale by the
///| [dim, hc] gamma (converter folded 1+w), output [hc*dim].
fn q4_grouped_norm(x : Array[Float], w : Array[Float],
                   hc : Int, dim : Int, eps : Float) -> Array[Float]? {
  let hc_dim = hc * dim
  if x.length() != hc_dim || w.length() != hc_dim { return None }
  let out = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc {
    let base = c * dim
    let mut ss = (0.0 : Float)
    for d in 0..<dim { let v = x[base + d]; ss = ss + v * v }
    let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(dim) + eps, (0.5 : Float))
    for d in 0..<dim { out[base + d] = x[base + d] * inv * w[base + d] }
  }
  Some(out)
}

///| PLE n-gram row ids for one token (fork llm_graph_input_qwen4exp_ple::set_input):
///| ctx[0]=tok, predecessors oldest-first (-1 = missing), an EOS anywhere earlier
///| in the window resets everything at or before it; row h = mixed % vocab[h] +
///| offsets[h] where mixed = ctx[0]*mult[0] xor ctx[j]*mult[j] (u64 wrap in the
///| reference; ctx*mult stays below 2^63 for this vocab so Int64 matches).
fn q4_ple_rows(tok : Int, prev : Array[Int], eos : Int,
               ngram : Int, per_gram : Int,
               offsets : Array[Int], vocab_sizes : Array[Int],
               mult : Array[Int64]) -> Array[Int]? {
  let n_prev = ngram - 1
  if n_prev < 1 || prev.length() != n_prev { return None }
  let n_heads = n_prev * per_gram
  if offsets.length() != n_heads || vocab_sizes.length() != n_heads ||
     mult.length() < ngram { return None }
  let ctx : Array[Int] = [tok]
  let mut cut = false
  for s in 1..<ngram {
    let t = if cut { -1 } else { prev[n_prev - s] }
    cut = cut || t < 0 || t == eos
    ctx.push(if cut { eos } else { t })
  }
  let out = Array::make(n_heads, 0)
  for n in 2..=ngram {
    let mut mixed : Int64 = ctx[0].to_int64() * mult[0]
    for j in 1..<n { mixed = mixed ^ (ctx[j].to_int64() * mult[j]) }
    let base = (n - 2) * per_gram
    for g in 0..<per_gram {
      let h = base + g
      out[h] = (mixed % vocab_sizes[h].to_int64()).to_int() + offsets[h]
    }
  }
  Some(out)
}

///| One PLE step for a single token / single sequence (fork build_ple):
///| key/value from the gathered emb, grouped norms over each stream, signed
///| square-root sigmoid gate, broadcast value gated per stream, depthwise
///| causal conv over the n-gram window, then hidden + gated + conv_out.
///| Returns (wide_out [hc*dim], new conv state [hist*hc_dim], hist = (kern-1)*dil).
fn q4_ple_step_core(emb : Array[Float], hidden : Array[Float],
                    key_w : Array[Float], value_w : Array[Float],
                    norm_key : Array[Float], norm_query : Array[Float],
                    norm_conv : Array[Float], conv_w : Array[Float],
                    state : Array[Float],
                    hc : Int, dim : Int, eps : Float,
                    kern : Int, dil : Int) -> (Array[Float], Array[Float])? {
  let hc_dim = hc * dim
  if kern < 1 || dil < 1 || key_w.length() % hc_dim != 0 { return None }
  let ple_in = key_w.length() / hc_dim
  if emb.length() != ple_in || value_w.length() != dim * dim { return None }
  if hidden.length() != hc_dim { return None }
  // key = key_w @ emb -> [hc_dim]; value = value_w @ emb -> [dim]
  let key = Array::make(hc_dim, (0.0 : Float))
  for o in 0..<hc_dim {
    let mut acc = (0.0 : Float)
    let ob = o * ple_in
    for i in 0..<ple_in { acc = acc + emb[i] * key_w[ob + i] }
    key[o] = acc
  }
  let value = Array::make(dim, (0.0 : Float))
  for o in 0..<dim {
    let mut acc = (0.0 : Float)
    let ob = o * dim
    for i in 0..<dim { acc = acc + emb[i] * value_w[ob + i] }
    value[o] = acc
  }
  q4_ple_step_kv(key, value, hidden, norm_key, norm_query, norm_conv, conv_w,
                 state, hc, dim, eps, kern, dil)
}

///| PLE tail with key/value precomputed (GPU BF16 GEMV path for qwen4exp).
fn q4_ple_step_kv(key : Array[Float], value : Array[Float],
                  hidden : Array[Float],
                  norm_key : Array[Float], norm_query : Array[Float],
                  norm_conv : Array[Float], conv_w : Array[Float],
                  state : Array[Float],
                  hc : Int, dim : Int, eps : Float,
                  kern : Int, dil : Int) -> (Array[Float], Array[Float])? {
  let hc_dim = hc * dim
  if kern < 1 || dil < 1 { return None }
  if key.length() != hc_dim || value.length() != dim { return None }
  if hidden.length() != hc_dim { return None }
  let hist = (kern - 1) * dil
  if state.length() != hist * hc_dim { return None }
  if conv_w.length() != kern * hc_dim { return None }
  let kn = q4_grouped_norm(key, norm_key, hc, dim, eps)
  guard kn is Some(key_n) else { return None }
  let qn = q4_grouped_norm(hidden, norm_query, hc, dim, eps)
  guard qn is Some(query) else { return None }
  // per-stream dot / sqrt(dim), signed sqrt, sigmoid
  let inv_sd = Float::from_int(1) / @math.powf(Float::from_int(dim), (0.5 : Float))
  let gated = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc {
    let base = c * dim
    let mut s = (0.0 : Float)
    for d in 0..<dim { s = s + key_n[base + d] * query[base + d] }
    s = s * inv_sd
    let zero = (0.0 : Float)
    let sg = if s > zero { Float::from_int(1) }
             else if s < zero { zero - Float::from_int(1) }
             else { zero }
    let a = if s < zero { zero - s } else { s }
    let a_clamped = if a > (0.000001 : Float) { a } else { (0.000001 : Float) }
    let mag = @math.powf(a_clamped, (0.5 : Float))
    let g = hv_sigmoid(sg * mag)
    for d in 0..<dim { gated[base + d] = value[d] * g }
  }
  // depthwise causal conv over [state rows; gated-normed new row]
  let gn = q4_grouped_norm(gated, norm_conv, hc, dim, eps)
  guard gn is Some(new_row) else { return None }
  let conv_out = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc_dim {
    let mut acc = (0.0 : Float)
    for k in 0..<kern {
      let tap = hist - (kern - 1 - k) * dil
      let v = if tap < hist { state[tap * hc_dim + c] } else { new_row[c] }
      acc = acc + v * conv_w[k + c * kern]
    }
    conv_out[c] = hv_silu(acc)
  }
  // roll state: drop the oldest row, append the new row
  let ns = Array::make(hist * hc_dim, (0.0 : Float))
  if hist > 0 {
    for r in 1..<hist {
      for c in 0..<hc_dim { ns[(r - 1) * hc_dim + c] = state[r * hc_dim + c] }
    }
    for c in 0..<hc_dim { ns[(hist - 1) * hc_dim + c] = new_row[c] }
  }
  let out = Array::make(hc_dim, (0.0 : Float))
  for i in 0..<hc_dim { out[i] = hidden[i] + gated[i] + conv_out[i] }
  Some((out, ns))
}

// ---- P2-04b unit tests ----


test "ple rows golden (real GGUF constants) tok=628 prev=[6801,279]" {
  let offs : Array[Int] = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
                            60000602, 70000771, 80000960, 90001183, 100001412,
                            110001659, 120001912, 130002173, 140002444, 150002747]
  let vsz : Array[Int] = [10000019, 10000079, 10000103, 10000121, 10000139,
                           10000141, 10000169, 10000189, 10000223, 10000229,
                           10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
  let mult : Array[Int64] = [23703573157769L, 20109073645365L, 8052911324071L]
  let prev : Array[Int] = [6801, 279]
  let r = q4_ple_rows(628, prev, 248044, 3, 8, offs, vsz, mult)
  guard r is Some(v) else { assert_eq(true, false); return }
  let want : Array[Int] = [9471528, 14551853, 26805654, 33579085, 40423742,
                            52299923, 68656714, 77588485, 86515151, 98626706,
                            105239900, 117537617, 124006712, 134709486, 141826244, 158914988]
  assert_eq(v.length(), 16)
  for i in 0..<16 { assert_eq(v[i], want[i]) }
}

test "ple rows golden missing predecessor (-1 reads as EOS)" {
  let offs : Array[Int] = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
                            60000602, 70000771, 80000960, 90001183, 100001412,
                            110001659, 120001912, 130002173, 140002444, 150002747]
  let vsz : Array[Int] = [10000019, 10000079, 10000103, 10000121, 10000139,
                           10000141, 10000169, 10000189, 10000223, 10000229,
                           10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
  let mult : Array[Int64] = [23703573157769L, 20109073645365L, 8052911324071L]
  let prev : Array[Int] = [316, -1]
  let r = q4_ple_rows(13847, prev, 248044, 3, 8, offs, vsz, mult)
  guard r is Some(v) else { assert_eq(true, false); return }
  let want : Array[Int] = [5933861, 13709978, 20279170, 31002787, 42409093,
                            58903993, 69603011, 78414664, 80684472, 99843894,
                            105353078, 113200289, 120930704, 134773777, 140280324, 159070686]
  for i in 0..<16 { assert_eq(v[i], want[i]) }
}

test "ple rows golden EOS in window resets the prefix" {
  let offs : Array[Int] = [0, 10000019, 20000098, 30000201, 40000322, 50000461,
                            60000602, 70000771, 80000960, 90001183, 100001412,
                            110001659, 120001912, 130002173, 140002444, 150002747]
  let vsz : Array[Int] = [10000019, 10000079, 10000103, 10000121, 10000139,
                           10000141, 10000169, 10000189, 10000223, 10000229,
                           10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
  let mult : Array[Int64] = [23703573157769L, 20109073645365L, 8052911324071L]
  let prev : Array[Int] = [248044, 10]
  let r = q4_ple_rows(5, prev, 248044, 3, 8, offs, vsz, mult)
  guard r is Some(v) else { assert_eq(true, false); return }
  let want : Array[Int] = [7943647, 18807040, 25157333, 37421984, 49688237,
                            51051252, 60135365, 73769355, 89121535, 92592292,
                            101633282, 110856677, 125391673, 137155547, 143643748, 151088173]
  for i in 0..<16 { assert_eq(v[i], want[i]) }
}

test "ple step: zero value/gate path adds only the conv tap, state rolls" {
  // hc=2 dim=2 -> hc_dim=4; ple_in=2; kern=2 dil=2 -> hist=2
  let eps = (0.00001 : Float)
  let emb : Array[Float] = [(1.0 : Float), (2.0 : Float)]
  let hidden : Array[Float] = [(1.0 : Float), (1.0 : Float), (1.0 : Float), (1.0 : Float)]
  let key_w : Array[Float] = Array::make(8, (0.0 : Float))       // all zero -> key=0 -> gate irrelevant
  let value_w : Array[Float] = Array::make(4, (0.0 : Float))     // value=0 -> gated=0
  let norm_key : Array[Float] = Array::make(4, (1.0 : Float))
  let norm_query : Array[Float] = Array::make(4, (1.0 : Float))
  let norm_conv : Array[Float] = Array::make(4, (1.0 : Float))
  let conv_w : Array[Float] = Array::make(8, (1.0 : Float))      // all taps weight 1
  let state : Array[Float] = [(1.0 : Float), (1.0 : Float), (1.0 : Float), (1.0 : Float),
                              (2.0 : Float), (2.0 : Float), (2.0 : Float), (2.0 : Float)]
  let r = q4_ple_step_core(emb, hidden, key_w, value_w, norm_key, norm_query,
                           norm_conv, conv_w, state, 2, 2, eps, 2, 2)
  guard r is Some((out, ns)) else { assert_eq(true, false); return }
  // gated = 0 (value 0); conv taps: k=0 reads state row0 (=1), k=1 reads the new row (=0)
  // conv_out = silu(1 + 0) per channel; out = hidden + silu(1)
  let e = hv_silu((1.0 : Float))
  for i in 0..<4 {
    assert_eq((out[i] - (hidden[i] + e)).abs() < (0.000001 : Float), true)
  }
  // state roll: hist=2 -> [old row1, new row]
  for i in 0..<4 {
    assert_eq((ns[i] - (2.0 : Float)).abs() < (0.000001 : Float), true)
    assert_eq((ns[4 + i] - (0.0 : Float)).abs() < (0.000001 : Float), true)
  }
}

test "ple step: zero conv weights make out == hidden exactly (gated=0 path)" {
  let eps = (0.00001 : Float)
  let emb : Array[Float] = [(1.0 : Float), (2.0 : Float)]
  let hidden : Array[Float] = [(1.0 : Float), (2.0 : Float), (3.0 : Float), (4.0 : Float)]
  let key_w : Array[Float] = Array::make(8, (0.0 : Float))
  let value_w : Array[Float] = Array::make(4, (0.0 : Float))
  let norm_key : Array[Float] = Array::make(4, (1.0 : Float))
  let norm_query : Array[Float] = Array::make(4, (1.0 : Float))
  let norm_conv : Array[Float] = Array::make(4, (1.0 : Float))
  let conv_w : Array[Float] = Array::make(8, (0.0 : Float))
  let state : Array[Float] = Array::make(8, (0.0 : Float))
  let r = q4_ple_step_core(emb, hidden, key_w, value_w, norm_key, norm_query,
                           norm_conv, conv_w, state, 2, 2, eps, 2, 2)
  guard r is Some((out, _ns)) else { assert_eq(true, false); return }
  for i in 0..<4 {
    assert_eq((out[i] - hidden[i]).abs() < (0.000001 : Float), true)
  }
}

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
  // comb = [down rows | inject tail rows], hc_dim=2, low_rank=1, hc=2
  let comb : Array[Float] = down_w + inj_w
  let x : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let y : Array[Float] = [(20.0 : Float), (40.0 : Float)]
  let a = q4_hc_mix_core(x, q4_fa(norm_w), q4_fa(comb), q4_fa(up_w), 2, 1, 1, eps)
  let b = q4_hc_mix_core(y, q4_fa(norm_w), q4_fa(comb), q4_fa(up_w), 2, 1, 1, eps)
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
  let comb : Array[Float] = down_w + inj_w
  let x : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let a = q4_hc_mix_core(x, q4_fa(norm_w), q4_fa(comb), q4_fa(up_w), 2, 1, 1, eps)
  guard a is Some((mixed, inj)) else { assert_eq(true, false); return }
  let expect = hv_sigmoid(hv_silu((1.5 : Float)))
  assert_eq((mixed[0] - expect).abs() < (0.000001 : Float), true)
  assert_eq((inj[0] - (2.0 : Float)).abs() < (0.000001 : Float), true)
  assert_eq((inj[1] - (2.0 : Float)).abs() < (0.000001 : Float), true)
}

test "comb layout: down rows first, inject rows at the tail (core reads by offset)" {
  // hc_dim=2, low_rank=1, hc=1 -> comb is [2, 2] row-major:
  //   down row 0 = comb[0..1], inject row 0 = comb[2..3]
  let comb : Array[Float] = []
  for i in 0..<4 { comb.push(Float::from_int(i)) }
  // down row is comb[0..1]; the inject row is comb[low_rank*hc_dim ..] = comb[2..3]
  let eps = (0.0 : Float)
  let norm_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let up_w : Array[Float] = [(1.0 : Float), (1.0 : Float)]
  let x : Array[Float] = [(2.0 : Float), (4.0 : Float)]
  let a = q4_hc_mix_core(x, q4_fa(norm_w), q4_fa(comb), q4_fa(up_w), 1, 2, 1, eps)
  guard a is Some((mixed, inj)) else { assert_eq(true, false); return }
  // xn = x/sqrt(mean(x^2)) with eps=0 -> xn=[1/sqrt(10), 2/sqrt(10)] scaled by norm_w=1
  // lo = down_row . xn = 1*xn0 + 2*xn1 = 5/sqrt(10); silu(lo/1)
  // gate = up . lo = lo ; mixed = xn0*sigmoid(gate)
  // inject[0] = inject_row . xn = comb[2]*xn0 + comb[3]*xn1 = 2*xn0 + 3*xn1
  let n10 = Float::from_int(1) / @math.powf((10.0 : Float), (0.5 : Float))
  let lo = hv_silu((4.0 : Float) * n10)
  let expect_m0 = (2.0 : Float) * n10 * hv_sigmoid(lo)
  let expect_m1 = (4.0 : Float) * n10 * hv_sigmoid(lo)
  assert_eq((mixed[0] - expect_m0).abs() < (0.000001 : Float), true)
  assert_eq((mixed[1] - expect_m1).abs() < (0.000001 : Float), true)
  assert_eq((inj[0] - ((16.0 : Float) * n10)).abs() < (0.000001 : Float), true)
}
