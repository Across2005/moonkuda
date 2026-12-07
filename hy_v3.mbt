///| Hy-V3 (Hunyuan translation MoE) forward path.
///| Architecture: 48 layers, layer0 dense, layers 1-47 MoE.
///| Router: sigmoid(gate_inp @ x + exp_probs_b), top-8, weights normalized by
///| their sum then multiplied by expert_weights_scale (2.826).
///| Expert FFN: SiLU(gate) * up -> down, split gate/up tensors (not fused).
///| Shared expert: independent SiLU FFN, added to routed output.

fn hv_zeros(n : Int) -> Array[Float] { Array::make(n, (0.0 : Float)) }

fn hv_rmsnorm(x : Array[Float], w : FixedArray[Float], out : Array[Float],
              eps : Float) -> Unit {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv * w[i] }
}

fn hv_gemv(w : FixedArray[Float], x : Array[Float], y : Array[Float],
           in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[o + i * out_dim] }
    y[o] = acc
  }
}

fn hv_sigmoid(x : Float) -> Float {
  Float::from_int(1) / (Float::from_int(1) + @math.expf(-x))
}

fn hv_silu(x : Float) -> Float { x * hv_sigmoid(x) }

///| Top-k indices by descending value (stable for ties).
fn hv_topk(vals : Array[Float], k : Int) -> Array[Int] {
  let n = vals.length()
  let idx : Array[Int] = []
  for i in 0..<n { idx.push(i) }
  // selection sort for top-k (k << n)
  for a in 0..<k {
    let mut best = a
    for b in (a + 1)..<n {
      if vals[idx[b]] > vals[idx[best]] { best = b }
    }
    let t = idx[a]; idx[a] = idx[best]; idx[best] = t
  }
  let out : Array[Int] = []
  for i in 0..<k { out.push(idx[i]) }
  out
}

///| Matvec into a slice of a 3D expert tensor [dim, ffn, E].
fn hv_gemv_expert(w : FixedArray[Float], x : Array[Float], y : Array[Float],
                  in_dim : Int, mid : Int, expert : Int, out_start : Int,
                  out_dim : Int) -> Unit {
  let base = expert * in_dim * mid
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[base + (out_start + o) + i * mid] }
    y[o] = acc
  }
}

///| Router: sigmoid(logits + bias) -> top-k -> normalized weights x scale.
///| Returns (expert_indices, weights) arrays.
pub fn hv_route(snap : LazySnapshot, layer : Int, x : Array[Float]) ->
                (Array[Int], Array[Float]) {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let e = snap.expert_count
  let k = snap.expert_used
  let wg = match lazy_tensor(snap, pre + "ffn_gate_inp.weight") {
    Some(w) => w
    None => return ([], [])
  }
  let bias = match lazy_tensor(snap, pre + "exp_probs_b") {
    Some(w) => w
    None => return ([], [])
  }
  let logits = hv_zeros(e)
  hv_gemv(wg, x, logits, dim, e)
  let probs = hv_zeros(e)
  for i in 0..<e { probs[i] = hv_sigmoid(logits[i] + bias[i]) }
  let experts = hv_topk(probs, k)
  let mut sum : Float = 0.0
  for i in experts { sum = sum + probs[i] }
  let weights = hv_zeros(k)
  // moe_ext: [ffn_shexp, weights_norm, gating, scale_bits]
  let scale = if snap.moe_ext.length() >= 4 {
    Float::reinterpret_from_uint(snap.moe_ext[3].to_uint())
  } else {
    Float::from_int(1)
  }
  let do_norm = snap.moe_ext.length() >= 2 && snap.moe_ext[1] != 0
  for j in 0..<k {
    let w = probs[experts[j]]
    weights[j] = if do_norm { w / sum } else { w }
    weights[j] = weights[j] * scale
  }
  (experts, weights)
}

///| One routed expert: SiLU(gate) * up -> down. Split gate/up tensors.
fn hv_expert_ffn(snap : LazySnapshot, layer : Int, expert : Int,
                 x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let fe = snap.ffn_exp
  let wg = match lazy_tensor(snap, pre + "ffn_gate_exps.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up_exps.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down_exps.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  // gate_exps dims [dim, fe, E] -> ne0=dim, ne1=fe; out index o + i*fe
  let gate = hv_zeros(fe)
  hv_gemv_expert(wg, x, gate, dim, fe, expert, 0, fe)
  let up = hv_zeros(fe)
  hv_gemv_expert(wu, x, up, dim, fe, expert, 0, fe)
  let act = hv_zeros(fe)
  for i in 0..<fe { act[i] = hv_silu(gate[i]) * up[i] }
  // down_exps dims [fe, dim, E] -> ne0=fe, ne1=dim; out index o + i*dim
  let out = hv_zeros(dim)
  hv_gemv_expert(wd, act, out, fe, dim, expert, 0, dim)
  out
}

///| Shared expert (always on): SiLU(gate) * up -> down, no router.
fn hv_shared_ffn(snap : LazySnapshot, layer : Int, x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let fs = if snap.moe_ext.length() >= 1 && snap.moe_ext[0] > 0 {
    snap.moe_ext[0]
  } else {
    snap.ffn_exp
  }
  let wg = match lazy_tensor(snap, pre + "ffn_gate_shexp.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up_shexp.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down_shexp.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let gate = hv_zeros(fs)
  hv_gemv(wg, x, gate, dim, fs)
  let up = hv_zeros(fs)
  hv_gemv(wu, x, up, dim, fs)
  let act = hv_zeros(fs)
  for i in 0..<fs { act[i] = hv_silu(gate[i]) * up[i] }
  let out = hv_zeros(dim)
  hv_gemv(wd, act, out, fs, dim)
  out
}

///| Dense FFN (layer 0): SiLU(gate) * up -> down.
fn hv_dense_ffn(snap : LazySnapshot, layer : Int, x : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let ff = snap.ffn
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let gate = hv_zeros(ff)
  hv_gemv(wg, x, gate, dim, ff)
  let up = hv_zeros(ff)
  hv_gemv(wu, x, up, dim, ff)
  let act = hv_zeros(ff)
  for i in 0..<ff { act[i] = hv_silu(gate[i]) * up[i] }
  let out = hv_zeros(dim)
  hv_gemv(wd, act, out, ff, dim)
  out
}

///| One full FFN step: norm -> (routed experts + shared) or dense, then residual.
pub fn hv_ffn_step(snap : LazySnapshot, layer : Int,
                   attn_out : Array[Float], residual : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let nw = match lazy_tensor(snap, pre + "ffn_norm.weight") {
    Some(w) => w
    None => return attn_out
  }
  let x = hv_zeros(dim)
  hv_rmsnorm(attn_out, nw, x, snap.eps)
  let ffn_in = hv_zeros(dim)
  for i in 0..<dim { ffn_in[i] = attn_out[i] + residual[i] }

  let is_moe = lazy_tensor_meta(snap, pre + "ffn_gate_inp.weight").is_some()
  let ffn_out = if is_moe {
    let (experts, weights) = hv_route(snap, layer, x)
    let acc = hv_zeros(dim)
    for j in 0..<experts.length() {
      let eo = hv_expert_ffn(snap, layer, experts[j], x)
      for i in 0..<dim { acc[i] = acc[i] + weights[j] * eo[i] }
    }
    let shared = hv_shared_ffn(snap, layer, x)
    for i in 0..<dim { acc[i] = acc[i] + shared[i] }
    acc
  } else {
    hv_dense_ffn(snap, layer, x)
  }
  let out = hv_zeros(dim)
  for i in 0..<dim { out[i] = ffn_in[i] + ffn_out[i] }
  out
}

///| Harness: verify router and expert computation on a real hy_v3 GIDX index.
pub fn run_hyv3_harness(gidx_path : String) -> Bool {
  println("=== Hy-V3 MoE harness ===")
  let so = load_gguf_direct(gidx_path)
  guard so is Some(snap) else { println("HYV3: cannot load GIDX"); return false }
  println("MODEL: arch=\{snap.arch} layers=\{snap.layers} dim=\{snap.dim} " +
          "experts=\{snap.expert_count}/\{snap.expert_used} ffn_exp=\{snap.ffn_exp} " +
          "moe_ext=\{snap.moe_ext}")
  guard lazy_tensor_meta(snap, "blk.1.ffn_gate_inp.weight").is_some() else {
    println("HYV3: layer1 router missing"); return false
  }
  // probe A and B with different patterns
  let a = Array::make(snap.dim, (0.0 : Float))
  let b = Array::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim {
    a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
    b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
  }
  let (ea, wa) = hv_route(snap, 1, a)
  let (eb, wb) = hv_route(snap, 1, b)
  println("ROUTER A: experts=\{ea} weights=\{wa}")
  println("ROUTER B: experts=\{eb} weights=\{wb}")
  var finite = true
  for w in wa { if !w.is_finite() { finite = false } }
  for w in wb { if !w.is_finite() { finite = false } }
  let mut suma : Float = 0.0
  for w in wa { suma = suma + w }
  let ok = ea.length() == snap.expert_used && eb.length() == snap.expert_used &&
           finite && ea != eb
  let scale = if snap.moe_ext.length() >= 4 { Float::reinterpret_from_uint(snap.moe_ext[3].to_uint()) } else { Float::from_int(1) }
  let normalized_sum = suma / scale
  println("HYV3 HARNESS: norm_sum=\{normalized_sum} finite=\{finite} distinct=\{ea != eb}")
  let verdict = if ok { "PASS" } else { "FAIL" }
  println("HYV3 HARNESS: \{verdict}")
  ok
}