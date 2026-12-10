///| MoE FFN: router (softmax top-k) + routed experts + shared expert.
///| Third-party reference: llama.cpp (MIT License, Copyright (c) 2023-2024 The ggml authors).\n///| See LICENSE.ggml in the repository root for the upstream license text.\n
///| Reference: llama.cpp src/llama-graph.cpp build_moe_ffn with
///| LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX and gemma4.cpp build_arch_graph.
///| Single-device path keeps all E experts addressable; top-k only selects
///| which k get evaluated, it never prunes the router's candidate set.

fn moe_zeros(n : Int) -> Array[Float] { Array::make(n, (0.0 : Float)) }

///| GELU (tanh approximation) matching ggml GELU for GEGLU.
pub fn gelu(x : Float) -> Float {
  let c = (0.7978845608028654 : Float)
  let k = (0.044715 : Float)
  let t = c * (x + k * x * x * x)
  0.5 * x * (Float::from_int(1) + @math.tanhf(t))
}

fn rmsnorm_in(x : Array[Float], w : FixedArray[Float], out : Array[Float], eps : Float) -> Unit {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv * w[i] }
}

///| General matvec with GGUF row-major layout [in, out]: w[o + i*out].
fn gemv(w : FixedArray[Float], x : Array[Float], y : Array[Float],
        in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[o + i * out_dim] }
    y[o] = acc
  }
}

///| Matvec for one expert slice of a GGUF 3D tensor with dims {ne0, ne1, E}.
///| ggml layout: ne0 fastest, so element(o, i, e) = w[o + i*ne0 + e*ne0*ne1].
///| `ne0` is the row stride (dim for gate_up, ffn_exp for down); `ne1` is the
///| column count; out_start/out_dim select a contiguous slice of ne1.
fn gemv_expert(w : FixedArray[Float], x : Array[Float], y : Array[Float],
               ne0 : Int, ne1 : Int, expert : Int, out_start : Int, out_dim : Int) -> Unit {
  let base = expert * ne0 * ne1
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<ne0 { acc = acc + x[i] * w[base + (out_start + o) + i * ne0] }
    y[o] = acc
  }
}

///| Softmax over router logits (stored expert-major: logits[e]).
fn softmax(logits : Array[Float], out : Array[Float]) -> Unit {
  let n = logits.length()
  let mut mx = logits[0]
  for i in 1..<n { if logits[i] > mx { mx = logits[i] } }
  let mut den : Float = 0.0
  for i in 0..<n {
    let e = @math.expf(logits[i] - mx)
    out[i] = e
    den = den + e
  }
  for i in 0..<n { out[i] = out[i] / den }
}

///| Select top-k expert ids by probability (descending, stable tie by index).
pub fn topk_indices(probs : Array[Float], k : Int) -> Array[Int] {
  let n = probs.length()
  let take = if k < n { k } else { n }
  let idx : Array[Int] = []
  let used = Array::make(n, false)
  for _ in 0..<take {
    let mut best = -1
    let mut bv = (-1.0 : Float)
    for e in 0..<n {
      if !used[e] && probs[e] > bv { bv = probs[e]; best = e }
    }
    if best < 0 { break }
    used[best] = true
    idx.push(best)
  }
  idx
}

///| Compute gemma4 MoE router logits: softmax over
///|   (RMSNorm(attn_out) * 1/sqrt(dim) * gate_inp_s) @ gate_inp
pub struct RouterOutput {
  probs : Array[Float]
  experts : Array[Int]
}

pub fn route_gemma4(
  snap : LazySnapshot,
  layer : Int,
  attn_out : Array[Float],
) -> RouterOutput {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let e = snap.expert_count
  let wg = match lazy_tensor(snap, pre + "ffn_gate_inp.weight") {
    Some(w) => w
    None => return { probs: moe_zeros(e), experts: [] }
  }
  let ws = match lazy_tensor(snap, pre + "ffn_gate_inp.scale") {
    Some(w) => w
    None => return { probs: moe_zeros(e), experts: [] }
  }
  let normed = moe_zeros(dim)
  // Router uses raw RMSNorm without learned weight, times per-channel scale.
  let mut ss : Float = 0.0
  for i in 0..<dim { ss = ss + attn_out[i] * attn_out[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(dim) + snap.eps, (0.5 : Float))
  let scale = Float::from_int(1) / @math.powf(Float::from_int(dim), (0.5 : Float))
  for i in 0..<dim { normed[i] = attn_out[i] * inv * scale * ws[i] }

  let logits = moe_zeros(e)
  gemv(wg, normed, logits, dim, e)
  let probs = moe_zeros(e)
  softmax(logits, probs)
  let experts = topk_indices(probs, snap.expert_used)
  { probs, experts }
}

///| GEGLU expert FFN for one selected expert:
///|   gate_up [dim, 2*ffn_exp, E] -> gate=first half, up=second half
///|   act = gelu(gate) * up; down [ffn_exp, dim, E] -> out
fn expert_geglu(
  snap : LazySnapshot,
  layer : Int,
  x : Array[Float],
  expert : Int,
) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let fe = snap.ffn_exp
  let wgu = match lazy_tensor(snap, pre + "ffn_gate_up_exps.weight") {
    Some(w) => w
    None => return moe_zeros(dim)
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down_exps.weight") {
    Some(w) => w
    None => return moe_zeros(dim)
  }
  let gate = moe_zeros(fe)
  let up = moe_zeros(fe)
  // gate_up dims {dim, 2*fe, E}: ne0=dim (input stride), ne1=2*fe (columns).
  gemv_expert(wgu, x, gate, dim, 2 * fe, expert, 0, fe)
  gemv_expert(wgu, x, up, dim, 2 * fe, expert, fe, fe)
  let act = moe_zeros(fe)
  for i in 0..<fe { act[i] = gelu(gate[i]) * up[i] }
  let out = moe_zeros(dim)
  // down dims {fe, dim, E}: ne0=fe (input stride), ne1=dim (columns).
  gemv_expert(wd, act, out, fe, dim, expert, 0, dim)
  out
}

///| Shared expert: standard GEGLU FFN with dense weights.
///| Returns the expert output before post_norm_1 (caller applies norm).
fn shared_expert(
  snap : LazySnapshot,
  layer : Int,
  x : Array[Float],
) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let nff = snap.ffn
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") {
    Some(w) => w
    None => return moe_zeros(dim)
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") {
    Some(w) => w
    None => return moe_zeros(dim)
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") {
    Some(w) => w
    None => return moe_zeros(dim)
  }
  let gate = moe_zeros(nff)
  let up = moe_zeros(nff)
  gemv(wg, x, gate, dim, nff)
  gemv(wu, x, up, dim, nff)
  let act = moe_zeros(nff)
  for i in 0..<nff { act[i] = gelu(gate[i]) * up[i] }
  let out = moe_zeros(dim)
  gemv(wd, act, out, nff, dim)
  out
}

///| Full gemma4 MoE FFN step for one token, given the attention residual
///| `attn_out` (already post-attention residual). Mirrors gemma4.cpp:
///|   shared = post_norm_1(GEGLU(norm_1(attn_out)))
///|   routed = post_norm_2(sum_k p_k * expert_k(norm_2(attn_out)))
///|   ffn_out = post_ffn_norm(shared + routed)
pub fn moe_ffn_step(
  snap : LazySnapshot,
  layer : Int,
  attn_out : Array[Float],
  router : RouterOutput,
) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let norm1 = match lazy_tensor(snap, pre + "ffn_norm.weight") {
    Some(w) => w
    None => return attn_out
  }
  let norm2 = match lazy_tensor(snap, pre + "pre_ffw_norm_2.weight") {
    Some(w) => w
    None => return attn_out
  }
  let post1 = match lazy_tensor(snap, pre + "post_ffw_norm_1.weight") {
    Some(w) => w
    None => return attn_out
  }
  let post2 = match lazy_tensor(snap, pre + "post_ffw_norm_2.weight") {
    Some(w) => w
    None => return attn_out
  }
  let postf = match lazy_tensor(snap, pre + "ffn_post_norm.weight") {
    Some(w) => w
    None => return attn_out
  }

  // shared expert branch
  let sx = moe_zeros(dim)
  rmsnorm_in(attn_out, norm1, sx, snap.eps)
  let shared = shared_expert(snap, layer, sx)
  let shared_n = moe_zeros(dim)
  rmsnorm_in(shared, post1, shared_n, snap.eps)

  // routed expert branch
  let rx = moe_zeros(dim)
  rmsnorm_in(attn_out, norm2, rx, snap.eps)
  let routed = moe_zeros(dim)
  for e in router.experts {
    let p = router.probs[e]
    let eo = expert_geglu(snap, layer, rx, e)
    for i in 0..<dim { routed[i] = routed[i] + p * eo[i] }
  }
  let routed_n = moe_zeros(dim)
  rmsnorm_in(routed, post2, routed_n, snap.eps)

  let combined = moe_zeros(dim)
  for i in 0..<dim { combined[i] = shared_n[i] + routed_n[i] }
  let out = moe_zeros(dim)
  rmsnorm_in(combined, postf, out, snap.eps)
  for i in 0..<dim { out[i] = out[i] + attn_out[i] }
  out
}
