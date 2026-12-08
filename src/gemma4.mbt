///| gemma4 full-attention + MoE layer forward.
///| Third-party reference: llama.cpp (MIT License, Copyright (c) 2023-2024 The ggml authors).\n///| See LICENSE.ggml in the repository root for the upstream license text.\n
///| Reference: llama.cpp src/models/gemma4.cpp build_arch_graph.
///| Differences from qwen35 stack: no fused q-gate, V uses RMSNorm,
///| partial RoPE from an external rope_freqs table, and MoE FFN with
///| shared expert + routed experts (see moe.mbt).
///| Numerical alignment with llama.cpp is not asserted here (see L7 blueprint).

fn g4_zeros(n : Int) -> Array[Float] { Array::make(n, (0.0 : Float)) }

fn g4_rmsnorm(
  x : Array[Float], w : FixedArray[Float], out : Array[Float],
  eps : Float, offset : Int, n : Int,
) -> Unit {
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[offset + i] * x[offset + i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[offset + i] * inv * w[i] }
}

fn g4_gemv(w : FixedArray[Float], x : Array[Float], y : Array[Float],
           in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[o + i * out_dim] }
    y[o] = acc
  }
}

///| Apply partial RoPE to a head vector. `freqs` is the external table from
///| rope_freqs.weight; pairs (2i, 2i+1) rotate by pos*freqs[i].
fn g4_rope(vec : Array[Float], freqs : FixedArray[Float], pos : Int) -> Unit {
  let npairs = freqs.length()
  let mut i = 0
  while i < npairs && 2 * i + 1 < vec.length() {
    let ang = Float::from_int(pos) * freqs[i]
    let c = @math.cosf(ang)
    let s = @math.sinf(ang)
    let a = vec[2 * i]
    let b = vec[2 * i + 1]
    vec[2 * i] = a * c - b * s
    vec[2 * i + 1] = a * s + b * c
    i = i + 1
  }
}

fn g4_softmax(scores : Array[Float], out : Array[Float], n : Int) -> Unit {
  let mut mx = scores[0]
  for i in 1..<n { if scores[i] > mx { mx = scores[i] } }
  let mut den : Float = 0.0
  for i in 0..<n {
    let e = @math.expf(scores[i] - mx)
    out[i] = e
    den = den + e
  }
  for i in 0..<n { out[i] = out[i] / den }
}

///| One gemma4 attention layer step (single token, incremental KV).
fn gemma4_attention_step(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  pos : Int,
  kv : Array[Float],
  seq_cap : Int,
) -> Array[Float] {
  let dim = snap.dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let pre = "blk." + layer.to_string() + "."
  let qdim = nh * hd
  let kvdim = nkv * hd

  let norm_w = match lazy_tensor(snap, pre + "attn_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  let x = g4_zeros(dim)
  g4_rmsnorm(hidden, norm_w, x, snap.eps, 0, dim)

  let wq = match lazy_tensor(snap, pre + "attn_q.weight") {
    Some(w) => w
    None => return hidden
  }
  let wk = match lazy_tensor(snap, pre + "attn_k.weight") {
    Some(w) => w
    None => return hidden
  }
  let wv = match lazy_tensor(snap, pre + "attn_v.weight") {
    Some(w) => w
    None => return hidden
  }
  let q = g4_zeros(qdim)
  let k = g4_zeros(kvdim)
  let v = g4_zeros(kvdim)
  g4_gemv(wq, x, q, dim, qdim)
  g4_gemv(wk, x, k, dim, kvdim)
  g4_gemv(wv, x, v, dim, kvdim)

  // Per-head Q/K RMSNorm with learned weight; V uses plain RMSNorm.
  let qnw = match lazy_tensor(snap, pre + "attn_q_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  let knw = match lazy_tensor(snap, pre + "attn_k_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  for h in 0..<nh {
    let seg = g4_zeros(hd)
    for d in 0..<hd { seg[d] = q[h * hd + d] }
    g4_rmsnorm(seg, qnw, seg, snap.eps, 0, hd)
    for d in 0..<hd { q[h * hd + d] = seg[d] }
  }
  for h in 0..<nkv {
    let seg = g4_zeros(hd)
    for d in 0..<hd { seg[d] = k[h * hd + d] }
    g4_rmsnorm(seg, knw, seg, snap.eps, 0, hd)
    for d in 0..<hd { k[h * hd + d] = seg[d] }
    let mut ss : Float = 0.0
    for d in 0..<hd { ss = ss + v[h * hd + d] * v[h * hd + d] }
    let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(hd) + snap.eps, (0.5 : Float))
    for d in 0..<hd { v[h * hd + d] = v[h * hd + d] * inv }
  }

  // RoPE: use global rope_freqs table if present; fallback to none.
  match lazy_tensor(snap, "rope_freqs.weight") {
    Some(freqs) => {
      for h in 0..<nh {
        let seg = g4_zeros(hd)
        for d in 0..<hd { seg[d] = q[h * hd + d] }
        g4_rope(seg, freqs, pos)
        for d in 0..<hd { q[h * hd + d] = seg[d] }
      }
      for h in 0..<nkv {
        let seg = g4_zeros(hd)
        for d in 0..<hd { seg[d] = k[h * hd + d] }
        g4_rope(seg, freqs, pos)
        for d in 0..<hd { k[h * hd + d] = seg[d] }
      }
    }
    None => ignore(())
  }

  // store K,V at pos
  let kbase = 0
  let vbase = seq_cap * kvdim
  for d in 0..<kvdim { kv[kbase + pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kv[vbase + pos * kvdim + d] = v[d] }

  let scale = Float::from_int(1) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let group = nh / nkv
  let attn = g4_zeros(qdim)
  for h in 0..<nh {
    let kh = h / group
    let scores = g4_zeros(pos + 1)
    let probs = g4_zeros(pos + 1)
    let mut mx = (-1000000000.0 : Float)
    for t in 0..<=pos {
      let mut sc : Float = 0.0
      for d in 0..<hd { sc = sc + q[h * hd + d] * kv[kbase + t * kvdim + kh * hd + d] }
      sc = sc * scale
      scores[t] = sc
      if sc > mx { mx = sc }
    }
    for t in 0..<=pos { scores[t] = @math.expf(scores[t] - mx) }
    g4_softmax(scores, probs, pos + 1)
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..<=pos { acc = acc + probs[t] * kv[vbase + t * kvdim + kh * hd + d] }
      attn[h * hd + d] = acc
    }
  }

  let wo = match lazy_tensor(snap, pre + "attn_output.weight") {
    Some(w) => w
    None => return hidden
  }
  let proj = g4_zeros(dim)
  g4_gemv(wo, attn, proj, qdim, dim)

  // attn_out = hidden + proj (gemma4 attention residual before FFN)
  let attn_out = g4_zeros(dim)
  for i in 0..<dim { attn_out[i] = hidden[i] + proj[i] }
  attn_out
}

///| Determine if a layer has routed experts (MoE) from tensor presence.
fn gemma4_is_moe(snap : LazySnapshot, layer : Int) -> Bool {
  match lazy_tensor(snap, "blk." + layer.to_string() + ".ffn_gate_inp.weight") {
    Some(_) => true
    None => false
  }
}

///| Dense FFN path for non-MoE gemma4 layers (GEGLU + post norm).
fn gemma4_dense_ffn(snap : LazySnapshot, layer : Int, attn_out : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let nff = snap.ffn
  let nw = match lazy_tensor(snap, pre + "ffn_norm.weight") { Some(w) => w; None => return attn_out }
  let pw = match lazy_tensor(snap, pre + "ffn_post_norm.weight") { Some(w) => w; None => return attn_out }
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") { Some(w) => w; None => return attn_out }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") { Some(w) => w; None => return attn_out }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") { Some(w) => w; None => return attn_out }
  let x = g4_zeros(dim)
  g4_rmsnorm(attn_out, nw, x, snap.eps, 0, dim)
  let g = g4_zeros(nff)
  let u = g4_zeros(nff)
  g4_gemv(wg, x, g, dim, nff)
  g4_gemv(wu, x, u, dim, nff)
  let a = g4_zeros(nff)
  for i in 0..<nff { a[i] = gelu(g[i]) * u[i] }
  let fo = g4_zeros(dim)
  g4_gemv(wd, a, fo, nff, dim)
  let normed = g4_zeros(dim)
  for i in 0..<dim { normed[i] = fo[i] + attn_out[i] }
  let out = g4_zeros(dim)
  g4_rmsnorm(normed, pw, out, snap.eps, 0, dim)
  out
}

///| Forward one token through the gemma4 layer stack.
pub fn gemma4_forward_token(
  snap : LazySnapshot,
  hidden : Array[Float],
  pos : Int,
  seq_cap : Int,
  kv : Array[Float],
  layer_limit : Int,
) -> Array[Float] {
  let mut h = hidden
  let limit = if layer_limit <= 0 || layer_limit > snap.layers { snap.layers } else { layer_limit }
  for layer in 0..<limit {
    let ao = gemma4_attention_step(snap, layer, h, pos, kv, seq_cap)
    if gemma4_is_moe(snap, layer) {
      let router = route_gemma4(snap, layer, ao)
      h = moe_ffn_step(snap, layer, ao, router)
    } else {
      h = gemma4_dense_ffn(snap, layer, ao)
    }
  }
  h
}
