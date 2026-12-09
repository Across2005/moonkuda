///| Full layer stack forward: interleave SSM (linear attention) layers and
///| full-attention layers per qwen35 layer_types, with real GGUF weights.
///| Third-party reference: llama.cpp (MIT License, Copyright (c) 2023-2024 The ggml authors).\n///| See LICENSE.ggml in the repository root for the upstream license text.\n
///| Pure host-side FP32 orchestration; backend-agnostic and deterministic.

///| Per-layer recurrent state collection for the whole model.
pub struct StackState {
  ssm_states : Array[SsmState]
  kv_cache : Array[Array[Float]]   // per full-attn layer: [2, n_kv, seq, head_dim]
  kv_len : Int
  norms : Array[Float]             // per-layer hidden RMS (diagnostics)
}

pub fn StackState::new(snap : LazySnapshot) -> StackState {
  let states : Array[SsmState] = []
  let conv_dim = 2 * snap.ssm_group * snap.ssm_state + snap.ssm_dt_rank * snap.ssm_state
  for layer in 0..<snap.layers {
    let prefix = "blk." + layer.to_string() + "."
    let is_ssm = match lazy_tensor(snap, prefix + "ssm_conv1d.weight") {
      Some(_) => true
      None => false
    }
    if is_ssm {
      states.push(SsmState::new(layer, conv_dim, snap.ssm_conv, snap.ssm_dt_rank, snap.ssm_state))
    } else {
      // placeholder so index == layer; never stepped for attention layers
      states.push(SsmState::new(layer, conv_dim, snap.ssm_conv, snap.ssm_dt_rank, snap.ssm_state))
    }
  }
  let kv_cache : Array[Array[Float]] = []
  for _ in 0..<snap.layers { kv_cache.push([]) }
  { ssm_states: states, kv_cache, kv_len: 0, norms: [] }
}

fn sigmoidf(x : Float) -> Float { Float::from_int(1) / (Float::from_int(1) + @math.expf(-x)) }

///| Matrix-vector product in GGML layout: a 2D weight is [in, out] with
///| `in` fastest-varying, so element(i, o) = w[i + o*in_dim].
fn gemv_io2(w : FixedArray[Float], x : Array[Float], y : Array[Float],
            in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    let base = o * in_dim
    for i in 0..<in_dim { acc = acc + x[i] * w[base + i] }
    y[o] = acc
  }
}

///| Rotary dimension count for the qwen35 family.
///| Source: GGUF metadata qwen35.rope.dimension_count (both local qwen35
///| models share 64; head_dim is 256, so only the first 64 dims rotate).
fn rope_n_rot() -> Int { 64 }

///| Rotary base for the qwen35 family.
///| Source: GGUF metadata qwen35.rope.freq_base = 10000000.0.
fn rope_freq_base() -> Float { 10000000.0 }

///| Partial NeoX rotary embedding over the first `n_rot` dims of each head.
///| Pair p is (p, p + n_rot/2) and rotates by theta_p = pos * base^(-2p/n_rot),
///| matching ggml's GGML_ROPE_TYPE_MROPE path for text-only positions.
fn apply_rope(v : Array[Float], pos : Int, head_dim : Int, n_heads : Int) -> Unit {
  let n_rot = rope_n_rot()
  if n_rot <= 0 || n_rot > head_dim { return }
  let half = n_rot / 2
  let theta_scale = @math.powf(rope_freq_base(), -2.0 / Float::from_int(n_rot))
  for h in 0..<n_heads {
    let mut theta = Float::from_int(pos)
    for p in 0..<half {
      let c = @math.cosf(theta)
      let s = @math.sinf(theta)
      let i0 = h * head_dim + p
      let i1 = i0 + half
      let x0 = v[i0]
      let x1 = v[i1]
      v[i0] = x0 * c - x1 * s
      v[i1] = x0 * s + x1 * c
      theta = theta * theta_scale
    }
  }
}

fn rmsnorm2(x : Array[Float], w : FixedArray[Float], out : Array[Float], eps : Float) -> Unit {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv * w[i] }
}

///| One full-attention layer step for a single token at `pos`.
///| Uses incremental KV: append current K,V, attend over all positions so far.
fn attention_step(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  pos : Int,
  kv : Array[Float],   // [2, seq_cap, n_kv, head_dim]
  seq_cap : Int,
) -> Array[Float] {
  let dim = snap.dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let pre = "blk." + layer.to_string() + "."
  let qdim = nh * hd
  let kvdim = nkv * hd

  let norm_w = match lazy_tensor(snap, pre + "attn_norm.weight") { Some(w) => w; None => return hidden }
  let x = Array::make(dim, (0.0 : Float))
  rmsnorm2(hidden, norm_w, x, snap.eps)

  // qwen35 fused q+gate projection: attn_q.weight [dim, 2*qdim]
  let wq = match lazy_tensor(snap, pre + "attn_q.weight") { Some(w) => w; None => return hidden }
  let qfull = Array::make(2 * qdim, (0.0 : Float))
  gemv_io2(wq, x, qfull, dim, 2 * qdim)
  // The fused Q projection is interleaved per head: [q_h0, gate_h0, q_h1,
  // gate_h1, ...] with a stride of 2*head_dim, not [all q | all gate].
  let q = Array::make(qdim, (0.0 : Float))
  for h in 0..<nh {
    for d in 0..<hd { q[h * hd + d] = qfull[h * 2 * hd + d] }
  }

  let wk = match lazy_tensor(snap, pre + "attn_k.weight") { Some(w) => w; None => return hidden }
  let wv = match lazy_tensor(snap, pre + "attn_v.weight") { Some(w) => w; None => return hidden }
  let k = Array::make(kvdim, (0.0 : Float))
  let v = Array::make(kvdim, (0.0 : Float))
  gemv_io2(wk, x, k, dim, kvdim)
  gemv_io2(wv, x, v, dim, kvdim)

  // QK norm per head
  let qnw = match lazy_tensor(snap, pre + "attn_q_norm.weight") { Some(w) => w; None => return hidden }
  let knw = match lazy_tensor(snap, pre + "attn_k_norm.weight") { Some(w) => w; None => return hidden }
  for h in 0..<nh {
    let seg = Array::make(hd, (0.0 : Float))
    for d in 0..<hd { seg[d] = q[h * hd + d] }
    let ns = Array::make(hd, (0.0 : Float))
    rmsnorm2(seg, qnw, ns, snap.eps)
    for d in 0..<hd { q[h * hd + d] = ns[d] }
  }
  for h in 0..<nkv {
    let seg = Array::make(hd, (0.0 : Float))
    for d in 0..<hd { seg[d] = k[h * hd + d] }
    let ns = Array::make(hd, (0.0 : Float))
    rmsnorm2(seg, knw, ns, snap.eps)
    for d in 0..<hd { k[h * hd + d] = ns[d] }
  }

  // Rotary embedding on Q and K (after per-head norm, before attention).
  apply_rope(q, pos, hd, nh)
  apply_rope(k, pos, hd, nkv)

  // store K,V at pos into kv buffer
  let kbase = 0
  let vbase = seq_cap * kvdim
  for d in 0..<kvdim { kv[kbase + pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kv[vbase + pos * kvdim + d] = v[d] }

  // attention over positions 0..=pos (causal), GQA grouping
  let scale = Float::from_int(1) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let attn = Array::make(qdim, (0.0 : Float))
  let group = nh / nkv
  for h in 0..<nh {
    let kh = h / group
    let scores = Array::make(pos + 1, (0.0 : Float))
    let mut mx : Float = -1000000000.0
    for t in 0..<=pos {
      let mut sc : Float = 0.0
      for d in 0..<hd { sc = sc + q[h * hd + d] * kv[kbase + t * kvdim + kh * hd + d] }
      sc = sc * scale
      scores[t] = sc
      if sc > mx { mx = sc }
    }
    let mut den : Float = 0.0
    for t in 0..<=pos { scores[t] = @math.expf(scores[t] - mx); den = den + scores[t] }
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..<=pos { acc = acc + scores[t] * kv[vbase + t * kvdim + kh * hd + d] }
      attn[h * hd + d] = acc / den
    }
  }

  // output gate (sigmoid of the per-head gate half) then wo projection
  for h in 0..<nh {
    for d in 0..<hd {
      attn[h * hd + d] = attn[h * hd + d] * sigmoidf(qfull[h * 2 * hd + hd + d])
    }
  }
  let wo = match lazy_tensor(snap, pre + "attn_output.weight") { Some(w) => w; None => return hidden }
  let proj = Array::make(dim, (0.0 : Float))
  gemv_io2(wo, attn, proj, qdim, dim)

  // FFN: qwen35 applies post_attention_norm to the residual sum
  // (cur = attn_out + inpSA), then adds the FFN output back to that sum.
  let res = Array::make(dim, (0.0 : Float))
  for i in 0..<dim { res[i] = hidden[i] + proj[i] }
  let post_w = match lazy_tensor(snap, pre + "post_attention_norm.weight") { Some(w) => w; None => return res }
  let hn = Array::make(dim, (0.0 : Float))
  rmsnorm2(res, post_w, hn, snap.eps)
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") { Some(w) => w; None => return res }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") { Some(w) => w; None => return res }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") { Some(w) => w; None => return res }
  let g = Array::make(snap.ffn, (0.0 : Float))
  let u = Array::make(snap.ffn, (0.0 : Float))
  gemv_io2(wg, hn, g, dim, snap.ffn)
  gemv_io2(wu, hn, u, dim, snap.ffn)
  for i in 0..<snap.ffn { g[i] = g[i] * sigmoidf(g[i]) * u[i] }
  let fo = Array::make(dim, (0.0 : Float))
  gemv_io2(wd, g, fo, snap.ffn, dim)

  let out = Array::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = res[i] + fo[i] }
  out
}

///| Determine if a layer is linear-attention (SSM) from its tensors.
fn is_ssm_layer(snap : LazySnapshot, layer : Int) -> Bool {
  let pre = "blk." + layer.to_string() + "."
  match lazy_tensor(snap, pre + "ssm_conv1d.weight") {
    Some(_) => true
    None => false
  }
}

///| Forward one token through the entire layer stack.
pub fn forward_token(snap : LazySnapshot, state : StackState,
                     hidden : Array[Float], pos : Int, seq_cap : Int) -> Array[Float] {
  let mut h = hidden
  for layer in 0..<snap.layers {
    let mut ss : Float = 0.0
    for vv in h { ss = ss + vv * vv }
    state.norms.push(@math.powf(ss / Float::from_int(h.length()), (0.5 : Float)))
    if is_ssm_layer(snap, layer) {
      h = ssm_step(snap, layer, h, state.ssm_states[layer])
    } else {
      // every attention layer owns its own KV buffer
      if state.kv_cache[layer].length() == 0 {
        let kvdim = snap.n_kv * snap.head_dim
        state.kv_cache[layer] = Array::make(2 * seq_cap * kvdim, (0.0 : Float))
      }
      h = attention_step(snap, layer, h, pos, state.kv_cache[layer], seq_cap)
    }
  }
  let mut ss2 : Float = 0.0
  for vv in h { ss2 = ss2 + vv * vv }
  state.norms.push(@math.powf(ss2 / Float::from_int(h.length()), (0.5 : Float)))
  // final output norm
  let on = match lazy_tensor(snap, "output_norm.weight") { Some(w) => w; None => return h }
  let out = Array::make(snap.dim, (0.0 : Float))
  rmsnorm2(h, on, out, snap.eps)
  out
}
