///| Full layer stack forward: interleave SSM (linear attention) layers and
///| full-attention layers per qwen35 layer_types, with real GGUF weights.
///| Pure host-side FP32 orchestration; backend-agnostic and deterministic.

///| Per-layer recurrent state collection for the whole model.
pub struct StackState {
  ssm_states : Array[SsmState]
  kv_cache : Array[Array[Float]]   // per full-attn layer: [2, n_kv, seq, head_dim]
  kv_len : Int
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
      states.push(SsmState::new(layer, conv_dim, snap.ssm_dt_rank, snap.ssm_state))
    } else {
      // placeholder so index == layer; never stepped for attention layers
      states.push(SsmState::new(layer, conv_dim, snap.ssm_dt_rank, snap.ssm_state))
    }
  }
  { ssm_states: states, kv_cache: [], kv_len: 0 }
}

fn sigmoidf(x : Float) -> Float { Float::from_int(1) / (Float::from_int(1) + @math.expf(-x)) }

fn gemv_io2(w : FixedArray[Float], x : Array[Float], y : Array[Float],
            in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[o + i * out_dim] }
    y[o] = acc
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
  let q = Array::make(qdim, (0.0 : Float))
  for i in 0..<qdim { q[i] = qfull[i] }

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

  // output gate (sigmoid of q gate half) then wo projection
  for i in 0..<qdim { attn[i] = attn[i] * sigmoidf(qfull[qdim + i]) }
  let wo = match lazy_tensor(snap, pre + "attn_output.weight") { Some(w) => w; None => return hidden }
  let proj = Array::make(dim, (0.0 : Float))
  gemv_io2(wo, attn, proj, qdim, dim)

  // FFN with post_attention_norm
  let post_w = match lazy_tensor(snap, pre + "post_attention_norm.weight") { Some(w) => w; None => return proj }
  let hn = Array::make(dim, (0.0 : Float))
  rmsnorm2(proj, post_w, hn, snap.eps)
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") { Some(w) => w; None => return proj }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") { Some(w) => w; None => return proj }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") { Some(w) => w; None => return proj }
  let g = Array::make(snap.ffn, (0.0 : Float))
  let u = Array::make(snap.ffn, (0.0 : Float))
  gemv_io2(wg, hn, g, dim, snap.ffn)
  gemv_io2(wu, hn, u, dim, snap.ffn)
  for i in 0..<snap.ffn { g[i] = g[i] * sigmoidf(g[i]) * u[i] }
  let fo = Array::make(dim, (0.0 : Float))
  gemv_io2(wd, g, fo, snap.ffn, dim)

  let out = Array::make(dim, (0.0 : Float))
  for i in 0..<dim { out[i] = hidden[i] + proj[i] + fo[i] }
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
    if is_ssm_layer(snap, layer) {
      h = ssm_step(snap, layer, h, state.ssm_states[layer], pos)
    } else {
      // allocate KV buffer lazily on first attention layer
      if state.kv_cache.length() == 0 {
        let kvdim = snap.n_kv * snap.head_dim
        state.kv_cache.push(Array::make(2 * seq_cap * kvdim, (0.0 : Float)))
      }
      h = attention_step(snap, layer, h, pos, state.kv_cache[0], seq_cap)
    }
  }
  // final output norm
  let on = match lazy_tensor(snap, "output_norm.weight") { Some(w) => w; None => return h }
  let out = Array::make(snap.dim, (0.0 : Float))
  rmsnorm2(h, on, out, snap.eps)
  out
}
