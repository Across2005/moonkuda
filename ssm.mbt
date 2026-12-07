///| Gated Delta Net (qwen35 linear attention) forward, pure MoonBit.
///| Follows llama.cpp src/models/delta-net-base.cpp build_delta_net_autoregressive
///| and src/models/qwen35.cpp build_layer_attn_linear (Apache-2.0 reference).
///| State layout per layer: conv [4, conv_dim] ring buffer + ssm [H_v, S_v, S_v].
///| All tensors are fetched on demand from a lazy v2 snapshot.

pub struct SsmState {
  layer : Int
  conv : Array[Float]
  conv_pos : Array[Int]
  ssm : Array[Float]
}

pub fn SsmState::new(layer : Int, conv_dim : Int, heads : Int, state_dim : Int) -> SsmState {
  let conv = Array::make(4 * conv_dim, (0.0 : Float))
  let ssm_arr = Array::make(heads * state_dim * state_dim, (0.0 : Float))
  { layer, conv, conv_pos: [0], ssm: ssm_arr }
}

fn ssm_zeros(n : Int) -> Array[Float] { Array::make(n, (0.0 : Float)) }

fn sigmoid(x : Float) -> Float { Float::from_int(1) / (Float::from_int(1) + @math.expf(-x)) }
fn softplus(x : Float) -> Float {
  if x > 20.0 { x } else { @math.ln_1pf(@math.expf(x)) }
}

fn gemv_io(w : FixedArray[Float], x : Array[Float], y : Array[Float],
           in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[o + i * out_dim] }
    y[o] = acc
  }
}

fn rmsnorm(x : Array[Float], w : FixedArray[Float], out : Array[Float], eps : Float) -> Unit {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv * w[i] }
}

fn l2norm(x : Array[Float], out : Array[Float], eps : Float) -> Unit {
  let n = x.length()
  let mut ss : Float = 0.0
  for i in 0..<n { ss = ss + x[i] * x[i] }
  let inv = Float::from_int(1) / @math.powf(ss + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv }
}

///| One SSM layer forward for a single token. `mut state` advances the conv ring.
pub fn ssm_step(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  st : SsmState,
  pos : Int,
) -> Array[Float] {
  let dim = snap.dim
  let ss_dim = snap.ssm_state
  let hk = snap.ssm_group
  let hv = snap.ssm_dt_rank
  let inner = snap.ssm_inner
  let conv_dim = 2 * hk * ss_dim + hv * ss_dim
  let pre = "blk." + layer.to_string() + "."

  let norm_w = match lazy_tensor(snap, pre + "attn_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  let x = ssm_zeros(dim)
  rmsnorm(hidden, norm_w, x, snap.eps)

  let wqkv = match lazy_tensor(snap, pre + "attn_qkv_gate.weight") {
    Some(w) => w
    None => return hidden
  }
  let qkv = ssm_zeros(conv_dim)
  gemv_io(wqkv, x, qkv, dim, conv_dim)
  let z = ssm_zeros(inner)
  for o in 0..<inner {
    let mut acc : Float = 0.0
    for i in 0..<dim { acc = acc + x[i] * wqkv[(conv_dim + o) + i * (conv_dim + inner)] }
    z[o] = acc
  }

  for c in 0..<conv_dim { st.conv[st.conv_pos[0] * conv_dim + c] = qkv[c] }
  let conv_w = match lazy_tensor(snap, pre + "ssm_conv1d.weight") {
    Some(w) => w
    None => return hidden
  }
  let conv_out = ssm_zeros(conv_dim)
  for c in 0..<conv_dim {
    let mut acc : Float = 0.0
    for t in 0..<4 {
      let idx = (st.conv_pos[0] + 1 + t) % 4
      acc = acc + st.conv[idx * conv_dim + c] * conv_w[t * conv_dim + c]
    }
    conv_out[c] = acc
  }
  st.conv_pos[0] = (st.conv_pos[0] + 1) % 4
  for c in 0..<conv_dim { conv_out[c] = conv_out[c] * sigmoid(conv_out[c]) }

  let head_v = inner / hv
  let q = ssm_zeros(hk * ss_dim)
  let k = ssm_zeros(hk * ss_dim)
  let v = ssm_zeros(hv * head_v)
  for h in 0..<hk {
    for d in 0..<ss_dim {
      q[h * ss_dim + d] = conv_out[h * ss_dim + d]
      k[h * ss_dim + d] = conv_out[hk * ss_dim + h * ss_dim + d]
    }
  }
  for h in 0..<hv {
    for d in 0..<head_v { v[h * head_v + d] = conv_out[2 * hk * ss_dim + h * head_v + d] }
  }
  for h in 0..<hk {
    let seg_q = ssm_zeros(ss_dim)
    let seg_k = ssm_zeros(ss_dim)
    for d in 0..<ss_dim {
      seg_q[d] = q[h * ss_dim + d]
      seg_k[d] = k[h * ss_dim + d]
    }
    let nq = ssm_zeros(ss_dim)
    let nk = ssm_zeros(ss_dim)
    l2norm(seg_q, nq, snap.eps)
    l2norm(seg_k, nk, snap.eps)
    for d in 0..<ss_dim {
      q[h * ss_dim + d] = nq[d]
      k[h * ss_dim + d] = nk[d]
    }
  }

  let ba = match lazy_tensor(snap, pre + "ssm_beta_alpha.weight") {
    Some(w) => w
    None => return hidden
  }
  let ba_vec = ssm_zeros(2 * hv)
  gemv_io(ba, x, ba_vec, dim, 2 * hv)
  let dt = match lazy_tensor(snap, pre + "ssm_dt.bias") {
    Some(w) => w
    None => return hidden
  }
  let a_log = match lazy_tensor(snap, pre + "ssm_a") {
    Some(w) => w
    None => return hidden
  }
  let gate = ssm_zeros(hv)
  let beta = ssm_zeros(hv)
  for h in 0..<hv {
    beta[h] = sigmoid(ba_vec[h])
    gate[h] = softplus(ba_vec[hv + h] + dt[h]) * a_log[h]
  }

  let scale = Float::from_int(1) / @math.powf(Float::from_int(ss_dim), (0.5 : Float))
  let out = ssm_zeros(inner)
  for h in 0..<hv {
    let kh = h % hk
    let base = h * ss_dim * ss_dim
    let decay = @math.expf(gate[h])
    for i in 0..<(ss_dim * ss_dim) { st.ssm[base + i] = st.ssm[base + i] * decay }
    let sk = ssm_zeros(ss_dim)
    for j in 0..<ss_dim {
      let mut acc : Float = 0.0
      for i in 0..<ss_dim { acc = acc + st.ssm[base + j * ss_dim + i] * k[kh * ss_dim + i] }
      sk[j] = acc
    }
    let d = ssm_zeros(ss_dim)
    for j in 0..<ss_dim { d[j] = (v[h * head_v + j] - sk[j]) * beta[h] }
    for j in 0..<ss_dim {
      let dj = d[j]
      for i in 0..<ss_dim {
        st.ssm[base + j * ss_dim + i] = st.ssm[base + j * ss_dim + i] + k[kh * ss_dim + i] * dj
      }
    }
    for j in 0..<ss_dim {
      let mut acc : Float = 0.0
      for i in 0..<ss_dim { acc = acc + st.ssm[base + j * ss_dim + i] * q[kh * ss_dim + i] }
      out[h * head_v + j] = acc * scale
    }
  }

  let norm_w = match lazy_tensor(snap, pre + "ssm_norm.weight") {
    Some(w) => w
    None => return hidden
  }
  let gated = ssm_zeros(inner)
  for h in 0..<hv {
    let mut ss : Float = 0.0
    for d in 0..<head_v { ss = ss + out[h * head_v + d] * out[h * head_v + d] }
    let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(head_v) + snap.eps, (0.5 : Float))
    for d in 0..<head_v {
      let zv = z[h * head_v + d]
      gated[h * head_v + d] = out[h * head_v + d] * inv * norm_w[d] * (zv * sigmoid(zv))
    }
  }

  let wo = match lazy_tensor(snap, pre + "ssm_out.weight") {
    Some(w) => w
    None => return hidden
  }
  let proj = ssm_zeros(dim)
  gemv_io(wo, gated, proj, inner, dim)

  let post_w = match lazy_tensor(snap, pre + "post_attention_norm.weight") {
    Some(w) => w
    None => return proj
  }
  let hn = ssm_zeros(dim)
  rmsnorm(proj, post_w, hn, snap.eps)
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") {
    Some(w) => w
    None => return proj
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") {
    Some(w) => w
    None => return proj
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") {
    Some(w) => w
    None => return proj
  }
  let g = ssm_zeros(snap.ffn)
  let u = ssm_zeros(snap.ffn)
  gemv_io(wg, hn, g, dim, snap.ffn)
  gemv_io(wu, hn, u, dim, snap.ffn)
  for i in 0..<snap.ffn { g[i] = g[i] * sigmoid(g[i]) * u[i] }
  let fo = ssm_zeros(dim)
  gemv_io(wd, g, fo, snap.ffn, dim)

  let out_h = ssm_zeros(dim)
  for i in 0..<dim { out_h[i] = hidden[i] + proj[i] + fo[i] }
  out_h
}
