///| Gated Delta Net (qwen35 linear attention) forward, pure MoonBit.
///| Semantics cross-checked against llama.cpp delta-net-base.cpp and
///| qwen35.cpp (MIT; see LICENSE.ggml), but state is modeled with MoonBit
///| structs instead of transliterating the C graph code.
///| State per layer: conv ring [conv_kernel, conv_dim] + ssm [H_v, S_v, S_v].
///| All tensors are fetched on demand from a lazy v2 snapshot.

///| Causal depthwise conv ring for one SSM layer. The newest sample lives at
///| `pos`; `tap(0, c)` is the oldest sample of the window, matching the model
///| semantics without exposing flat [kernel, channels] indexing.
struct ConvRing {
  data : Array[Float]
  mut pos : Int
  channels : Int
  kernel : Int
}

fn ConvRing::new(channels : Int, kernel : Int) -> ConvRing {
  let k = if kernel > 0 { kernel } else { 4 }
  { data: Array::make(k * channels, (0.0 : Float)), pos: 0, channels, kernel: k }
}

///| Write the newest token's channels into the ring.
fn ConvRing::write(self : ConvRing, x : Array[Float]) -> Unit {
  for c in 0..<self.channels { self.data[self.pos * self.channels + c] = x[c] }
}

///| Kernel tap `t` for channel `c`; tap 0 reads the oldest sample.
fn ConvRing::tap(self : ConvRing, t : Int, c : Int) -> Float {
  self.data[conv_tap_index(self.pos, t, self.kernel) * self.channels + c]
}

fn ConvRing::advance(self : ConvRing) -> Unit {
  self.pos = (self.pos + 1) % self.kernel
}

///| Recurrent state of the gated delta rule: one [S_v, S_v] matrix per value
///| head. Row j belongs to value dim j; column i to key dim i.
struct DeltaState {
  data : Array[Float]
  heads : Int
  state_dim : Int
}

fn DeltaState::new(heads : Int, state_dim : Int) -> DeltaState {
  { data: Array::make(heads * state_dim * state_dim, (0.0 : Float)), heads, state_dim }
}

///| One decay + delta update + readout for value head `h`, key head `kh`.
fn DeltaState::step(
  self : DeltaState,
  h : Int,
  kh : Int,
  q : Array[Float],
  k : Array[Float],
  v : Array[Float],
  beta : Float,
  gate : Float,
  scale : Float,
  out : Array[Float],
) -> Unit {
  let s = self.state_dim
  let head_v = v.length() / self.heads
  let base = h * s * s
  let decay = @math.expf(gate)
  for i in 0..<(s * s) { self.data[base + i] = self.data[base + i] * decay }
  let sk = ssm_zeros(s)
  for j in 0..<s {
    let mut acc : Float = 0.0
    for i in 0..<s { acc = acc + self.data[base + j * s + i] * k[kh * s + i] }
    sk[j] = acc
  }
  let d = ssm_zeros(s)
  for j in 0..<s { d[j] = (v[h * head_v + j] - sk[j]) * beta }
  for j in 0..<s {
    let dj = d[j]
    for i in 0..<s {
      self.data[base + j * s + i] = self.data[base + j * s + i] + k[kh * s + i] * dj
    }
  }
  for j in 0..<s {
    let mut acc : Float = 0.0
    for i in 0..<s { acc = acc + self.data[base + j * s + i] * q[kh * s + i] }
    out[h * head_v + j] = acc * scale
  }
}

pub struct SsmState {
  layer : Int
  conv : ConvRing
  delta : DeltaState
}

pub fn SsmState::new(
  layer : Int,
  conv_dim : Int,
  conv_kernel : Int,
  heads : Int,
  state_dim : Int,
) -> SsmState {
  let conv = ConvRing::new(conv_dim, conv_kernel)
  let delta = DeltaState::new(heads, state_dim)
  { layer, conv, delta }
}

fn ssm_zeros(n : Int) -> Array[Float] { Array::make(n, (0.0 : Float)) }

///| Ring index of the sample that conv tap `t` multiplies. The ring keeps the
///| newest sample at `conv_pos`; the window order is [oldest ... newest].
fn conv_tap_index(conv_pos : Int, t : Int, kernel : Int) -> Int {
  (conv_pos + 1 + t) % kernel
}

test "ssm conv taps read oldest-first window" {
  // kernel 4, newest at slot 0 -> window order [1, 2, 3, 0].
  assert_eq(conv_tap_index(0, 0, 4), 1)
  assert_eq(conv_tap_index(0, 3, 4), 0)
  // kernel 4, newest at slot 3 -> window order [0, 1, 2, 3].
  assert_eq(conv_tap_index(3, 0, 4), 0)
  assert_eq(conv_tap_index(3, 3, 4), 3)
  // kernel 3 proves the mapping is not hardcoded to 4.
  assert_eq(conv_tap_index(2, 0, 3), 0)
  assert_eq(conv_tap_index(2, 1, 3), 1)
  assert_eq(conv_tap_index(2, 2, 3), 2)
}

test "conv ring keeps the causal window" {
  let ring = ConvRing::new(1, 3)
  let one : Array[Float] = [1.0]
  let two : Array[Float] = [2.0]
  let three : Array[Float] = [3.0]
  ring.write(one)
  assert_eq(ring.tap(0, 0), 0.0)
  assert_eq(ring.tap(2, 0), 1.0)
  ring.advance()
  ring.write(two)
  assert_eq(ring.tap(0, 0), 0.0)
  assert_eq(ring.tap(1, 0), 1.0)
  assert_eq(ring.tap(2, 0), 2.0)
  ring.advance()
  ring.write(three)
  assert_eq(ring.tap(0, 0), 1.0)
  assert_eq(ring.tap(2, 0), 3.0)
}

test "delta state applies gated delta rule" {
  let st = DeltaState::new(1, 2)
  let q : Array[Float] = [1.0, 0.0]
  let k : Array[Float] = [1.0, 0.0]
  let v : Array[Float] = [2.0, 3.0]
  let out : Array[Float] = [0.0, 0.0]
  let scale = Float::from_int(1) / @math.powf(2.0, (0.5 : Float))
  st.step(0, 0, q, k, v, 1.0, 0.0, scale, out)
  assert_eq(out[0], 2.0 * scale)
  assert_eq(out[1], 3.0 * scale)
}

fn sigmoid(x : Float) -> Float { Float::from_int(1) / (Float::from_int(1) + @math.expf(-x)) }
fn softplus(x : Float) -> Float {
  if x > 20.0 { x } else { @math.ln_1pf(@math.expf(x)) }
}

///| Matrix-vector product in GGML layout: a 2D weight is [in, out] with
///| `in` fastest-varying, so element(i, o) = w[i + o*in_dim].
fn gemv_io(w : FixedArray[Float], x : Array[Float], y : Array[Float],
           in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    let base = o * in_dim
    for i in 0..<in_dim { acc = acc + x[i] * w[base + i] }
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
fn ssm_step_core(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  st : SsmState,
  norm_w : FixedArray[Float]?,  // None = input already normalized (qwen4exp feeds hc_mix output)
) -> Array[Float] {
  let dim = snap.dim
  let ss_dim = snap.ssm_state
  let hk = snap.ssm_group
  let hv = snap.ssm_dt_rank
  let inner = snap.ssm_inner
  let conv_dim = 2 * hk * ss_dim + hv * ss_dim
  let pre = "blk." + layer.to_string() + "."

  let x = ssm_zeros(dim)
  match norm_w {
    Some(w) => rmsnorm(hidden, w, x, snap.eps)
    None => for i in 0..<dim { x[i] = hidden[i] }
  }

  // qkv projection and z gate: qwen35 GGUF stores them either fused
  // (attn_qkv_gate.weight = [dim, conv_dim + n_z], as in Qwen3.8) or split
  // (attn_qkv.weight + attn_gate.weight, as in Qwen3.5). Support both.
  let qkv = ssm_zeros(conv_dim)
  let z = ssm_zeros(inner)
  let split_qkv = lazy_tensor(snap, pre + "attn_qkv.weight")
  if split_qkv is Some(_) {
    let wq = match split_qkv { Some(w) => w; None => return hidden }
    gemv_io(wq, x, qkv, dim, conv_dim)
    match lazy_tensor(snap, pre + "attn_gate.weight") {
      Some(wg) => gemv_io(wg, x, z, dim, inner)
      None => return hidden
    }
  } else {
    let wz = match lazy_tensor(snap, pre + "attn_qkv_gate.weight") {
      Some(w) => w
      None => return hidden
    }
    let all = ssm_zeros(conv_dim + inner)
    gemv_io(wz, x, all, dim, conv_dim + inner)
    for i in 0..<conv_dim { qkv[i] = all[i] }
    for i in 0..<inner { z[i] = all[conv_dim + i] }
  }

  let kernel = st.conv.kernel
  st.conv.write(qkv)
  let conv_w = match lazy_tensor(snap, pre + "ssm_conv1d.weight") {
    Some(w) => w
    None => return hidden
  }
  let conv_out = ssm_zeros(conv_dim)
  for c in 0..<conv_dim {
    let mut acc : Float = 0.0
    for t in 0..<kernel {
      acc = acc + st.conv.tap(t, c) * conv_w[t + c * kernel]
    }
    conv_out[c] = acc
  }
  st.conv.advance()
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

  // beta and alpha: fused (ssm_beta_alpha.weight = [dim, 2*hv]) in Qwen3.8,
  // split (ssm_beta.weight / ssm_alpha.weight) in Qwen3.5.
  let beta_vec = ssm_zeros(hv)
  let alpha_vec = ssm_zeros(hv)
  let fused_ba = lazy_tensor(snap, pre + "ssm_beta_alpha.weight")
  if fused_ba is Some(_) {
    let w = match fused_ba { Some(v) => v; None => return hidden }
    let all = ssm_zeros(2 * hv)
    gemv_io(w, x, all, dim, 2 * hv)
    for i in 0..<hv { beta_vec[i] = all[i]; alpha_vec[i] = all[hv + i] }
  } else {
    let wb = match lazy_tensor(snap, pre + "ssm_beta.weight") {
      Some(v) => v
      None => return hidden
    }
    let wa = match lazy_tensor(snap, pre + "ssm_alpha.weight") {
      Some(v) => v
      None => return hidden
    }
    gemv_io(wb, x, beta_vec, dim, hv)
    gemv_io(wa, x, alpha_vec, dim, hv)
  }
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
    beta[h] = sigmoid(beta_vec[h])
    gate[h] = softplus(alpha_vec[h] + dt[h]) * a_log[h]
  }

  let scale = Float::from_int(1) / @math.powf(Float::from_int(ss_dim), (0.5 : Float))
  let out = ssm_zeros(inner)
  for h in 0..<hv {
    st.delta.step(h, h % hk, q, k, v, beta[h], gate[h], scale, out)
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

  // FFN: qwen35 applies post_attention_norm to the residual sum
  // (cur = attn_out + residual), then adds the FFN output back to that sum.
  let res = ssm_zeros(dim)
  for i in 0..<dim { res[i] = hidden[i] + proj[i] }
  let post_w = match lazy_tensor(snap, pre + "post_attention_norm.weight") {
    Some(w) => w
    None => return res
  }
  let hn = ssm_zeros(dim)
  rmsnorm(res, post_w, hn, snap.eps)
  let wg = match lazy_tensor(snap, pre + "ffn_gate.weight") {
    Some(w) => w
    None => return res
  }
  let wu = match lazy_tensor(snap, pre + "ffn_up.weight") {
    Some(w) => w
    None => return res
  }
  let wd = match lazy_tensor(snap, pre + "ffn_down.weight") {
    Some(w) => w
    None => return res
  }
  let g = ssm_zeros(snap.ffn)
  let u = ssm_zeros(snap.ffn)
  gemv_io(wg, hn, g, dim, snap.ffn)
  gemv_io(wu, hn, u, dim, snap.ffn)
  for i in 0..<snap.ffn { g[i] = g[i] * sigmoid(g[i]) * u[i] }
  let fo = ssm_zeros(dim)
  gemv_io(wd, g, fo, snap.ffn, dim)

  let out_h = ssm_zeros(dim)
  for i in 0..<dim { out_h[i] = res[i] + fo[i] }
  out_h
}

///| qwen35-style entry: apply the layer input norm, then run the core.
///| A missing attn_norm keeps the historical no-op behavior (returns hidden),
///| so existing callers behave byte-identically to before the split.
pub fn ssm_step(
  snap : LazySnapshot,
  layer : Int,
  hidden : Array[Float],
  st : SsmState,
) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  match lazy_tensor(snap, pre + "attn_norm.weight") {
    Some(w) => ssm_step_core(snap, layer, hidden, st, Some(w))
    None => hidden
  }
}
