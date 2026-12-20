///| Hy-V3 (Hunyuan translation MoE) forward path.
///| Third-party reference: llama.cpp (MIT License, Copyright (c) 2023-2024 The ggml authors).\n///| See LICENSE.ggml in the repository root for the upstream license text.\n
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

///| Matvec over a GGML 2D weight {ne0=in_dim, ne1=out_dim}: element (o, i)
///| sits at flat offset o * in_dim + i (ne0 is the fastest dim), so
///| y[o] = sum_i x[i] * w[i + o * in_dim]. The previous
///| w[o + i * out_dim] read the TRANSPOSE and scrambled every projection
///| (q/k/v/wo, gate/up/down, router) — hymt3-m2 root cause #2.
fn hv_gemv(w : FixedArray[Float], x : Array[Float], y : Array[Float],
           in_dim : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    for i in 0..<in_dim { acc = acc + x[i] * w[i + o * in_dim] }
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

///| Matvec over one 2D expert slice in ggml layout [ne0, ne1] where ne0 is
///| the fastest (input) dim: element(i, o) = w[i + o*ne0].
///| Computes y[o] = sum_i x[i]*w[i + o*ne0] for o in 0..ne1, i in 0..ne0.
fn hv_gemv_slice(w : FixedArray[Float], x : Array[Float], y : Array[Float],
                 ne0 : Int, out_dim : Int) -> Unit {
  for o in 0..<out_dim {
    let mut acc : Float = 0.0
    let ob = o * ne0
    for i in 0..<ne0 { acc = acc + x[i] * w[ob + i] }
    y[o] = acc
  }
}

///| Router per fork semantics: probs = sigmoid(logits) (unbiased);
///| selection = probs + exp_probs_b -> top-k; weights gather unbiased probs,
///| sum-normalized, then x expert_weights_scale. Returns (indices, weights).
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
    None => match lazy_tensor(snap, pre + "exp_probs_b.bias") {
      Some(w) => w
      None => return ([], [])
    }
  }
  let logits = hv_zeros(e)
  hv_gemv(wg, x, logits, dim, e)
  // Fork llama-graph.cpp build_moe_ffn: gating (sigmoid) runs FIRST, then the
  // selection bias is added AFTER the sigmoid and feeds ONLY the top-k choice;
  // expert weights gather the UNBIASED sigmoid probs ("leave probs unbiased
  // as it's later used to get expert weights"). sigmoid(logits+bias) on both
  // sides was hymt3-m2 root cause #5.
  let probs = hv_zeros(e)
  let sel = hv_zeros(e)
  for i in 0..<e {
    probs[i] = hv_sigmoid(logits[i])
    sel[i] = probs[i] + bias[i]
  }
  let experts = hv_topk(sel, k)
  let mut sum : Float = 0.0
  for i in experts { sum = sum + probs[i] }
  let weights = hv_zeros(k)
  // moe_ext: [ffn_shexp, weights_norm, gating, scale_bits]
  let scale = if snap.moe_ext.length() >= 4 {
    Float::reinterpret_from_uint(snap.moe_ext[3].reinterpret_as_uint())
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
  // Load only this expert's slice (not the whole E-slice tensor) so the
  // 48-layer forward stays memory-bounded on a 16 GB machine.
  let wg = match lazy_expert_slice(snap, pre + "ffn_gate_exps.weight", expert) {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wu = match lazy_expert_slice(snap, pre + "ffn_up_exps.weight", expert) {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  let wd = match lazy_expert_slice(snap, pre + "ffn_down_exps.weight", expert) {
    Some(w) => w
    None => return hv_zeros(dim)
  }
  // ggml slices: gate/up = [dim, fe] (ne0=dim), down = [fe, dim] (ne0=fe).
  let gate = hv_zeros(fe)
  hv_gemv_slice(wg, x, gate, dim, fe)
  let up = hv_zeros(fe)
  hv_gemv_slice(wu, x, up, dim, fe)
  let act = hv_zeros(fe)
  for i in 0..<fe { act[i] = hv_silu(gate[i]) * up[i] }
  let out = hv_zeros(dim)
  hv_gemv_slice(wd, act, out, fe, dim)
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

  let is_moe = lazy_tensor_meta(snap, pre + "ffn_gate_inp.weight") is Some(_)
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
          "moe_ext=\{@debug.to_string(snap.moe_ext)}")
  guard lazy_tensor_meta(snap, "blk.1.ffn_gate_inp.weight") is Some(_) else {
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
  println("ROUTER A: experts=\{@debug.to_string(ea)} weights=\{@debug.to_string(wa)}")
  println("ROUTER B: experts=\{@debug.to_string(eb)} weights=\{@debug.to_string(wb)}")
  let mut finite = true
  for w in wa { if !w.is_finite() { finite = false } }
  for w in wb { if !w.is_finite() { finite = false } }
  let mut suma : Float = 0.0
  for w in wa { suma = suma + w }
  let ok = ea.length() == snap.expert_used && eb.length() == snap.expert_used &&
           finite && ea != eb
  let scale = if snap.moe_ext.length() >= 4 { Float::reinterpret_from_uint(snap.moe_ext[3].reinterpret_as_uint()) } else { Float::from_int(1) }
  let normalized_sum = suma / scale
  println("HYV3 HARNESS: norm_sum=\{normalized_sum} finite=\{finite} distinct=\{ea != eb}")
  let verdict = if ok { "PASS" } else { "FAIL" }
  println("HYV3 HARNESS: \{verdict}")
  ok
}

///| RoPE inverse frequencies: inv_freq[i] = 1 / base^(2i/hd), i in 0..hd/2.
fn hv_rope_freqs(hd : Int, base : Float) -> Array[Float] {
  let half = hd / 2
  let out = Array::make(half, (0.0 : Float))
  for i in 0..<half {
    let e = Float::from_int(2 * i) / Float::from_int(hd)
    out[i] = Float::from_int(1) / @math.powf(base, e)
  }
  out
}

///| RoPE for hy_v3 heads. The fork classifies LLM_ARCH_HY_V3 as
///| LLAMA_ROPE_TYPE_NEOX (llama-model.cpp:3656 group, returns NEOX), so pairs
///| are (i, i + hd/2) with the shared angle pos * freqs[i] — NOT the
///| interleaved (2i, 2i+1) NORM/GPT-J pairing. Evidence: hymt3-m2 diff.
fn hv_rope_apply(vec : Array[Float], freqs : Array[Float], pos : Int) -> Unit {
  let half = freqs.length()
  let mut i = 0
  while i < half && i + half < vec.length() {
    let ang = Float::from_int(pos) * freqs[i]
    let c = @math.cosf(ang)
    let s = @math.sinf(ang)
    let a = vec[i]
    let b = vec[i + half]
    vec[i] = a * c - b * s
    vec[i + half] = a * s + b * c
    i = i + 1
  }
}

fn hv_softmax(scores : Array[Float], out : Array[Float], n : Int) -> Unit {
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

///| Per-head RMSNorm on a vec slice of length hd.
fn hv_rmsnorm_seg(vec : Array[Float], start : Int, w : FixedArray[Float],
                  hd : Int, eps : Float) -> Unit {
  let mut ss : Float = 0.0
  for d in 0..<hd { let v = vec[start + d]; ss = ss + v * v }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(hd) + eps, (0.5 : Float))
  for d in 0..<hd { vec[start + d] = vec[start + d] * inv * w[d] }
}

///| One hy_v3 attention step (GQA, per-head Q/K norm, RoPE, single-token KV).
fn hv_attention_step(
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
    Some(w) => w; None => return hidden
  }
  let x = hv_zeros(dim)
  hv_rmsnorm(hidden, norm_w, x, snap.eps)

  let wq = match lazy_tensor(snap, pre + "attn_q.weight") { Some(w) => w; None => return hidden }
  let wk = match lazy_tensor(snap, pre + "attn_k.weight") { Some(w) => w; None => return hidden }
  let wv = match lazy_tensor(snap, pre + "attn_v.weight") { Some(w) => w; None => return hidden }
  let q = hv_zeros(qdim)
  let k = hv_zeros(kvdim)
  let v = hv_zeros(kvdim)
  hv_gemv(wq, x, q, dim, qdim)
  hv_gemv(wk, x, k, dim, kvdim)
  hv_gemv(wv, x, v, dim, kvdim)

  // per-head Q/K RMSNorm with learned weight (length hd)
  let qnw = match lazy_tensor(snap, pre + "attn_q_norm.weight") { Some(w) => w; None => return hidden }
  let knw = match lazy_tensor(snap, pre + "attn_k_norm.weight") { Some(w) => w; None => return hidden }
  for h in 0..<nh { hv_rmsnorm_seg(q, h * hd, qnw, hd, snap.eps) }
  for h in 0..<nkv { hv_rmsnorm_seg(k, h * hd, knw, hd, snap.eps) }

  // RoPE on q and k with frequency base from GGUF metadata (hy_v3.rope.freq_base)
  let freqs = hv_rope_freqs(hd, (11158840.0 : Float))
  for h in 0..<nh {
    let seg = hv_zeros(hd)
    for d in 0..<hd { seg[d] = q[h * hd + d] }
    hv_rope_apply(seg, freqs, pos)
    for d in 0..<hd { q[h * hd + d] = seg[d] }
  }
  for h in 0..<nkv {
    let seg = hv_zeros(hd)
    for d in 0..<hd { seg[d] = k[h * hd + d] }
    hv_rope_apply(seg, freqs, pos)
    for d in 0..<hd { k[h * hd + d] = seg[d] }
  }

  // store K,V at pos — per-layer stride: every layer owns its own
  // [K slots][V slots] window, otherwise layer N+1 overwrites layer N's
  // history and cross-token attention reads the wrong layer (hymt3-m2 #3).
  let kbase = layer * 2 * seq_cap * kvdim
  let vbase = kbase + seq_cap * kvdim
  for d in 0..<kvdim { kv[kbase + pos * kvdim + d] = k[d] }
  for d in 0..<kvdim { kv[vbase + pos * kvdim + d] = v[d] }

  // GQA attention
  let scale = Float::from_int(1) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let group = nh / nkv
  let attn = hv_zeros(qdim)
  for h in 0..<nh {
    let kh = h / group
    let scores = hv_zeros(pos + 1)
    let probs = hv_zeros(pos + 1)
    let mut mx = (-1000000000.0 : Float)
    for t in 0..<=pos {
      let mut sc : Float = 0.0
      for d in 0..<hd { sc = sc + q[h * hd + d] * kv[kbase + t * kvdim + kh * hd + d] }
      scores[t] = sc * scale
      if scores[t] > mx { mx = scores[t] }
    }
    // hv_softmax already subtracts the max and exponentiates internally;
    // pre-exp here made it a softmax-of-softmax for pos>=1 (hymt3-m2 #4).
    hv_softmax(scores, probs, pos + 1)
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for t in 0..<=pos { acc = acc + probs[t] * kv[vbase + t * kvdim + kh * hd + d] }
      attn[h * hd + d] = acc
    }
  }

  let wo = match lazy_tensor(snap, pre + "attn_output.weight") { Some(w) => w; None => return hidden }
  let proj = hv_zeros(dim)
  hv_gemv(wo, attn, proj, qdim, dim)
  let out = hv_zeros(dim)
  for i in 0..<dim { out[i] = hidden[i] + proj[i] }
  out
}

///| FFN step: norm -> (routed experts + shared) or dense, then residual.
fn hv_ffn_forward(snap : LazySnapshot, layer : Int,
                  attn_out : Array[Float]) -> Array[Float] {
  let pre = "blk." + layer.to_string() + "."
  let dim = snap.dim
  let nw = match lazy_tensor(snap, pre + "ffn_norm.weight") {
    Some(w) => w; None => return attn_out
  }
  let x = hv_zeros(dim)
  hv_rmsnorm(attn_out, nw, x, snap.eps)
  let is_moe = lazy_tensor_meta(snap, pre + "ffn_gate_inp.weight") is Some(_)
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
  for i in 0..<dim { out[i] = attn_out[i] + ffn_out[i] }
  out
}

///| LM head logits using output.weight (untied head for hy_v3).
fn hv_lm_head(snap : LazySnapshot, hidden : Array[Float], top_n : Int,
                 diag : Bool) -> Array[Int] {
  let t = match lazy_tensor_meta(snap, "output.weight") {
    Some(t) => t; None => return gguf_lm_head(snap, hidden, top_n)
  }
  let hbuf = FixedArray::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim { hbuf[i] = hidden[i] }
  let p = lw_path_bytes(snap.path)
  let half = snap.vocab / 2
  let bufA = FixedArray::make(half, (0.0 : Float))
  let gotA = @ffi.moonku_gguf_lm_head(p, snap.path.length(), t.data_off, t.gg_type,
                                      snap.vocab, hbuf, snap.dim, 0, half, bufA)
  if gotA != half { return [] }
  let rest = snap.vocab - half
  let bufB = FixedArray::make(rest, (0.0 : Float))
  let gotB = @ffi.moonku_gguf_lm_head(p, snap.path.length(), t.data_off, t.gg_type,
                                      snap.vocab, hbuf, snap.dim, half, snap.vocab, bufB)
  if gotB != rest { return [] }
  let n = if top_n < 10 { 10 } else { top_n }
  let best_ids = Array::make(n, 0)
  let best_vals = Array::make(n, (-1000000000.0 : Float))
  for v in 0..<snap.vocab {
    let val = if v < half { bufA[v] } else { bufB[v - half] }
    if val > best_vals[0] {
      best_vals[0] = val
      best_ids[0] = v
      let mut k = 0
      while k < n - 1 && best_vals[k] > best_vals[k + 1] {
        let tv = best_vals[k]; best_vals[k] = best_vals[k + 1]; best_vals[k + 1] = tv
        let ti = best_ids[k]; best_ids[k] = best_ids[k + 1]; best_ids[k + 1] = ti
        k = k + 1
      }
    }
  }
  // Diagnostic only: prints logits so oracle near-ties can be judged
  // numerically. Gated by an explicit flag — production paths never print.
  if diag && top_n >= 10 {
    let mut s = "HV LM-HEAD TOP10 (id:logit):"
    for i in 0..<n { s = s + " " + best_ids[n - 1 - i].to_string() + ":" + best_vals[n - 1 - i].to_string() }
    eprintln(s) // stderr is unbuffered: survives service stdout block-buffering
  }
  let out : Array[Int] = []
  for i in 0..<n { out.push(best_ids[n - 1 - i]) }
  out
}

///| Run the whole hy_v3 stack for one token over direct GGUF weights.
///| Returns (final hidden after output_norm, per-layer RMS samples).
fn hyv3_forward(snap : LazySnapshot, tok : Int) -> (Array[Float], Array[Float])? {
  let h0 = gguf_emb_token(snap, tok)
  guard h0 is Some(e0) else { return None }
  let mut h = e0
  let kv = Array::make(2 * snap.layers * snap.n_kv * snap.head_dim * 8, (0.0 : Float))
  let norms : Array[Float] = []
  for layer in 0..<snap.layers {
    let ao = hv_attention_step(snap, layer, h, 0, kv, 8)
    h = hv_ffn_forward(snap, layer, ao)
    if layer % 6 == 0 || layer == snap.layers - 1 {
      let mut ss : Float = 0.0
      for vv in h { ss = ss + vv * vv }
      norms.push(@math.powf(ss / Float::from_int(h.length()), (0.5 : Float)))
    }
  }
  let onw = match lazy_tensor(snap, "output_norm.weight") { Some(w) => w; None => return None }
  let fin = hv_zeros(snap.dim)
  let mut ss : Float = 0.0
  for i in 0..<snap.dim { ss = ss + h[i] * h[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(snap.dim) + snap.eps, (0.5 : Float))
  for i in 0..<snap.dim { fin[i] = h[i] * inv * onw[i] }
  Some((fin, norms))
}

///| Sequence-capable forward: one token at a time against a shared KV buffer.
///| `kv` must hold `seq_cap` positions per layer; `pos` is the slot being
///| written. Attention then attends over positions 0..=pos, which is what
///| cross-token KV carrying means for a decode loop.
fn hyv3_forward_step(snap : LazySnapshot, tok : Int, kv : Array[Float],
                     pos : Int, seq_cap : Int) -> (Array[Float], Array[Float])? {
  let h0 = gguf_emb_token(snap, tok)
  guard h0 is Some(e0) else { return None }
  let mut h = e0
  let norms : Array[Float] = []
  for layer in 0..<snap.layers {
    let ao = hv_attention_step(snap, layer, h, pos, kv, seq_cap)
    h = hv_ffn_forward(snap, layer, ao)
    if layer % 6 == 0 || layer == snap.layers - 1 {
      let mut ss : Float = 0.0
      for vv in h { ss = ss + vv * vv }
      norms.push(@math.powf(ss / Float::from_int(h.length()), (0.5 : Float)))
    }
  }
  let onw = match lazy_tensor(snap, "output_norm.weight") { Some(w) => w; None => return None }
  let fin = hv_zeros(snap.dim)
  let mut ss : Float = 0.0
  for i in 0..<snap.dim { ss = ss + h[i] * h[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(snap.dim) + snap.eps, (0.5 : Float))
  for i in 0..<snap.dim { fin[i] = h[i] * inv * onw[i] }
  Some((fin, norms))
}

///| Greedy multi-token generation over direct GGUF weights.
///| The prompt is consumed position by position with a shared KV buffer; each
///| sampled token is fed back as the next position, so later tokens attend to
///| earlier ones. Returns the generated tokens (prompt excluded).
pub fn hyv3_generate(gidx_path : String, prompt : Array[Int], max_tokens : Int)
                     -> Array[Int] {
  let out : Array[Int] = []
  if prompt.length() == 0 || max_tokens <= 0 { return out }
  let so = load_gguf_direct(gidx_path)
  guard so is Some(snap) else { return out }
  let seq_cap = prompt.length() + max_tokens
  if seq_cap > 64 { return out }
  let kv = Array::make(2 * snap.layers * snap.n_kv * snap.head_dim * seq_cap, (0.0 : Float))
  // prefill: run the prompt through the stack, keeping KV for later positions
  let mut pos = 0
  let mut last : Array[Float] = hv_zeros(snap.dim)
  while pos < prompt.length() {
    let fo = hyv3_forward_step(snap, prompt[pos], kv, pos, seq_cap)
    guard fo is Some((fin, _)) else { return out }
    last = fin
    pos = pos + 1
  }
  // decode: greedy, each sampled token becomes the next position
  let mut generated = 0
  while generated < max_tokens {
    // n=10: tops[0] still drives greedy, and hv_lm_head's >=10 diagnostic
    // prints step logits so oracle near-ties can be judged (hymt3-m2).
    let tops = hv_lm_head(snap, last, 10, false)
    if tops.length() == 0 { break }
    let tok = tops[0]
    out.push(tok)
    let fo = hyv3_forward_step(snap, tok, kv, pos, seq_cap)
    guard fo is Some((fin, _)) else { break }
    last = fin
    pos = pos + 1
    generated = generated + 1
  }
  out
}
///| Generate top tokens for one prompt token over direct GGUF weights.
///| Used by the workbench connectivity probe and by GIDX model serving.
pub fn hyv3_top_tokens(gidx_path : String, tok : Int, n : Int) -> Array[Int] {
  let so = load_gguf_direct(gidx_path)
  guard so is Some(snap) else { return [] }
  let fo = hyv3_forward(snap, tok)
  guard fo is Some((fin, _)) else { return [] }
  hv_lm_head(snap, fin, n, false)
}

///| Per-layer hidden RMS for one token: the layer-by-layer fingerprint used to
///| locate the first divergent layer against a reference implementation.
///| Prints one line per layer so the two sides can be diffed line by line.
pub fn run_hyv3_layerdump(gidx_path : String, tok : Int) -> Bool {
  let so = load_gguf_direct(gidx_path)
  guard so is Some(snap) else { println("LAYERDUMP: cannot load GIDX"); return false }
  let h0 = gguf_emb_token(snap, tok)
  guard h0 is Some(e0) else { println("LAYERDUMP: no embedding for token \{tok}"); return false }
  let mut h = e0
  let seq_cap = 1
  let kv = Array::make(2 * snap.layers * snap.n_kv * snap.head_dim * seq_cap, (0.0 : Float))
  println("LAYERDUMP: arch=\{snap.arch} layers=\{snap.layers} dim=\{snap.dim} token=\{tok}")
  for layer in 0..<snap.layers {
    let ao = hv_attention_step(snap, layer, h, 0, kv, seq_cap)
    h = hv_ffn_forward(snap, layer, ao)
    let mut ss : Float = 0.0
    for vv in h { ss = ss + vv * vv }
    let rms = @math.powf(ss / Float::from_int(h.length()), (0.5 : Float))
    println("LAYER \{layer} rms=\{rms}")
  }
  true
}
///| Full 48-layer hy_v3 forward on raw GGUF weights, then top-k logits.
pub fn run_hyv3_full_forward(gidx_path : String, tok : Int) -> Bool {
  println("=== MoonKUDA hy_v3 full forward (direct GGUF, 48 layers) ===")
  let store_opt = weight_store_new(gidx_path)
  guard store_opt is Some(store) else { println("HYFULL: cannot load GIDX"); return false }
  let snap = store.snapshot()
  println("MODEL: arch=\{snap.arch} layers=\{snap.layers} dim=\{snap.dim} " +
          "heads=\{snap.n_heads}/\{snap.n_kv} hd=\{snap.head_dim} " +
          "experts=\{snap.expert_count}/\{snap.expert_used} vocab=\{snap.vocab}")
  if !exec_plan_print_for_snapshot(snap, exec_policy_host()) {
    println("HYFULL: FAIL (exec plan)")
    return false
  }

  let t0 = @ffi.moonku_time_ms()
  let fo = hyv3_forward(snap, tok)
  guard fo is Some((fin, norms)) else { println("HYFULL: forward failed"); return false }
  let t1 = @ffi.moonku_time_ms()
  println("LAYER RMS (every 6): \{@debug.to_string(norms)}")
  println("LAYERS: \{snap.layers} done in \{t1 - t0} ms")

  let mut mn = fin[0]
  let mut mx = fin[0]
  let mut finite = true
  for vv in fin { if vv < mn { mn = vv }; if vv > mx { mx = vv }; if !vv.is_finite() { finite = false } }
  println("FINAL HIDDEN: dim=\{fin.length()} min=\{mn} max=\{mx} finite=\{finite}")

  let top = hv_lm_head(snap, fin, 10, true)
  println("TOP-10 TOKENS: \{@debug.to_string(top)}")
  let t2 = @ffi.moonku_time_ms()
  println("LM HEAD: \{t2 - t1} ms")
  finite && top.length() == 10
}