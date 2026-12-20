///| DSpark speculative decoding for MiniCPM5 (native MoonKUDA implementation).
///|
///| Reference semantics:
///|   - DeepSpec (deepseek-ai/DeepSpec) `deepspec/modeling/dspark/qwen3/modeling.py`
///|     and `deepspec/eval/dspark/draft_ops.py`
///|     (DFlash encoder/decoder + VanillaMarkov head + confidence head).
///|   - llama.cpp `src/models/dspark.cpp` / `dflash.cpp` target-layer injection
///|     and anchor-first block layout.
///|
///| Structure:
///|   draft = 5-layer Qwen3 backbone (q/k per-head RMSNorm, full-head NeoX RoPE,
///|   SwiGLU FFN) that attends to context KV computed from encoded target hidden
///|   states (fc 5*2048 -> 2048 + enc.output_norm) injected at target token
///|   positions, plus a 7-token noise block [anchor, mask x 6] processed with
///|   non-causal attention.
///|   The draft LM head is the target's `output.weight`; logits per block
///|   position are biased by a VanillaMarkov head:
///|     bias_i = markov_w2 @ markov_w1[prev_i]
///|     prev_0 = anchor, prev_{i>0} = sampled draft token_{i-1}
///|   The optional confidence head predicts acceptance:
///|     sigmoid(conf_proj @ [hidden_i; markov_w1[prev_i]] + conf_bias).
///|   Verification is greedy prefix acceptance against the target logits.

pub struct DSparkConfig {
  block_size : Int
  mask_token_id : Int
  ///| 0-based target decoder layer outputs to extract (GGUF layer ids - 1).
  target_layers : Array[Int]
  markov_rank : Int
  has_confidence_head : Bool
  sample_from_anchor : Bool
  draft_snap : LazySnapshot
}

pub struct DSparkKv {
  n_layers : Int
  n_kv : Int
  hd : Int
  kvdim : Int
  cap : Int
  mut len : Int
  k : Array[Float]
  v : Array[Float]
}

pub struct DSparkProposal {
  tokens : Array[Int]
  confidences : Array[Float]
}

pub struct DSparkResult {
  tokens : Array[Int]
  proposals : Int
  accepted_draft : Int
  target_forwards : Int
  log : Array[String]
}

fn dp_slice(src : Array[Float], start : Int, len : Int) -> Array[Float] {
  let out = Array::make(len, (0.0 : Float))
  for i in 0..<len {
    if start + i < src.length() { out[i] = src[start + i] }
  }
  out
}

fn dp_zeros(n : Int) -> Array[Float] {
  Array::make(n, (0.0 : Float))
}

///| Load DSpark draft metadata from its GIDX + original GGUF header.
pub fn dspark_load(draft_gidx : String) -> DSparkConfig? {
  let snap = match load_gguf_direct(draft_gidx) {
    Some(s) => s
    None => return None
  }
  let meta = match @engine.read_gguf_meta(snap.path, 16 * 1024 * 1024) {
    Some(m) => m
    None => return None
  }
  // Feature-based validation: DSpark draft layout is identified by its
  // metadata keys and required Markov/fc tensors, not by arch name strings.
  let block_size = @engine.gguf_int(meta, "dflash.block_size")
  if block_size <= 0 || block_size > 64 { return None }
  let raw_layers = @engine.gguf_int_array(meta, "dflash.target_layers")
  if raw_layers.length() == 0 { return None }
  let target_layers : Array[Int] = []
  for l in raw_layers {
    // GGUF stores the target layer-input index (layer output index + 1).
    let out_layer = l - 1
    if out_layer < 0 { return None }
    target_layers.push(out_layer)
  }
  let mut mask_token_id = @engine.gguf_int(meta, "tokenizer.ggml.mask_token_id")
  if mask_token_id < 0 { mask_token_id = 5 }
  let sfa_raw = @engine.gguf_int(meta, "dflash.sample_from_anchor")
  let sample_from_anchor = if sfa_raw < 0 { true } else { sfa_raw != 0 }
  let rank_dims = match lazy_dims(snap, "markov_w1.weight") {
    Some(d) => d
    None => return None
  }
  if rank_dims.length() < 2 { return None }
  let markov_rank = rank_dims[0]
  let has_conf = lazy_tensor_meta(snap, "conf_proj.weight") is Some(_)
  Some({
    block_size,
    mask_token_id,
    target_layers,
    markov_rank,
    has_confidence_head: has_conf,
    sample_from_anchor,
    draft_snap: snap,
  })
}

fn dspark_kv_new(n_layers : Int, n_kv : Int, hd : Int, cap : Int) -> DSparkKv {
  let kvdim = n_kv * hd
  {
    n_layers,
    n_kv,
    hd,
    kvdim,
    cap,
    len: 0,
    k: Array::make(n_layers * cap * kvdim, (0.0 : Float)),
    v: Array::make(n_layers * cap * kvdim, (0.0 : Float)),
  }
}

///| Draft encoder: fc(concat target features) -> enc.output_norm RMSNorm.
fn dp_encode_feature(d : DSparkConfig, target_feats : Array[Float])
  -> Array[Float]? {
  let snap = d.draft_snap
  if target_feats.length() != d.target_layers.length() * snap.dim {
    return None
  }
  let fc = match m5_gemv(snap, "fc.weight", target_feats) {
    Some(v) => v
    None => return None
  }
  let norm_w = match lazy_tensor(snap, "enc.output_norm.weight") {
    Some(w) => w
    None => return None
  }
  let out = dp_zeros(snap.dim)
  hv_rmsnorm(fc, norm_w, out, snap.eps)
  Some(out)
}

///| Inject one encoded target feature into the draft context KV at position pos.
fn dp_inject_context(d : DSparkConfig, enc : Array[Float], pos : Int,
                     kv : DSparkKv) -> Bool {
  let snap = d.draft_snap
  let hd = kv.hd
  let nkv = kv.n_kv
  let kvdim = kv.kvdim
  if pos < 0 || pos >= kv.cap || enc.length() != snap.dim { return false }
  let theta = if snap.rope_freq_base > (0.0 : Float) {
    snap.rope_freq_base
  } else {
    (5000000.0 : Float)
  }
  let freqs = hv_rope_freqs(hd, theta)
  for l in 0..<kv.n_layers {
    let pre = "blk." + l.to_string() + "."
    let k = match m5_gemv(snap, pre + "attn_k.weight", enc) {
      Some(v) => v
      None => return false
    }
    if k.length() != kvdim { return false }
    let knw = match lazy_tensor(snap, pre + "attn_k_norm.weight") {
      Some(w) => w
      None => return false
    }
    for h in 0..<nkv {
      let off = h * hd
      hv_rmsnorm_seg(k, off, knw, hd, snap.eps)
      let seg = dp_zeros(hd)
      for dd in 0..<hd { seg[dd] = k[off + dd] }
      hv_rope_apply(seg, freqs, pos)
      for dd in 0..<hd { k[off + dd] = seg[dd] }
    }
    let v = match m5_gemv(snap, pre + "attn_v.weight", enc) {
      Some(v) => v
      None => return false
    }
    if v.length() != kvdim { return false }
    let base = (l * kv.cap + pos) * kvdim
    for i in 0..<kvdim {
      kv.k[base + i] = k[i]
      kv.v[base + i] = v[i]
    }
  }
  true
}

///| One draft noise-block forward: [anchor, mask x (block_size-1)] at positions
///| start_pos .. start_pos+block_size-1, attending non-causally to context KV
///| plus the whole block. Returns block_size * dim hidden states after norm.
fn dp_block_hidden(d : DSparkConfig, target : LazySnapshot, kv : DSparkKv,
                   start_pos : Int, anchor_tok : Int) -> Array[Float]? {
  let snap = d.draft_snap
  let bsz = d.block_size
  let dim = snap.dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let hd = snap.head_dim
  let qdim = nh * hd
  let kvdim = nkv * hd
  let ff = snap.ffn
  let eps = snap.eps
  let theta = if snap.rope_freq_base > (0.0 : Float) {
    snap.rope_freq_base
  } else {
    (5000000.0 : Float)
  }
  let freqs = hv_rope_freqs(hd, theta)
  let scale = Float::from_int(1) /
    @math.powf(Float::from_int(hd), (0.5 : Float))
  let h : Array[Array[Float]] = []
  for b in 0..<bsz {
    let tok = if b == 0 { anchor_tok } else { d.mask_token_id }
    match gguf_emb_token(target, tok) {
      Some(e) => h.push(e)
      None => return None
    }
  }
  for l in 0..<snap.layers {
    let pre = "blk." + l.to_string() + "."
    let anorm = match lazy_tensor(snap, pre + "attn_norm.weight") {
      Some(w) => w
      None => return None
    }
    let qn = match lazy_tensor(snap, pre + "attn_q_norm.weight") {
      Some(w) => w
      None => return None
    }
    let kn = match lazy_tensor(snap, pre + "attn_k_norm.weight") {
      Some(w) => w
      None => return None
    }
    let qs = dp_zeros(bsz * qdim)
    let ks = dp_zeros(bsz * kvdim)
    let vs = dp_zeros(bsz * kvdim)
    for b in 0..<bsz {
      let xn = dp_zeros(dim)
      hv_rmsnorm(h[b], anorm, xn, eps)
      let q = match m5_gemv(snap, pre + "attn_q.weight", xn) {
        Some(v) => v
        None => return None
      }
      if q.length() != qdim { return None }
      for hh in 0..<nh {
        hv_rmsnorm_seg(q, hh * hd, qn, hd, eps)
        let seg = dp_zeros(hd)
        for dd in 0..<hd { seg[dd] = q[hh * hd + dd] }
        hv_rope_apply(seg, freqs, start_pos + b)
        for dd in 0..<hd { q[hh * hd + dd] = seg[dd] }
      }
      let k = match m5_gemv(snap, pre + "attn_k.weight", xn) {
        Some(v) => v
        None => return None
      }
      if k.length() != kvdim { return None }
      for hh in 0..<nkv {
        hv_rmsnorm_seg(k, hh * hd, kn, hd, eps)
        let seg = dp_zeros(hd)
        for dd in 0..<hd { seg[dd] = k[hh * hd + dd] }
        hv_rope_apply(seg, freqs, start_pos + b)
        for dd in 0..<hd { k[hh * hd + dd] = seg[dd] }
      }
      let v = match m5_gemv(snap, pre + "attn_v.weight", xn) {
        Some(v) => v
        None => return None
      }
      if v.length() != kvdim { return None }
      let qb = b * qdim
      let kb = b * kvdim
      for i in 0..<qdim { qs[qb + i] = q[i] }
      for i in 0..<kvdim {
        ks[kb + i] = k[i]
        vs[kb + i] = v[i]
      }
    }
    let attn = dp_zeros(bsz * qdim)
    let group = nh / nkv
    let ctx_n = kv.len
    let nkeys = ctx_n + bsz
    for b in 0..<bsz {
      let qb = b * qdim
      for hh in 0..<nh {
        let kh = hh / group
        let scores = dp_zeros(nkeys)
        for t in 0..<ctx_n {
          let mut sc : Float = 0.0
          let kbase = (l * kv.cap + t) * kvdim + kh * hd
          for dd in 0..<hd {
            sc = sc + qs[qb + hh * hd + dd] * kv.k[kbase + dd]
          }
          scores[t] = sc * scale
        }
        for j in 0..<bsz {
          let mut sc : Float = 0.0
          let kb = j * kvdim + kh * hd
          for dd in 0..<hd {
            sc = sc + qs[qb + hh * hd + dd] * ks[kb + dd]
          }
          scores[ctx_n + j] = sc * scale
        }
        let probs = dp_zeros(nkeys)
        hv_softmax(scores, probs, nkeys)
        for dd in 0..<hd {
          let mut acc : Float = 0.0
          for t in 0..<ctx_n {
            acc = acc +
              probs[t] * kv.v[(l * kv.cap + t) * kvdim + kh * hd + dd]
          }
          for j in 0..<bsz {
            acc = acc + probs[ctx_n + j] * vs[j * kvdim + kh * hd + dd]
          }
          attn[qb + hh * hd + dd] = acc
        }
      }
    }
    let ffn_norm = match lazy_tensor(snap, pre + "ffn_norm.weight") {
      Some(w) => w
      None => return None
    }
    for b in 0..<bsz {
      let avec = dp_slice(attn, b * qdim, qdim)
      let o = match m5_gemv(snap, pre + "attn_output.weight", avec) {
        Some(v) => v
        None => return None
      }
      if o.length() != dim { return None }
      for i in 0..<dim { h[b][i] = h[b][i] + o[i] }
      let xn = dp_zeros(dim)
      hv_rmsnorm(h[b], ffn_norm, xn, eps)
      let gate = match m5_gemv(snap, pre + "ffn_gate.weight", xn) {
        Some(v) => v
        None => return None
      }
      let up = match m5_gemv(snap, pre + "ffn_up.weight", xn) {
        Some(v) => v
        None => return None
      }
      if gate.length() != ff || up.length() != ff { return None }
      let act = dp_zeros(ff)
      for i in 0..<ff { act[i] = hv_silu(gate[i]) * up[i] }
      let down = match m5_gemv(snap, pre + "ffn_down.weight", act) {
        Some(v) => v
        None => return None
      }
      if down.length() != dim { return None }
      for i in 0..<dim { h[b][i] = h[b][i] + down[i] }
    }
  }
  let onw = match lazy_tensor(snap, "output_norm.weight") {
    Some(w) => w
    None => return None
  }
  let out = dp_zeros(bsz * dim)
  for b in 0..<bsz {
    let fin = dp_zeros(dim)
    hv_rmsnorm(h[b], onw, fin, eps)
    for i in 0..<dim { out[b * dim + i] = fin[i] }
  }
  Some(out)
}

///| Full LM-head logits from the target's untied output.weight.
fn dp_lm_logits(target : LazySnapshot, hidden : Array[Float])
  -> Array[Float]? {
  let t = match lazy_tensor_meta(target, "output.weight") {
    Some(t) => t
    None => return None
  }
  let dim = target.dim
  let vocab = target.vocab
  if vocab <= 0 || hidden.length() != dim { return None }
  let hbuf = FixedArray::make(dim, (0.0 : Float))
  for i in 0..<dim { hbuf[i] = hidden[i] }
  let out = FixedArray::make(vocab, (0.0 : Float))
  let p = lw_path_bytes(target.path)
  let got = @ffi.moonku_gguf_lm_head(
    p, target.path.length(), t.data_off, t.gg_type,
    vocab, hbuf, dim, 0, vocab, out,
  )
  if got != vocab { return None }
  Some(q4_to_arr(out))
}

///| One row of a GGUF 2D tensor (used for markov_w1 embedding lookup).
fn dp_tensor_row_f32(snap : LazySnapshot, name : String, row : Int,
                     row_len : Int) -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return None
  }
  if t.dims.length() < 2 || row < 0 || row >= t.dims[1] || row_len != t.dims[0] {
    return None
  }
  let rb = match q4_row_bytes(t.gg_type, row_len) {
    Some(x) => x
    None => return None
  }
  let off = t.data_off + row.to_int64() * rb
  let out = FixedArray::make(row_len, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_dequant(
    p, snap.path.length(), off, t.gg_type, out, row_len,
  )
  if got != row_len { return None }
  Some(q4_to_arr(out))
}

fn dp_confidence(d : DSparkConfig, hidden : Array[Float], markov : Array[Float])
  -> Float? {
  if !d.has_confidence_head { return Some(1.0) }
  let snap = d.draft_snap
  let feat = dp_zeros(hidden.length() + markov.length())
  for i in 0..<hidden.length() { feat[i] = hidden[i] }
  for i in 0..<markov.length() { feat[hidden.length() + i] = markov[i] }
  let cg = match m5_gemv(snap, "conf_proj.weight", feat) {
    Some(v) => v
    None => return None
  }
  if cg.length() < 1 { return None }
  let cb = match lazy_tensor(snap, "conf_proj.bias") {
    Some(w) => w
    None => return None
  }
  let b = if cb.length() > 0 { cb[0] } else { (0.0 : Float) }
  Some(hv_sigmoid(cg[0] + b))
}

///| Draft block proposal: base logits + chained VanillaMarkov bias + confidence.
fn dp_propose(d : DSparkConfig, target : LazySnapshot, kv : DSparkKv,
              start_pos : Int, anchor_tok : Int, max_drafts : Int,
              p_min : Float) -> DSparkProposal? {
  let hidden_all = match dp_block_hidden(d, target, kv, start_pos, anchor_tok) {
    Some(h) => h
    None => return None
  }
  let snap = d.draft_snap
  let dim = snap.dim
  let vocab = target.vocab
  let want = if max_drafts < d.block_size {
    max_drafts
  } else {
    d.block_size
  }
  let tokens : Array[Int] = []
  let confs : Array[Float] = []
  let mut prev = anchor_tok
  let w2_bias : Array[Float]? = if
    lazy_tensor_meta(snap, "markov_w2.bias") is Some(_) {
    match lazy_tensor(snap, "markov_w2.bias") {
      Some(w) => Some(q4_to_arr(w))
      None => None
    }
  } else {
    None
  }
  for i in 0..<want {
    let hb = dp_slice(hidden_all, i * dim, dim)
    let base = match dp_lm_logits(target, hb) {
      Some(v) => v
      None => return None
    }
    let mvec = match dp_tensor_row_f32(snap, "markov_w1.weight", prev,
                                       d.markov_rank) {
      Some(v) => v
      None => return None
    }
    let bias = match m5_gemv(snap, "markov_w2.weight", mvec) {
      Some(v) => v
      None => return None
    }
    if bias.length() != vocab || base.length() != vocab { return None }
    let mut best = 0
    let mut best_v = base[0] + bias[0]
    match w2_bias {
      Some(b) => if b.length() == vocab { best_v = best_v + b[0] }
      None => ()
    }
    for v in 1..<vocab {
      let mut s = base[v] + bias[v]
      match w2_bias {
        Some(b) => if b.length() == vocab { s = s + b[v] }
        None => ()
      }
      if s > best_v {
        best_v = s
        best = v
      }
    }
    let conf = match dp_confidence(d, hb, mvec) {
      Some(c) => c
      None => return None
    }
    if p_min > (0.0 : Float) && conf < p_min {
      break
    }
    tokens.push(best)
    confs.push(conf)
    prev = best
  }
  Some({ tokens, confidences: confs })
}

fn dp_cycle_log(cycle : Int, start : Int, draft : Array[Int], accepted : Int,
                next_tok : Int) -> String {
  let mut ds = "["
  for i, t in draft {
    if i > 0 { ds = ds + "," }
    ds = ds + t.to_string()
  }
  ds = ds + "]"
  "CYCLE " + cycle.to_string() + " start=" + start.to_string() +
  " drafts=" + ds + " accepted=" + accepted.to_string() +
  " next=" + next_tok.to_string()
}

///| Native greedy MiniCPM5 target + DSpark draft speculative decoding.
pub fn minicpm5_dspark_generate(target_gidx : String, draft_gidx : String,
                                prompt : Array[Int], max_new_tokens : Int,
                                p_min : Float) -> DSparkResult? {
  if prompt.length() == 0 || max_new_tokens <= 0 { return None }
  let target = match load_gguf_direct(target_gidx) {
    Some(s) => s
    None => return None
  }
  let d = match dspark_load(draft_gidx) {
    Some(x) => x
    None => return None
  }
  let block_size = d.block_size
  let need = prompt.length() + max_new_tokens + block_size + 8
  let seq_cap = if need > 128 { 128 } else { need }
  let tkv = Array::make(
    2 * target.layers * target.n_kv * target.head_dim * seq_cap,
    (0.0 : Float),
  )
  let dkv = dspark_kv_new(
    d.draft_snap.layers, d.draft_snap.n_kv, d.draft_snap.head_dim, seq_cap,
  )
  let log : Array[String] = []
  let mut layers_s = "["
  for i, l in d.target_layers {
    if i > 0 { layers_s = layers_s + "," }
    layers_s = layers_s + l.to_string()
  }
  layers_s = layers_s + "]"
  log.push(
    "CONFIG: block_size=" + block_size.to_string() +
    " mask_token_id=" + d.mask_token_id.to_string() +
    " target_layers(0-based)=" + layers_s +
    " markov_rank=" + d.markov_rank.to_string() +
    " confidence_head=" +
    (if d.has_confidence_head { "true" } else { "false" }) +
    " sample_from_anchor=" +
    (if d.sample_from_anchor { "true" } else { "false" }),
  )
  let mut last = dp_zeros(target.dim)
  let mut target_forwards = 0
  for pos in 0..<prompt.length() {
    let fo = m5_forward_step_capture(
      target, prompt[pos], tkv, pos, seq_cap, d.target_layers,
    )
    let (fin, feats) = match fo {
      Some(x) => x
      None => return None
    }
    target_forwards += 1
    let enc = match dp_encode_feature(d, feats) {
      Some(e) => e
      None => return None
    }
    if !dp_inject_context(d, enc, pos, dkv) { return None }
    last = fin
  }
  dkv.len = prompt.length()
  let tops = hv_lm_head(target, last, 1, false)
  if tops.length() == 0 { return None }
  let mut anchor = tops[0]
  let out : Array[Int] = [anchor]
  let mut start = prompt.length()
  let mut proposals = 0
  let mut accepted_total = 0
  while out.length() < max_new_tokens {
    let remaining = max_new_tokens - out.length()
    let max_drafts = if remaining < block_size { remaining } else { block_size }
    let prop = match dp_propose(d, target, dkv, start, anchor, max_drafts, p_min) {
      Some(p) => p
      None => return None
    }
    let n_draft = prop.tokens.length()
    let verify_len = n_draft + 1
    let verify_ids = Array::make(verify_len, 0)
    verify_ids[0] = anchor
    for i in 0..<n_draft { verify_ids[i + 1] = prop.tokens[i] }
    let next_ids = Array::make(verify_len, 0)
    let vfeats : Array[Array[Float]] = []
    for i in 0..<verify_len {
      let pos = start + i
      if pos >= seq_cap { return None }
      let fo = m5_forward_step_capture(
        target, verify_ids[i], tkv, pos, seq_cap, d.target_layers,
      )
      let (fin, feats) = match fo {
        Some(x) => x
        None => return None
      }
      target_forwards += 1
      let tp = hv_lm_head(target, fin, 1, false)
      if tp.length() == 0 { return None }
      next_ids[i] = tp[0]
      vfeats.push(feats)
    }
    let mut k = 0
    while k < n_draft && next_ids[k] == prop.tokens[k] { k += 1 }
    accepted_total += k
    for i in 0..<k { out.push(prop.tokens[i]) }
    let next_token = next_ids[k]
    out.push(next_token)
    proposals += 1
    log.push(dp_cycle_log(proposals, start, prop.tokens, k, next_token))
    for i in 0..<=k {
      let enc = match dp_encode_feature(d, vfeats[i]) {
        Some(e) => e
        None => return None
      }
      if !dp_inject_context(d, enc, start + i, dkv) { return None }
    }
    start = start + k + 1
    dkv.len = start
    anchor = next_token
  }
  let trimmed : Array[Int] = []
  for i in 0..<max_new_tokens {
    if i < out.length() { trimmed.push(out[i]) }
  }
  Some({
    tokens: trimmed,
    proposals,
    accepted_draft: accepted_total,
    target_forwards,
    log,
  })
}

///| CLI runner: print config/cycle logs/stats and PASS verdict.
pub fn run_minicpm5_dspark(target_gidx : String, draft_gidx : String,
                           prompt : Array[Int], max_new_tokens : Int,
                           p_min : Float) -> Bool {
  println("=== MoonKUDA MiniCPM5 + DSpark native speculative decode ===")
  let t0 = @ffi.moonku_time_ms()
  let res_opt = minicpm5_dspark_generate(
    target_gidx, draft_gidx, prompt, max_new_tokens, p_min,
  )
  let t1 = @ffi.moonku_time_ms()
  let res = match res_opt {
    Some(r) => r
    None => {
      println("M5DSPARK: FAIL")
      return false
    }
  }
  for line in res.log { println(line) }
  println("M5DSPARK TOKENS: \{@debug.to_string(res.tokens)}")
  println(
    "M5DSPARK STATS: proposals=\{res.proposals} accepted_draft=\{res.accepted_draft}" +
    " target_forwards=\{res.target_forwards} total_ms=\{t1 - t0}",
  )
  println("M5DSPARK: PASS")
  true
}
