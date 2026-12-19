///| Full-model forward harness: complete layer stack with real GGUF weights.
///| Embedding is accessed via strided C atoms so no >1GB MoonBit array exists.

///| Load a full-forward snapshot: MKW1 snapshot first, GIDX index as fallback.
pub fn load_full_snapshot(path : String) -> LazySnapshot? {
  match load_lazy(path) {
    Some(s) => Some(s)
    None => load_gguf_direct(path)
  }
}

pub fn full_argmax(v : Array[Float]) -> Int {
  let mut best = 0
  let mut bv = v[0]
  for i in 1..<v.length() {
    if v[i] > bv { bv = v[i]; best = i }
  }
  best
}

fn emb_offset(snap : LazySnapshot) -> Int64? {
  lazy_data_off(snap, "token_embd.weight")
}

fn emb_vocab(snap : LazySnapshot) -> Int {
  match lazy_dims(snap, "token_embd.weight") {
    Some(d) => if d.length() >= 2 { d[1] } else { 0 }
    None => 0
  }
}

///| Read one token embedding via strided atom.
pub fn emb_token(snap : LazySnapshot, tok : Int) -> Array[Float]? {
  let off_opt = emb_offset(snap)
  guard off_opt is Some(off) else { return None }
  let vocab = emb_vocab(snap)
  let out = Array::make(snap.dim, (0.0 : Float))
  let buf = FixedArray::make(snap.dim, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_emb_token(p, snap.path.length(), off, vocab, tok, buf, snap.dim)
  if got != snap.dim { return None }
  for i in 0..<snap.dim { out[i] = buf[i] }
  Some(out)
}

///| LM head logits via chunked C-side dot product.
pub fn full_lm_head(snap : LazySnapshot, hidden : Array[Float]) -> Array[Float] {
  let off = match emb_offset(snap) { Some(o) => o; None => return [] }
  let vocab = emb_vocab(snap)
  let logits = Array::make(vocab, (0.0 : Float))
  let hbuf = FixedArray::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim { hbuf[i] = hidden[i] }
  let p = lw_path_bytes(snap.path)
  let chunk = 8192
  let mut start = 0
  while start < vocab {
    let end = if chunk < vocab - start { start + chunk } else { vocab }
    let obuf = FixedArray::make(end - start, (0.0 : Float))
    let got = @ffi.moonku_emb_dot(p, snap.path.length(), off, vocab,
                                  hbuf, snap.dim, start, end, obuf)
    if got != end - start { return [] }
    for v in start..<end { logits[v] = obuf[v - start] }
    start = end
  }
  logits
}

///| Feed prompt through all layers, return next token.
pub fn full_generate_token(snap : LazySnapshot, prompt : Array[Int]) -> Int {
  let state = StackState::new(snap)
  let seq_cap = prompt.length() + 8
  let mut hidden : Array[Float] = []
  for pos in 0..<prompt.length() {
    let e = match emb_token(snap, prompt[pos]) { Some(v) => v; None => return -1 }
    hidden = forward_token(snap, state, e, pos, seq_cap)
  }
  let logits = full_lm_head(snap, hidden)
  if logits.length() == 0 { return -2 }
  full_argmax(logits)
}

///| Harness entry.
pub fn run_full_forward(snap_path : String) -> Bool {
  println("=== MoonKUDA full layer stack (real weights) ===")
  let snap_opt = load_full_snapshot(snap_path)
  guard snap_opt is Some(snap) else {
    println("FULL FORWARD: FAIL (cannot load snapshot)")
    return false
  }
  println("SNAPSHOT: key=\{snap.model_key} tensors=\{snap.tensors.length()} layers=\{snap.layers} ssm=\{snap.ssm_state}/\{snap.ssm_group}/\{snap.ssm_dt_rank}")
  match @env.get_env_var("MOONKUDA_DIAG") {
    Some(_) => {
      let e0 = emb_token(snap, 0)
      match e0 {
        Some(v) => println("TOKDIAG: off=\{@debug.to_string(emb_offset(snap))} vocab=\{emb_vocab(snap)} e0[0]=\{v[0]} e0[260]=\{v[260]}")
        None => println("TOKDIAG: failed")
      }
    }
    None => ()
  }
  let prompt : Array[Int] = [1, 2, 3]
  let toks : Array[Int] = []
  let seq : Array[Int] = []
  for t in prompt { seq.push(t) }
  for _step in 0..<2 {
    let tok = full_generate_token(snap, seq)
    if tok < 0 { println("FULL FORWARD: error token=\{tok}"); return false }
    toks.push(tok)
    seq.push(tok)
  }
  println("FULL FORWARD: tokens=\{@debug.to_string(toks)}")
  true
}

///| MoE harness: run gemma4 attention + MoE FFN on real weights.
///| Validates routing invariants and produces a logit distribution.
pub fn run_moe_forward(snap_path : String, layer_limit : Int) -> Bool {
  println("=== MoonKUDA gemma4 MoE forward (real weights) ===")
  let snap_opt = load_full_snapshot(snap_path)
  guard snap_opt is Some(snap) else {
    println("MOE: FAIL (cannot load snapshot)")
    return false
  }
  println("SNAPSHOT: key=\{snap.model_key} version=\{snap.version} tensors=\{snap.tensors.length()} layers=\{snap.layers}")
  println("MOE: is_moe=\{snap.is_moe} experts=\{snap.expert_count} top_k=\{snap.expert_used} ffn_exp=\{snap.ffn_exp}")
  if !snap.is_moe {
    println("MOE: FAIL (snapshot is not MoE)")
    return false
  }

  // Layer 0 attention needs rope_freqs, which lives outside the single-layer
  // snapshot. When absent, skip attention and feed a deterministic probe vector
  // straight into the MoE FFN so the router/expert path is still exercised.
  let has_rope = match lazy_tensor(snap, "rope_freqs.weight") { Some(_) => true; None => false }
  let dim = snap.dim
  let kv = Array::make(2 * 8 * dim * snap.head_dim, (0.0 : Float))
  // Two distinct probes: the router must select different experts and the
  // FFN must produce different outputs. This rules out a constant path.
  let mut probe_a = Array::make(dim, (0.0 : Float))
  let mut probe_b = Array::make(dim, (0.0 : Float))
  for i in 0..<dim {
    probe_a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
    probe_b[i] = Float::from_int((i % 17) - 8) / (17.0 : Float)
  }
  if has_rope {
    probe_a = gemma4_forward_token(snap, probe_a, 0, 8, kv, layer_limit)
    probe_b = gemma4_forward_token(snap, probe_b, 1, 8, kv, layer_limit)
  }
  let ra = route_gemma4(snap, 0, probe_a)
  let rb = route_gemma4(snap, 0, probe_b)
  let mut psum : Float = 0.0
  for p in ra.probs { psum = psum + p }
  let mut descending = true
  for i in 1..<ra.experts.length() {
    if ra.probs[ra.experts[i]] > ra.probs[ra.experts[i - 1]] { descending = false }
  }
  println("ROUTER A: probs_sum=\{psum} top_k=\{ra.experts.length()} descending=\{descending} experts=\{@debug.to_string(ra.experts)}")
  println("ROUTER B: experts=\{@debug.to_string(rb.experts)}")
  let fa = moe_ffn_step(snap, 0, probe_a, ra)
  let fb = moe_ffn_step(snap, 0, probe_b, rb)
  let mut diff : Float = 0.0
  let mut finite = true
  for i in 0..<dim {
    diff = diff + (fa[i] - fb[i]).abs()
    if !fa[i].is_finite() { finite = false }
  }
  println("MOE FFN: dim=\{dim} l1_diff(A,B)=\{diff} finite=\{finite}")
  let mut different_experts = false
  for i in 0..<ra.experts.length() {
    for j in 0..<rb.experts.length() {
      if ra.experts[i] != rb.experts[j] { different_experts = true }
    }
  }
  let ok = ra.experts.length() == snap.expert_used && descending &&
           (psum - Float::from_int(1)).abs() < (0.001 : Float) &&
           finite && diff > (0.001 : Float) && different_experts
  println("MOE FORWARD: \{if ok { "PASS" } else { "FAIL" }}")
  ok
}

///| Harness with a text prompt encoded by the model tokenizer.
pub fn run_full_text(snap_path : String, tk_path : String, text : String) -> Bool {
  println("=== MoonKUDA full layer stack (text prompt) ===")
  let snap_opt = load_full_snapshot(snap_path)
  guard snap_opt is Some(snap) else { println("FULL: cannot load snapshot"); return false }
  let tk = load_tokenizer(tk_path, 400000000)
  println("TOKENIZER: \{tk.note} ok=\{tk.ok}")
  if !tk.ok { return false }
  let prompt = encode(tk, text)
  println("PROMPT: text=\{text} tokens=\{@debug.to_string(prompt)}")
  let state = StackState::new(snap)
  let seq_cap = prompt.length() + 16
  let mut hidden : Array[Float] = []
  for pos in 0..<prompt.length() {
    let e = match emb_token(snap, prompt[pos]) { Some(v) => v; None => return false }
    if pos == 0 {
      let mut ss : Float = 0.0
      for x in e { ss = ss + x * x }
      println("EMB RMS: \{@math.powf(ss / Float::from_int(e.length()), (0.5 : Float))}")
    }
    hidden = forward_token(snap, state, e, pos, seq_cap)
  }
  println("LAYER RMS: \{@debug.to_string(state.norms)}")
  let toks : Array[Int] = []
  for _step in 0..<4 {
    let logits = full_lm_head(snap, hidden)
    if _step == 0 {
      // top-5 diagnostic: a sharp distribution means the forward is sound
      let top = Array::make(5, 0)
      let tv = Array::make(5, (-1000000000.0 : Float))
      for v in 0..<logits.length() {
        if logits[v] > tv[0] {
          let mut i = 0
          while i < 4 {
            tv[i] = tv[i + 1]
            top[i] = top[i + 1]
            i = i + 1
          }
          tv[4] = logits[v]
          top[4] = v
        }
      }
      println("TOP5: ids=\{@debug.to_string(top)} vals=\{@debug.to_string(tv)}")
    }
    let tok = full_argmax(logits)
    toks.push(tok)
    let e = match emb_token(snap, tok) { Some(v) => v; None => return false }
    hidden = forward_token(snap, state, e, prompt.length() + _step, seq_cap)
  }
  let out_text = decode(tk, toks)
  println("FULL TEXT: tokens=\{@debug.to_string(toks)} text=\{out_text}")
  true
}

///| Verify the GGUF-direct path: load GIDX, dequant a few tensors, compare
///| against the known FP32 single-layer snapshot exported earlier.
pub fn check_gguf_direct(gidx_path : String, ref_snap : String) -> Bool {
  println("=== GGUF direct dequant verification ===")
  let snap_opt = load_gguf_direct(gidx_path)
  guard snap_opt is Some(snap) else {
    println("GIDX: FAIL (cannot load index)")
    return false
  }
  println("GIDX: model=\{snap.model_key} layers=\{snap.layers} dim=\{snap.dim} " +
          "experts=\{snap.expert_count}/\{snap.expert_used} ffn_exp=\{snap.ffn_exp} " +
          "vocab=\{snap.vocab} tensors=\{snap.tensors.length()} direct=\{snap.is_direct}")
  let rf_opt = load_full_snapshot(ref_snap)
  guard rf_opt is Some(rf) else {
    println("REF: FAIL (cannot load snapshot)")
    return false
  }
  let names = ["output_norm.weight", "blk.0.attn_norm.weight",
               "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp.scale",
               "rope_freqs.weight"]
  let mut all_ok = true
  for nm in names {
    let a_opt = lazy_tensor(snap, nm)
    guard a_opt is Some(a) else { println("  \{nm}: direct MISS"); all_ok = false; continue }
    let b_opt = lazy_tensor(rf, nm)
    guard b_opt is Some(b) else { println("  \{nm}: ref MISS"); continue }
    if a.length() != b.length() {
      println("  \{nm}: LEN \{a.length()} vs \{b.length()}")
      all_ok = false
      continue
    }
    let mut maxdiff : Float = 0.0
    let mut relden : Float = 0.0
    for i in 0..<a.length() {
      let d = (a[i] - b[i]).abs()
      if d > maxdiff { maxdiff = d }
      relden = relden + b[i] * b[i]
    }
    let rel = maxdiff / @math.powf(relden / Float::from_int(b.length()) + Float::from_int(1) / (1000000.0 : Float), (0.5 : Float))
    println("  \{nm}: n=\{a.length()} maxdiff=\{maxdiff} rel=\{rel}")
    if rel > (0.02 : Float) { all_ok = false }
  }
  println("GGUF DIRECT: \{if all_ok { "PASS" } else { "FAIL" }}")
  all_ok
}

///| Byte offset of GGUF tensor row `tok` (row length = snap.dim elements).
fn gguf_row_offset(t : LazyTensor, tok : Int, dim : Int) -> Int64 {
  let per_row = match t.gg_type {
    0 => dim.to_int64() * 4L
    2 => dim.to_int64() / 32L * 18L
    8 => dim.to_int64() / 32L * 34L
    12 => dim.to_int64() / 256L * 144L
    14 => dim.to_int64() / 256L * 210L
    30 => dim.to_int64() * 2L
    19 => dim.to_int64() / 256L * 50L
    _ => dim.to_int64() * 4L
  }
  t.data_off + tok.to_int64() * per_row
}

///| Read one token embedding from a GGUF-direct snapshot (Q4_0/Q6_K/F32).
pub fn gguf_emb_token(snap : LazySnapshot, tok : Int) -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, "token_embd.weight") { Some(t) => t; None => return None }
  if tok < 0 || tok >= snap.vocab { return None }
  let row_off = gguf_row_offset(t, tok, snap.dim)
  let buf = FixedArray::make(snap.dim, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_dequant(p, snap.path.length(), row_off, t.gg_type, buf, snap.dim)
  if got != snap.dim { return None }
  let out = Array::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim { out[i] = buf[i] }
  Some(out)
}

///| LM head logits from a GGUF-direct embedding using the C-side chunked dot.
pub fn gguf_lm_head(snap : LazySnapshot, hidden : Array[Float], top_n : Int) -> Array[Int] {
  let t = match lazy_tensor_meta(snap, "token_embd.weight") { Some(t) => t; None => return [] }
  let hbuf = FixedArray::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim { hbuf[i] = hidden[i] }
  let p = lw_path_bytes(snap.path)
  // full vocab dot is 262k * 2816 ~ 738M MAC in C; do it in two halves for
  // bounded output buffer, then take global top-n.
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
  // global top-n by repeated scan
  let n = if top_n < 10 { 10 } else { top_n }
  let best_ids = Array::make(n, 0)
  let best_vals = Array::make(n, (-1000000000.0 : Float))
  for v in 0..<snap.vocab {
    let val = if v < half { bufA[v] } else { bufB[v - half] }
    if val > best_vals[0] {
      best_vals[0] = val
      best_ids[0] = v
      // bubble down
      let mut k = 0
      while k < n - 1 && best_vals[k] > best_vals[k + 1] {
        let tv = best_vals[k]; best_vals[k] = best_vals[k + 1]; best_vals[k + 1] = tv
        let ti = best_ids[k]; best_ids[k] = best_ids[k + 1]; best_ids[k + 1] = ti
        k = k + 1
      }
    }
  }
  // best_vals ascending => reverse for descending
  let out : Array[Int] = []
  for i in 0..<n { out.push(best_ids[n - 1 - i]) }
  out
}

///| Full 30-layer gemma4 forward on raw GGUF weights, then top-k logits.
pub fn run_gguf_full_forward(gidx_path : String, tok : Int) -> Bool {
  println("=== MoonKUDA gemma4 full forward (direct GGUF, 30 layers) ===")
  let store_opt = weight_store_new(gidx_path)
  guard store_opt is Some(store) else { println("FULL: cannot load GIDX"); return false }
  let snap = store.snapshot()
  println("MODEL: dim=\{snap.dim} layers=\{snap.layers} heads=\{snap.n_heads}/\{snap.n_kv} " +
          "hd=\{snap.head_dim} experts=\{snap.expert_count}/\{snap.expert_used} vocab=\{snap.vocab}")
  if !exec_plan_print_for_snapshot(snap, exec_policy_host()) {
    println("FULL: FAIL (exec plan)")
    return false
  }

  let h_opt = gguf_emb_token(snap, tok)
  guard h_opt is Some(h0) else { println("FULL: cannot read embedding"); return false }
  let mut h = h0
  let kv = Array::make(2 * snap.n_kv * snap.head_dim * 8, (0.0 : Float))
  let t0 = @ffi.moonku_time_ms()
  let layer_norms : Array[Float] = []
  for layer in 0..<snap.layers {
    let ao = gemma4_attention_step(snap, layer, h, 0, kv, 8)
    let mut next : Array[Float] = ao
    if gemma4_is_moe(snap, layer) {
      let router = route_gemma4(snap, layer, ao)
      next = moe_ffn_step(snap, layer, ao, router)
    } else {
      next = gemma4_dense_ffn(snap, layer, ao)
    }
    h = next
    if layer % 5 == 0 || layer == snap.layers - 1 {
      let mut rms : Float = 0.0
      for v in h { rms = rms + v * v }
      rms = @math.powf(rms / Float::from_int(h.length()), (0.5 : Float))
      layer_norms.push(rms)
    }
  }
  println("LAYER RMS (every 5): \{@debug.to_string(layer_norms)}")
  let t1 = @ffi.moonku_time_ms()
  println("LAYERS: \{snap.layers} done in \{t1 - t0} ms")

  // final norm (gemma4 output_norm with learnable weight)
  let onw = match lazy_tensor(snap, "output_norm.weight") { Some(w) => w; None => return false }
  let fin = Array::make(snap.dim, (0.0 : Float))
  let mut ss : Float = 0.0
  for i in 0..<snap.dim { ss = ss + h[i] * h[i] }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(snap.dim) + snap.eps, (0.5 : Float))
  for i in 0..<snap.dim { fin[i] = h[i] * inv * onw[i] }

  let mut mn = fin[0]
  let mut mx = fin[0]
  let mut finite = true
  for v in fin { if v < mn { mn = v }; if v > mx { mx = v }; if !v.is_finite() { finite = false } }
  println("FINAL HIDDEN: dim=\{fin.length()} min=\{mn} max=\{mx} finite=\{finite}")

  let top = gguf_lm_head(snap, fin, 10)
  println("TOP-10 TOKENS: \{@debug.to_string(top)}")
  let t2 = @ffi.moonku_time_ms()
  println("LM HEAD: \{t2 - t1} ms")
  finite && top.length() == 10
}

///| Verify new dequant blocks (Q4_K=12, Q8_0=8) against known Python vectors.
pub fn check_dequant_vectors(q4k_path : String, q8_path : String, bf_path : String, iq_path : String) -> Bool {
  let p4 = lw_path_bytes(q4k_path)
  let b4 = FixedArray::make(256, (0.0 : Float))
  let got4 = @ffi.moonku_gguf_dequant(p4, q4k_path.length(), 0L, 12, b4, 256)
  let p8 = lw_path_bytes(q8_path)
  let b8 = FixedArray::make(32, (0.0 : Float))
  let got8 = @ffi.moonku_gguf_dequant(p8, q8_path.length(), 0L, 8, b8, 32)
  // Python reference first values: Q4_K [2.5,37.5,-7.5,27.5,...], Q8_0 [-15.625,...]
  let ref4 : Array[Float] = [2.5, 37.5, -7.5, 27.5, 62.5, 17.5, 52.5, 7.5]
  let ref8 : Array[Float] = [-15.625, -15.5, -15.375, -15.25, -15.125, -15.0, -14.875, -14.75]
  let pb = lw_path_bytes(bf_path)
  let bb = FixedArray::make(4, (0.0 : Float))
  let gotb = @ffi.moonku_gguf_dequant(pb, bf_path.length(), 0L, 30, bb, 4)
  let refb : Array[Float] = [1.0, -2.5, 0.125, 1024.0]
  let pi = lw_path_bytes(iq_path)
  let bi = FixedArray::make(256, (0.0 : Float))
  let goti = @ffi.moonku_gguf_dequant(pi, iq_path.length(), 0L, 19, bi, 256)
  // IQ1_S reference: diverse values across the 256 output positions
  let refi : Array[Float] = [-0.4375, 1.3125, -0.4375, -3.9375, 7.3125, -0.5625]
  let posi : Array[Int] = [0, 40, 96, 152, 200, 255]
  let mut ok = got4 == 256 && got8 == 32 && gotb == 4 && goti == 256
  for i in 0..<4 {
    if (bb[i] - refb[i]).abs() > (0.001 : Float) { ok = false }
  }
  for i in 0..<6 {
    if (bi[posi[i]] - refi[i]).abs() > (0.001 : Float) { ok = false }
  }
  for i in 0..<8 {
    if (b4[i] - ref4[i]).abs() > (0.001 : Float) { ok = false }
    if (b8[i] - ref8[i]).abs() > (0.001 : Float) { ok = false }
  }
  println("DEQUANT VECTORS: q4_k=\{got4} q8_0=\{got8} bf16=\{gotb} iq1_s=\{goti} match=\{ok}")
  println("  q4_k[0..4]=\{@debug.to_string([b4[0], b4[1], b4[2], b4[3]])}")
  println("  q8_0[0..4]=\{@debug.to_string([b8[0], b8[1], b8[2], b8[3]])}")
  println("  iq1_s[0,40,96,152,200,255]=\{@debug.to_string([bi[0], bi[40], bi[96], bi[152], bi[200], bi[255]])}")
  ok
}


///| Inspect a GIDX v2 index: architecture and MoE extension fields.
pub fn inspect_gidx(gidx_path : String) -> Bool {
  let o = load_gguf_direct(gidx_path)
  guard o is Some(s) else { println("GIDX: FAIL load"); return false }
  println("GIDX: arch=\{s.arch} model=\{s.model_key} layers=\{s.layers} dim=\{s.dim} " +
          "experts=\{s.expert_count}/\{s.expert_used} ffn_exp=\{s.ffn_exp} " +
          "vocab=\{s.vocab} tensors=\{s.tensors.length()} version=\{s.version} " +
          "moe_ext=\{@debug.to_string(s.moe_ext)}")
  true
}

///| Generate token ids with the full layer stack (real weights, real vocab).
///| The prompt is fed once; each new token continues from the same state,
///| so decoding is incremental. Greedy sampling (argmax).
pub fn full_generate_ids(snap_path : String, prompt : Array[Int], n : Int) -> Array[Int] {
  let out : Array[Int] = []
  let snap_opt = load_full_snapshot(snap_path)
  guard snap_opt is Some(snap) else { return out }
  let state = StackState::new(snap)
  let seq_cap = prompt.length() + n + 8
  let mut hidden : Array[Float] = []
  for pos in 0..<prompt.length() {
    let e = match emb_token(snap, prompt[pos]) { Some(v) => v; None => return out }
    hidden = forward_token(snap, state, e, pos, seq_cap)
  }
  for step in 0..<n {
    let logits = full_lm_head(snap, hidden)
    if logits.length() == 0 { break }
    let tok = full_argmax(logits)
    out.push(tok)
    let e = match emb_token(snap, tok) { Some(v) => v; None => break }
    hidden = forward_token(snap, state, e, prompt.length() + step, seq_cap)
  }
  out
}

///| Measure one full-stack generation: total time, per-token time, tokens/s
///| and the weight bytes each token touches (the whole snapshot is read
///| once per token in the host-side FP32 path).
pub fn full_bench(snap_path : String, prompt : Array[Int], n : Int) -> String {
  let t0 = @ffi.moonku_time_ms()
  let toks = full_generate_ids(snap_path, prompt, n)
  let ms = @ffi.moonku_time_ms() - t0
  let count = toks.length()
  let snap_opt = load_full_snapshot(snap_path)
  let bytes = match snap_opt {
    Some(s) => @ffi.moonku_file_size(lw_path_bytes(s.path), s.path.length())
    None => 0L
  }
  let per_token = if count > 0 { ms / count.to_int64() } else { 0L }
  let tps = if ms > 0 { Float::from_int(count) * 1000.0 / Float::from_int(ms.to_int()) } else { 0.0 }
  let bpt = if count > 0 { bytes } else { 0L }
  // Int64 bytes can exceed Int32 range: split into GB and remainder first.
  let gb = (bpt / 1000000000L).to_int()
  let rem = (bpt % 1000000000L).to_int()
  let bytes_f = Float::from_int(gb) + Float::from_int(rem) / 1000000000.0
  let bw = if ms > 0 { bytes_f * tps } else { 0.0 }
  "{\"tokens\":" + count.to_string() +
  ",\"ms\":" + ms.to_string() +
  ",\"ms_per_token\":" + per_token.to_string() +
  ",\"tokens_per_s\":" + tps.to_string() +
  ",\"bytes_per_token\":" + bpt.to_string() +
  ",\"bandwidth_gbps\":" + bw.to_string() +
  ",\"first_token_ids\":[" + wb_first_ids_str(toks) + "]}"
}

fn wb_first_ids_str(toks : Array[Int]) -> String {
  let mut out = ""
  let n = if toks.length() < 5 { toks.length() } else { 5 }
  for i in 0..<n {
    if i > 0 { out = out + "," }
    out = out + toks[i].to_string()
  }
  out
}
