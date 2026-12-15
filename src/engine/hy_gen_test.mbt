///| P2-7 G: device greedy generation (embed + 48 layers + output_norm +
///| untied BF16 LM head + device argmax) against the host port of the same
///| composition on real hy-mt3 weights. prompt = 2 tokens, 2 new tokens,
///| positions 0..3 within kv_cap = 8; the second token attends to the first
///| (cross-step KV carry), which the agreement on tokens 2 and 3 verifies.

///| Host LM head top-1: full-vocab logits via the C oracle (absolute file
///| offset), then argmax with the tie rule of hv_lm_head (strictly greater
///| only, so ties keep the smallest index).
fn hy_host_lmhead_top1(m : @engine.GgufMeta, path : String, fin : FixedArray[Float],
                        dim : Int, vocab : Int) -> Int {
  let t = match @engine.gguf_tensor(m, "output.weight") { Some(x) => x; None => return -1 }
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  let logits = FixedArray::make(vocab, (0.0 : Float))
  let got = @ffi.moonku_gguf_lm_head(pb, path.length(), @engine.tensor_file_offset(m, t),
                                      t.ggml_type, vocab, fin, dim, 0, vocab, logits)
  if got != vocab { return -2 }
  let mut best = 0
  for v in 1..<vocab { if logits[v] > logits[best] { best = v } }
  best
}

///| Host greedy loop (matches the device order): each step embeds the
///| current token, runs 48 layers at the step position, then — from the
///| prefill last position through the second-to-last step — samples
///| top-1 which becomes the next step token. Returns the max_new samples.
fn hy_host_generate(m : @engine.GgufMeta, path : String, prompt : Array[Int],
                     max_new : Int, dim : Int, nh : Int, nkv : Int, hd : Int,
                     fe : Int, ff : Int, n_exp : Int, topk : Int, kv_cap : Int,
                     scale : Float, eps : Float, base : Float) -> Array[Int] {
  let out : Array[Int] = []
  let emb = match t_read(m, "token_embd.weight") { Some((b, _)) => b; None => return out }
  let onw = match t_read_f32(m, "output_norm.weight") { Some(w) => w; None => return out }
  let n_layers = 48
  let kvdim = nkv * hd
  let kvKs : Array[FixedArray[Float]] = []
  let kvVs : Array[FixedArray[Float]] = []
  for _ in 0..<n_layers {
    kvKs.push(FixedArray::make(kv_cap * kvdim, (0.0 : Float)))
    kvVs.push(FixedArray::make(kv_cap * kvdim, (0.0 : Float)))
  }
  let total = prompt.length() + max_new
  let mut tok = prompt[0]
  for step in 0..<total {
    let mut h = hy_host_bf16_row(emb, tok, dim)
    for li in 0..<n_layers {
      h = hy_host_layer_any(m, li, h, step, kvKs[li], kvVs[li], dim, nh, nkv,
                             hd, fe, ff, n_exp, topk, scale, eps, base, path)
    }
    if step < prompt.length() - 1 {
      tok = prompt[step + 1]
    } else if step < total - 1 {
      let fin = FixedArray::make(dim, (0.0 : Float))
      let mut ss : Float = 0.0
      for i in 0..<dim { ss = ss + h[i] * h[i] }
      let inv = (1.0 : Float) / @math.powf(ss / Float::from_int(dim) + eps, (0.5 : Float))
      for i in 0..<dim { fin[i] = h[i] * inv * onw[i] }
      let top = hy_host_lmhead_top1(m, path, fin, dim, 120832)
      out.push(top)
      tok = top
    }
  }
  out
}

test "P2-7 G: device greedy generation matches host" {
  if !hy_gguf_present() { println("P2-7 G SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let dim = 2048
  let nh = 32
  let nkv = 4
  let hd = 128
  let fe = 768
  let ff = 6912
  let n_exp = 128
  let topk = 8
  let kv_cap = 8
  let eps = @engine.gguf_float(m, "hy_v3.attention.layer_norm_rms_epsilon")
  let scale = @engine.gguf_float(m, "hy_v3.expert_weights_scale")
  let base : Float = 11158840.0
  let prompt : Array[Int] = [9419, 2000]
  let max_new = 2
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let f = match @engine.hy_forward_build(m, path, 48, kv_cap, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("P2-7 G build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  let t0 = @ffi.moonku_time_ms()
  let dev = match @engine.hy_generate_dev(f, prompt, max_new, stream) {
    Ok(x) => x
    Err(e) => { println("P2-7 G dev: " + @engine.transport_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "gen"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  let mut dsv = ""
  for t in dev { dsv = dsv + t.to_string() + "," }
  println("P2-7 G DEV: tokens=" + dsv + " ms=" + (t1 - t0).to_string())
  let _ = dsv
  assert_eq(dev.length(), max_new)
  let host = hy_host_generate(m, path, prompt, max_new, dim, nh, nkv, hd, fe, ff,
                               n_exp, topk, kv_cap, scale, eps, base)
  let mut ds = ""
  for t in dev { ds = ds + t.to_string() + "," }
  let mut hs = ""
  for t in host { hs = hs + t.to_string() + "," }
  println("P2-7 G: dev=" + ds + " host=" + hs)
  assert_eq(host.length(), max_new)
  let mut same = dev.length() == host.length()
  if same {
    for i in 0..<dev.length() { if dev[i] != host[i] { same = false } }
  }
  assert_eq(same, true)
  @engine.hy_forward_free(f)
  ignore(@engine.stream_destroy(stream))
}
