///| Device-side greedy generation entry (P1-7 step 4).
///|
///| The whole decode path runs on the device: the embedding of the current
///| token is dequantized from the resident Q8_0 token_embd table, the 24
///| decoder layers run back to back, and the tied LM head produces the next
///| token id with the device-side argmax. The only value that reaches the
///| host per token is the 4-byte token id.
///|
///| Host reference: src/full_forward.mbt (full_generate_token) over the
///| layer stack in src/stack.mbt and the SSM path in src/ssm.mbt.

///| Every kernel the generation path needs.
pub struct GenKernels {
  layer : LayerKernels
  lmhead : LmHeadKernels
}

///| Load the generation kernels.
pub fn load_gen_kernels() -> Result[GenKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let layer = match load_layer_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      let lmhead = match load_lmhead_kernels() { Ok(x) => x; Err(e) => return Err(e) }
      Ok({ layer: layer, lmhead: lmhead })
    }
  }
}

///| Scratch and per-layer control state of one generation session.
pub struct GenScratch {
  layer : LayerScratch
  lmhead : LmHeadScratch
  ///| Convolution ring position per layer (advanced by the recurrent layers).
  ring_pos : Array[Int]
  ///| Token positions consumed so far (the KV cache slot and sequence length).
  mut pos : Int
}

///| Allocate the generation scratch for a model with the given layer count.
pub fn gen_scratch_alloc(layers : Int, dim : Int, q_dim : Int, kv_dim : Int,
                          conv_dim : Int, inner : Int, hk : Int, hv : Int,
                          ss : Int, seq : Int, n_heads : Int, vocab : Int,
                          tab_pos : Int) -> Result[GenScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let layer = match layer_scratch_alloc(dim, q_dim, kv_dim, conv_dim, inner,
                                            hk, hv, ss, seq, n_heads, tab_pos) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let lmhead = match lmhead_scratch_alloc(vocab) {
        Ok(x) => x; Err(e) => return Err(e)
      }
      let ring = []
      for _i in 0..<layers { ring.push(0) }
      Ok({ layer: layer, lmhead: lmhead, ring_pos: ring, pos: 0 })
    }
  }
}

///| Free the generation scratch.
pub fn gen_scratch_free(s : GenScratch) -> Unit {
  layer_scratch_free(s.layer)
  lmhead_scratch_free(s.lmhead)
}

///| Zero the device state (the KV cache, the convolution rings and the delta
///| states). dev_alloc does not zero memory, and a fresh session must start
///| from a clean state.
pub fn gen_state_zero(st : DeviceStates) -> Unit {
  for p in st.kv_dev {
    ignore(@ffi.moonku_cu_memset(p, 0L, (0 : Byte),
                                 (st.kv_stride * st.kv_capacity * 4).to_int64()))
  }
  for p in st.conv_dev {
    ignore(@ffi.moonku_cu_memset(p, 0L, (0 : Byte), (st.conv_len * 4).to_int64()))
  }
  for p in st.delta_dev {
    ignore(@ffi.moonku_cu_memset(p, 0L, (0 : Byte), (st.delta_len * 4).to_int64()))
  }
}

///| Advance the token counter of a session by one.
pub fn gen_advance_pos(sc : GenScratch) -> Unit {
  sc.pos = sc.pos + 1
}

///| The token counter of a session.
pub fn gen_pos(sc : GenScratch) -> Int {
  sc.pos
}

///| Restore the token position of a session from a snapshot (L30).
pub fn gen_set_pos(sc : GenScratch, pos : Int) -> Unit {
  if pos >= 0 { sc.pos = pos }
}

///| Restore the per-layer convolution ring positions from a snapshot (L30).
pub fn gen_set_ring_pos(sc : GenScratch, ring : Array[Int]) -> Unit {
  let n = if ring.length() < sc.ring_pos.length() {
    ring.length()
  } else {
    sc.ring_pos.length()
  }
  for i in 0..<n {
    if ring[i] >= 0 { sc.ring_pos[i] = ring[i] }
  }
}

///| Reset the per-layer control state of a session (ring positions and the
///| token counter).
pub fn gen_reset(sc : GenScratch) -> Unit {
  for i in 0..<sc.ring_pos.length() { sc.ring_pos[i] = 0 }
  sc.pos = 0
}

///| Greedy generation on the device.
///|
///| The prompt tokens are consumed first (each one runs the full layer
///| stack), then up to max_new tokens are produced. The returned array holds
///| the generated token ids only. eos < 0 disables the stop token.
///| lmhead_w carries the tied token_embd (also the embedding table) and the
///| final output_norm.
pub fn gen_dev_greedy(kn : GenKernels, lw : Array[LayerWeightsDev],
                       st : DeviceStates, sc : GenScratch,
                       lmhead_w : LmHeadWeightsDev, prompt : Array[Int],
                       max_new : Int, eos : Int, dim : Int, ffn : Int,
                       vocab : Int, n_heads : Int, n_kv : Int, head_dim : Int,
                       eps : Float, stream : UInt64) -> Result[Array[Int], TransportError] {
  let out : Array[Int] = []
  if prompt.length() == 0 { return Ok(out) }
  let emb_dev = lmhead_w.token_embd
  let mut last_hidden = sc.layer.embed_out
  // 1. consume the prompt
  for i in 0..<prompt.length() {
    let e = embed_dev(kn.layer, emb_dev, sc.layer.embed_out, prompt[i], dim)
    guard e is Ok(_) else { return Err(Unsupported("embed failed")) }
    let r = layer_exec_dev(kn.layer, lw, st, sc.layer, sc.layer.embed_out,
                            sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                            head_dim, eps, stream)
    guard r is Ok(v) else { return Err(Unsupported("layer stack failed")) }
    last_hidden = v
    sc.pos = sc.pos + 1
  }
  // 2. greedy loop: the LM head consumes the last hidden state
  for step in 0..<max_new {
    let tok = lmhead_argmax_dev(kn.lmhead, lmhead_w, sc.lmhead, last_hidden,
                                dim, vocab, eps, stream)
    guard tok is Ok(t) else { return Err(Unsupported("lm head failed")) }
    out.push(t)
    if eos >= 0 && t == eos { break }
    if step == max_new - 1 { break }
    let e = embed_dev(kn.layer, emb_dev, sc.layer.embed_out, t, dim)
    guard e is Ok(_) else { return Err(Unsupported("embed failed")) }
    let r = layer_exec_dev(kn.layer, lw, st, sc.layer, sc.layer.embed_out,
                            sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                            head_dim, eps, stream)
    guard r is Ok(v) else { return Err(Unsupported("layer stack failed")) }
    last_hidden = v
    sc.pos = sc.pos + 1
  }
  Ok(out)
}
