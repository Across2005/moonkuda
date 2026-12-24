///| Device-side LM head: final RMS-norm -> token-embedding GEMV (all
///| 248320 logits stay on the device) -> single-block device argmax ->
///| 4-byte token id as the only value returned to the host (P1-6).
///| The LM head is the tied token_embd.weight (Q8_0, ggml [K=1024,
///| M=248320], 270 MB, resident since P1-2); no output.weight exists.

///| Loaded kernel handles for the LM head path.
pub struct LmHeadKernels {
  rms : KernelHandle
  fq8 : KernelHandle
  a1 : KernelHandle
  a2 : KernelHandle
  a3 : KernelHandle
}

///| Load every LM-head kernel. Fails loudly on the first failure.
pub fn load_lmhead_kernels() -> Result[LmHeadKernels, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let rms = match load_kernel(PTX_RMSNORM_ROWS, "rmsnorm_rows") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: rmsnorm_rows"))
      }
      let fq8 = match load_fused_q8() {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: fused q8 gemv"))
      }
      let a1 = match load_kernel(PTX_ARGMAX_SCAN1, "argmax_scan1") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan1"))
      }
      let a2 = match load_kernel(PTX_ARGMAX_SCAN2, "argmax_scan2") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan2"))
      }
      let a3 = match load_kernel(PTX_ARGMAX_SCAN3, "argmax_scan3") {
        Ok(h) => h; Err(_) => return Err(Unsupported("load failed: argmax_scan3"))
      }
      Ok({ rms: rms, fq8: fq8, a1: a1, a2: a2, a3: a3 })
    }
  }
}

///| The LM-head weights of the model, resident on the device.
pub struct LmHeadWeightsDev {
  ///| token_embd.weight raw Q8_0 bytes (tied head).
  token_embd : UInt64
  ///| output_norm.weight F32 bytes.
  output_norm : UInt64
}

///| Build the LM-head weights from the residency table (P1-2 upload).
pub fn lmhead_from_resident(w : ResidentWeights) -> LmHeadWeightsDev? {
  let e = match resident_get(w, "token_embd.weight") {
    Some(t) => t.dev; None => return None
  }
  let n = match resident_get(w, "output_norm.weight") {
    Some(t) => t.dev; None => return None
  }
  Some(lmhead_weights_new(e, n))
}

///| Explicit constructor: external packages cannot build the struct literal.
pub fn lmhead_weights_new(token_embd : UInt64, output_norm : UInt64) -> LmHeadWeightsDev {
  { token_embd: token_embd, output_norm: output_norm }
}

///| Scratch buffers of the LM-head path.
pub struct LmHeadScratch {
  normed : UInt64
  logits : UInt64
  result : UInt64
  ///| Stage-1 value plane (one f32 per logit).
  v1 : UInt64
  ///| Stage-1 index plane (one u32 per logit).
  i1 : UInt64
  ///| Stage-2 value plane (one f32 per thread).
  v2 : UInt64
  ///| Stage-2 index plane (one u32 per thread).
  i2 : UInt64
  ///| All scratch allocated bytes.
  bytes : Int
}

///| Allocate the scratch buffers for the LM-head path (normed buffer sized
///| for the model's hidden dim; the legacy 1024-wide variant is kept below).
pub fn lmhead_scratch_alloc_dim(vocab : Int, dim : Int)
  -> Result[LmHeadScratch, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let mut bytes = 0
      let owned : Array[UInt64] = []
      let alloc = fn(n : Int) -> Result[UInt64, TransportError] {
        let out = FixedArray::make(1, 0UL)
        if dev_alloc((n.to_int64() * 4L), out) != 0 {
          for p in owned { ignore(dev_free(p)) }
          Err(Unsupported("lmhead scratch alloc failed"))
        } else {
          owned.push(out[0])
          bytes = bytes + n * 4
          Ok(out[0])
        }
      }
      let normed = match alloc(dim) { Ok(v) => v; Err(e) => return Err(e) }
      let logits = match alloc(vocab) { Ok(v) => v; Err(e) => return Err(e) }
      let result = match alloc(1) { Ok(v) => v; Err(e) => return Err(e) }
      let v1 = match alloc(vocab) { Ok(v) => v; Err(e) => return Err(e) }
      let i1 = match alloc(vocab) { Ok(v) => v; Err(e) => return Err(e) }
      let v2 = match alloc(1024) { Ok(v) => v; Err(e) => return Err(e) }
      let i2 = match alloc(1024) { Ok(v) => v; Err(e) => return Err(e) }
      Ok({ normed: normed, logits: logits, result: result, v1: v1, i1: i1, v2: v2, i2: i2, bytes: bytes })
    }
  }
}

///| Legacy wrapper: allocate a scratch with a 1024-wide normed buffer.
pub fn lmhead_scratch_alloc(vocab : Int) -> Result[LmHeadScratch, TransportError] {
  lmhead_scratch_alloc_dim(vocab, 1024)
}

///| Free the scratch buffers.
pub fn lmhead_scratch_free(s : LmHeadScratch) -> Unit {
  ignore(dev_free(s.normed)); ignore(dev_free(s.logits)); ignore(dev_free(s.result))
  ignore(dev_free(s.v1)); ignore(dev_free(s.i1)); ignore(dev_free(s.v2)); ignore(dev_free(s.i2))
}

///| Final norm + LM head GEMV + device argmax; returns the greedy token
///| id. `hidden_dev` holds the last-layer hidden state (dim F32) and is
///| left unmodified. The only host-visible value is the 4-byte token id.
pub fn lmhead_argmax_dev(kn : LmHeadKernels, w : LmHeadWeightsDev,
                           s : LmHeadScratch, hidden_dev : UInt64,
                           dim : Int, vocab : Int, eps : Float,
                           stream : UInt64) -> Result[Int, TransportError] {
  // 1. final rmsnorm (rows=1)
  let r1 = launch(kn.rms, [hidden_dev, w.output_norm, s.normed,
                             dim.to_uint64(), f32_param(eps)],
                    1U, 32U, stream)
  guard r1 is Ok(_) else { return Err(Unsupported("final norm failed")) }
  // 2. LM head gemv over the tied embedding: [dim, vocab] -> logits[vocab]
  let g1 = launch_fused_gemv(kn.fq8, w.token_embd, s.normed, s.logits,
                               vocab, dim, stream)
  guard g1 is Ok(_) else { return Err(Unsupported("lmhead gemv failed")) }
  // 3. three-stage global-memory argmax
  let nb = ((vocab + 255) / 256).reinterpret_as_uint()
  let s1 = launch(kn.a1, [s.logits, s.v1, s.i1, vocab.to_uint64()], nb, 256U, stream)
  guard s1 is Ok(_) else { return Err(Unsupported("argmax stage1 failed")) }
  let s2 = launch(kn.a2, [s.v1, s.i1, s.v2, s.i2, vocab.to_uint64()], 1U, 1024U, stream)
  guard s2 is Ok(_) else { return Err(Unsupported("argmax stage2 failed")) }
  let s3 = launch(kn.a3, [s.v2, s.i2, s.result, 1024UL], 1U, 1U, stream)
  guard s3 is Ok(_) else { return Err(Unsupported("argmax stage3 failed")) }
  let arc = stream_sync(stream)
  if arc != 0 { return Err(Unsupported("argmax sync failed rc=" + arc.to_string())) }
  // 4. the only host readback: the 4-byte token id
  let buf = FixedArray::make(4, (0 : Byte))
  if dev_read_bytes(s.result, buf, 4L) != 0 {
    return Err(Unsupported("token id readback failed"))
  }
  let id = (buf[0].to_int() & 0xFF) | ((buf[1].to_int() & 0xFF) << 8) |
    ((buf[2].to_int() & 0xFF) << 16) | ((buf[3].to_int() & 0xFF) << 24)
  Ok(id)
}
