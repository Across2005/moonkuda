///| Tier 0 weight residency (P1-2).
///|
///| The 0.8B model's weights are 763.8 MiB of raw Q8_0 bytes. They are
///| uploaded to the device **as-is**: the fused Q8_0 GEMV kernel dequantizes
///| on the fly, so nothing is expanded to F32 and the device footprint
///| equals the file footprint.
///|
///| Upload path: file -> pinned staging -> device, one tensor at a time, on a
///| dedicated stream. The tensor payloads are read with a positioned read
///| (moonku_read_file_at) so the 800 MB file is never materialised on the host.

///| One resident tensor on the device.
pub struct ResidentTensor {
  ///| Tensor name in the GGUF.
  name : String
  ///| Device pointer.
  dev : UInt64
  ///| Byte length of the payload.
  bytes : Int
  ///| ggml type of the payload.
  ggml_type : Int
}

///| The resident weight set of one model.
pub struct ResidentWeights {
  ///| Per-tensor residency, in upload order.
  tensors : Array[ResidentTensor]
  ///| Total device bytes occupied.
  total_bytes : Int
  mut freed : Bool
}

///| Look up a resident tensor by name.
pub fn resident_get(w : ResidentWeights, name : String) -> ResidentTensor? {
  for t in w.tensors {
    if t.name == name { return Some(t) }
  }
  None
}

///| Read a tensor's raw bytes from the GGUF into a host buffer.
///| `out` must be at least `nbytes` long.
pub fn read_tensor_bytes(m : GgufMeta, t : GgufTensor, out : FixedArray[Byte]) -> Int {
  let n = tensor_bytes(t)
  if n <= 0 { return -1 }
  if out.length() < n { return -2 }
  let pb = gg_path_bytes(m.path)
  let off = tensor_file_offset(m, t)
  let got = @ffi.moonku_read_file_at(pb, m.path.length(), off, out, n)
  if got != n { return -3 }
  n
}

///| Upload one tensor to the device through pinned staging.
pub fn upload_tensor(m : GgufMeta, t : GgufTensor, stream : UInt64,
                      staging : UInt64, staging_bytes : Int) -> Result[ResidentTensor, TransportError] {
  let n = tensor_bytes(t)
  if n <= 0 { return Err(Unsupported("tensor " + t.name + " has no computable byte length")) }
  if n > staging_bytes { return Err(Unsupported("tensor " + t.name + " exceeds the staging buffer")) }
  let hostbuf = FixedArray::make(n, (0 : Byte))
  let rc = read_tensor_bytes(m, t, hostbuf)
  if rc != n { return Err(Unsupported("read of " + t.name + " failed: " + rc.to_string())) }
  let w = pinned_write(staging, hostbuf, n.to_int64())
  if w != 0 { return Err(Unsupported("pinned_write failed for " + t.name)) }
  let devout = FixedArray::make(1, 0UL)
  if dev_alloc(n.to_int64(), devout) != 0 { return Err(Unsupported("dev_alloc failed for " + t.name)) }
  let c = pinned_h2d_async(staging, devout[0], n.to_int64(), stream)
  if c != 0 {
    ignore(dev_free(devout[0]))
    return Err(Unsupported("H2D failed for " + t.name))
  }
  Ok({ name: t.name, dev: devout[0], bytes: n, ggml_type: t.ggml_type })
}

///| Upload every tensor of the model to the device.
///| `staging_bytes` sizes the pinned buffer used for the transfer.
pub fn upload_all(m : GgufMeta, names : Array[String], staging_bytes : Int)
                  -> Result[ResidentWeights, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let st = FixedArray::make(1, 0UL)
      let sres = stream_create(st)
      guard sres is Ok(stream) else { return Err(Unsupported("stream_create failed")) }
      let ho = FixedArray::make(1, 0UL)
      let hres = pinned_alloc(staging_bytes.to_int64(), 0U, ho)
      guard hres is Ok(staging) else {
        ignore(stream_destroy(stream))
        return Err(NoHostAlloc)
      }
      let tensors : Array[ResidentTensor] = []
      let mut total = 0
      for nm in names {
        match gguf_tensor(m, nm) {
          Some(t) => {
            match upload_tensor(m, t, stream, staging, staging_bytes) {
              Err(e) => {
                for rt in tensors {
                  ignore(dev_free(rt.dev))
                }
                ignore(pinned_release(staging))
                ignore(stream_destroy(stream))
                return Err(e)
              }
              Ok(rt) => {
                // The staging buffer is reused for the next tensor, so the copy
                // enqueued for this one must have completed before the next
                // pinned_write overwrites it. Without this, the payload of
                // every tensor is corrupted by its successor.
                ignore(stream_sync(stream))
                total = total + rt.bytes
                tensors.push(rt)
              }
            }
          }
          None => ()
        }
      }
      ignore(stream_sync(stream))
      ignore(pinned_release(staging))
      ignore(stream_destroy(stream))
      Ok({ tensors: tensors, total_bytes: total, freed: false })
    }
  }
}

///| Free every resident tensor.
pub fn free_resident(w : ResidentWeights) -> Unit {
  if w.freed { return }
  w.freed = true
  for t in w.tensors {
    ignore(dev_free(t.dev))
  }
}

///| The names of every tensor the engine needs, in upload order.
///| The token embedding comes first (it is also the LM head), then the
///| per-layer tensors, then the output norm.
pub fn resident_tensor_names(m : GgufMeta, a : ArchSpec) -> Array[String] {
  let names : Array[String] = []
  names.push("token_embd.weight")
  names.push("output_norm.weight")
  for pos in 0..<arch_layer_count(a) {
    match resolve_layer_tensors(m, a, pos) {
      Some(t) => {
        names.push(t.attn_norm)
        names.push(t.ffn_gate)
        names.push(t.ffn_up)
        names.push(t.ffn_down)
        names.push(t.post_attn_norm)
        if t.attn_q.length() > 0 {
          names.push(t.attn_q)
          names.push(t.attn_k)
          names.push(t.attn_v)
          names.push(t.attn_output)
          names.push(t.attn_q_norm)
          names.push(t.attn_k_norm)
        }
        if t.attn_qkv_gate.length() > 0 {
          names.push(t.attn_qkv_gate)
          names.push(t.ssm_a)
          names.push(t.ssm_beta_alpha)
          names.push(t.ssm_conv1d)
          names.push(t.ssm_dt_bias)
          names.push(t.ssm_norm)
          names.push(t.ssm_out)
        }
      }
      None => ()
    }
  }
  names
}