///| Device-side runtime state (P1-3).
///|
///| Two kinds of state outlive a single token and therefore must live on
///| the device, not on the host:
///|  * the KV cache of the full-attention layers (6 of 24), and
///|  * the SSM state of the recurrent layers (18 of 24): a convolution ring
///|    plus the gated-delta-rule matrix.
///|
///| The SSM dimensions come from the GGUF and match the host implementation
///| in src/ssm.mbt exactly:
///|    conv_dim  = 2*group_count*state_size + time_step_rank*state_size
///|    conv ring = conv_kernel * conv_dim
///|    delta     = value_heads * state_size * state_size
///| For qwen35: conv_dim 6144, conv ring 24576 floats, delta 262144 floats
///| per recurrent layer — 1.15 MB, 20.6 MB for all 18 recurrent layers.

///| The device state of one model.
pub struct DeviceStates {
  ///| KV cache buffer per full-attention layer (layer index into the list).
  kv_dev : Array[UInt64]
  ///| The layer id each KV buffer belongs to.
  kv_layers : Array[Int]
  ///| Floats per token per KV layer (K and V together).
  kv_stride : Int
  ///| Maximum tokens the KV cache holds.
  kv_capacity : Int
  ///| Convolution ring buffer per recurrent layer.
  conv_dev : Array[UInt64]
  ///| The layer id each conv buffer belongs to.
  conv_layers : Array[Int]
  ///| Floats per conv ring.
  conv_len : Int
  ///| Delta-rule state buffer per recurrent layer.
  delta_dev : Array[UInt64]
  ///| The layer id each delta buffer belongs to.
  delta_layers : Array[Int]
  ///| Floats per delta state.
  delta_len : Int
}

///| Convolution width of the SSM path, from the GGUF parameters.
pub fn ssm_conv_dim(a : ArchSpec) -> Int {
  2 * a.ssm.group_count * a.ssm.state_size + a.ssm.time_step_rank * a.ssm.state_size
}

///| Floats in one convolution ring.
pub fn ssm_conv_len(a : ArchSpec) -> Int {
  a.ssm.conv_kernel * ssm_conv_dim(a)
}

///| Floats in one delta-rule state.
pub fn ssm_delta_len(a : ArchSpec) -> Int {
  a.ssm.time_step_rank * a.ssm.state_size * a.ssm.state_size
}

///| Floats of KV cache per token, per attention layer (K and V together).
pub fn kv_stride(a : ArchSpec) -> Int {
  2 * a.n_kv_heads * a.head_dim
}

///| Allocate the device state for a model.
///| `max_tokens` is the sequence length the KV cache must hold.
pub fn alloc_device_states(a : ArchSpec, max_tokens : Int)
                            -> Result[DeviceStates, TransportError] {
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let kv_dev : Array[UInt64] = []
      let kv_layers : Array[Int] = []
      let conv_dev : Array[UInt64] = []
      let conv_layers : Array[Int] = []
      let delta_dev : Array[UInt64] = []
      let delta_layers : Array[Int] = []
      if max_tokens <= 0 {
        return Err(Unsupported("max_tokens must be positive"))
      }
      if a.layers.length() != a.layer_ids.length() {
        return Err(Unsupported("arch layer list length mismatch"))
      }
      let cleanup = fn() {
        for d in kv_dev { ignore(dev_free(d)) }
        for d in conv_dev { ignore(dev_free(d)) }
        for d in delta_dev { ignore(dev_free(d)) }
      }
      let stride = kv_stride(a)
      for pos in 0..<arch_layer_count(a) {
        let lid = a.layer_ids[pos]
        match a.layers[pos] {
          FullAttention => {
            let out = FixedArray::make(1, 0UL)
            let bytes = stride.to_int64() * max_tokens.to_int64() * 4L
            if dev_alloc(bytes, out) != 0 {
              cleanup()
              return Err(Unsupported("kv cache allocation failed for layer " + lid.to_string()))
            }
            kv_dev.push(out[0])
            kv_layers.push(lid)
          }
          Recurrent => {
            let oc = FixedArray::make(1, 0UL)
            let cb = ssm_conv_len(a).to_int64() * 4L
            if dev_alloc(cb, oc) != 0 {
              cleanup()
              return Err(Unsupported("conv state allocation failed for layer " + lid.to_string()))
            }
            conv_dev.push(oc[0])
            conv_layers.push(lid)
            let od = FixedArray::make(1, 0UL)
            let db = ssm_delta_len(a).to_int64() * 4L
            if dev_alloc(db, od) != 0 {
              cleanup()
              return Err(Unsupported("delta state allocation failed for layer " + lid.to_string()))
            }
            delta_dev.push(od[0])
            delta_layers.push(lid)
          }
        }
      }
      Ok({
        kv_dev: kv_dev,
        kv_layers: kv_layers,
        kv_stride: stride,
        kv_capacity: max_tokens,
        conv_dev: conv_dev,
        conv_layers: conv_layers,
        conv_len: ssm_conv_len(a),
        delta_dev: delta_dev,
        delta_layers: delta_layers,
        delta_len: ssm_delta_len(a),
      })
    }
  }
}

///| Free the device state.
pub fn free_device_states(s : DeviceStates) -> Unit {
  for d in s.kv_dev { ignore(dev_free(d)) }
  for d in s.conv_dev { ignore(dev_free(d)) }
  for d in s.delta_dev { ignore(dev_free(d)) }
}

///| Device bytes the state occupies.
pub fn device_states_bytes(s : DeviceStates) -> Int {
  let n = s.kv_dev.length() * s.kv_stride * s.kv_capacity * 4 +
    s.conv_dev.length() * s.conv_len * 4 +
    s.delta_dev.length() * s.delta_len * 4
  n
}

///| A readable summary of the device state.
pub fn device_states_summary(s : DeviceStates) -> String {
  "kv_layers=" + s.kv_dev.length().to_string() +
  " (stride=" + s.kv_stride.to_string() + " f32/token, capacity=" + s.kv_capacity.to_string() + ")" +
  " conv_layers=" + s.conv_dev.length().to_string() +
  " (ring=" + s.conv_len.to_string() + " f32)" +
  " delta_layers=" + s.delta_dev.length().to_string() +
  " (state=" + s.delta_len.to_string() + " f32)" +
  " total_bytes=" + device_states_bytes(s).to_string()
}