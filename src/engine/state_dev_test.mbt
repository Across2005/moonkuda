///| P1-3 assertions: the device-side runtime state.
///|
///| The KV cache and the SSM state must live on the device: a host-resident
///| state would be re-uploaded per layer per token, which is exactly the
///| bottleneck the residency plan exists to remove.

test "P1-3: device state for the 0.8B has the right shape and size" {
  if !@engine.qwen08b_gguf_present() {
    println("P1-3 SKIP: gguf not present at " + @engine.QWEN08B_GGUF)
    assert_eq(true, true)
    return
  }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x
    None => {
      assert_eq("gguf meta parsed", "gguf meta parse failed")
      return
    }
  }
  let a = match @engine.arch_from_gguf(m) {
    Some(x) => x
    None => {
      assert_eq("arch spec built", "arch spec not built")
      return
    }
  }

  // dimensions, derived exactly as the host SSM does in src/ssm.mbt
  // conv_dim = 2*group_count*state_size + time_step_rank*state_size = 6144
  assert_eq(@engine.ssm_conv_dim(a), 6144)
  assert_eq(@engine.ssm_conv_len(a), 24576)
  assert_eq(@engine.ssm_delta_len(a), 262144)
  // kv stride = 2 (K,V) * kv_heads * head_dim = 2*2*256 = 1024 floats/token/layer
  assert_eq(@engine.kv_stride(a), 1024)

  let cap = 4096
  let s = match @engine.alloc_device_states(a, cap) {
    Ok(x) => x
    Err(e) => {
      println("P1-3 FAIL: device state allocation failed: " + @engine.transport_error_string(e))
      assert_eq("device state allocated", "allocation failed: " + @engine.transport_error_string(e))
      return
    }
  }
  println("P1-3 STATE: " + @engine.device_states_summary(s))

  // 6 attention layers get a KV cache, 18 recurrent layers get SSM state
  assert_eq(s.kv_dev.length(), 6)
  assert_eq(s.conv_dev.length(), 18)
  assert_eq(s.delta_dev.length(), 18)
  assert_eq(s.kv_capacity, cap)
  assert_eq(s.kv_stride, 1024)
  assert_eq(s.conv_len, 24576)
  assert_eq(s.delta_len, 262144)

  // the KV layer ids are the 6 full-attention layers
  assert_eq(@engine.contains_int(s.kv_layers, 3), true)
  assert_eq(@engine.contains_int(s.kv_layers, 23), true)
  assert_eq(@engine.contains_int(s.kv_layers, 0), false)

  // total bytes: 6 * 1024 * 4096 * 4 (kv) + 18 * 24576 * 4 (conv) + 18 * 262144 * 4 (delta)
  assert_eq(@engine.device_states_bytes(s), 100663296 + 1769472 + 18874368)

  // the buffers are usable: write a pattern into one KV slot and read it back
  let kv = s.kv_dev[0]
  let payload = FixedArray::make(1024, (0 : Byte))
  for i in 0..<1024 { payload[i] = ((i * 31 + 7) % 251).to_byte() }
  assert_eq(@engine.dev_write_bytes(kv, payload, 1024L), 0)
  let back = FixedArray::make(1024, (0 : Byte))
  assert_eq(@engine.dev_read_bytes(kv, back, 1024L), 0)
  let mut diff = 0
  for i in 0..<1024 {
    if payload[i] != back[i] { diff = diff + 1 }
  }
  println("P1-3 KVSLOT: mismatches=" + diff.to_string())
  assert_eq(diff, 0)

  @engine.free_device_states(s)
}