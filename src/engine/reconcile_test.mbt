///| P1-0 assertions: the facts the residency plan depends on.
///|
///| These are deliberately assertions, not prints. A wrong layer bound or a
///| wrong head_dim does not crash the engine — it silently produces wrong
///| numbers — so each is pinned here.

///| The GGUF lives outside the repository (it is an 800 MB model artifact), so
///| its absence is reported explicitly as a skip rather than a silent pass.
fn qwen08b_available() -> Bool {
  let pb = FixedArray::make(@engine.QWEN08B_GGUF.length(), (0 : Byte))
  for i in 0..<@engine.QWEN08B_GGUF.length() {
    pb[i] = @engine.QWEN08B_GGUF[i].to_byte()
  }
  @ffi.moonku_file_size(pb, @engine.QWEN08B_GGUF.length()) > 0L
}

test "P1-0 (2)(3): qwen08b gguf reconciles the layer inventory and head_dim" {
  if !qwen08b_available() {
    println("P1-0 SKIP: gguf not present at " + @engine.QWEN08B_GGUF)
    assert_eq(true, true)
    return
  }
  let r = match @engine.reconcile_qwen08b(@engine.QWEN08B_GGUF) {
    Some(x) => x
    None => {
      println("P1-0 FAIL: gguf meta parse returned None")
      assert_eq("gguf meta parsed", "gguf meta parse failed")
      return
    }
  }
  println("P1-0 RECONCILE: " + @engine.reconciled_summary(r))

  // (3) head_dim follows the GGUF's own attention.key_length / value_length
  assert_eq(r.key_length, 256)
  assert_eq(r.value_length, 256)
  assert_eq(@engine.reconciled_head_dim(r), 256)
  // the derived value that is WRONG for this architecture: embedding_length
  // / head_count gives 128, because the query projection is wider than the
  // head dimension. Pinned so nobody reintroduces the derivation.
  assert_eq(r.embedding_length / r.head_count, 128)
  assert_eq(r.embedding_length, 1024)
  assert_eq(r.head_count, 8)
  assert_eq(r.head_count_kv, 2)
  assert_eq(r.feed_forward_length, 3584)
  assert_eq(r.context_length, 262144)

  // (2) the layer inventory comes from the tensor index
  assert_eq(r.layers.length(), 24)
  assert_eq(r.attn_layers.length(), 24)
  assert_eq(r.ssm_layers.length(), 18)
  // the 6 pure-attention layers are every fourth layer from 3
  assert_eq(@engine.contains_int(r.ssm_layers, 3), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 7), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 11), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 15), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 19), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 23), false)
  assert_eq(@engine.contains_int(r.ssm_layers, 0), true)
  assert_eq(@engine.contains_int(r.ssm_layers, 22), true)

  // the declared block_count disagrees with the tensor inventory: the
  // inventory wins, and the gap is recorded rather than hidden
  assert_eq(r.declared_block_count, 25)
  assert_eq(r.declared_block_count - r.layers.length(), 1)
  // the metadata's own per-layer recurrent flags agree with the tensors for
  // every layer the file ships, which is what explains the 1-layer gap
  assert_eq(r.declared_recurrent.length(), 25)
  assert_eq(@engine.recurrent_flags_agree(r), true)

  // weight bytes: the 763.8 MiB figure the residency budget is sized against
  assert_eq(r.total_weight_bytes, 800881920)
}

test "P1-0 (1): device memory bandwidth W is measured on the real device" {
  // two transfer sizes: a mid-size one and one close to the 764 MiB the 0.8B
  // weight set occupies, so the residency budget can be sized on a realistic
  // transfer rather than a cache-resident one
  let sizes = [134217728L, 536870912L]
  for sz in sizes {
    match @engine.measure_bandwidth(sz, 20) {
      Err(e) => {
        println("P1-0 FAIL: bandwidth measurement unavailable: " + @engine.transport_error_string(e))
        assert_eq("device bandwidth measured", "bandwidth measurement unavailable: " + @engine.transport_error_string(e))
      }
      Ok(b) => {
        println("P1-0 BANDWIDTH: bytes=" + b.bytes.to_string() +
                " iters=" + b.iters.to_string() +
                " d2d=" + b.d2d_gbps.to_string() + " GB/s (" + b.d2d_ms.to_string() + " ms)" +
                " h2d_pinned=" + b.h2d_gbps.to_string() + " GB/s (" + b.h2d_ms.to_string() + " ms)")
        assert_eq(b.d2d_gbps > (1.0 : Float), true)
        assert_eq(b.h2d_gbps > (1.0 : Float), true)
        assert_eq(b.d2d_ms > (0.0 : Float), true)
        assert_eq(b.h2d_ms > (0.0 : Float), true)
      }
    }
  }
}