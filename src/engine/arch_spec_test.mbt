///| P1-1 assertions: the architecture description and the tensor-name
///| resolution, checked against the real 0.8B GGUF.
///|
///| The point of this test is that the engine never hard-codes a model: the
///| layer kind, the tensor names and the alias candidates all come from the
///| file. If a layer's tensors fail to resolve, the engine must find out here
///| and not halfway through a generation.

test "P1-1: qwen08b ArchSpec describes the hybrid architecture" {
  if !@engine.qwen08b_gguf_present() {
    println("P1-1 SKIP: gguf not present at " + @engine.QWEN08B_GGUF)
    assert_eq(true, true)
    return
  }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x
    None => {
      println("P1-1 FAIL: gguf meta parse returned None")
      assert_eq("gguf meta parsed", "gguf meta parse failed")
      return
    }
  }
  let a = match @engine.arch_from_gguf(m) {
    Some(x) => x
    None => {
      println("P1-1 FAIL: arch_from_gguf returned None")
      assert_eq("arch spec built", "arch spec not built")
      return
    }
  }
  println("P1-1 ARCH: " + @engine.arch_summary(a))

  assert_eq(a.arch, "qwen35")
  assert_eq(@engine.arch_layer_count(a), 24)
  assert_eq(@engine.arch_full_attention_count(a), 6)
  assert_eq(@engine.arch_recurrent_count(a), 18)
  assert_eq(a.dim, 1024)
  assert_eq(a.ffn, 3584)
  assert_eq(a.n_heads, 8)
  assert_eq(a.n_kv_heads, 2)
  assert_eq(a.head_dim, 256)
  assert_eq(a.ctx, 262144)
  assert_eq(a.vocab, 248320)
  assert_eq(a.tied_embedding, true)
  assert_eq(a.rope_base > (9999999.0 : Float), true)
  assert_eq(a.rope_dim_count, 64)
  assert_eq(a.ssm.state_size, 128)
  assert_eq(a.ssm.conv_kernel, 4)
  assert_eq(a.ssm.group_count, 16)
  assert_eq(a.ssm.time_step_rank, 16)
  assert_eq(a.ssm.inner_size, 2048)

  // KV cache: only the 6 full-attention layers hold one.
  // 2 (K and V) * 2 kv heads * 256 head_dim * 2 bytes * 6 layers = 12288 B/token
  assert_eq(@engine.arch_kv_bytes_per_token(a), 12288)

  // The GGUF stores tensors in lexicographic layer order (0, 1, 10, 11, ...,
  // 19, 2, 20, ...), so the layer list must be sorted by id. Without this the
  // kind of layer 15 is the kind of layer 1 — a silent misconfiguration that
  // resolves the wrong tensors.
  assert_eq(a.layer_ids.length(), 24)
  for i in 1..<a.layer_ids.length() {
    assert_eq(a.layer_ids[i] > a.layer_ids[i - 1], true)
  }
  assert_eq(a.layer_ids[0], 0)
  assert_eq(a.layer_ids[23], 23)
  // layer 15 is a full-attention layer (every 4th from 3)
  match a.layers[15] {
    @engine.LayerKind::FullAttention => ()
    @engine.LayerKind::Recurrent => {
      println("P1-1 FAIL: layer 15 must be full-attention")
      assert_eq("layer 15 is full-attention", "layer 15 is recurrent")
    }
  }
  match a.layers[0] {
    @engine.LayerKind::Recurrent => ()
    @engine.LayerKind::FullAttention => {
      println("P1-1 FAIL: layer 0 must be recurrent")
      assert_eq("layer 0 is recurrent", "layer 0 is full-attention")
    }
  }
}

test "P1-1: every layer of qwen08b resolves its tensors by role" {
  if !@engine.qwen08b_gguf_present() {
    println("P1-1 SKIP: gguf not present at " + @engine.QWEN08B_GGUF)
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
  // every layer must resolve every tensor it needs
  for l in 0..<@engine.arch_layer_count(a) {
    let t = match @engine.resolve_layer_tensors(m, a, l) {
      Some(x) => x
      None => {
        println("P1-1 FAIL: layer " + l.to_string() + " did not resolve; missing roles: " + @engine.join_strings(@engine.layer_missing_roles(m, l), ", "))
        println("P1-1 RESOLVED: " + @engine.layer_role_report(m, l))
        assert_eq("layer " + l.to_string() + " resolved", "layer " + l.to_string() + " did not resolve")
        return
      }
    }
    assert_eq(t.layer, l)
    // the resolved name must exist in the file
    assert_eq(@engine.gguf_tensor(m, t.attn_norm) is Some(_), true)
    assert_eq(@engine.gguf_tensor(m, t.ffn_gate) is Some(_), true)
    assert_eq(@engine.gguf_tensor(m, t.ffn_up) is Some(_), true)
    assert_eq(@engine.gguf_tensor(m, t.ffn_down) is Some(_), true)
    assert_eq(@engine.gguf_tensor(m, t.post_attn_norm) is Some(_), true)
    match a.layers[l] {
      @engine.LayerKind::FullAttention => {
        assert_eq(@engine.gguf_tensor(m, t.attn_q) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.attn_k) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.attn_v) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.attn_output) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.attn_q_norm) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.attn_k_norm) is Some(_), true)
        // a full-attention layer has no SSM path
        assert_eq(t.ssm_out, "")
      }
      @engine.LayerKind::Recurrent => {
        assert_eq(@engine.gguf_tensor(m, t.attn_qkv_gate) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.ssm_out) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.ssm_conv1d) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.ssm_norm) is Some(_), true)
        assert_eq(@engine.gguf_tensor(m, t.ssm_dt_bias) is Some(_), true)
        // a recurrent layer has no KV-cache attention projections
        assert_eq(t.attn_q, "")
        assert_eq(t.attn_output, "")
      }
    }
  }
  // the global tensors resolve, and the embedding is the tied LM head
  let g = match @engine.resolve_global_tensors(m) {
    Some(x) => x
    None => {
      println("P1-1 FAIL: global tensors did not resolve")
      assert_eq("global tensors resolved", "global tensors did not resolve")
      return
    }
  }
  assert_eq(g.token_embd, "token_embd.weight")
  assert_eq(g.output_norm, "output_norm.weight")
  assert_eq(g.output, "")
}