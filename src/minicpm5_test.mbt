///| L44 MiniCPM5-MoE ModelSpec sidecar and CLI helper tests (pure CPU).

test "L44 MiniCPM5 spec sidecar: gated 160/16 MoE metadata" {
  let r = @src.read_spec_sidecar(
    "docs/evidence/moonkuda/weights/minicpm5-moe.gidx",
  )
  guard r is Some(Ok(spec)) else {
    assert_eq("spec sidecar parse", "failed")
    return
  }
  assert_eq(spec.arch_id, "minicpm5_moe")
  assert_eq(spec.common.dim, 2048)
  assert_eq(spec.common.ffn, 8192)
  assert_eq(spec.common.vocab, 130560)
  assert_eq(spec.common.layers, 28)
  assert_eq(spec.attention.n_heads, 32)
  assert_eq(spec.attention.n_kv, 2)
  assert_eq(spec.attention.head_dim, 128)
  assert_eq(spec.attention.attention_gate, true)
  assert_eq(spec.attention.qk_norm, false)
  assert_eq(spec.embedding.tied_lm_head, false)
  assert_eq(spec.embedding.has_lm_head_tensor, true)
  match spec.ffn {
    @engine.FfnSpec::Moe(m) => {
      assert_eq(m.expert_count, 160)
      assert_eq(m.expert_used, 16)
      assert_eq(m.expert_ffn, 512)
      assert_eq(m.router, "sigmoid")
      assert_eq(m.weights_norm, true)
      assert_eq(m.gating, 2)
      assert_eq(m.shared_expert, true)
      assert_eq(m.per_layer_ffn.length(), 0)
      assert_eq((m.scale - (3.66 : Float)).abs() < (0.0001 : Float), true)
    }
    _ => assert_eq("ffn kind", "moe")
  }
  assert_eq(@src.spec_forward_missing(spec).length(), 0)
}

test "L44 MiniCPM5 token id list parser" {
  assert_eq(@src.m5_parse_ids("608,4894 304"), [608, 4894, 304])
  assert_eq(@src.m5_parse_ids(""), [])
  assert_eq(@src.m5_parse_ids("0"), [0])
}

test "L44 MiniCPM5 DSpark draft GIDX metadata" {
  let s = @src.load_gguf_direct(
    "docs/evidence/moonkuda/weights/minicpm5-dspark.gidx",
  )
  guard s is Some(snap) else {
    assert_eq("draft gidx load", "failed")
    return
  }
  assert_eq(snap.arch, "dflash")
  assert_eq(snap.layers, 5)
  assert_eq(snap.dim, 2048)
  assert_eq(snap.n_heads, 32)
  assert_eq(snap.n_kv, 2)
  assert_eq(snap.head_dim, 128)
  assert_eq(snap.tensors.length(), 62)
  assert_eq(snap.eps, (0.000001 : Float))
  assert_eq(
    (snap.rope_freq_base - (5000000.0 : Float)).abs() < (1.0 : Float),
    true,
  )
}
