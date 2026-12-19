///| L42 schema validation tests kept in the main package (pure CPU), so the
///| engine test executable (GPU transport + hy layers) does not get longer.

///| Build a minimal valid ModelSpec for validation tests.
fn spec_unit_sample() -> @engine.ModelSpec {
  {
    schema_version: @engine.MODEL_SPEC_SCHEMA_VERSION,
    arch_id: "unit",
    tree_path: ["decoder", "uniform", "dense", "unit"],
    common: {
      dim: 32, ffn: 64, vocab: 128, layers: 2, declared_layers: 2,
      context: 0, eps: 0.00001,
    },
    schedule: @engine.ScheduleSpec::Uniform,
    attention: {
      kind: @engine.AttentionKind::Gqa,
      qkv_layout: @engine.QkvLayout::Separate,
      n_heads: 4,
      n_kv: 2,
      head_dim: 8,
      qk_norm: false,
      v_norm: false,
      attention_gate: false,
      causal: true,
      rope: {
        kind: @engine.RopeKind::FullNeoX,
        theta: 10000.0,
        dim_count: 8,
        sections: [],
      },
    },
    state: {
      kind: @engine.StateKind::KvOnly,
      ssm_state: 0,
      ssm_group: 0,
      ssm_dt_rank: 0,
      ssm_inner: 0,
      ssm_conv: 0,
      fused_qkv_gate: false,
    },
    ffn: @engine.FfnSpec::Dense({
      activation: @engine.FfnActivation::SiLU,
      gated: true,
      fused_gate_up: false,
    }),
    residual: @engine.ResidualSpec::Standard,
    embedding: {
      tied_lm_head: true,
      has_lm_head_tensor: false,
      has_ple: false,
      ple_dim: 0,
      ple_layer: -1,
      ple_ngram: 0,
      ple_heads_per_ngram: 0,
      ple_conv_kernel: 0,
    },
    extras: { rope_freqs: false, indexer_heads: 0, excluded_blocks: [] },
    tokenizer: "gpt2_bpe",
    tensor_roles: [
      { role: @engine.TensorRole::TokenEmbedding,
        pattern: "token_embd.weight", required: true },
      { role: @engine.TensorRole::OutputNorm,
        pattern: "output_norm.weight", required: true },
    ],
  }
}

test "L42 spec validate: accepts minimal sample and reports paths" {
  let spec = spec_unit_sample()
  assert_eq(@engine.validate_model_spec(spec).length(), 0)
  assert_eq(@engine.spec_tree_path(spec), "decoder/uniform/dense/unit")
  assert_eq(@engine.spec_logical_layers(spec), 2)
  let bad_heads = { ..spec, attention: { ..spec.attention, n_kv: 0 } }
  let errs = @engine.validate_model_spec(bad_heads)
  let mut found = false
  for e in errs {
    if e.path == "attention.n_kv" { found = true }
  }
  assert_eq(found, true)
}

test "L42 spec validate: catches hybrid/moe/loop invariants" {
  let spec = spec_unit_sample()
  let bad_loop = { ..spec,
    schedule: @engine.ScheduleSpec::Looped({
      physical_layers: 1,
      loops: 0,
      norm_per_loop: true,
    }),
  }
  let mut saw_phys = false
  let mut saw_loops = false
  for e in @engine.validate_model_spec(bad_loop) {
    if e.path == "schedule.physical_layers" { saw_phys = true }
    if e.path == "schedule.loops" { saw_loops = true }
  }
  assert_eq(saw_phys, true)
  assert_eq(saw_loops, true)
  let bad_moe = { ..spec,
    schedule: @engine.ScheduleSpec::Uniform,
    ffn: @engine.FfnSpec::Moe({
      activation: @engine.FfnActivation::SiLU,
      expert_count: 4,
      expert_used: 8,
      expert_ffn: 16,
      router: "softmax",
      weights_norm: false,
      gating: 0,
      scale: 1.0,
      shared_expert: false,
      per_layer_ffn: [],
    }),
  }
  let mut saw_used = false
  let mut saw_gate_inp = false
  for e in @engine.validate_model_spec(bad_moe) {
    if e.path == "ffn.expert_used" { saw_used = true }
    if e.path == "tensor_roles" && e.message.contains("FfnGateInp") {
      saw_gate_inp = true
    }
  }
  assert_eq(saw_used, true)
  assert_eq(saw_gate_inp, true)
}
