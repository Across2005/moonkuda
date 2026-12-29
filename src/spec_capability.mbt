///| L42 Phase 4: spec-derived capability reports shared by catalog, workbench,
///| service and selfcheck. Decisions use ModelSpec feature enums only; no
///| architecture-name string branches live here.

pub(all) struct SpecCapability {
  ok : Bool
  tree_path : String
  capability : String
  missing_nodes : Array[String]
}

///| Feature nodes the current GIDX serving/generation path still lacks.
///| An empty list means the spec matches the supported feature combination.
pub fn spec_forward_missing(spec : @engine.ModelSpec) -> Array[String] {
  // Feature combinations backed by a dedicated GPU runner are served even
  // though the generic host decoder does not cover them.
  if runner_spec_is_gemma4_gpu(spec) || runner_spec_is_muse_gpu(spec) ||
     runner_spec_is_nanbeige_gpu(spec) || runner_spec_is_qwen4_gpu(spec) {
    return []
  }
  let missing : Array[String] = []
  match spec.schedule {
    @engine.ScheduleSpec::Uniform => ()
    @engine.ScheduleSpec::Hybrid(_) => missing.push("forward:schedule/hybrid")
    @engine.ScheduleSpec::Looped(_) => missing.push("forward:schedule/looped")
  }
  match spec.attention.kind {
    @engine.AttentionKind::Gqa => ()
    @engine.AttentionKind::GqaQsa => missing.push("forward:attention/gqa_qsa")
  }
  match spec.attention.qkv_layout {
    @engine.QkvLayout::Separate => ()
    @engine.QkvLayout::FusedQGate =>
      missing.push("forward:attention/qkv_layout/fused_q_gate")
    @engine.QkvLayout::FusedQkvGate =>
      missing.push("forward:attention/qkv_layout/fused_qkv_gate")
  }
  match spec.state.kind {
    @engine.StateKind::KvOnly => ()
    @engine.StateKind::Gdn => missing.push("forward:state/gdn")
    @engine.StateKind::DeltaSsm => missing.push("forward:state/delta_ssm")
  }
  match spec.ffn {
    @engine.FfnSpec::Dense(_) => missing.push("forward:ffn/dense")
    @engine.FfnSpec::Moe(m) =>
      if m.router != "sigmoid" {
        missing.push("forward:ffn/router=" + m.router)
      }
  }
  match spec.residual {
    @engine.ResidualSpec::Standard => ()
    @engine.ResidualSpec::HyperConnection(_) =>
      missing.push("forward:residual/hyper_connection")
  }
  if spec.embedding.has_ple {
    missing.push("forward:embedding/ple")
  }
  missing
}

///| Build a capability report from a snapshot using the ModelSpec resolver
///| (sidecar first, legacy resolver fallback).
pub fn spec_capability_from_snapshot(snap : LazySnapshot) -> SpecCapability {
  match build_model_spec(snap) {
    Ok(spec) => {
      let tree = @engine.spec_tree_path(spec)
      let missing = spec_forward_missing(spec)
      let forward = if missing.length() == 0 { "ready" } else { "pending" }
      let capability = "tree=" + tree +
        " tokenizer=" + spec.tokenizer +
        " layers=" + spec.common.layers.to_string() +
        " kv_slots=" + @engine.spec_kv_layers(spec).to_string() +
        " forward=" + forward
      { ok: true, tree_path: tree, capability, missing_nodes: missing }
    }
    Err(errs) => {
      let missing : Array[String] = []
      for e in errs {
        missing.push(e.path + ": " + e.message)
      }
      {
        ok: false,
        tree_path: "unknown",
        capability: "spec-error",
        missing_nodes: missing,
      }
    }
  }
}

///| Build a capability report by opening a snapshot/GIDX path through the
///| format-neutral WeightStore.
pub fn spec_capability_for_path(path : String) -> SpecCapability {
  match weight_store_new(path) {
    Some(store) => spec_capability_from_snapshot(store.snapshot())
    None => {
      ok: false,
      tree_path: "unknown",
      capability: "unloadable",
      missing_nodes: ["weights: load failed"],
    }
  }
}

test "L42 SpecCapability: tiny nanbeige is ready via the looped runner" {
  guard weight_store_new("tests/fixtures/nanbeige_tiny.bin") is Some(store) else {
    assert_eq("open weight store", "failed")
    return
  }
  let cap = spec_capability_from_snapshot(store.snapshot())
  assert_eq(cap.ok, true)
  assert_eq(cap.tree_path, "decoder/uniform/dense/looped/nanbeige")
  assert_true(cap.capability.contains("forward=ready"))
  assert_eq(cap.missing_nodes.length(), 0)
}
