///| L42 Phase 3: execution policy and plan shell.
///|
///| `ExecPolicy` captures target/residency/prefetch/kernel switches that used
///| to be read directly from environment variables inside the qwen4 forward.
///| `ExecutionPlan` is a pure data projection of ModelSpec + ExecPolicy into
///| per-layer and state-layout slots. Existing kernels stay unchanged; Phase 3
///| wires the policy into the existing fast paths as a compatibility shell.

pub(all) enum ExecTarget {
  CpuHost
  Sim
  GpuPtx
}

pub(all) enum ResidencyPolicy {
  StreamLayer
  Tiered
  Resident
}

pub(all) enum OpImpl {
  Host
  Sim
  GpuPtx
}

pub(all) struct ExecPolicy {
  target : ExecTarget
  residency : ResidencyPolicy
  batch : Bool
  aux : Bool
  prefetch : Bool
  tier0 : Bool
  delta_gpu : Bool
  vocab_chunk : Int
}

pub(all) struct LayerPlan {
  slot : Int
  physical_layer : Int
  loop_idx : Int
  kind : @engine.LayerKind
  op : OpImpl
}

pub(all) struct StateLayout {
  kv_slots : Int
  recurrent_slots : Int
  loops : Int
  delta_gpu : Bool
}

pub(all) struct ExecutionPlan {
  spec : @engine.ModelSpec
  policy : ExecPolicy
  layers : Array[LayerPlan]
  state_layout : StateLayout
}

fn exec_target_name(target : ExecTarget) -> String {
  match target {
    ExecTarget::CpuHost => "cpu_host"
    ExecTarget::Sim => "sim"
    ExecTarget::GpuPtx => "gpu_ptx"
  }
}

fn exec_residency_name(residency : ResidencyPolicy) -> String {
  match residency {
    ResidencyPolicy::StreamLayer => "stream_layer"
    ResidencyPolicy::Tiered => "tiered"
    ResidencyPolicy::Resident => "resident"
  }
}

fn exec_op_name(op : OpImpl) -> String {
  match op {
    OpImpl::Host => "host"
    OpImpl::Sim => "sim"
    OpImpl::GpuPtx => "gpu_ptx"
  }
}

fn exec_bool_name(v : Bool) -> String {
  if v { "true" } else { "false" }
}

///| Map an env-style switch string to a policy flag. Absent keeps the
///| historical default; "0" disables; any other value enables.
fn exec_flag(v : String?, default : Bool) -> Bool {
  match v {
    None => default
    Some("0") => false
    Some(_) => true
  }
}

///| Build a policy from explicit switch values (env strings or None). The
///| qwen4 fast-path defaults stay enabled: batch/aux/prefetch/tier0/delta_gpu.
pub fn exec_policy_from_vars(
  batch_var : String?,
  aux_var : String?,
  prefetch_var : String?,
  tier0_var : String?,
  delta_gpu_var : String?,
) -> ExecPolicy {
  let batch_on = exec_flag(batch_var, true)
  let aux_on = exec_flag(aux_var, true)
  let prefetch_on = exec_flag(prefetch_var, true)
  let tier0_on = exec_flag(tier0_var, true)
  let delta_on = exec_flag(delta_gpu_var, true)
  let residency = if tier0_on {
    ResidencyPolicy::Tiered
  } else {
    ResidencyPolicy::StreamLayer
  }
  {
    target: ExecTarget::GpuPtx,
    residency,
    batch: batch_on,
    aux: aux_on,
    prefetch: prefetch_on,
    tier0: tier0_on,
    delta_gpu: delta_on,
    vocab_chunk: 8192,
  }
}

///| Read the existing qwen4 env switches into an ExecPolicy.
pub fn exec_policy_from_env() -> ExecPolicy {
  exec_policy_from_vars(
    @env.get_env_var("MOONKUDA_Q4_BATCH"),
    @env.get_env_var("MOONKUDA_Q4_AUX"),
    @env.get_env_var("MOONKUDA_Q4_PREFETCH"),
    @env.get_env_var("MOONKUDA_Q4_TIER0"),
    @env.get_env_var("MOONKUDA_Q4_DELTA_GPU"),
  )
}

///| Host-only policy for the CPU forward harnesses (hy_v3 / gemma4 / dense).
pub fn exec_policy_host() -> ExecPolicy {
  {
    target: ExecTarget::CpuHost,
    residency: ResidencyPolicy::StreamLayer,
    batch: false,
    aux: false,
    prefetch: false,
    tier0: false,
    delta_gpu: false,
    vocab_chunk: 8192,
  }
}

pub fn exec_policy_summary(policy : ExecPolicy) -> String {
  "target=" + exec_target_name(policy.target) +
  " residency=" + exec_residency_name(policy.residency) +
  " batch=" + exec_bool_name(policy.batch) +
  " aux=" + exec_bool_name(policy.aux) +
  " prefetch=" + exec_bool_name(policy.prefetch) +
  " tier0=" + exec_bool_name(policy.tier0) +
  " delta_gpu=" + exec_bool_name(policy.delta_gpu) +
  " vocab_chunk=" + policy.vocab_chunk.to_string()
}

///| Build a declarative execution plan from a validated ModelSpec and policy.
///| Pure data: no device allocation or kernel selection happens here.
pub fn execution_plan_build(spec : @engine.ModelSpec, policy : ExecPolicy) -> ExecutionPlan {
  let op = match policy.target {
    ExecTarget::CpuHost => OpImpl::Host
    ExecTarget::Sim => OpImpl::Sim
    ExecTarget::GpuPtx => OpImpl::GpuPtx
  }
  let layers : Array[LayerPlan] = []
  match spec.schedule {
    @engine.ScheduleSpec::Uniform => {
      for i in 0..<spec.common.layers {
        layers.push({
          slot: i,
          physical_layer: i,
          loop_idx: 0,
          kind: @engine.LayerKind::FullAttention,
          op,
        })
      }
    }
    @engine.ScheduleSpec::Hybrid(h) => {
      for i in 0..<spec.common.layers {
        let kind = if i < h.layer_kinds.length() {
          h.layer_kinds[i]
        } else {
          @engine.LayerKind::FullAttention
        }
        layers.push({
          slot: i,
          physical_layer: i,
          loop_idx: 0,
          kind,
          op,
        })
      }
    }
    @engine.ScheduleSpec::Looped(l) => {
      let mut slot = 0
      for lp in 0..<l.loops {
        for i in 0..<l.physical_layers {
          layers.push({
            slot,
            physical_layer: i,
            loop_idx: lp,
            kind: @engine.LayerKind::FullAttention,
            op,
          })
          slot += 1
        }
      }
    }
  }
  let logical = @engine.spec_logical_layers(spec)
  let kv_slots = @engine.spec_kv_layers(spec)
  let recurrent_slots = if logical >= kv_slots { logical - kv_slots } else { 0 }
  let loops = match spec.schedule {
    @engine.ScheduleSpec::Looped(l) => l.loops
    _ => 1
  }
  let delta_gpu = match spec.state.kind {
    @engine.StateKind::DeltaSsm => policy.delta_gpu
    _ => false
  }
  let state_layout = {
    kv_slots,
    recurrent_slots,
    loops,
    delta_gpu,
  }
  { spec, policy, layers, state_layout }
}

pub fn execution_plan_summary(plan : ExecutionPlan) -> String {
  "PLAN: arch=" + plan.spec.arch_id +
  " tree=" + @engine.spec_tree_path(plan.spec) +
  " layers=" + plan.layers.length().to_string() +
  " kv_slots=" + plan.state_layout.kv_slots.to_string() +
  " recurrent_slots=" + plan.state_layout.recurrent_slots.to_string() +
  " loops=" + plan.state_layout.loops.to_string() +
  " state_delta_gpu=" + exec_bool_name(plan.state_layout.delta_gpu) +
  " ops=" + exec_op_name(plan.layers[0].op) +
  " " + exec_policy_summary(plan.policy)
}

///| Build and print the plan for a snapshot; returns false only when the
///| ModelSpec cannot be built. Used by the per-arch CLI harnesses.
fn exec_plan_print_for_snapshot(snap : LazySnapshot, policy : ExecPolicy) -> Bool {
  match build_model_spec(snap) {
    Ok(spec) => {
      let plan = execution_plan_build(spec, policy)
      println(execution_plan_summary(plan))
      true
    }
    Err(errs) => {
      for e in errs { println("PLAN ERR " + e.path + ": " + e.message) }
      println("PLAN: FAIL")
      false
    }
  }
}

test "L42 ExecPolicy: env switches map to policy fields" {
  let defaults = exec_policy_from_vars(None, None, None, None, None)
  assert_eq(exec_target_name(defaults.target), "gpu_ptx")
  assert_eq(exec_residency_name(defaults.residency), "tiered")
  assert_eq(defaults.batch, true)
  assert_eq(defaults.aux, true)
  assert_eq(defaults.prefetch, true)
  assert_eq(defaults.tier0, true)
  assert_eq(defaults.delta_gpu, true)
  assert_eq(defaults.vocab_chunk, 8192)

  let off = exec_policy_from_vars(Some("0"), Some("0"), Some("0"),
                                  Some("0"), Some("0"))
  assert_eq(exec_residency_name(off.residency), "stream_layer")
  assert_eq(off.batch, false)
  assert_eq(off.aux, false)
  assert_eq(off.prefetch, false)
  assert_eq(off.tier0, false)
  assert_eq(off.delta_gpu, false)

  let mixed = exec_policy_from_vars(Some("1"), None, Some("0"),
                                    None, Some("0"))
  assert_eq(mixed.batch, true)
  assert_eq(mixed.aux, true)
  assert_eq(mixed.prefetch, false)
  assert_eq(mixed.tier0, true)
  assert_eq(mixed.delta_gpu, false)

  let host = exec_policy_host()
  assert_eq(exec_target_name(host.target), "cpu_host")
  assert_eq(exec_residency_name(host.residency), "stream_layer")
  assert_eq(host.batch, false)
  assert_eq(host.prefetch, false)
}

test "L42 ExecutionPlan: tiny nanbeige plan expands looped slots" {
  guard weight_store_new("tests/fixtures/nanbeige_tiny.bin") is Some(store) else {
    assert_eq("open weight store", "failed")
    return
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      assert_eq("build spec", "failed")
      return
    }
  }
  let plan = execution_plan_build(spec, exec_policy_host())
  assert_eq(plan.layers.length(), 4)
  assert_eq(plan.state_layout.kv_slots, 4)
  assert_eq(plan.state_layout.recurrent_slots, 0)
  assert_eq(plan.state_layout.loops, 2)
  assert_eq(plan.state_layout.delta_gpu, false)
  assert_eq(plan.layers[0].slot, 0)
  assert_eq(plan.layers[0].physical_layer, 0)
  assert_eq(plan.layers[0].loop_idx, 0)
  assert_eq(plan.layers[2].slot, 2)
  assert_eq(plan.layers[2].physical_layer, 0)
  assert_eq(plan.layers[2].loop_idx, 1)
  let summary = execution_plan_summary(plan)
  assert_true(summary.contains("PLAN: arch=nanbeige"))
  assert_true(summary.contains("tree=decoder/uniform/dense/looped/nanbeige"))
  assert_true(summary.contains("layers=4"))
  assert_true(summary.contains("target=cpu_host"))
  assert_true(summary.contains("ops=host"))
}
