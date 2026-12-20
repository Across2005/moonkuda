///| L42 Phase 0: build a declarative @engine.ModelSpec from an existing
///| LazySnapshot (MKW1 snapshot or GIDX direct index). This is a read-only
///| legacy resolver: it does not change any forward path. Phase 1 moves the
///| per-arch constants into converter-emitted spec metadata.

fn spec_tensor_exists(snap : LazySnapshot, name : String) -> Bool {
  lazy_tensor_meta(snap, name) is Some(_)
}

fn spec_any_tensor_suffix(snap : LazySnapshot, suffix : String) -> Bool {
  let tail = "." + suffix
  for t in snap.tensors {
    if t.name.has_suffix(tail) { return true }
  }
  false
}

fn spec_block_layers(snap : LazySnapshot) -> Int {
  let mut max_id = -1
  for t in snap.tensors {
    if t.name.has_prefix("blk.") {
      let mut i = 4
      let mut v = 0
      let mut any = false
      while i < t.name.length() {
        let c = t.name[i].to_int()
        if c >= 48 && c <= 57 {
          any = true
          v = v * 10 + (c - 48)
          i += 1
        } else {
          break
        }
      }
      if any && v > max_id { max_id = v }
    }
  }
  if max_id >= 0 { max_id + 1 } else { snap.layers }
}

fn spec_has_nextn_at(snap : LazySnapshot, layer : Int) -> Bool {
  let prefix = "blk." + layer.to_string() + "."
  for t in snap.tensors {
    if t.name.has_prefix(prefix) && t.name.contains("nextn") { return true }
  }
  false
}

fn spec_detect_arch(snap : LazySnapshot) -> String {
  if snap.arch == "qwen4exp" || snap.arch == "hy_v3" || snap.arch == "qwen35" ||
    snap.arch == "gemma4" || snap.arch == "nanbeige" {
    return snap.arch
  }
  let k = snap.model_key
  if k == "qwen08b" || k == "qwen2b" || k.has_prefix("sage15") ||
    k.has_prefix("qwen3") {
    return "qwen35"
  }
  if k.has_prefix("nanbeige") {
    return "nanbeige"
  }
  if k.has_prefix("gemma4") {
    return "gemma4"
  }
  if k.has_prefix("qwen4exp") {
    return "qwen4exp"
  }
  if k.has_prefix("hy_v3") {
    return "hy_v3"
  }
  // Structural legacy fallback.
  if spec_tensor_exists(snap, "blk.0.hc_attn_norm.weight") {
    return "qwen4exp"
  }
  if spec_tensor_exists(snap, "blk.1.exp_probs_b") {
    return "hy_v3"
  }
  if spec_tensor_exists(snap, "rope_freqs.weight") {
    return "gemma4"
  }
  if spec_any_tensor_suffix(snap, "ssm_conv1d.weight") {
    return "qwen35"
  }
  ""
}

fn spec_role_add(roles : Array[@engine.RoleBinding], role : @engine.TensorRole,
                 pattern : String, required : Bool) -> Unit {
  roles.push({ role, pattern, required })
}

fn spec_layer_pattern(suffix : String) -> String {
  "blk.*." + suffix
}

fn spec_build_roles(snap : LazySnapshot, arch : String,
                    state : @engine.StateSpec, ffn : @engine.FfnSpec,
                    residual : @engine.ResidualSpec, emb : @engine.EmbeddingSpec,
                    extras : @engine.ExtrasSpec, qkv : @engine.QkvLayout) -> Array[@engine.RoleBinding] {
  let roles : Array[@engine.RoleBinding] = []
  spec_role_add(roles, @engine.TokenEmbedding, "token_embd.weight", true)
  let output_norm_pattern = if spec_tensor_exists(snap, "output_hc_norm.weight") {
    "output_hc_norm.weight"
  } else {
    "output_norm.weight"
  }
  spec_role_add(roles, @engine.OutputNorm, output_norm_pattern, true)
  if emb.has_lm_head_tensor {
    let lm_name = if spec_tensor_exists(snap, "lm_head.weight") {
      "lm_head.weight"
    } else {
      "output.weight"
    }
    spec_role_add(roles, @engine.LmHead, lm_name, true)
  }
  if extras.rope_freqs {
    spec_role_add(roles, @engine.RopeFreqs, "rope_freqs.weight", true)
  }
  // Common attention / dense FFN roles. HyperConnection architectures apply
  // their pre-attention norm through hc_attn_norm (own role) instead of a
  // standalone attn_norm tensor.
  let has_hc = match residual {
    @engine.ResidualSpec::HyperConnection(_) => true
    _ => false
  }
  if !has_hc {
    spec_role_add(roles, @engine.AttnNorm, spec_layer_pattern("attn_norm.weight"), true)
  }
  if arch != "qwen35" && arch != "qwen4exp" {
    spec_role_add(roles, @engine.AttnQ, spec_layer_pattern("attn_q.weight"), true)
    spec_role_add(roles, @engine.AttnK, spec_layer_pattern("attn_k.weight"), true)
    spec_role_add(roles, @engine.AttnV, spec_layer_pattern("attn_v.weight"), true)
    spec_role_add(roles, @engine.AttnOutput, spec_layer_pattern("attn_output.weight"), true)
  } else if arch == "qwen35" {
    spec_role_add(roles, @engine.AttnQ, spec_layer_pattern("attn_q.weight"), true)
    spec_role_add(roles, @engine.AttnK, spec_layer_pattern("attn_k.weight"), true)
    spec_role_add(roles, @engine.AttnV, spec_layer_pattern("attn_v.weight"), true)
    spec_role_add(roles, @engine.AttnOutput, spec_layer_pattern("attn_output.weight"), true)
    if spec_any_tensor_suffix(snap, "attn_q_norm.weight") {
      spec_role_add(roles, @engine.AttnQNorm, spec_layer_pattern("attn_q_norm.weight"), true)
      spec_role_add(roles, @engine.AttnKNorm, spec_layer_pattern("attn_k_norm.weight"), true)
    }
  } else {
    // qwen4exp has both attention layers and recurrent layers.
    spec_role_add(roles, @engine.AttnQ, spec_layer_pattern("attn_q.weight"), false)
    spec_role_add(roles, @engine.AttnK, spec_layer_pattern("attn_k.weight"), false)
    spec_role_add(roles, @engine.AttnV, spec_layer_pattern("attn_v.weight"), false)
    spec_role_add(roles, @engine.AttnOutput, spec_layer_pattern("attn_output.weight"), false)
  }
  if arch == "gemma4" {
    spec_role_add(roles, @engine.AttnQNorm, spec_layer_pattern("attn_q_norm.weight"), true)
    spec_role_add(roles, @engine.AttnKNorm, spec_layer_pattern("attn_k_norm.weight"), true)
    spec_role_add(roles, @engine.FfnNorm, spec_layer_pattern("ffn_norm.weight"), true)
    spec_role_add(roles, @engine.FfnPostNorm, spec_layer_pattern("ffn_post_norm.weight"), false)
  }
  if spec_any_tensor_suffix(snap, "post_attention_norm.weight") {
    spec_role_add(roles, @engine.PostAttnNorm,
      spec_layer_pattern("post_attention_norm.weight"), true)
  }
  match ffn {
    @engine.FfnSpec::Moe(_) => {
      spec_role_add(roles, @engine.FfnGateInp,
        spec_layer_pattern("ffn_gate_inp.weight"), true)
      if spec_any_tensor_suffix(snap, "ffn_gate_inp_shexp.weight") {
        spec_role_add(roles, @engine.FfnGateInpShexp,
          spec_layer_pattern("ffn_gate_inp_shexp.weight"), false)
      }
      if spec_any_tensor_suffix(snap, "ffn_gate_up_exps.weight") {
        // Fused gate+up expert projection (gemma4).
        spec_role_add(roles, @engine.FfnGateExps,
          spec_layer_pattern("ffn_gate_up_exps.weight"), true)
      } else {
        spec_role_add(roles, @engine.FfnGateExps,
          spec_layer_pattern("ffn_gate_exps.weight"), true)
        spec_role_add(roles, @engine.FfnUpExps,
          spec_layer_pattern("ffn_up_exps.weight"), true)
      }
      spec_role_add(roles, @engine.FfnDownExps,
        spec_layer_pattern("ffn_down_exps.weight"), true)
      if spec_any_tensor_suffix(snap, "ffn_gate_shexp.weight") {
        spec_role_add(roles, @engine.FfnGateShexp,
          spec_layer_pattern("ffn_gate_shexp.weight"), false)
        spec_role_add(roles, @engine.FfnUpShexp,
          spec_layer_pattern("ffn_up_shexp.weight"), false)
        spec_role_add(roles, @engine.FfnDownShexp,
          spec_layer_pattern("ffn_down_shexp.weight"), false)
      }
      if spec_any_tensor_suffix(snap, "ffn_gate.weight") &&
        spec_any_tensor_suffix(snap, "ffn_down.weight") {
        // Dense shared expert tensors (gemma4 uses ffn_gate/up/down for shared).
        spec_role_add(roles, @engine.FfnGate,
          spec_layer_pattern("ffn_gate.weight"), false)
        spec_role_add(roles, @engine.FfnUp,
          spec_layer_pattern("ffn_up.weight"), false)
        spec_role_add(roles, @engine.FfnDown,
          spec_layer_pattern("ffn_down.weight"), false)
      }
      if arch == "hy_v3" {
        spec_role_add(roles, @engine.FfnExpProbsB,
          spec_layer_pattern("exp_probs_b"), true)
      }
    }
    @engine.FfnSpec::Dense(_) => {
      if spec_any_tensor_suffix(snap, "ffn_norm.weight") {
        spec_role_add(roles, @engine.FfnNorm, spec_layer_pattern("ffn_norm.weight"), true)
      }
      if spec_any_tensor_suffix(snap, "ffn_gate_up.weight") {
        spec_role_add(roles, @engine.FfnGate, spec_layer_pattern("ffn_gate_up.weight"), true)
      } else {
        spec_role_add(roles, @engine.FfnGate, spec_layer_pattern("ffn_gate.weight"), true)
        spec_role_add(roles, @engine.FfnUp, spec_layer_pattern("ffn_up.weight"), true)
      }
      spec_role_add(roles, @engine.FfnDown, spec_layer_pattern("ffn_down.weight"), true)
    }
  }
  match state.kind {
    @engine.StateKind::Gdn | @engine.StateKind::DeltaSsm => {
      if state.fused_qkv_gate {
        spec_role_add(roles, @engine.AttnQkvGate,
          spec_layer_pattern("attn_qkv_gate.weight"), true)
      } else {
        spec_role_add(roles, @engine.AttnQkv,
          spec_layer_pattern("attn_qkv.weight"), true)
        spec_role_add(roles, @engine.AttnGate,
          spec_layer_pattern("attn_gate.weight"), true)
      }
      spec_role_add(roles, @engine.SsmA, spec_layer_pattern("ssm_a"), true)
      if spec_any_tensor_suffix(snap, "ssm_beta_alpha.weight") {
        spec_role_add(roles, @engine.SsmBetaAlpha,
          spec_layer_pattern("ssm_beta_alpha.weight"), true)
      } else {
        spec_role_add(roles, @engine.SsmBeta,
          spec_layer_pattern("ssm_beta.weight"), true)
        spec_role_add(roles, @engine.SsmAlpha,
          spec_layer_pattern("ssm_alpha.weight"), true)
      }
      spec_role_add(roles, @engine.SsmConv1d,
        spec_layer_pattern("ssm_conv1d.weight"), true)
      spec_role_add(roles, @engine.SsmDtBias,
        spec_layer_pattern("ssm_dt.bias"), true)
      spec_role_add(roles, @engine.SsmNorm,
        spec_layer_pattern("ssm_norm.weight"), true)
      spec_role_add(roles, @engine.SsmOut,
        spec_layer_pattern("ssm_out.weight"), true)
    }
    @engine.StateKind::KvOnly => ()
  }
  match residual {
    @engine.ResidualSpec::HyperConnection(_) => {
      spec_role_add(roles, @engine.HcAttnNorm,
        spec_layer_pattern("hc_attn_norm.weight"), true)
      spec_role_add(roles, @engine.HcFfnNorm,
        spec_layer_pattern("hc_ffn_norm.weight"), true)
      spec_role_add(roles, @engine.HcAttnUp,
        spec_layer_pattern("hc_attn_up.weight"), true)
      spec_role_add(roles, @engine.HcAttnDownInject,
        spec_layer_pattern("hc_attn_down_inject.weight"), true)
      spec_role_add(roles, @engine.HcFfnUp,
        spec_layer_pattern("hc_ffn_up.weight"), true)
      spec_role_add(roles, @engine.HcFfnDownInject,
        spec_layer_pattern("hc_ffn_down_inject.weight"), true)
    }
    @engine.ResidualSpec::Standard => ()
  }
  if emb.has_ple {
    let ple_layer = emb.ple_layer
    let ple_prefix = "blk." + ple_layer.to_string() + "."
    spec_role_add(roles, @engine.PleKey, ple_prefix + "ple_key.weight", true)
    spec_role_add(roles, @engine.PleValue, ple_prefix + "ple_value.weight", true)
    spec_role_add(roles, @engine.PleConv1d, ple_prefix + "ple_conv1d.weight", true)
    spec_role_add(roles, @engine.PleNormConv, ple_prefix + "ple_norm_conv.weight", true)
    spec_role_add(roles, @engine.PleNormKey, ple_prefix + "ple_norm_key.weight", true)
    spec_role_add(roles, @engine.PleNormQuery, ple_prefix + "ple_norm_query.weight", true)
  }
  if extras.indexer_heads > 0 {
    spec_role_add(roles, @engine.IndexerQProj,
      spec_layer_pattern("indexer.q_proj.weight"), true)
  }
  // Keep qkv layout visible in bindings for alternate projection layouts.
  match qkv {
    @engine.QkvLayout::FusedQkvGate => ()
    @engine.QkvLayout::FusedQGate => ()
    @engine.QkvLayout::Separate => ()
  }
  roles
}

fn spec_activation_for(arch : String, is_moe : Bool) -> @engine.FfnActivation {
  if arch == "gemma4" {
    if is_moe { @engine.FfnActivation::GEGLU } else { @engine.FfnActivation::GELU }
  } else {
    @engine.FfnActivation::SiLU
  }
}

fn spec_rope_for(snap : LazySnapshot, arch : String,
                 has_rope_freqs : Bool) -> @engine.RopeSpec {
  if has_rope_freqs {
    return {
      kind: @engine.RopeKind::FreqTable,
      theta: if snap.rope_freq_base > (0.0 : Float) { snap.rope_freq_base } else { 0.0 },
      dim_count: snap.head_dim,
      sections: snap.rope_sections,
    }
  }
  if arch == "nanbeige" {
    return {
      kind: @engine.RopeKind::FullNeoX,
      theta: 120000000.0,
      dim_count: snap.head_dim,
      sections: [],
    }
  }
  if arch == "qwen35" {
    return {
      kind: @engine.RopeKind::PartialNeoX,
      theta: 10000000.0,
      dim_count: 64,
      sections: [],
    }
  }
  if arch == "qwen4exp" && snap.rope_sections.length() > 0 {
    let mut sum = 0
    for x in snap.rope_sections { sum = sum + x }
    let dc = if snap.rope_dim_count > 0 { snap.rope_dim_count } else { sum * 2 }
    return {
      kind: @engine.RopeKind::SectionedNeoX,
      theta: if snap.rope_freq_base > (0.0 : Float) { snap.rope_freq_base } else { 10000000.0 },
      dim_count: dc,
      sections: snap.rope_sections,
    }
  }
  if arch == "hy_v3" {
    let dc = if snap.rope_dim_count > 0 { snap.rope_dim_count } else { snap.head_dim }
    return {
      kind: @engine.RopeKind::FullNeoX,
      theta: if snap.rope_freq_base > (0.0 : Float) { snap.rope_freq_base } else { 11158840.0 },
      dim_count: dc,
      sections: [],
    }
  }
  // Generic full-head RoPE for models with only dims in metadata.
  if snap.rope_dim_count > 0 || snap.head_dim > 0 {
    return {
      kind: @engine.RopeKind::FullNeoX,
      theta: if snap.rope_freq_base > (0.0 : Float) { snap.rope_freq_base } else { 10000.0 },
      dim_count: if snap.rope_dim_count > 0 { snap.rope_dim_count } else { snap.head_dim },
      sections: snap.rope_sections,
    }
  }
  {
    kind: @engine.RopeKind::None,
    theta: 0.0,
    dim_count: 0,
    sections: [],
  }
}

fn spec_build_ffn(snap : LazySnapshot, arch : String)
  -> Result[@engine.FfnSpec, Array[@engine.SpecError]] {
  let is_moe = snap.is_moe
  if is_moe {
    if snap.expert_count <= 0 || snap.expert_used <= 0 || snap.ffn_exp <= 0 {
      let errs : Array[@engine.SpecError] = [
        @engine.spec_error("ffn", "MoE metadata missing expert_count/expert_used/ffn_exp"),
      ]
      return Err(errs)
    }
    let has_ext = snap.moe_ext.length() >= 4
    let weights_norm = has_ext && snap.moe_ext[1] != 0
    let gating = if has_ext { snap.moe_ext[2] } else { 0 }
    let scale = if has_ext {
      Float::reinterpret_from_uint(snap.moe_ext[3].reinterpret_as_uint())
    } else {
      1.0
    }
    let router = if arch == "hy_v3" || gating == 2 { "sigmoid" } else { "softmax" }
    let shared = spec_any_tensor_suffix(snap, "ffn_gate_shexp.weight") ||
      (has_ext && snap.moe_ext[0] > 0) ||
      (spec_any_tensor_suffix(snap, "ffn_gate.weight") &&
       spec_any_tensor_suffix(snap, "ffn_down.weight"))
    Ok(@engine.FfnSpec::Moe({
      activation: spec_activation_for(arch, true),
      expert_count: snap.expert_count,
      expert_used: snap.expert_used,
      expert_ffn: snap.ffn_exp,
      router,
      weights_norm,
      gating,
      scale,
      shared_expert: shared,
      per_layer_ffn: snap.ffn_arr,
    }))
  } else {
    let fused = spec_any_tensor_suffix(snap, "ffn_gate_up.weight")
    Ok(@engine.FfnSpec::Dense({
      activation: spec_activation_for(arch, false),
      gated: true,
      fused_gate_up: fused,
    }))
  }
}

///| Build a ModelSpec from existing snapshot metadata (legacy resolver).
fn build_legacy_spec(snap : LazySnapshot)
  -> Result[@engine.ModelSpec, Array[@engine.SpecError]] {
  let arch = spec_detect_arch(snap)
  if arch == "" {
    let errs : Array[@engine.SpecError] = [
      @engine.spec_error("arch_id",
        "unsupported architecture (arch=\"" + snap.arch +
        "\", model_key=\"" + snap.model_key + "\")"),
    ]
    return Err(errs)
  }
  let max_layers = spec_block_layers(snap)
  let declared_layers = snap.layers
  let mut layers = max_layers
  let excluded_blocks : Array[Int] = []
  if arch == "qwen4exp" {
    let last = max_layers - 1
    if last >= 0 && spec_has_nextn_at(snap, last) {
      layers = last
      excluded_blocks.push(last)
    }
  }
  if layers <= 0 {
    let errs : Array[@engine.SpecError] = [
      @engine.spec_error("common.layers", "no block layers found"),
    ]
    return Err(errs)
  }
  let mut schedule = @engine.ScheduleSpec::Uniform
  if arch == "qwen35" {
    let kinds : Array[@engine.LayerKind] = []
    for i in 0..<layers {
      let is_rec = spec_tensor_exists(snap, "blk." + i.to_string() + ".ssm_conv1d.weight")
      if is_rec {
        kinds.push(@engine.LayerKind::Recurrent)
      } else {
        kinds.push(@engine.LayerKind::FullAttention)
      }
    }
    schedule = @engine.ScheduleSpec::Hybrid({ layer_kinds: kinds })
  } else if arch == "qwen4exp" {
    let kinds : Array[@engine.LayerKind] = []
    for i in 0..<layers {
      let pre = "blk." + i.to_string() + "."
      let has_attn = spec_tensor_exists(snap, pre + "attn_q.weight")
      let has_rec = spec_tensor_exists(snap, pre + "attn_qkv_gate.weight") ||
        spec_tensor_exists(snap, pre + "ssm_conv1d.weight")
      if has_attn && !has_rec {
        kinds.push(@engine.LayerKind::FullAttention)
      } else if !has_attn && has_rec {
        kinds.push(@engine.LayerKind::Recurrent)
      } else {
        let errs : Array[@engine.SpecError] = [
          @engine.spec_error("schedule.layer_kinds",
            "ambiguous layer kind at layer " + i.to_string()),
        ]
        return Err(errs)
      }
    }
    schedule = @engine.ScheduleSpec::Hybrid({ layer_kinds: kinds })
  } else if arch == "nanbeige" {
    schedule = @engine.ScheduleSpec::Looped({
      physical_layers: layers,
      loops: 2,
      norm_per_loop: true,
    })
  }
  let has_rope_freqs = spec_tensor_exists(snap, "rope_freqs.weight")
  let rope = spec_rope_for(snap, arch, has_rope_freqs)
  let mut attn_kind = @engine.AttentionKind::Gqa
  let mut qkv_layout = @engine.QkvLayout::Separate
  let mut qk_norm = false
  let mut attention_gate = false
  if arch == "qwen35" {
    qkv_layout = @engine.QkvLayout::FusedQGate
    qk_norm = spec_any_tensor_suffix(snap, "attn_q_norm.weight")
    attention_gate = true
  } else if arch == "qwen4exp" {
    if snap.indexer_heads > 0 {
      attn_kind = @engine.AttentionKind::GqaQsa
    }
    qk_norm = spec_any_tensor_suffix(snap, "attn_q_norm.weight")
  } else if arch == "gemma4" {
    qk_norm = true
  } else if arch == "nanbeige" {
    // Separate Q/K/V/O, no QK norm, no attention gate.
  }
  let v_norm = false
  let attention = @engine.AttentionSpec::{
    kind: attn_kind,
    qkv_layout,
    n_heads: snap.n_heads,
    n_kv: snap.n_kv,
    head_dim: snap.head_dim,
    qk_norm,
    v_norm,
    attention_gate,
    causal: true,
    rope,
  }
  let mut state_kind = @engine.StateKind::KvOnly
  let mut fused_qkv = false
  if arch == "qwen35" || arch == "qwen4exp" {
    state_kind = if arch == "qwen4exp" { @engine.StateKind::DeltaSsm } else { @engine.StateKind::Gdn }
    // qwen35 can be split (Qwen3.5: attn_qkv + attn_gate) or fused (Qwen3.8: attn_qkv_gate).
    // qwen4exp uses fused attn_qkv_gate on recurrent layers.
    let mut found_rec = false
    for i in 0..<layers {
      let pre = "blk." + i.to_string() + "."
      if spec_tensor_exists(snap, pre + "ssm_conv1d.weight") ||
        spec_tensor_exists(snap, pre + "attn_qkv_gate.weight") {
        if spec_tensor_exists(snap, pre + "attn_qkv_gate.weight") {
          fused_qkv = true
        }
        found_rec = true
        break
      }
    }
    if !found_rec {
      // fall back to first layer check for qwen4exp where ssm_conv1d may be named differently
      fused_qkv = spec_tensor_exists(snap, "blk.0.attn_qkv_gate.weight")
    }
  }
  let state = @engine.StateSpec::{
    kind: state_kind,
    ssm_state: snap.ssm_state,
    ssm_group: snap.ssm_group,
    ssm_dt_rank: snap.ssm_dt_rank,
    ssm_inner: snap.ssm_inner,
    ssm_conv: snap.ssm_conv,
    fused_qkv_gate: fused_qkv,
  }
  let ffn = match spec_build_ffn(snap, arch) {
    Ok(f) => f
    Err(errs) => return Err(errs)
  }
  let residual = if snap.hc_count > 0 {
    @engine.ResidualSpec::HyperConnection({
      count: snap.hc_count,
      low_rank: snap.hc_low_rank,
    })
  } else {
    @engine.ResidualSpec::Standard
  }
  let has_output = spec_tensor_exists(snap, "output.weight")
  let has_lm_head = spec_tensor_exists(snap, "lm_head.weight")
  let has_lm_head_tensor = has_output || has_lm_head
  let tied = !has_lm_head_tensor
  let has_ple = snap.ple_layer >= 0 || snap.ple_dim > 0
  let embedding = @engine.EmbeddingSpec::{
    tied_lm_head: tied,
    has_lm_head_tensor,
    has_ple,
    ple_dim: snap.ple_dim,
    ple_layer: snap.ple_layer,
    ple_ngram: snap.ple_ngram,
    ple_heads_per_ngram: snap.ple_heads_per_ngram,
    ple_conv_kernel: snap.ple_conv_kernel,
  }
  let extras = @engine.ExtrasSpec::{
    rope_freqs: has_rope_freqs,
    indexer_heads: snap.indexer_heads,
    excluded_blocks,
  }
  let tree_path : Array[String] = if arch == "nanbeige" {
    ["decoder", "uniform", "dense", "looped", "nanbeige"]
  } else if arch == "qwen35" {
    ["decoder", "hybrid", "dense", "qwen35"]
  } else if arch == "qwen4exp" {
    ["decoder", "hybrid", "moe", "qwen4exp"]
  } else if arch == "hy_v3" {
    ["decoder", "uniform", "moe", "hy_v3"]
  } else {
    ["decoder", "uniform", "moe", "gemma4"]
  }
  let tokenizer = if arch == "nanbeige" { "sentencepiece_bpe" } else { "gpt2_bpe" }
  let effective_ffn = if snap.ffn > 0 {
    snap.ffn
  } else if snap.ffn_exp > 0 {
    snap.ffn_exp
  } else {
    0
  }
  let common = @engine.CommonSpec::{
    dim: snap.dim,
    ffn: effective_ffn,
    vocab: if snap.vocab > 0 { snap.vocab } else { spec_vocab_from_tensors(snap) },
    layers,
    declared_layers,
    context: 0,
    eps: snap.eps,
  }
  let tensor_roles = spec_build_roles(snap, arch, state, ffn, residual,
    embedding, extras, qkv_layout)
  let spec : @engine.ModelSpec = {
    schema_version: @engine.MODEL_SPEC_SCHEMA_VERSION,
    arch_id: arch,
    tree_path,
    common,
    schedule,
    attention,
    state,
    ffn,
    residual,
    embedding,
    extras,
    tokenizer,
    tensor_roles,
  }
  let errs = @engine.validate_model_spec(spec)
  if errs.length() > 0 { return Err(errs) }
  Ok(spec)
}

fn spec_result_from_sidecar(r : Result[@engine.ModelSpec, String])
  -> Result[@engine.ModelSpec, Array[@engine.SpecError]] {
  match r {
    Ok(spec) => {
      let errs = @engine.validate_model_spec(spec)
      if errs.length() > 0 { Err(errs) } else { Ok(spec) }
    }
    Err(msg) => Err([@engine.spec_error("spec_json", msg)])
  }
}

///| Build and validate a ModelSpec: prefer `<snapshot>.spec.json` sidecar,
///| fall back to the Phase 0 legacy resolver when no sidecar exists.
pub fn build_model_spec(snap : LazySnapshot)
  -> Result[@engine.ModelSpec, Array[@engine.SpecError]] {
  match read_spec_sidecar_for_snapshot(snap) {
    Some(r) => spec_result_from_sidecar(r)
    None => build_legacy_spec(snap)
  }
}

fn spec_write_file(path : String, text : String) -> Bool {
  let p = lw_path_bytes(path)
  let buf = FixedArray::make(text.length() + 1, b'\x00')
  for i in 0..<text.length() {
    buf[i] = (text[i].to_uint() & 0xFF).to_byte()
  }
  @ffi.moonku_write_file(p, path.length(), buf, text.length()) == text.length()
}

///| L43 Phase 0: write a schema v1 `.spec.json` sidecar from a snapshot/GIDX.
///| Default output is `<path>.spec.json`; an extra argument writes elsewhere.
pub fn run_spec_write(path : String, out_arg : String) -> Bool {
  println("=== MoonKUDA spec write (schema v1) ===")
  let snap_opt = load_full_snapshot(path)
  guard snap_opt is Some(snap) else {
    println("SPECWRITE: FAIL (cannot load metadata from " + path + ")")
    return false
  }
  let spec_res = match read_spec_sidecar_for_snapshot(snap) {
    Some(r) => spec_result_from_sidecar(r)
    None => build_legacy_spec(snap)
  }
  match spec_res {
    Ok(spec) => {
      let out = if out_arg.length() > 0 { out_arg } else { path + ".spec.json" }
      let json = @engine.spec_to_json(spec)
      if !spec_write_file(out, json) {
        println("SPECWRITE: FAIL (cannot write " + out + ")")
        return false
      }
      println("SPECWRITE: out=" + out + " bytes=" + json.length().to_string() +
              " schema=" + spec.schema_version.to_string())
      println("TREE: " + @engine.spec_tree_path(spec))
      println("SPECWRITE: PASS")
      true
    }
    Err(errs) => {
      for e in errs {
        println("SPEC ERR " + e.path + ": " + e.message)
      }
      println("SPECWRITE: FAIL")
      false
    }
  }
}

fn spec_vocab_from_tensors(snap : LazySnapshot) -> Int {
  match lazy_dims(snap, "token_embd.weight") {
    Some(d) => if d.length() >= 2 { d[1] } else { 0 }
    None => snap.vocab
  }
}

///| Read-only spec dump harness. `json_mode` prints the schema v1 JSON too.
pub fn run_spec_dump(path : String, json_mode : Bool) -> Bool {
  println("=== MoonKUDA spec dump (read-only, schema v1) ===")
  let snap_opt = load_full_snapshot(path)
  guard snap_opt is Some(snap) else {
    println("SPECDUMP: FAIL (cannot load metadata from " + path + ")")
    return false
  }
  let fmt = if snap.is_direct { "GIDX" } else { "MKW1" }
  println("SOURCE: path=" + path + " format=" + fmt +
    " model_key=" + snap.model_key + " arch=" + snap.arch)
  let spec_res = match snapshot_spec_sidecar_path(snap) {
    Some(src) =>
      match read_spec_sidecar_for_snapshot(snap) {
        Some(r) => {
          println("META: source=" + src)
          spec_result_from_sidecar(r)
        }
        None => {
          println("META: source=legacy resolver")
          build_legacy_spec(snap)
        }
      }
    None => {
      println("META: source=legacy resolver")
      build_legacy_spec(snap)
    }
  }
  match spec_res {
    Ok(spec) => {
      println("TREE: " + @engine.spec_tree_path(spec))
      println("SPEC: " + @engine.spec_summary(spec))
      if json_mode {
        println("JSON: " + @engine.spec_to_json(spec))
      }
      println("SPECDUMP: PASS")
      true
    }
    Err(errs) => {
      for e in errs {
        println("SPEC ERR " + e.path + ": " + e.message)
      }
      println("SPECDUMP: FAIL")
      false
    }
  }
}

///| Whitebox Phase 0 check on the deterministic tiny Nanbeige fixture.
test "L42 spec dump: nanbeige tiny snapshot builds clean spec" {
  guard load_lazy("tests/fixtures/nanbeige_tiny.bin") is Some(snap) else {
    assert_eq("load tiny snapshot", "failed")
    return
  }
  let spec = match build_model_spec(snap) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      assert_eq("spec built", "failed")
      return
    }
  }
  assert_eq(spec.schema_version, @engine.MODEL_SPEC_SCHEMA_VERSION)
  assert_eq(spec.arch_id, "nanbeige")
  assert_eq(@engine.spec_tree_path(spec), "decoder/uniform/dense/looped/nanbeige")
  assert_eq(@engine.spec_logical_layers(spec), 4)
  assert_eq(spec.common.layers, 2)
  assert_eq(spec.common.dim, 32)
  assert_eq(spec.attention.n_heads, 4)
  assert_eq(spec.attention.n_kv, 2)
  match spec.schedule {
    @engine.ScheduleSpec::Looped(l) => {
      assert_eq(l.physical_layers, 2)
      assert_eq(l.loops, 2)
      assert_eq(l.norm_per_loop, true)
    }
    _ => assert_eq("schedule", "not looped")
  }
  assert_eq(@engine.validate_model_spec(spec).length(), 0)
  let js = @engine.spec_to_json(spec)
  println("L42 TINY SPEC JSON: " + js)
  let parsed = @json.parse(js) catch {
    _ => {
      assert_eq("json parse", "failed")
      return
    }
  }
  guard parsed is {
    "schema_version": Number(sv, ..),
    "arch_id": String(aid),
    "tree_path": Array(_),
    ..
  } else {
    assert_eq("json shape", "failed")
    return
  }
  assert_eq(sv.to_int(), 1)
  assert_eq(aid, "nanbeige")
  assert_true(js.contains("\"schedule\":{\"kind\":\"looped\""))
  assert_true(js.contains("\"tokenizer\":\"sentencepiece_bpe\""))
}
