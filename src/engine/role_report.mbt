///| Report which roles of a layer resolve and which do not.
///| Used by tests and by the engine's startup diagnostics: a layer whose
///| tensors do not resolve must be reported by name, not silently skipped.
pub fn layer_role_report(m : GgufMeta, layer : Int) -> String {
  let mut out = "layer " + layer.to_string() + ":"
  let roles = [
    AttnNorm, AttnQ, AttnK, AttnV, AttnOutput, AttnQNorm, AttnKNorm, AttnQkvGate,
    FfnNorm, FfnGate, FfnUp, FfnDown, PostAttnNorm,
    SsmA, SsmBetaAlpha, SsmBeta, SsmAlpha, SsmConv1d, SsmDtBias, SsmNorm, SsmOut,
  ]
  for r in roles {
    match resolve_role(m, r, layer) {
      Some(n) => out = out + " " + n
      None => ()
    }
  }
  out
}

///| Names of the roles that do NOT resolve for a layer.
pub fn layer_missing_roles(m : GgufMeta, layer : Int) -> Array[String] {
  let out : Array[String] = []
  let roles = [
    AttnNorm, AttnQ, AttnK, AttnV, AttnOutput, AttnQNorm, AttnKNorm, AttnQkvGate,
    FfnNorm, FfnGate, FfnUp, FfnDown, PostAttnNorm,
    SsmA, SsmBetaAlpha, SsmBeta, SsmAlpha, SsmConv1d, SsmDtBias, SsmNorm, SsmOut,
  ]
  for r in roles {
    if resolve_role(m, r, layer) is None {
      out.push(role_name(r))
    }
  }
  out
}

///| A readable name for a role.
pub fn role_name(r : TensorRole) -> String {
  match r {
    AttnNorm => "attn_norm"
    AttnQ => "attn_q"
    AttnK => "attn_k"
    AttnV => "attn_v"
    AttnOutput => "attn_output"
    AttnQNorm => "attn_q_norm"
    AttnKNorm => "attn_k_norm"
    AttnQkvGate => "attn_qkv_gate"
    FfnNorm => "ffn_norm"
    FfnGate => "ffn_gate"
    FfnUp => "ffn_up"
    FfnDown => "ffn_down"
    PostAttnNorm => "post_attention_norm"
    SsmA => "ssm_a"
    SsmBetaAlpha => "ssm_beta_alpha"
    SsmBeta => "ssm_beta"
    SsmAlpha => "ssm_alpha"
    SsmConv1d => "ssm_conv1d"
    SsmDtBias => "ssm_dt_bias"
    SsmNorm => "ssm_norm"
    SsmOut => "ssm_out"
  }
}