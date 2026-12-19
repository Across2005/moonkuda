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
    TokenEmbedding => "token_embd"
    OutputNorm => "output_norm"
    LmHead => "lm_head"
    RopeFreqs => "rope_freqs"
    AttnGate => "attn_gate"
    AttnQkv => "attn_qkv"
    FfnGateInp => "ffn_gate_inp"
    FfnGateInpShexp => "ffn_gate_inp_shexp"
    FfnGateExps => "ffn_gate_exps"
    FfnUpExps => "ffn_up_exps"
    FfnDownExps => "ffn_down_exps"
    FfnGateShexp => "ffn_gate_shexp"
    FfnUpShexp => "ffn_up_shexp"
    FfnDownShexp => "ffn_down_shexp"
    FfnExpProbsB => "exp_probs_b"
    HcAttnNorm => "hc_attn_norm"
    HcFfnNorm => "hc_ffn_norm"
    HcAttnUp => "hc_attn_up"
    HcAttnDownInject => "hc_attn_down_inject"
    HcFfnUp => "hc_ffn_up"
    HcFfnDownInject => "hc_ffn_down_inject"
    PleKey => "ple_key"
    PleValue => "ple_value"
    PleConv1d => "ple_conv1d"
    PleNormConv => "ple_norm_conv"
    PleNormKey => "ple_norm_key"
    PleNormQuery => "ple_norm_query"
    IndexerQProj => "indexer.q_proj"
    FfnPostNorm => "ffn_post_norm"
  }
}