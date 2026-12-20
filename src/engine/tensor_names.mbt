///| Tensor name resolution (P1-1).
///|
///| Layer tensors are looked up by role, not by hard-coded name. Each role
///| carries a list of candidate names and the first one that exists in the
///| file wins. That is how aliases are handled:
///|   * ssm_beta_alpha vs the split ssm_beta / ssm_alpha variant,
///|   * the fused attn_qkv_gate projection vs separate attn_q/k/v,
///|   * attn_output vs attn_proj naming.
///| No model-specific string is hard-coded anywhere else.

///| The role a tensor plays inside a layer.
pub(all) enum TensorRole {
  AttnNorm
  AttnQ
  AttnK
  AttnV
  AttnOutput
  AttnQNorm
  AttnKNorm
  AttnQkvGate
  FfnNorm
  FfnGate
  FfnUp
  FfnDown
  PostAttnNorm
  SsmA
  SsmBetaAlpha
  SsmBeta
  SsmAlpha
  SsmConv1d
  SsmDtBias
  SsmNorm
  SsmOut
  // Global (layer parameter ignored) canonical roles.
  TokenEmbedding
  OutputNorm
  LmHead
  RopeFreqs
  // Additional attention / projection aliases.
  AttnGate
  AttnQkv
  // MoE and shared-expert roles.
  FfnGateInp
  FfnGateInpShexp
  FfnGateExps
  FfnUpExps
  FfnDownExps
  FfnGateShexp
  FfnUpShexp
  FfnDownShexp
  FfnExpProbsB
  // qwen4exp hyper-connection / PLE / indexer roles.
  HcAttnNorm
  HcFfnNorm
  HcAttnUp
  HcAttnDownInject
  HcFfnUp
  HcFfnDownInject
  PleKey
  PleValue
  PleConv1d
  PleNormConv
  PleNormKey
  PleNormQuery
  IndexerQProj
  // gemma4 extra FFN norm aliases.
  FfnPostNorm
}

///| The resolved tensor names of one layer.
pub struct LayerTensors {
  layer : Int
  ///| Pre-attention norm.
  attn_norm : String
  ///| Query projection (full-attention layers only).
  attn_q : String
  ///| Key projection (full-attention layers only).
  attn_k : String
  ///| Value projection (full-attention layers only).
  attn_v : String
  ///| Attention output projection (full-attention layers only).
  attn_output : String
  ///| Per-head query norm.
  attn_q_norm : String
  ///| Per-head key norm.
  attn_k_norm : String
  ///| Fused qkv+gate projection (recurrent layers only).
  attn_qkv_gate : String
  ///| Feed-forward norm.
  ffn_norm : String
  ///| Feed-forward gate projection.
  ffn_gate : String
  ///| Feed-forward up projection.
  ffn_up : String
  ///| Feed-forward down projection.
  ffn_down : String
  ///| Post-attention norm.
  post_attn_norm : String
  ///| SSM decay parameter (recurrent layers only).
  ssm_a : String
  ///| Fused beta/alpha projection (recurrent layers only).
  ssm_beta_alpha : String
  ///| Convolution weights (recurrent layers only).
  ssm_conv1d : String
  ///| Time-step bias (recurrent layers only).
  ssm_dt_bias : String
  ///| SSM norm (recurrent layers only).
  ssm_norm : String
  ///| SSM output projection (recurrent layers only).
  ssm_out : String
}

///| Build a `blk.N.` prefixed name.
pub fn blk_name(layer : Int, suffix : String) -> String {
  "blk." + layer.to_string() + "." + suffix
}

///| Candidate names for a role, in priority order.
pub fn role_candidates(role : TensorRole, layer : Int) -> Array[String] {
  match role {
    AttnNorm => [blk_name(layer, "attn_norm.weight")]
    AttnQ => [blk_name(layer, "attn_q.weight"), blk_name(layer, "attn_qkv.weight")]
    AttnK => [blk_name(layer, "attn_k.weight"), blk_name(layer, "attn_kv.weight")]
    AttnV => [blk_name(layer, "attn_v.weight")]
    AttnOutput => [blk_name(layer, "attn_output.weight"), blk_name(layer, "attn_proj.weight"), blk_name(layer, "attn_o.weight")]
    AttnQNorm => [blk_name(layer, "attn_q_norm.weight")]
    AttnKNorm => [blk_name(layer, "attn_k_norm.weight")]
    AttnQkvGate => [blk_name(layer, "attn_qkv_gate.weight"), blk_name(layer, "attn_qkv.weight")]
    // This architecture has no separate ffn_norm: the norm applied before the
    // feed-forward block IS post_attention_norm. Both roles therefore resolve
    // to it here, and ffn_norm stays as the alias for architectures that do
    // have one.
    FfnNorm => [blk_name(layer, "post_attention_norm.weight"), blk_name(layer, "ffn_norm.weight")]
    FfnGate => [blk_name(layer, "ffn_gate.weight"), blk_name(layer, "ffn_gate_up.weight")]
    FfnUp => [blk_name(layer, "ffn_up.weight")]
    FfnDown => [blk_name(layer, "ffn_down.weight")]
    PostAttnNorm => [blk_name(layer, "post_attention_norm.weight"), blk_name(layer, "post_ffn_norm.weight")]
    SsmA => [blk_name(layer, "ssm_a"), blk_name(layer, "ssm_a_log")]
    SsmBetaAlpha => [blk_name(layer, "ssm_beta_alpha.weight")]
    SsmBeta => [blk_name(layer, "ssm_beta.weight")]
    SsmAlpha => [blk_name(layer, "ssm_alpha.weight")]
    SsmConv1d => [blk_name(layer, "ssm_conv1d.weight"), blk_name(layer, "ssm_conv.weight")]
    SsmDtBias => [blk_name(layer, "ssm_dt.bias"), blk_name(layer, "ssm_dt_bias")]
    SsmNorm => [blk_name(layer, "ssm_norm.weight")]
    SsmOut => [blk_name(layer, "ssm_out.weight")]
    TokenEmbedding => ["token_embd.weight"]
    OutputNorm => ["output_norm.weight"]
    LmHead => ["output.weight", "lm_head.weight"]
    RopeFreqs => ["rope_freqs.weight"]
    AttnGate => [blk_name(layer, "attn_gate.weight")]
    AttnQkv => [blk_name(layer, "attn_qkv.weight")]
    FfnGateInp => [blk_name(layer, "ffn_gate_inp.weight")]
    FfnGateInpShexp => [blk_name(layer, "ffn_gate_inp_shexp.weight")]
    FfnGateExps => [blk_name(layer, "ffn_gate_exps.weight")]
    FfnUpExps => [blk_name(layer, "ffn_up_exps.weight")]
    FfnDownExps => [blk_name(layer, "ffn_down_exps.weight")]
    FfnGateShexp => [blk_name(layer, "ffn_gate_shexp.weight")]
    FfnUpShexp => [blk_name(layer, "ffn_up_shexp.weight")]
    FfnDownShexp => [blk_name(layer, "ffn_down_shexp.weight")]
    FfnExpProbsB => [blk_name(layer, "exp_probs_b"), blk_name(layer, "exp_probs_b.bias")]
    HcAttnNorm => [blk_name(layer, "hc_attn_norm.weight")]
    HcFfnNorm => [blk_name(layer, "hc_ffn_norm.weight")]
    HcAttnUp => [blk_name(layer, "hc_attn_up.weight")]
    HcAttnDownInject => [blk_name(layer, "hc_attn_down_inject.weight")]
    HcFfnUp => [blk_name(layer, "hc_ffn_up.weight")]
    HcFfnDownInject => [blk_name(layer, "hc_ffn_down_inject.weight")]
    PleKey => [blk_name(layer, "ple_key.weight")]
    PleValue => [blk_name(layer, "ple_value.weight")]
    PleConv1d => [blk_name(layer, "ple_conv1d.weight")]
    PleNormConv => [blk_name(layer, "ple_norm_conv.weight")]
    PleNormKey => [blk_name(layer, "ple_norm_key.weight")]
    PleNormQuery => [blk_name(layer, "ple_norm_query.weight")]
    IndexerQProj => [blk_name(layer, "indexer.q_proj.weight")]
    FfnPostNorm => [blk_name(layer, "ffn_post_norm.weight")]
  }
}

///| Resolve a role to the first candidate name that exists in the file.
pub fn resolve_role(m : GgufMeta, role : TensorRole, layer : Int) -> String? {
  for c in role_candidates(role, layer) {
    if gguf_tensor(m, c) is Some(_) { return Some(c) }
  }
  None
}

///| Resolve every tensor of one layer, by role.
///| Recurrent layers carry the fused qkv_gate projection and the SSM path;
///| full-attention layers carry q/k/v/output and the KV cache.
pub fn resolve_layer_tensors(m : GgufMeta, a : ArchSpec, layer : Int) -> LayerTensors? {
  if layer < 0 || layer >= arch_layer_count(a) { return None }
  let kind = a.layers[layer]
  // the position in the spec is not the layer id: resolve names against the id
  let lid = a.layer_ids[layer]
  let attn_norm = match resolve_role(m, AttnNorm, lid) { Some(x) => x; None => return None }
  let ffn_norm = match resolve_role(m, FfnNorm, lid) { Some(x) => x; None => return None }
  let ffn_gate = match resolve_role(m, FfnGate, lid) { Some(x) => x; None => return None }
  let ffn_up = match resolve_role(m, FfnUp, lid) { Some(x) => x; None => return None }
  let ffn_down = match resolve_role(m, FfnDown, lid) { Some(x) => x; None => return None }
  let post = match resolve_role(m, PostAttnNorm, lid) { Some(x) => x; None => return None }
  let mut attn_q = ""
  let mut attn_k = ""
  let mut attn_v = ""
  let mut attn_output = ""
  let mut attn_q_norm = ""
  let mut attn_k_norm = ""
  let mut attn_qkv_gate = ""
  let mut ssm_a = ""
  let mut ssm_beta_alpha = ""
  let mut ssm_conv1d = ""
  let mut ssm_dt_bias = ""
  let mut ssm_norm = ""
  let mut ssm_out = ""
  match kind {
    FullAttention => {
      attn_q = match resolve_role(m, AttnQ, lid) { Some(x) => x; None => return None }
      attn_k = match resolve_role(m, AttnK, lid) { Some(x) => x; None => return None }
      attn_v = match resolve_role(m, AttnV, lid) { Some(x) => x; None => return None }
      attn_output = match resolve_role(m, AttnOutput, lid) { Some(x) => x; None => return None }
      attn_q_norm = match resolve_role(m, AttnQNorm, lid) { Some(x) => x; None => return None }
      attn_k_norm = match resolve_role(m, AttnKNorm, lid) { Some(x) => x; None => return None }
    }
    Recurrent => {
      attn_qkv_gate = match resolve_role(m, AttnQkvGate, lid) { Some(x) => x; None => return None }
      ssm_a = match resolve_role(m, SsmA, lid) { Some(x) => x; None => return None }
      ssm_conv1d = match resolve_role(m, SsmConv1d, lid) { Some(x) => x; None => return None }
      ssm_dt_bias = match resolve_role(m, SsmDtBias, lid) { Some(x) => x; None => return None }
      ssm_norm = match resolve_role(m, SsmNorm, lid) { Some(x) => x; None => return None }
      ssm_out = match resolve_role(m, SsmOut, lid) { Some(x) => x; None => return None }
      // beta/alpha may be fused or split; the fused form is preferred.
      ssm_beta_alpha = match resolve_role(m, SsmBetaAlpha, lid) {
        Some(x) => x
        None => {
          let b = match resolve_role(m, SsmBeta, lid) { Some(x) => x; None => return None }
          let al = match resolve_role(m, SsmAlpha, lid) { Some(x) => x; None => return None }
          b + "|" + al
        }
      }
    }
  }
  Some({
    layer: layer,
    attn_norm: attn_norm,
    attn_q: attn_q,
    attn_k: attn_k,
    attn_v: attn_v,
    attn_output: attn_output,
    attn_q_norm: attn_q_norm,
    attn_k_norm: attn_k_norm,
    attn_qkv_gate: attn_qkv_gate,
    ffn_norm: ffn_norm,
    ffn_gate: ffn_gate,
    ffn_up: ffn_up,
    ffn_down: ffn_down,
    post_attn_norm: post,
    ssm_a: ssm_a,
    ssm_beta_alpha: ssm_beta_alpha,
    ssm_conv1d: ssm_conv1d,
    ssm_dt_bias: ssm_dt_bias,
    ssm_norm: ssm_norm,
    ssm_out: ssm_out,
  })
}

///| The global (non-layer) tensor names.
pub struct GlobalTensors {
  ///| Token embedding; also the LM head when tied.
  token_embd : String
  ///| Final norm.
  output_norm : String
  ///| Untied LM head, empty when the embedding is tied.
  output : String
}

///| Resolve the global tensors.
pub fn resolve_global_tensors(m : GgufMeta) -> GlobalTensors? {
  let emb = match gguf_tensor(m, "token_embd.weight") { Some(_) => "token_embd.weight"; None => return None }
  let onorm = match gguf_tensor(m, "output_norm.weight") { Some(_) => "output_norm.weight"; None => return None }
  let out = match gguf_tensor(m, "output.weight") { Some(_) => "output.weight"; None => "" }
  Some({ token_embd: emb, output_norm: onorm, output: out })
}
///| Map a canonical role name (as emitted by role_name / spec JSON) back to
///| the TensorRole enum. Used by the L42 schema v1 sidecar parser.
pub fn tensor_role_from_name(name : String) -> TensorRole? {
  let roles : Array[TensorRole] = [
    AttnNorm, AttnQ, AttnK, AttnV, AttnOutput, AttnQNorm, AttnKNorm,
    AttnQkvGate, FfnNorm, FfnGate, FfnUp, FfnDown, PostAttnNorm, SsmA,
    SsmBetaAlpha, SsmBeta, SsmAlpha, SsmConv1d, SsmDtBias, SsmNorm, SsmOut,
    TokenEmbedding, OutputNorm, LmHead, RopeFreqs, AttnGate, AttnQkv,
    FfnGateInp, FfnGateInpShexp, FfnGateExps, FfnUpExps, FfnDownExps,
    FfnGateShexp, FfnUpShexp, FfnDownShexp, FfnExpProbsB, HcAttnNorm,
    HcFfnNorm, HcAttnUp, HcAttnDownInject, HcFfnUp, HcFfnDownInject, PleKey,
    PleValue, PleConv1d, PleNormConv, PleNormKey, PleNormQuery, IndexerQProj,
    FfnPostNorm,
  ]
  for r in roles {
    if role_name(r) == name { return Some(r) }
  }
  None
}
