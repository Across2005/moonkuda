///| Architecture description (P1-1).
///|
///| Every architectural difference between models lives here as data, not as
///| per-model code. The layer loop reads this and executes; it does not know
///| what qwen35 or hy_v3 are.
///|
///| For qwen35 the architecture is hybrid: every layer has an attention path,
///| 18 of them additionally carry an SSM path (with the attention projection
///| fused into attn_qkv_gate), and 6 are pure attention.

///| What a layer does.
pub(all) enum LayerKind {
  ///| Full attention layer: separate attn_q / attn_k / attn_v / attn_output.
  FullAttention
  ///| Recurrent layer: gated attention sharing the fused attn_qkv_gate
  ///| projection, plus an SSM path.
  Recurrent
}

///| SSM parameters (qwen35 / qwen4 family).
pub struct SsmSpec {
  ///| Convolution kernel width.
  conv_kernel : Int
  ///| Per-channel state size.
  state_size : Int
  ///| Number of state groups.
  group_count : Int
  ///| Time-step (delta) projection rank.
  time_step_rank : Int
  ///| SSM inner size.
  inner_size : Int
}

///| The full architecture description of one model.
pub struct ArchSpec {
  ///| GGUF architecture string.
  arch : String
  ///| Per-layer kind, in ascending layer order.
  layers : Array[LayerKind]
  ///| Layer ids, ascending, parallel to `layers`.
  ///| The GGUF stores tensors in lexicographic layer order, so the kind list
  ///| must be keyed by id, never by file position.
  layer_ids : Array[Int]
  ///| Model width.
  dim : Int
  ///| Feed-forward width.
  ffn : Int
  ///| Query head count.
  n_heads : Int
  ///| Key/value head count (GQA).
  n_kv_heads : Int
  ///| Head dimension (attention.key_length).
  head_dim : Int
  ///| Context length.
  ctx : Int
  ///| RoPE base frequency.
  rope_base : Float
  ///| Number of rotary dimensions.
  rope_dim_count : Int
  ///| Per-section rotary dimension counts.
  rope_sections : Array[Int]
  ///| Vocabulary size.
  vocab : Int
  ///| True when the LM head reuses the token embedding.
  tied_embedding : Bool
  ///| SSM parameters (absent for pure-attention architectures).
  ssm : SsmSpec
}

///| Number of layers.
pub fn arch_layer_count(a : ArchSpec) -> Int {
  a.layers.length()
}

///| Number of pure-attention layers.
pub fn arch_full_attention_count(a : ArchSpec) -> Int {
  let mut n = 0
  for k in a.layers {
    match k {
      FullAttention => n = n + 1
      Recurrent => ()
    }
  }
  n
}

///| Number of recurrent (SSM) layers.
pub fn arch_recurrent_count(a : ArchSpec) -> Int {
  let mut n = 0
  for k in a.layers {
    match k {
      FullAttention => ()
      Recurrent => n = n + 1
    }
  }
  n
}

///| Bytes of KV cache per token, in F16, over the attention layers only.
///| 2 (K and V) * kv_heads * head_dim * 2 bytes per attention layer.
pub fn arch_kv_bytes_per_token(a : ArchSpec) -> Int {
  2 * a.n_kv_heads * a.head_dim * 2 * arch_full_attention_count(a)
}

///| Build the architecture description from a parsed GGUF.
///| The layer list comes from the tensor inventory (not from block_count),
///| and the per-layer kind is decided by which projections the layer has.
pub fn arch_from_gguf(m : GgufMeta) -> ArchSpec? {
  let prefix = m.arch + "."
  let layer_ids = gguf_layer_indices(m)
  if layer_ids.length() == 0 { return None }
  let ssm_layers = gguf_ssm_layers(m)
  let layers : Array[LayerKind] = []
  for l in layer_ids {
    if contains_int(ssm_layers, l) {
      layers.push(Recurrent)
    } else {
      layers.push(FullAttention)
    }
  }
  // vocab comes from the token embedding: ggml stores it as [dim, vocab]
  let mut vocab = 0
  match gguf_tensor(m, "token_embd.weight") {
    Some(t) => {
      if t.dims.length() == 2 { vocab = t.dims[1] }
    }
    None => ()
  }
  let tied = gguf_tensor(m, "output.weight") is None
  let key_length = gguf_int(m, prefix + "attention.key_length")
  let value_length = gguf_int(m, prefix + "attention.value_length")
  let head_dim = if key_length > 0 { key_length } else { value_length }
  Some({
    arch: m.arch,
    layers: layers,
    layer_ids: layer_ids,
    dim: gguf_int(m, prefix + "embedding_length"),
    ffn: gguf_int(m, prefix + "feed_forward_length"),
    n_heads: gguf_int(m, prefix + "attention.head_count"),
    n_kv_heads: gguf_int(m, prefix + "attention.head_count_kv"),
    head_dim: head_dim,
    ctx: gguf_int(m, prefix + "context_length"),
    rope_base: gguf_float(m, prefix + "rope.freq_base"),
    rope_dim_count: gguf_int(m, prefix + "rope.dimension_count"),
    rope_sections: gguf_int_array(m, prefix + "rope.dimension_sections"),
    vocab: vocab,
    tied_embedding: tied,
    ssm: {
      conv_kernel: gguf_int(m, prefix + "ssm.conv_kernel"),
      state_size: gguf_int(m, prefix + "ssm.state_size"),
      group_count: gguf_int(m, prefix + "ssm.group_count"),
      time_step_rank: gguf_int(m, prefix + "ssm.time_step_rank"),
      inner_size: gguf_int(m, prefix + "ssm.inner_size"),
    },
  })
}

///| A readable one-line summary of the architecture.
pub fn arch_summary(a : ArchSpec) -> String {
  "arch=" + a.arch +
  " layers=" + arch_layer_count(a).to_string() +
  " (full_attn=" + arch_full_attention_count(a).to_string() +
  " recurrent=" + arch_recurrent_count(a).to_string() + ")" +
  " dim=" + a.dim.to_string() +
  " ffn=" + a.ffn.to_string() +
  " heads=" + a.n_heads.to_string() + "/" + a.n_kv_heads.to_string() +
  " head_dim=" + a.head_dim.to_string() +
  " ctx=" + a.ctx.to_string() +
  " vocab=" + a.vocab.to_string() +
  " tied=" + a.tied_embedding.to_string() +
  " rope_base=" + a.rope_base.to_string() +
  " rope_dims=" + a.rope_dim_count.to_string() +
  " ssm_state=" + a.ssm.state_size.to_string() +
  " kv_per_token=" + arch_kv_bytes_per_token(a).to_string() + "B"
}