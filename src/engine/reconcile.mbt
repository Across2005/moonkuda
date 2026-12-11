///| P1-0 reconciliation: the facts the residency plan depends on.
///|
///| (1) device memory bandwidth W (measured on the real device),
///| (2) the layer inventory — the GGUF metadata declares block_count = 25 and
///|     the tokenizer-free metadata block lists 25 recurrent/full-attention
///|     flags, but the tensor index ships only 24 block layers, so the loop
///|     bound must come from the tensor inventory, and
///| (3) head_dim, which follows the GGUF's own attention.key_length /
///|     attention.value_length (256) — NOT embedding_length / head_count
///|     (which gives 128 and is wrong for this architecture, because the
///|     query projection is wider than the head dimension).
///|
///| These are exactly the class of errors that do not crash: a wrong loop
///| bound silently drops a layer, a wrong head_dim silently corrupts the GQA
///| group mapping. So each one is asserted, not assumed.

///| The 0.8B GGUF used by the P1 phase.
pub const QWEN08B_GGUF : String = "E:/model/_snapshots/conanfans/Qwen3.8-0.8B-Distill/Qwen3.8-0.8B-Distill-Q8_0.gguf"

///| Head bytes read for the GGUF index. The metadata block of this model ends
///| at 10.44 MiB (the tokenizer vocab lives in it), so the header read has to
///| be sized for that, not for the tensor index alone.
pub const GGUF_HEAD_BYTES : Int = 16 * 1024 * 1024

///| Reconciled architecture facts for the 0.8B model.
pub struct Reconciled {
  ///| GGUF architecture string.
  arch : String
  ///| Block layers that actually carry tensors.
  layers : Array[Int]
  ///| Layers with an attention projection.
  attn_layers : Array[Int]
  ///| Layers with an SSM path.
  ssm_layers : Array[Int]
  ///| block_count as declared in the GGUF metadata.
  declared_block_count : Int
  ///| embedding_length from metadata.
  embedding_length : Int
  ///| head_count from metadata.
  head_count : Int
  ///| head_count_kv from metadata.
  head_count_kv : Int
  ///| attention.key_length from metadata (the head dimension).
  key_length : Int
  ///| attention.value_length from metadata.
  value_length : Int
  ///| feed_forward_length from metadata.
  feed_forward_length : Int
  ///| context_length from metadata.
  context_length : Int
  ///| Per-layer recurrent flags as declared by the metadata.
  declared_recurrent : Array[Bool]
  ///| Total bytes of all tensor payloads.
  total_weight_bytes : Int
}

///| head_dim from the GGUF's own key/value length.
pub fn reconciled_head_dim(r : Reconciled) -> Int {
  if r.key_length > 0 { r.key_length } else { r.value_length }
}

///| True when the 0.8B GGUF is present on this machine.
///| The model file lives outside the repository (it is an 800 MB artifact), so
///| tests report its absence explicitly instead of passing silently.
pub fn qwen08b_gguf_present() -> Bool {
  let pb = gg_path_bytes(QWEN08B_GGUF)
  @ffi.moonku_file_size(pb, QWEN08B_GGUF.length()) > 0L
}

///| Read the GGUF and reconcile the facts the plan depends on.
pub fn reconcile_qwen08b(path : String) -> Reconciled? {
  match read_gguf_meta(path, GGUF_HEAD_BYTES) {
    None => None
    Some(m) => {
      let prefix = m.arch + "."
      let mut total = 0
      for t in m.tensors { total = total + tensor_bytes(t) }
      Some({
        arch: m.arch,
        layers: gguf_layer_indices(m),
        attn_layers: gguf_attention_layers(m),
        ssm_layers: gguf_ssm_layers(m),
        declared_block_count: gguf_int(m, prefix + "block_count"),
        embedding_length: gguf_int(m, prefix + "embedding_length"),
        head_count: gguf_int(m, prefix + "attention.head_count"),
        head_count_kv: gguf_int(m, prefix + "attention.head_count_kv"),
        key_length: gguf_int(m, prefix + "attention.key_length"),
        value_length: gguf_int(m, prefix + "attention.value_length"),
        feed_forward_length: gguf_int(m, prefix + "feed_forward_length"),
        context_length: gguf_int(m, prefix + "context_length"),
        declared_recurrent: gguf_bool_array(m, prefix + "attention.recurrent_layers"),
        total_weight_bytes: total,
      })
    }
  }
}

///| A readable one-line summary of the reconciliation.
pub fn reconciled_summary(r : Reconciled) -> String {
  "arch=" + r.arch +
  " layers=" + r.layers.length().to_string() +
  " (declared " + r.declared_block_count.to_string() + ")" +
  " attn_layers=" + r.attn_layers.length().to_string() +
  " ssm_layers=" + r.ssm_layers.length().to_string() +
  " dim=" + r.embedding_length.to_string() +
  " heads=" + r.head_count.to_string() + "/" + r.head_count_kv.to_string() +
  " head_dim=" + reconciled_head_dim(r).to_string() +
  " ffn=" + r.feed_forward_length.to_string() +
  " ctx=" + r.context_length.to_string() +
  " weight_bytes=" + r.total_weight_bytes.to_string()
}

///| True when the metadata's recurrent flags agree with the tensor inventory
///| for the layers the file actually ships.
pub fn recurrent_flags_agree(r : Reconciled) -> Bool {
  let flags = r.declared_recurrent
  if flags.length() < r.layers.length() { return false }
  for l in r.layers {
    if l < 0 || l >= flags.length() { return false }
    let declared_recurrent = flags[l]
    let tensor_has_ssm = contains_int(r.ssm_layers, l)
    if declared_recurrent != tensor_has_ssm { return false }
  }
  true
}