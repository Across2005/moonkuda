///| EngineProfile: the auto-derived model shape for the MoE supply chain
///| (L25-O1). Every number the streaming layer needs — widths, per-layer
///| FFN kind, per-tensor expert dtypes and slice sizes, and the per-token
///| byte budget — comes from the GGUF metadata, not from per-model
///| literals. The L19 mixed-quant lesson (a wrong dtype can match the host
///| while both are wrong) is why dtypes and slice bytes are first-class
///| profile fields, not dispatch-site reads.

///| Per-layer FFN kind, decided by tensor presence.
pub enum FfnKind {
  DenseFfn
  MoeFfn
}

///| The MoE supply geometry of one layer (zeros for dense layers).
pub struct MoeLayerInfo {
  gate_type : Int
  up_type : Int
  down_type : Int
  gate_slice : Int
  up_slice : Int
  down_slice : Int
}

///| Everything the streaming pipeline may need to know about one model.
pub struct EngineProfile {
  arch : String
  dim : Int
  n_heads : Int
  n_kv : Int
  head_dim : Int
  ffn : Int
  ffn_expert : Int
  n_experts : Int
  topk : Int
  vocab : Int
  rope_base : Float
  eps : Float
  scale : Float
  tied : Bool
  ///| Trunk layers only: a layer counts iff it carries attention-or-SSM
  ///| tensors AND an FFN (dense or MoE). MTP draft blocks (blk.40.nextn.*)
  ///| carry neither at their own prefix and drop out.
  n_layers : Int
  layer_ids : Array[Int]
  recurrent : Array[Bool]
  ffn_kinds : Array[FfnKind]
  moe : Array[MoeLayerInfo]
  ///| Largest single expert slice across all layers (reader slot size).
  max_slice_bytes : Int
  ///| topk x (gate+up+down) summed over all MoE layers (Int64: the model
  ///| byte budgets exceed Int32 once multiplied by layers).
  bytes_per_token : Int64
}

///| Derive the profile from parsed GGUF metadata. Unknown architectures are
///| rejected, never defaulted (O1-4).
///| Expert slice bytes for a 3D quantized expert tensor, computed on
///| Int64 (tensor_elems multiplies dims in Int32 and overflows on
///| 2048x512x256 — discovered by the L25 qwen4exp profile test).
///| Bytes of ONE expert slice: dims [d0, d1, E] stores E experts of
///| d0xd1 elements contiguously, so the per-expert block math runs on
///| d0*d1 elements directly — NO division by E (that was a units bug,
///| and q4exp's first-round bpt=0 came from tensor_bytes missing the
///| IQ1_S=19 branch, not from overflow). Int64 chain throughout.
///| Returns 0 for unsupported types (supply chain rejects at upload).
fn profile_slice_bytes(t : GgufTensor, n_exp : Int) -> Int {
  if t.dims.length() != 3 || n_exp <= 0 { return 0 }
  let ne : Int64 = t.dims[0].to_int64() * t.dims[1].to_int64()
  let per : Int64 = match t.ggml_type {
    0 => ne * 4L
    1 => ne * 2L
    8 => (ne / 32L) * 34L
    12 => (ne / 256L) * 144L
    14 => (ne / 256L) * 210L
    19 => (ne / 256L) * 50L
    30 => ne * 2L
    _ => 0L
  }
  if per <= 0L || per > 2147483000L { return 0 }
  per.to_int()
}

///| Layer i is a MoE FFN layer (blackbox-testable predicate: the enum
///| constructors are package-private).
pub fn profile_is_moe(p : EngineProfile, i : Int) -> Bool {
  match p.ffn_kinds[i] {
    MoeFfn => true
    DenseFfn => false
  }
}

///| GGUF metadata schema names the legacy streaming profile understands.
///| Kept as a match table; forward/serving decisions use ModelSpec features.
pub fn profile_arch_supported(arch : String) -> Bool {
  match arch {
    "qwen35" | "hy_v3" | "qwen4exp" => true
    _ => false
  }
}

pub fn profile_from_gguf(m : GgufMeta) -> Result[EngineProfile, String] {
  if !profile_arch_supported(m.arch) {
    return Err("unknown arch: " + m.arch)
  }
  let prefix = m.arch + "."
  let ids_all = gguf_layer_indices(m)
  let ssm = gguf_ssm_layers(m)
  // MTP/draft blocks are excluded from the trunk: they carry blk.N.nextn.*
  // tensors (P2-09 decision: qwen4exp n_layer = block_count - nextn).
  let ids : Array[Int] = []
  let rec : Array[Bool] = []
  let kinds : Array[FfnKind] = []
  let moe : Array[MoeLayerInfo] = []
  let mut max_slice = 0
  let mut bpt : Int64 = 0L
  for l in ids_all {
    let pre = "blk." + l.to_string() + "."
    let a1 = gguf_tensor(m, pre + "attn_q.weight") is Some(_)
    let a2 = gguf_tensor(m, pre + "attn_qkv_gate.weight") is Some(_)
    let is_attn = a1 || a2
    let is_ssm = contains_int(ssm, l)
    let nextn_key = "blk." + l.to_string() + ".nextn."
    let mut is_mtp = false
    for t in m.tensors {
      if t.name.contains(nextn_key) { is_mtp = true; break }
    }
    if is_mtp { continue }
    let ge = match gguf_tensor(m, pre + "ffn_gate_exps.weight") { Some(t) => Some(t); None => None }
    let dense = gguf_tensor(m, pre + "ffn_gate.weight") is Some(_)
    if !(is_attn || is_ssm) { continue }
    if ge is None && !dense { continue }
    ids.push(l)
    rec.push(is_ssm)
    match ge {
      Some(t) => {
        let ne = if t.dims.length() == 3 && t.dims[2] > 0 { t.dims[2] } else { 0 }
        let gs = profile_slice_bytes(t, ne)
        let us = match gguf_tensor(m, pre + "ffn_up_exps.weight") { Some(u) => profile_slice_bytes(u, ne); None => 0 }
        let ds = match gguf_tensor(m, pre + "ffn_down_exps.weight") { Some(d) => profile_slice_bytes(d, ne); None => 0 }
        let ut = match gguf_tensor(m, pre + "ffn_up_exps.weight") { Some(u) => u.ggml_type; None => 0 }
        let dt = match gguf_tensor(m, pre + "ffn_down_exps.weight") { Some(d) => d.ggml_type; None => 0 }
        kinds.push(MoeFfn)
        moe.push({ gate_type: t.ggml_type, up_type: ut, down_type: dt,
                   gate_slice: gs, up_slice: us, down_slice: ds })
        if gs > max_slice { max_slice = gs }
        if us > max_slice { max_slice = us }
        if ds > max_slice { max_slice = ds }
      }
      None => {
        kinds.push(DenseFfn)
        moe.push({ gate_type: 0, up_type: 0, down_type: 0,
                   gate_slice: 0, up_slice: 0, down_slice: 0 })
      }
    }
  }
  let mut vocab = 0
  match gguf_tensor(m, "token_embd.weight") {
    Some(t) => { if t.dims.length() == 2 { vocab = t.dims[1] } }
    None => ()
  }
  let kl = gguf_int(m, prefix + "attention.key_length")
  let vl = gguf_int(m, prefix + "attention.value_length")
  let hd = if kl > 0 { kl } else { vl }
  // gguf_int yields -1 for absent keys: a model without MoE metadata has
  // zero experts, not negative ones. Normalize the three supply fields.
  let nz = fn(x : Int) -> Int { if x < 0 { 0 } else { x } }
  let topk = nz(gguf_int(m, prefix + "expert_used_count"))
  for ml in moe {
    if ml.gate_slice > 0 {
      bpt = bpt + (topk.to_int64() * (ml.gate_slice.to_int64() + ml.up_slice.to_int64() + ml.down_slice.to_int64()))
    }
  }
  Ok({
    arch: m.arch,
    dim: gguf_int(m, prefix + "embedding_length"),
    n_heads: gguf_int(m, prefix + "attention.head_count"),
    n_kv: gguf_int(m, prefix + "attention.head_count_kv"),
    head_dim: hd,
    ffn: gguf_int(m, prefix + "feed_forward_length"),
    ffn_expert: nz(gguf_int(m, prefix + "expert_feed_forward_length")),
    n_experts: nz(gguf_int(m, prefix + "expert_count")),
    topk: topk,
    vocab: vocab,
    rope_base: gguf_float(m, prefix + "rope.freq_base"),
    eps: gguf_float(m, prefix + "attention.layer_norm_rms_epsilon"),
    scale: gguf_float(m, prefix + "expert_weights_scale"),
    tied: gguf_tensor(m, "output.weight") is None,
    n_layers: ids.length(),
    layer_ids: ids,
    recurrent: rec,
    ffn_kinds: kinds,
    moe: moe,
    max_slice_bytes: max_slice,
    bytes_per_token: bpt,
  })
}
