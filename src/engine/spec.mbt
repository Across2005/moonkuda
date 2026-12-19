///| L42 Phase 0: declarative ModelSpec schema (v1), validation and JSON dump.
///|
///| Pure metadata: describes computation semantics (tree path, schedule,
///| attention/rope, state, FFN/MoE, residual, embedding, extras) and does NOT
///| select residency/kernel/backend policy. Existing forward paths are
///| untouched in Phase 0.

///| Schema version for the serialized ModelSpec JSON.
pub const MODEL_SPEC_SCHEMA_VERSION : Int = 1

///| One validation issue with a stable path (e.g. "schedule.loops").
pub(all) struct SpecError {
  path : String
  message : String
}

///| Layer schedule tree node (LayerKind itself is defined in arch_spec.mbt).
pub(all) enum ScheduleSpec {
  Uniform
  Hybrid(HybridSchedule)
  Looped(LoopSpec)
}

pub(all) struct HybridSchedule {
  ///| Layer kind indexed by layer id; length == common.layers.
  layer_kinds : Array[LayerKind]
}

pub(all) struct LoopSpec {
  physical_layers : Int
  loops : Int
  ///| Apply the shared final RMSNorm after every loop (Nanbeige).
  norm_per_loop : Bool
}

///| Attention computational family.
pub(all) enum AttentionKind {
  Gqa
  GqaQsa
}

///| Projection layout.
pub(all) enum QkvLayout {
  Separate
  ///| attn_q carries [q | gate] interleaved per head (qwen35 full-attn).
  FusedQGate
  ///| Recurrent/SSM projection fused qkv+gate or split qkv+gate.
  FusedQkvGate
}

///| Rotary embedding family.
pub(all) enum RopeKind {
  None
  FullNeoX
  PartialNeoX
  SectionedNeoX
  FreqTable
}

pub(all) struct RopeSpec {
  kind : RopeKind
  theta : Float
  dim_count : Int
  sections : Array[Int]
}

pub(all) struct AttentionSpec {
  kind : AttentionKind
  qkv_layout : QkvLayout
  n_heads : Int
  n_kv : Int
  head_dim : Int
  qk_norm : Bool
  v_norm : Bool
  attention_gate : Bool
  causal : Bool
  rope : RopeSpec
}

///| Recurrent / KV state family.
pub(all) enum StateKind {
  KvOnly
  Gdn
  DeltaSsm
}

pub(all) struct StateSpec {
  kind : StateKind
  ssm_state : Int
  ssm_group : Int
  ssm_dt_rank : Int
  ssm_inner : Int
  ssm_conv : Int
  ///| Recurrent-layer projection uses fused attn_qkv_gate; false = split qkv+gate.
  fused_qkv_gate : Bool
}

pub(all) enum FfnActivation {
  SiLU
  GELU
  GEGLU
}

pub(all) struct DenseFfnSpec {
  activation : FfnActivation
  gated : Bool
  fused_gate_up : Bool
}

pub(all) struct MoeFfnSpec {
  activation : FfnActivation
  expert_count : Int
  expert_used : Int
  expert_ffn : Int
  router : String
  weights_norm : Bool
  gating : Int
  scale : Float
  shared_expert : Bool
  per_layer_ffn : Array[Int]
}

pub(all) enum FfnSpec {
  Dense(DenseFfnSpec)
  Moe(MoeFfnSpec)
}

pub(all) struct HcSpec {
  count : Int
  low_rank : Int
}

pub(all) enum ResidualSpec {
  Standard
  HyperConnection(HcSpec)
}

pub(all) struct EmbeddingSpec {
  tied_lm_head : Bool
  has_lm_head_tensor : Bool
  has_ple : Bool
  ple_dim : Int
  ple_layer : Int
  ple_ngram : Int
  ple_heads_per_ngram : Int
  ple_conv_kernel : Int
}

pub(all) struct ExtrasSpec {
  rope_freqs : Bool
  indexer_heads : Int
  excluded_blocks : Array[Int]
}

pub(all) struct RoleBinding {
  role : TensorRole
  pattern : String
  required : Bool
}

pub(all) struct CommonSpec {
  dim : Int
  ffn : Int
  vocab : Int
  ///| Executable layers (physical layers for Looped; trunk layers for MTP MoE).
  layers : Int
  ///| Layers declared by source metadata (kept for reconciliation diagnostics).
  declared_layers : Int
  context : Int
  eps : Float
}

pub(all) struct ModelSpec {
  schema_version : Int
  arch_id : String
  tree_path : Array[String]
  common : CommonSpec
  schedule : ScheduleSpec
  attention : AttentionSpec
  state : StateSpec
  ffn : FfnSpec
  residual : ResidualSpec
  embedding : EmbeddingSpec
  extras : ExtrasSpec
  tokenizer : String
  tensor_roles : Array[RoleBinding]
}

///| Number of physical/executable layers for non-looped models, or the logical
///| layer count (physical_layers * loops) for Looped models.
pub fn spec_logical_layers(spec : ModelSpec) -> Int {
  match spec.schedule {
    Looped(l) => l.physical_layers * l.loops
    _ => spec.common.layers
  }
}

///| Number of logical KV-bearing layers for resource sizing.
pub fn spec_kv_layers(spec : ModelSpec) -> Int {
  match spec.schedule {
    Looped(l) => l.physical_layers * l.loops
    Hybrid(h) => {
      let mut n = 0
      for k in h.layer_kinds {
        match k {
          FullAttention => n = n + 1
          Recurrent => ()
        }
      }
      n
    }
    Uniform => spec.common.layers
  }
}

///| Join the tree path with "/".
pub fn spec_tree_path(spec : ModelSpec) -> String {
  let mut out = ""
  for i, p in spec.tree_path {
    if i > 0 { out = out + "/" }
    out = out + p
  }
  out
}

fn spec_bool(b : Bool) -> String {
  if b { "true" } else { "false" }
}

fn spec_activation_name(a : FfnActivation) -> String {
  match a {
    SiLU => "silu"
    GELU => "gelu"
    GEGLU => "geglu"
  }
}

fn spec_schedule_name(s : ScheduleSpec) -> String {
  match s {
    Uniform => "uniform"
    Hybrid(h) => {
      let mut a = 0
      let mut r = 0
      for k in h.layer_kinds {
        match k {
          FullAttention => a = a + 1
          Recurrent => r = r + 1
        }
      }
      "hybrid(attn=" + a.to_string() + ",recurrent=" + r.to_string() + ")"
    }
    Looped(l) =>
      "looped(physical=" + l.physical_layers.to_string() +
      ",loops=" + l.loops.to_string() +
      ",norm_per_loop=" + spec_bool(l.norm_per_loop) + ")"
  }
}

fn spec_attention_name(a : AttentionSpec) -> String {
  let kind = match a.kind {
    Gqa => "gqa"
    GqaQsa => "gqa_qsa"
  }
  let layout = match a.qkv_layout {
    Separate => "qkvo"
    FusedQGate => "fused_q_gate"
    FusedQkvGate => "fused_qkv_gate"
  }
  let rk = match a.rope.kind {
    None => "none"
    FullNeoX => "full"
    PartialNeoX => "partial"
    SectionedNeoX => "sectioned"
    FreqTable => "freq_table"
  }
  kind + "/" + layout + "/rope=" + rk + "(" + a.rope.dim_count.to_string() + ")"
}

fn spec_ffn_name(f : FfnSpec) -> String {
  match f {
    Dense(d) => "dense(" + spec_activation_name(d.activation) + ")"
    Moe(m) =>
      "moe(e=" + m.expert_count.to_string() + "/" + m.expert_used.to_string() +
      ",ffn=" + m.expert_ffn.to_string() + ",router=" + m.router +
      ",shared=" + spec_bool(m.shared_expert) + ")"
  }
}

fn spec_residual_name(r : ResidualSpec) -> String {
  match r {
    Standard => "standard"
    HyperConnection(h) =>
      "hc(" + h.count.to_string() + "/" + h.low_rank.to_string() + ")"
  }
}

fn spec_state_name(k : StateKind) -> String {
  match k {
    KvOnly => "kv"
    Gdn => "gdn"
    DeltaSsm => "delta_ssm"
  }
}

///| Human-readable one-line summary for logs and specdump.
pub fn spec_summary(spec : ModelSpec) -> String {
  let layer_info = spec.common.layers.to_string() +
    "(declared=" + spec.common.declared_layers.to_string() +
    ",logical=" + spec_logical_layers(spec).to_string() + ")"
  "schema=" + spec.schema_version.to_string() +
  " arch=" + spec.arch_id +
  " tree=" + spec_tree_path(spec) +
  " dim=" + spec.common.dim.to_string() +
  " layers=" + layer_info +
  " schedule=" + spec_schedule_name(spec.schedule) +
  " attention=" + spec_attention_name(spec.attention) +
  " state=" + spec_state_name(spec.state.kind) +
  " ffn=" + spec_ffn_name(spec.ffn) +
  " residual=" + spec_residual_name(spec.residual) +
  " tied_lm_head=" + spec_bool(spec.embedding.tied_lm_head) +
  " tokenizer=" + spec.tokenizer +
  " roles=" + spec.tensor_roles.length().to_string()
}

fn spec_has_role(roles : Array[RoleBinding], role : TensorRole) -> Bool {
  let target = role_name(role)
  for r in roles {
    if role_name(r.role) == target { return true }
  }
  false
}

fn spec_err(errs : Array[SpecError], path : String, message : String) -> Unit {
  errs.push({ path, message })
}

///| Validate ModelSpec invariants. Returns an empty array on success.
pub fn validate_model_spec(spec : ModelSpec) -> Array[SpecError] {
  let errs : Array[SpecError] = []
  if spec.schema_version != MODEL_SPEC_SCHEMA_VERSION {
    spec_err(errs, "schema_version",
      "expected " + MODEL_SPEC_SCHEMA_VERSION.to_string() +
      ", got " + spec.schema_version.to_string())
  }
  if spec.arch_id.length() == 0 {
    spec_err(errs, "arch_id", "must be non-empty")
  }
  if spec.tree_path.length() < 2 || spec.tree_path[0] != "decoder" {
    spec_err(errs, "tree_path",
      "must start with decoder/<branch>..., got len=" +
      spec.tree_path.length().to_string())
  }
  if spec.common.dim <= 0 { spec_err(errs, "common.dim", "must be > 0") }
  if spec.common.ffn <= 0 { spec_err(errs, "common.ffn", "must be > 0") }
  if spec.common.vocab <= 0 { spec_err(errs, "common.vocab", "must be > 0") }
  if spec.common.layers <= 0 { spec_err(errs, "common.layers", "must be > 0") }
  if spec.common.eps <= (0.0 : Float) {
    spec_err(errs, "common.eps", "must be > 0")
  }
  if spec.attention.n_heads <= 0 {
    spec_err(errs, "attention.n_heads", "must be > 0")
  }
  if spec.attention.n_kv <= 0 {
    spec_err(errs, "attention.n_kv", "must be > 0")
  }
  if spec.attention.head_dim <= 0 {
    spec_err(errs, "attention.head_dim", "must be > 0")
  }
  if spec.attention.n_heads > 0 && spec.attention.n_kv > 0 &&
    spec.attention.n_heads % spec.attention.n_kv != 0 {
    spec_err(errs, "attention.n_kv", "n_heads must be divisible by n_kv")
  }
  match spec.schedule {
    Uniform =>
      match spec.state.kind {
        KvOnly => ()
        _ => spec_err(errs, "schedule", "Uniform with recurrent state kind is inconsistent")
      }
    Hybrid(h) => {
      if h.layer_kinds.length() != spec.common.layers {
        spec_err(errs, "schedule.layer_kinds",
          "length " + h.layer_kinds.length().to_string() +
          " != common.layers " + spec.common.layers.to_string())
      }
      let mut n_attn = 0
      let mut n_rec = 0
      for k in h.layer_kinds {
        match k {
          FullAttention => n_attn = n_attn + 1
          Recurrent => n_rec = n_rec + 1
        }
      }
      if n_attn == 0 {
        spec_err(errs, "schedule.layer_kinds", "hybrid needs attention layers")
      }
      if n_rec == 0 {
        spec_err(errs, "schedule.layer_kinds", "hybrid needs recurrent layers")
      }
      if n_rec > 0 {
        match spec.state.kind {
          KvOnly => spec_err(errs, "state.kind",
            "hybrid recurrent layers require Gdn or DeltaSsm state")
          _ => ()
        }
      }
    }
    Looped(l) => {
      if l.physical_layers != spec.common.layers {
        spec_err(errs, "schedule.physical_layers",
          "physical_layers " + l.physical_layers.to_string() +
          " != common.layers " + spec.common.layers.to_string())
      }
      if l.loops < 1 {
        spec_err(errs, "schedule.loops", "must be >= 1")
      }
    }
  }
  match spec.state.kind {
    Gdn | DeltaSsm => {
      if spec.state.ssm_state <= 0 {
        spec_err(errs, "state.ssm_state", "must be > 0")
      }
      if spec.state.ssm_group <= 0 {
        spec_err(errs, "state.ssm_group", "must be > 0")
      }
      if spec.state.ssm_dt_rank <= 0 {
        spec_err(errs, "state.ssm_dt_rank", "must be > 0")
      }
      if spec.state.ssm_inner <= 0 {
        spec_err(errs, "state.ssm_inner", "must be > 0")
      }
      if spec.state.ssm_conv <= 0 {
        spec_err(errs, "state.ssm_conv", "must be > 0")
      }
    }
    KvOnly => ()
  }
  match spec.ffn {
    Dense(_) => ()
    Moe(m) => {
      if m.expert_count <= 0 {
        spec_err(errs, "ffn.expert_count", "must be > 0")
      }
      if m.expert_used <= 0 || m.expert_used > m.expert_count {
        spec_err(errs, "ffn.expert_used", "must be in 1..=expert_count")
      }
      if m.expert_ffn <= 0 {
        spec_err(errs, "ffn.expert_ffn", "must be > 0")
      }
      if m.router.length() == 0 {
        spec_err(errs, "ffn.router", "must be non-empty")
      }
      if m.per_layer_ffn.length() > 0 &&
        m.per_layer_ffn.length() != spec.common.layers {
        spec_err(errs, "ffn.per_layer_ffn", "length must be 0 or common.layers")
      }
      for i, v in m.per_layer_ffn {
        if v <= 0 {
          spec_err(errs, "ffn.per_layer_ffn[" + i.to_string() + "]", "must be > 0")
        }
      }
    }
  }
  match spec.residual {
    Standard => ()
    HyperConnection(h) => {
      if h.count <= 0 { spec_err(errs, "residual.count", "must be > 0") }
      if h.low_rank <= 0 { spec_err(errs, "residual.low_rank", "must be > 0") }
    }
  }
  if spec.embedding.has_ple {
    if spec.embedding.ple_dim <= 0 {
      spec_err(errs, "embedding.ple_dim", "must be > 0")
    }
    if spec.embedding.ple_layer < 0 {
      spec_err(errs, "embedding.ple_layer", "must be >= 0")
    }
    if spec.embedding.ple_ngram <= 0 {
      spec_err(errs, "embedding.ple_ngram", "must be > 0")
    }
    if spec.embedding.ple_conv_kernel <= 0 {
      spec_err(errs, "embedding.ple_conv_kernel", "must be > 0")
    }
  }
  if !spec.embedding.tied_lm_head && !spec.embedding.has_lm_head_tensor {
    spec_err(errs, "embedding.lm_head", "untied model must declare an lm_head tensor")
  }
  if spec.extras.indexer_heads < 0 {
    spec_err(errs, "extras.indexer_heads", "must be >= 0")
  }
  if spec.extras.indexer_heads > 0 {
    match spec.attention.kind {
      GqaQsa => ()
      Gqa => spec_err(errs, "attention.kind", "indexer_heads > 0 requires GqaQsa")
    }
  }
  if spec.attention.rope.dim_count < 0 ||
    spec.attention.rope.dim_count > spec.attention.head_dim {
    spec_err(errs, "attention.rope.dim_count", "must be within 0..=head_dim")
  }
  if spec.tensor_roles.length() == 0 {
    spec_err(errs, "tensor_roles", "must declare at least one role binding")
  }
  for i, rb in spec.tensor_roles {
    if rb.pattern.length() == 0 {
      spec_err(errs, "tensor_roles[" + i.to_string() + "].pattern", "must be non-empty")
    }
  }
  if !spec_has_role(spec.tensor_roles, TokenEmbedding) {
    spec_err(errs, "tensor_roles", "missing required TokenEmbedding role")
  }
  if !spec_has_role(spec.tensor_roles, OutputNorm) {
    spec_err(errs, "tensor_roles", "missing required OutputNorm role")
  }
  match spec.ffn {
    Moe(_) =>
      if !spec_has_role(spec.tensor_roles, FfnGateInp) {
        spec_err(errs, "tensor_roles", "MoE missing FfnGateInp role")
      }
    Dense(_) => ()
  }
  errs
}

fn json_str(s : String) -> String {
  let mut out = "\""
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c == 34 {
      out = out + "\\\""
    } else if c == 92 {
      out = out + "\\\\"
    } else if c == 10 {
      out = out + "\\n"
    } else if c == 13 {
      out = out + "\\r"
    } else if c == 9 {
      out = out + "\\t"
    } else {
      out = out + (c).unsafe_to_char().to_string()
    }
  }
  out + "\""
}

fn json_bool(b : Bool) -> String {
  if b { "true" } else { "false" }
}

fn json_str_array(a : Array[String]) -> String {
  let mut out = "["
  for i, x in a {
    if i > 0 { out = out + "," }
    out = out + json_str(x)
  }
  out + "]"
}

fn json_int_array(a : Array[Int]) -> String {
  let mut out = "["
  for i, x in a {
    if i > 0 { out = out + "," }
    out = out + x.to_string()
  }
  out + "]"
}

fn json_float(f : Float) -> String {
  if !f.is_finite() { return "null" }
  f.to_string()
}

fn json_role(r : TensorRole) -> String {
  json_str(role_name(r))
}

fn json_layer_kind(k : LayerKind) -> String {
  match k {
    FullAttention => "\"full_attention\""
    Recurrent => "\"recurrent\""
  }
}

fn json_schedule(s : ScheduleSpec) -> String {
  match s {
    Uniform => "{\"kind\":\"uniform\"}"
    Hybrid(h) => {
      let mut kinds = "["
      for i, k in h.layer_kinds {
        if i > 0 { kinds = kinds + "," }
        kinds = kinds + json_layer_kind(k)
      }
      kinds = kinds + "]"
      "{\"kind\":\"hybrid\",\"layer_kinds\":" + kinds + "}"
    }
    Looped(l) =>
      "{\"kind\":\"looped\",\"physical_layers\":" + l.physical_layers.to_string() +
      ",\"loops\":" + l.loops.to_string() +
      ",\"norm_per_loop\":" + json_bool(l.norm_per_loop) + "}"
  }
}

fn json_rope_kind(k : RopeKind) -> String {
  match k {
    None => "\"none\""
    FullNeoX => "\"full_neox\""
    PartialNeoX => "\"partial_neox\""
    SectionedNeoX => "\"sectioned_neox\""
    FreqTable => "\"freq_table\""
  }
}

fn json_attn_kind(k : AttentionKind) -> String {
  match k {
    Gqa => "\"gqa\""
    GqaQsa => "\"gqa_qsa\""
  }
}

fn json_qkv_layout(l : QkvLayout) -> String {
  match l {
    Separate => "\"separate\""
    FusedQGate => "\"fused_q_gate\""
    FusedQkvGate => "\"fused_qkv_gate\""
  }
}

fn json_state_kind(k : StateKind) -> String {
  match k {
    KvOnly => "\"kv_only\""
    Gdn => "\"gdn\""
    DeltaSsm => "\"delta_ssm\""
  }
}

fn json_activation(a : FfnActivation) -> String {
  match a {
    SiLU => "\"silu\""
    GELU => "\"gelu\""
    GEGLU => "\"geglu\""
  }
}

fn json_attention(a : AttentionSpec) -> String {
  "{\"kind\":" + json_attn_kind(a.kind) +
  ",\"qkv_layout\":" + json_qkv_layout(a.qkv_layout) +
  ",\"n_heads\":" + a.n_heads.to_string() +
  ",\"n_kv\":" + a.n_kv.to_string() +
  ",\"head_dim\":" + a.head_dim.to_string() +
  ",\"qk_norm\":" + json_bool(a.qk_norm) +
  ",\"v_norm\":" + json_bool(a.v_norm) +
  ",\"attention_gate\":" + json_bool(a.attention_gate) +
  ",\"causal\":" + json_bool(a.causal) +
  ",\"rope\":{\"kind\":" + json_rope_kind(a.rope.kind) +
  ",\"theta\":" + json_float(a.rope.theta) +
  ",\"dim_count\":" + a.rope.dim_count.to_string() +
  ",\"sections\":" + json_int_array(a.rope.sections) + "}}"
}

fn json_state(s : StateSpec) -> String {
  "{\"kind\":" + json_state_kind(s.kind) +
  ",\"ssm_state\":" + s.ssm_state.to_string() +
  ",\"ssm_group\":" + s.ssm_group.to_string() +
  ",\"ssm_dt_rank\":" + s.ssm_dt_rank.to_string() +
  ",\"ssm_inner\":" + s.ssm_inner.to_string() +
  ",\"ssm_conv\":" + s.ssm_conv.to_string() +
  ",\"fused_qkv_gate\":" + json_bool(s.fused_qkv_gate) + "}"
}

fn json_ffn(f : FfnSpec) -> String {
  match f {
    Dense(d) =>
      "{\"kind\":\"dense\",\"activation\":" + json_activation(d.activation) +
      ",\"gated\":" + json_bool(d.gated) +
      ",\"fused_gate_up\":" + json_bool(d.fused_gate_up) + "}"
    Moe(m) =>
      "{\"kind\":\"moe\",\"activation\":" + json_activation(m.activation) +
      ",\"expert_count\":" + m.expert_count.to_string() +
      ",\"expert_used\":" + m.expert_used.to_string() +
      ",\"expert_ffn\":" + m.expert_ffn.to_string() +
      ",\"router\":" + json_str(m.router) +
      ",\"weights_norm\":" + json_bool(m.weights_norm) +
      ",\"gating\":" + m.gating.to_string() +
      ",\"scale\":" + json_float(m.scale) +
      ",\"shared_expert\":" + json_bool(m.shared_expert) +
      ",\"per_layer_ffn\":" + json_int_array(m.per_layer_ffn) + "}"
  }
}

fn json_residual(r : ResidualSpec) -> String {
  match r {
    Standard => "{\"kind\":\"standard\"}"
    HyperConnection(h) =>
      "{\"kind\":\"hyper_connection\",\"count\":" + h.count.to_string() +
      ",\"low_rank\":" + h.low_rank.to_string() + "}"
  }
}

fn json_embedding(e : EmbeddingSpec) -> String {
  "{\"tied_lm_head\":" + json_bool(e.tied_lm_head) +
  ",\"has_lm_head_tensor\":" + json_bool(e.has_lm_head_tensor) +
  ",\"has_ple\":" + json_bool(e.has_ple) +
  ",\"ple_dim\":" + e.ple_dim.to_string() +
  ",\"ple_layer\":" + e.ple_layer.to_string() +
  ",\"ple_ngram\":" + e.ple_ngram.to_string() +
  ",\"ple_heads_per_ngram\":" + e.ple_heads_per_ngram.to_string() +
  ",\"ple_conv_kernel\":" + e.ple_conv_kernel.to_string() + "}"
}

fn json_extras(x : ExtrasSpec) -> String {
  "{\"rope_freqs\":" + json_bool(x.rope_freqs) +
  ",\"indexer_heads\":" + x.indexer_heads.to_string() +
  ",\"excluded_blocks\":" + json_int_array(x.excluded_blocks) + "}"
}

fn json_roles(rs : Array[RoleBinding]) -> String {
  let mut out = "["
  for i, r in rs {
    if i > 0 { out = out + "," }
    out = out + "{\"role\":" + json_role(r.role) +
      ",\"pattern\":" + json_str(r.pattern) +
      ",\"required\":" + json_bool(r.required) + "}"
  }
  out + "]"
}

///| Serialize the ModelSpec as schema v1 JSON.
pub fn spec_to_json(spec : ModelSpec) -> String {
  "{\"schema_version\":" + spec.schema_version.to_string() +
  ",\"arch_id\":" + json_str(spec.arch_id) +
  ",\"tree_path\":" + json_str_array(spec.tree_path) +
  ",\"common\":{\"dim\":" + spec.common.dim.to_string() +
    ",\"ffn\":" + spec.common.ffn.to_string() +
    ",\"vocab\":" + spec.common.vocab.to_string() +
    ",\"layers\":" + spec.common.layers.to_string() +
    ",\"declared_layers\":" + spec.common.declared_layers.to_string() +
    ",\"context\":" + spec.common.context.to_string() +
    ",\"eps\":" + json_float(spec.common.eps) + "}" +
  ",\"schedule\":" + json_schedule(spec.schedule) +
  ",\"attention\":" + json_attention(spec.attention) +
  ",\"state\":" + json_state(spec.state) +
  ",\"ffn\":" + json_ffn(spec.ffn) +
  ",\"residual\":" + json_residual(spec.residual) +
  ",\"embedding\":" + json_embedding(spec.embedding) +
  ",\"extras\":" + json_extras(spec.extras) +
  ",\"tokenizer\":" + json_str(spec.tokenizer) +
  ",\"tensor_roles\":" + json_roles(spec.tensor_roles) + "}"
}

///| Construct a SpecError (public helper for external legacy resolvers).
pub fn spec_error(path : String, message : String) -> SpecError {
  { path, message }
}


///| Build a minimal valid ModelSpec for validation tests (whitebox).
fn spec_unit_sample() -> ModelSpec {
  {
    schema_version: MODEL_SPEC_SCHEMA_VERSION,
    arch_id: "unit",
    tree_path: ["decoder", "uniform", "dense", "unit"],
    common: { dim: 32, ffn: 64, vocab: 128, layers: 2, declared_layers: 2,
      context: 0, eps: 0.00001 },
    schedule: Uniform,
    attention: {
      kind: Gqa,
      qkv_layout: Separate,
      n_heads: 4,
      n_kv: 2,
      head_dim: 8,
      qk_norm: false,
      v_norm: false,
      attention_gate: false,
      causal: true,
      rope: { kind: FullNeoX, theta: 10000.0, dim_count: 8, sections: [] },
    },
    state: { kind: KvOnly, ssm_state: 0, ssm_group: 0, ssm_dt_rank: 0,
      ssm_inner: 0, ssm_conv: 0, fused_qkv_gate: false },
    ffn: Dense({ activation: SiLU, gated: true, fused_gate_up: false }),
    residual: Standard,
    embedding: { tied_lm_head: true, has_lm_head_tensor: false, has_ple: false,
      ple_dim: 0, ple_layer: -1, ple_ngram: 0, ple_heads_per_ngram: 0,
      ple_conv_kernel: 0 },
    extras: { rope_freqs: false, indexer_heads: 0, excluded_blocks: [] },
    tokenizer: "gpt2_bpe",
    tensor_roles: [
      { role: TokenEmbedding, pattern: "token_embd.weight", required: true },
      { role: OutputNorm, pattern: "output_norm.weight", required: true },
    ],
  }
}

test "L42 spec validate: accepts minimal sample and reports paths" {
  let spec = spec_unit_sample()
  assert_eq(validate_model_spec(spec).length(), 0)
  assert_eq(spec_tree_path(spec), "decoder/uniform/dense/unit")
  assert_eq(spec_logical_layers(spec), 2)
  let bad_heads = { ..spec, attention: { ..spec.attention, n_kv: 0 } }
  let errs = validate_model_spec(bad_heads)
  let mut found = false
  for e in errs {
    if e.path == "attention.n_kv" { found = true }
  }
  assert_eq(found, true)
}

test "L42 spec validate: catches hybrid/moe/loop invariants" {
  let spec = spec_unit_sample()
  let bad_loop = { ..spec,
    schedule: Looped({ physical_layers: 1, loops: 0, norm_per_loop: true }),
  }
  let mut saw_phys = false
  let mut saw_loops = false
  for e in validate_model_spec(bad_loop) {
    if e.path == "schedule.physical_layers" { saw_phys = true }
    if e.path == "schedule.loops" { saw_loops = true }
  }
  assert_eq(saw_phys, true)
  assert_eq(saw_loops, true)
  let bad_moe = { ..spec,
    schedule: Uniform,
    ffn: Moe({
      activation: SiLU,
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
  for e in validate_model_spec(bad_moe) {
    if e.path == "ffn.expert_used" { saw_used = true }
    if e.path == "tensor_roles" && e.message.contains("FfnGateInp") {
      saw_gate_inp = true
    }
  }
  assert_eq(saw_used, true)
  assert_eq(saw_gate_inp, true)
}