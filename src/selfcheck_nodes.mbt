///| L43 Phase 2: node-based selfcheck helpers.
///| C1/C2 checks are driven by ModelSpec tensor_roles and feature nodes;
///| no architecture-name branches live in selfcheck.mbt.

fn sc_find_byte(s : String, target : Int) -> Int {
  for i in 0..<s.length() {
    if s[i].to_int() == target { return i }
  }
  -1
}

fn sc_slice(s : String, from : Int, to : Int) -> String {
  let a = if from < 0 { 0 } else { from }
  let b = if to > s.length() { s.length() } else { to }
  let mut out = ""
  let mut i = a
  while i < b {
    out = out + (s[i].to_int()).unsafe_to_char().to_string()
    i += 1
  }
  out
}

fn sc_starts_with(s : String, pre : String) -> Bool {
  if pre.length() > s.length() { return false }
  for i in 0..<pre.length() {
    if s[i] != pre[i] { return false }
  }
  true
}

///| Glob matcher supporting '*' anywhere; tensor role patterns are small.
fn sc_glob_match(pat : String, s : String) -> Bool {
  let star = sc_find_byte(pat, 42)
  if star < 0 { return pat == s }
  let prefix = sc_slice(pat, 0, star)
  if !sc_starts_with(s, prefix) { return false }
  let rest = sc_slice(pat, star + 1, pat.length())
  let mut i = prefix.length()
  while i <= s.length() {
    if sc_glob_match(rest, sc_slice(s, i, s.length())) { return true }
    i += 1
  }
  false
}

fn sc_matching_names(snap : LazySnapshot, pattern : String) -> Array[String] {
  let out : Array[String] = []
  for t in snap.tensors {
    if sc_glob_match(pattern, t.name) { out.push(t.name) }
  }
  out
}

fn sc_role_present(snap : LazySnapshot, spec : @engine.ModelSpec,
                   role_name : String) -> Bool {
  for rb in spec.tensor_roles {
    if @engine.role_name(rb.role) == role_name {
      return sc_matching_names(snap, rb.pattern).length() > 0
    }
  }
  false
}

///| Required role bindings resolved from spec.tensor_roles -> actual tensors.
pub fn sc_roles_presence(snap : LazySnapshot, spec : @engine.ModelSpec)
  -> (Bool, String) {
  let mut required = 0
  let mut missing = 0
  let mut missing_names = ""
  for rb in spec.tensor_roles {
    if rb.required {
      required += 1
      if sc_matching_names(snap, rb.pattern).length() == 0 {
        missing += 1
        if missing <= 6 {
          if missing_names.length() > 0 { missing_names = missing_names + "," }
          missing_names = missing_names + @engine.role_name(rb.role)
        }
      }
    }
  }
  let suffix = if missing > 0 { " [" + missing_names + "]" } else { "" }
  (missing == 0,
   "roles=" + required.to_string() + " missing=" + missing.to_string() + suffix)
}

fn sc_check_role_inner_dim(snap : LazySnapshot, spec : @engine.ModelSpec,
                           role_name : String, dim : Int) -> Bool {
  for rb in spec.tensor_roles {
    if @engine.role_name(rb.role) == role_name {
      let names = sc_matching_names(snap, rb.pattern)
      if names.length() == 0 { return true }
      for n in names {
        match lazy_dims(snap, n) {
          Some(d) => if d.length() < 2 || d[0] != dim { return false }
          None => return false
        }
      }
      return true
    }
  }
  true
}

fn sc_check_expert_role_dims(snap : LazySnapshot, spec : @engine.ModelSpec,
                             role_name : String, expert_ffn : Int,
                             expert_count : Int) -> Bool {
  for rb in spec.tensor_roles {
    if @engine.role_name(rb.role) == role_name {
      let names = sc_matching_names(snap, rb.pattern)
      if names.length() == 0 { return true }
      for n in names {
        match lazy_dims(snap, n) {
          Some(d) => {
            // Expert slice layout: [dim, ffn_exp, E] (gate/up), fused
            // [dim, 2*ffn_exp, E] (gate_up), or transposed down [ffn_exp, dim, E].
            let inner_ok = d.length() >= 3 && d[2] == expert_count &&
              ((d[0] == spec.common.dim &&
                (d[1] == expert_ffn || d[1] == expert_ffn * 2)) ||
               (d[0] == expert_ffn && d[1] == spec.common.dim))
            if !inner_ok { return false }
          }
          None => return false
        }
      }
      return true
    }
  }
  true
}

fn sc_role_first_dims(snap : LazySnapshot, spec : @engine.ModelSpec,
                      role_name : String) -> Array[Int]? {
  for rb in spec.tensor_roles {
    if @engine.role_name(rb.role) == role_name {
      let names = sc_matching_names(snap, rb.pattern)
      if names.length() > 0 { return lazy_dims(snap, names[0]) }
    }
  }
  None
}

///| Generic C2 dimension coherence + feature-node metadata checks.
pub fn sc_role_dims(snap : LazySnapshot, spec : @engine.ModelSpec)
  -> (Bool, String) {
  let emb_ok = match sc_role_first_dims(snap, spec, "token_embd") {
    Some(d) => d.length() >= 2 && d[0] == spec.common.dim &&
               d[1] == spec.common.vocab
    None => false
  }
  let qkv_ok = sc_check_role_inner_dim(snap, spec, "attn_q", spec.common.dim) &&
               sc_check_role_inner_dim(snap, spec, "attn_k", spec.common.dim) &&
               sc_check_role_inner_dim(snap, spec, "attn_v", spec.common.dim)
  let exps_ok = match spec.ffn {
    @engine.FfnSpec::Moe(m) =>
      sc_check_expert_role_dims(snap, spec, "ffn_gate_exps",
                                m.expert_ffn, m.expert_count) &&
      sc_check_expert_role_dims(snap, spec, "ffn_up_exps",
                                m.expert_ffn, m.expert_count) &&
      sc_check_expert_role_dims(snap, spec, "ffn_down_exps",
                                m.expert_ffn, m.expert_count)
    _ => true
  }
  let rope_ok = match spec.attention.rope.kind {
    @engine.RopeKind::SectionedNeoX => {
      let mut sum = 0
      for s in spec.attention.rope.sections { sum = sum + s }
      spec.attention.rope.dim_count > 0 &&
      spec.attention.rope.dim_count <= spec.attention.head_dim &&
      sum * 2 == spec.attention.rope.dim_count
    }
    _ => true
  }
  let idx_ok = if spec.extras.indexer_heads > 0 {
    sc_role_present(snap, spec, "indexer.q_proj")
  } else { true }
  let ssm_ok = match spec.state.kind {
    @engine.StateKind::Gdn | @engine.StateKind::DeltaSsm =>
      spec.state.ssm_state > 0 && spec.state.ssm_group > 0 &&
      spec.state.ssm_inner > 0 && sc_role_present(snap, spec, "ssm_conv1d")
    _ => true
  }
  let ple_ok = if spec.embedding.has_ple {
    sc_role_present(snap, spec, "ple_conv1d")
  } else { true }
  let ok = emb_ok && qkv_ok && exps_ok && rope_ok && idx_ok && ssm_ok && ple_ok
  let detail = "emb=" + emb_ok.to_string() + " qkv=" + qkv_ok.to_string() +
    " exps=" + exps_ok.to_string() + " rope=" + rope_ok.to_string() +
    " idx=" + idx_ok.to_string() + " ssm=" + ssm_ok.to_string() +
    " ple=" + ple_ok.to_string()
  (ok, detail)
}

pub fn sc_node_is_sigmoid_moe(spec : @engine.ModelSpec) -> Bool {
  let router_ok = match spec.ffn {
    @engine.FfnSpec::Moe(m) => m.router == "sigmoid"
    _ => false
  }
  let state_ok = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let schedule_ok = match spec.schedule {
    @engine.ScheduleSpec::Uniform => true
    _ => false
  }
  let residual_ok = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  router_ok && state_ok && schedule_ok && residual_ok
}

pub fn sc_node_is_delta_ssm(spec : @engine.ModelSpec) -> Bool {
  match spec.state.kind {
    @engine.StateKind::DeltaSsm => true
    _ => false
  }
}

///| C1 feature node: HyperConnection and/or PLE metadata + role presence.
pub fn sc_node_hcple(snap : LazySnapshot, spec : @engine.ModelSpec)
  -> (Bool, Bool, String) {
  let has_hc = match spec.residual {
    @engine.ResidualSpec::HyperConnection(_) => true
    _ => false
  }
  if !has_hc && !spec.embedding.has_ple {
    return (false, true, "not applicable")
  }
  let mut hc_ok = true
  let mut hc_detail = "hc=none"
  if has_hc {
    hc_ok = snap.hc_count > 0 && snap.hc_low_rank > 0 &&
            sc_role_present(snap, spec, "hc_attn_norm") &&
            sc_role_present(snap, spec, "hc_ffn_norm")
    hc_detail = "hc=" + snap.hc_count.to_string() + "/" +
                snap.hc_low_rank.to_string()
  }
  let mut ple_ok = true
  let mut ple_detail = "ple=none"
  if spec.embedding.has_ple {
    ple_ok = snap.ple_layer >= 0 && snap.ple_ngram > 0 &&
             snap.ple_conv_kernel > 0 &&
             snap.ple_offsets.length() == snap.ple_vocab.length() &&
             snap.ple_mult.length() == snap.ple_ngram &&
             sc_role_present(snap, spec, "ple_key") &&
             sc_role_present(snap, spec, "ple_conv1d")
    ple_detail = "ple_layer=" + snap.ple_layer.to_string() +
      " ngram=" + snap.ple_ngram.to_string() +
      " k=" + snap.ple_conv_kernel.to_string() +
      " heads=" + snap.ple_vocab.length().to_string() +
      " offs=" + snap.ple_offsets.length().to_string() +
      " mult=" + snap.ple_mult.length().to_string()
  }
  (true, hc_ok && ple_ok, hc_detail + " " + ple_detail)
}

///| C3 node: replay the first ffn_gate_exps role tensor twice.
pub fn sc_node_replay(snap : LazySnapshot, spec : @engine.ModelSpec)
  -> (Bool, Bool, String) {
  let is_moe = match spec.ffn {
    @engine.FfnSpec::Moe(_) => true
    _ => false
  }
  if !is_moe {
    return (false, true, "no MoE expert role")
  }
  let mut target = ""
  for rb in spec.tensor_roles {
    if @engine.role_name(rb.role) == "ffn_gate_exps" {
      let names = sc_matching_names(snap, rb.pattern)
      if names.length() > 0 { target = names[0] }
      break
    }
  }
  if target.length() == 0 {
    return (false, true, "no ffn_gate_exps tensor role match")
  }
  let a = lazy_expert_slice(snap, target, 0)
  let b = lazy_expert_slice(snap, target, 0)
  guard a is Some(x) && b is Some(y) else {
    return (true, false, target + " expert slice unreadable")
  }
  if x.length() == 0 || x.length() != y.length() {
    return (true, false, target + " empty or mismatched slice")
  }
  let mut identical = true
  let mut finite = true
  let mut nonzero = 0
  for i in 0..<x.length() {
    if x[i].reinterpret_as_uint() != y[i].reinterpret_as_uint() {
      identical = false
    }
    if !x[i].is_finite() { finite = false }
    if x[i] != (0.0 : Float) { nonzero = nonzero + 1 }
  }
  let ok = identical && finite && nonzero > 0
  (true, ok, "tensor=" + target + " elems=" + x.length().to_string() +
   " bit_identical=" + identical.to_string() +
   " finite=" + finite.to_string() +
   " nonzero=" + nonzero.to_string())
}

///| C4 feature-node routing checks.
pub fn sc_node_route(snap : LazySnapshot, spec : @engine.ModelSpec)
  -> (Bool, String) {
  let is_moe = match spec.ffn {
    @engine.FfnSpec::Moe(_) => true
    _ => false
  }
  if !is_moe {
    return (true, "skipped (dense FFN)")
  }
  if sc_node_is_delta_ssm(spec) {
    let a = Array::make(snap.dim, (0.0 : Float))
    let b = Array::make(snap.dim, (0.0 : Float))
    for i in 0..<snap.dim {
      a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
      b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
    }
    let ra = q4_route_layer(snap, 1, a)
    let rb = q4_route_layer(snap, 1, b)
    guard ra is Some((ea, wa)) && rb is Some((eb, wb)) else {
      return (false, "delta_ssm router read failed")
    }
    let k = snap.expert_used
    let mut ok = ea.length() == k && eb.length() == k
    for e in ea { if e < 0 || e >= snap.expert_count { ok = false } }
    for e in eb { if e < 0 || e >= snap.expert_count { ok = false } }
    let mut finite = true
    let mut sa : Float = 0.0
    let mut sb : Float = 0.0
    for w in wa {
      if !w.is_finite() { finite = false }
      sa = sa + w
    }
    for w in wb {
      if !w.is_finite() { finite = false }
      sb = sb + w
    }
    if ea == eb { ok = false }
    ok = ok && finite
    return (ok, "router=delta_ssm top-" + k.to_string() +
            " finite=" + finite.to_string() +
            " distinct=" + (ea != eb).to_string() +
            " sumA=" + sa.to_string() + " sumB=" + sb.to_string() +
            " expertsA=" + @debug.to_string(ea))
  }
  let sigmoid = match spec.ffn {
    @engine.FfnSpec::Moe(m) => m.router == "sigmoid"
    _ => false
  }
  if !(sigmoid && sc_node_is_sigmoid_moe(spec) &&
       sc_role_present(snap, spec, "exp_probs_b")) {
    return (true, "skipped (router style not sigmoid-top-k)")
  }
  let a = Array::make(snap.dim, (0.0 : Float))
  let b = Array::make(snap.dim, (0.0 : Float))
  for i in 0..<snap.dim {
    a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
    b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
  }
  let (ea, wa) = hv_route(snap, 1, a)
  let (eb, wb) = hv_route(snap, 1, b)
  let mut ok = ea.length() == snap.expert_used && eb.length() == snap.expert_used
  for e in ea { if e < 0 || e >= snap.expert_count { ok = false } }
  for e in eb { if e < 0 || e >= snap.expert_count { ok = false } }
  let mut finite = true
  for w in wa { if !w.is_finite() { finite = false } }
  for w in wb { if !w.is_finite() { finite = false } }
  if ea == eb { ok = false }
  ok = ok && finite
  (ok, "router=sigmoid top-" + snap.expert_used.to_string() +
   " finite=" + finite.to_string() +
   " distinct=" + (ea != eb).to_string() +
   " expertsA=" + @debug.to_string(ea))
}

test "L43 selfcheck nodes: dense tiny fixture roles, dims, and node coverage" {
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
  assert_true(sc_glob_match("blk.*.attn_q.weight", "blk.0.attn_q.weight"))
  assert_true(!sc_glob_match("blk.*.attn_q.weight", "blk.0.attn_k.weight"))
  let (roles_ok, roles_detail) = sc_roles_presence(snap, spec)
  assert_true(roles_ok)
  let (dims_ok, dims_detail) = sc_role_dims(snap, spec)
  assert_true(dims_ok)
  let (hc_applicable, hc_ok, _) = sc_node_hcple(snap, spec)
  assert_true(!hc_applicable && hc_ok)
  let (replay_covered, replay_ok, _) = sc_node_replay(snap, spec)
  assert_true(!replay_covered && replay_ok)
  let (route_ok, _) = sc_node_route(snap, spec)
  assert_true(route_ok)
  println("L43 SELFCHECK NODES TINY: " + roles_detail + " | " + dims_detail)
}
