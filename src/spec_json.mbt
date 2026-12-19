///| L42 Phase 1: parse/serialize ModelSpec schema v1 JSON and read
///| `<snapshot>.spec.json` sidecars. Kept in the main package because core/json
///| is imported there; no forward path is touched.

#derive(Debug)
suberror SpecParseError {
  SpecParseError(String)
}

fn[T] spp_fail(msg : String) -> T raise SpecParseError {
  raise SpecParseError(msg)
}

fn spp_obj(j : Json, path : String) -> Map[String, Json] raise SpecParseError {
  match j {
    Object(m) => m
    _ => spp_fail("expected object at " + path)
  }
}

fn spp_field(j : Json, path : String, key : String) -> Json raise SpecParseError {
  let m = spp_obj(j, path)
  match m.get(key) {
    Some(v) => v
    None => spp_fail("missing " + path + "." + key)
  }
}

fn spp_str(j : Json, path : String) -> String raise SpecParseError {
  match j {
    String(s) => s
    _ => spp_fail("expected string at " + path)
  }
}

fn spp_bool(j : Json, path : String) -> Bool raise SpecParseError {
  match j {
    True => true
    False => false
    _ => spp_fail("expected bool at " + path)
  }
}

fn spp_int(j : Json, path : String) -> Int raise SpecParseError {
  match j {
    Number(n, ..) => n.to_int()
    _ => spp_fail("expected number at " + path)
  }
}

fn spp_float(j : Json, path : String) -> Float raise SpecParseError {
  match j {
    Number(n, ..) => Float::from_double(n)
    _ => spp_fail("expected number at " + path)
  }
}

fn spp_str_array(j : Json, path : String) -> Array[String] raise SpecParseError {
  match j {
    Array(a) => {
      let out : Array[String] = []
      for i, v in a {
        out.push(spp_str(v, path + "[" + i.to_string() + "]"))
      }
      out
    }
    _ => spp_fail("expected array at " + path)
  }
}

fn spp_int_array(j : Json, path : String) -> Array[Int] raise SpecParseError {
  match j {
    Array(a) => {
      let out : Array[Int] = []
      for i, v in a {
        out.push(spp_int(v, path + "[" + i.to_string() + "]"))
      }
      out
    }
    _ => spp_fail("expected array at " + path)
  }
}

fn spp_schedule(j : Json, path : String) -> @engine.ScheduleSpec raise SpecParseError {
  let kind = spp_str(spp_field(j, path, "kind"), path + ".kind")
  if kind == "uniform" {
    return @engine.ScheduleSpec::Uniform
  }
  if kind == "looped" {
    return @engine.ScheduleSpec::Looped({
      physical_layers: spp_int(spp_field(j, path, "physical_layers"),
        path + ".physical_layers"),
      loops: spp_int(spp_field(j, path, "loops"), path + ".loops"),
      norm_per_loop: spp_bool(spp_field(j, path, "norm_per_loop"),
        path + ".norm_per_loop"),
    })
  }
  if kind == "hybrid" {
    let kinds_raw = match spp_field(j, path, "layer_kinds") {
      Array(a) => a
      _ => spp_fail("expected array at " + path + ".layer_kinds")
    }
    let kinds : Array[@engine.LayerKind] = []
    for i, v in kinds_raw {
      let k = spp_str(v, path + ".layer_kinds[" + i.to_string() + "]")
      if k == "full_attention" {
        kinds.push(@engine.LayerKind::FullAttention)
      } else if k == "recurrent" {
        kinds.push(@engine.LayerKind::Recurrent)
      } else {
        spp_fail("unknown layer kind \"" + k + "\" at " + path + ".layer_kinds")
      }
    }
    return @engine.ScheduleSpec::Hybrid({ layer_kinds: kinds })
  }
  spp_fail("unknown schedule kind \"" + kind + "\" at " + path + ".kind")
}

fn spp_rope(j : Json, path : String) -> @engine.RopeSpec raise SpecParseError {
  let kind_s = spp_str(spp_field(j, path, "kind"), path + ".kind")
  let kind : @engine.RopeKind = if kind_s == "none" {
    @engine.RopeKind::None
  } else if kind_s == "full_neox" {
    @engine.RopeKind::FullNeoX
  } else if kind_s == "partial_neox" {
    @engine.RopeKind::PartialNeoX
  } else if kind_s == "sectioned_neox" {
    @engine.RopeKind::SectionedNeoX
  } else if kind_s == "freq_table" {
    @engine.RopeKind::FreqTable
  } else {
    spp_fail("unknown rope kind \"" + kind_s + "\" at " + path + ".kind")
  }
  {
    kind,
    theta: spp_float(spp_field(j, path, "theta"), path + ".theta"),
    dim_count: spp_int(spp_field(j, path, "dim_count"), path + ".dim_count"),
    sections: spp_int_array(spp_field(j, path, "sections"), path + ".sections"),
  }
}

fn spp_attention(j : Json, path : String) -> @engine.AttentionSpec raise SpecParseError {
  let kind_s = spp_str(spp_field(j, path, "kind"), path + ".kind")
  let kind : @engine.AttentionKind = if kind_s == "gqa" {
    @engine.AttentionKind::Gqa
  } else if kind_s == "gqa_qsa" {
    @engine.AttentionKind::GqaQsa
  } else {
    spp_fail("unknown attention kind \"" + kind_s + "\" at " + path + ".kind")
  }
  let layout_s = spp_str(spp_field(j, path, "qkv_layout"), path + ".qkv_layout")
  let qkv_layout : @engine.QkvLayout = if layout_s == "separate" {
    @engine.QkvLayout::Separate
  } else if layout_s == "fused_q_gate" {
    @engine.QkvLayout::FusedQGate
  } else if layout_s == "fused_qkv_gate" {
    @engine.QkvLayout::FusedQkvGate
  } else {
    spp_fail("unknown qkv_layout \"" + layout_s + "\" at " + path + ".qkv_layout")
  }
  {
    kind,
    qkv_layout,
    n_heads: spp_int(spp_field(j, path, "n_heads"), path + ".n_heads"),
    n_kv: spp_int(spp_field(j, path, "n_kv"), path + ".n_kv"),
    head_dim: spp_int(spp_field(j, path, "head_dim"), path + ".head_dim"),
    qk_norm: spp_bool(spp_field(j, path, "qk_norm"), path + ".qk_norm"),
    v_norm: spp_bool(spp_field(j, path, "v_norm"), path + ".v_norm"),
    attention_gate: spp_bool(spp_field(j, path, "attention_gate"),
      path + ".attention_gate"),
    causal: spp_bool(spp_field(j, path, "causal"), path + ".causal"),
    rope: spp_rope(spp_field(j, path, "rope"), path + ".rope"),
  }
}

fn spp_state(j : Json, path : String) -> @engine.StateSpec raise SpecParseError {
  let kind_s = spp_str(spp_field(j, path, "kind"), path + ".kind")
  let kind : @engine.StateKind = if kind_s == "kv_only" {
    @engine.StateKind::KvOnly
  } else if kind_s == "gdn" {
    @engine.StateKind::Gdn
  } else if kind_s == "delta_ssm" {
    @engine.StateKind::DeltaSsm
  } else {
    spp_fail("unknown state kind \"" + kind_s + "\" at " + path + ".kind")
  }
  {
    kind,
    ssm_state: spp_int(spp_field(j, path, "ssm_state"), path + ".ssm_state"),
    ssm_group: spp_int(spp_field(j, path, "ssm_group"), path + ".ssm_group"),
    ssm_dt_rank: spp_int(spp_field(j, path, "ssm_dt_rank"),
      path + ".ssm_dt_rank"),
    ssm_inner: spp_int(spp_field(j, path, "ssm_inner"), path + ".ssm_inner"),
    ssm_conv: spp_int(spp_field(j, path, "ssm_conv"), path + ".ssm_conv"),
    fused_qkv_gate: spp_bool(spp_field(j, path, "fused_qkv_gate"),
      path + ".fused_qkv_gate"),
  }
}

fn spp_activation(s : String, path : String) -> @engine.FfnActivation raise SpecParseError {
  if s == "silu" {
    @engine.FfnActivation::SiLU
  } else if s == "gelu" {
    @engine.FfnActivation::GELU
  } else if s == "geglu" {
    @engine.FfnActivation::GEGLU
  } else {
    spp_fail("unknown activation \"" + s + "\" at " + path)
  }
}

fn spp_ffn(j : Json, path : String) -> @engine.FfnSpec raise SpecParseError {
  let kind = spp_str(spp_field(j, path, "kind"), path + ".kind")
  let act_s = spp_str(spp_field(j, path, "activation"), path + ".activation")
  let activation = spp_activation(act_s, path + ".activation")
  if kind == "dense" {
    return @engine.FfnSpec::Dense({
      activation,
      gated: spp_bool(spp_field(j, path, "gated"), path + ".gated"),
      fused_gate_up: spp_bool(spp_field(j, path, "fused_gate_up"),
        path + ".fused_gate_up"),
    })
  }
  if kind == "moe" {
    return @engine.FfnSpec::Moe({
      activation,
      expert_count: spp_int(spp_field(j, path, "expert_count"),
        path + ".expert_count"),
      expert_used: spp_int(spp_field(j, path, "expert_used"),
        path + ".expert_used"),
      expert_ffn: spp_int(spp_field(j, path, "expert_ffn"),
        path + ".expert_ffn"),
      router: spp_str(spp_field(j, path, "router"), path + ".router"),
      weights_norm: spp_bool(spp_field(j, path, "weights_norm"),
        path + ".weights_norm"),
      gating: spp_int(spp_field(j, path, "gating"), path + ".gating"),
      scale: spp_float(spp_field(j, path, "scale"), path + ".scale"),
      shared_expert: spp_bool(spp_field(j, path, "shared_expert"),
        path + ".shared_expert"),
      per_layer_ffn: spp_int_array(spp_field(j, path, "per_layer_ffn"),
        path + ".per_layer_ffn"),
    })
  }
  spp_fail("unknown ffn kind \"" + kind + "\" at " + path + ".kind")
}

fn spp_residual(j : Json, path : String) -> @engine.ResidualSpec raise SpecParseError {
  let kind = spp_str(spp_field(j, path, "kind"), path + ".kind")
  if kind == "standard" {
    return @engine.ResidualSpec::Standard
  }
  if kind == "hyper_connection" {
    return @engine.ResidualSpec::HyperConnection({
      count: spp_int(spp_field(j, path, "count"), path + ".count"),
      low_rank: spp_int(spp_field(j, path, "low_rank"), path + ".low_rank"),
    })
  }
  spp_fail("unknown residual kind \"" + kind + "\" at " + path + ".kind")
}

fn spp_embedding(j : Json, path : String) -> @engine.EmbeddingSpec raise SpecParseError {
  {
    tied_lm_head: spp_bool(spp_field(j, path, "tied_lm_head"),
      path + ".tied_lm_head"),
    has_lm_head_tensor: spp_bool(spp_field(j, path, "has_lm_head_tensor"),
      path + ".has_lm_head_tensor"),
    has_ple: spp_bool(spp_field(j, path, "has_ple"), path + ".has_ple"),
    ple_dim: spp_int(spp_field(j, path, "ple_dim"), path + ".ple_dim"),
    ple_layer: spp_int(spp_field(j, path, "ple_layer"), path + ".ple_layer"),
    ple_ngram: spp_int(spp_field(j, path, "ple_ngram"), path + ".ple_ngram"),
    ple_heads_per_ngram: spp_int(spp_field(j, path, "ple_heads_per_ngram"),
      path + ".ple_heads_per_ngram"),
    ple_conv_kernel: spp_int(spp_field(j, path, "ple_conv_kernel"),
      path + ".ple_conv_kernel"),
  }
}

fn spp_extras(j : Json, path : String) -> @engine.ExtrasSpec raise SpecParseError {
  {
    rope_freqs: spp_bool(spp_field(j, path, "rope_freqs"), path + ".rope_freqs"),
    indexer_heads: spp_int(spp_field(j, path, "indexer_heads"),
      path + ".indexer_heads"),
    excluded_blocks: spp_int_array(spp_field(j, path, "excluded_blocks"),
      path + ".excluded_blocks"),
  }
}

fn spp_roles(j : Json, path : String) -> Array[@engine.RoleBinding] raise SpecParseError {
  let arr = match j {
    Array(a) => a
    _ => spp_fail("expected array at " + path)
  }
  let out : Array[@engine.RoleBinding] = []
  for i, v in arr {
    let p = path + "[" + i.to_string() + "]"
    let role_s = spp_str(spp_field(v, p, "role"), p + ".role")
    let role = match @engine.tensor_role_from_name(role_s) {
      Some(r) => r
      None => spp_fail("unknown tensor role \"" + role_s + "\" at " + p + ".role")
    }
    out.push({
      role,
      pattern: spp_str(spp_field(v, p, "pattern"), p + ".pattern"),
      required: spp_bool(spp_field(v, p, "required"), p + ".required"),
    })
  }
  out
}

fn spp_spec_root(j : Json) -> @engine.ModelSpec raise SpecParseError {
  let path = "spec"
  let common_j = spp_field(j, path, "common")
  let common : @engine.CommonSpec = {
    dim: spp_int(spp_field(common_j, path + ".common", "dim"),
      path + ".common.dim"),
    ffn: spp_int(spp_field(common_j, path + ".common", "ffn"),
      path + ".common.ffn"),
    vocab: spp_int(spp_field(common_j, path + ".common", "vocab"),
      path + ".common.vocab"),
    layers: spp_int(spp_field(common_j, path + ".common", "layers"),
      path + ".common.layers"),
    declared_layers: spp_int(spp_field(common_j, path + ".common",
      "declared_layers"), path + ".common.declared_layers"),
    context: spp_int(spp_field(common_j, path + ".common", "context"),
      path + ".common.context"),
    eps: spp_float(spp_field(common_j, path + ".common", "eps"),
      path + ".common.eps"),
  }
  let spec : @engine.ModelSpec = {
    schema_version: spp_int(spp_field(j, path, "schema_version"),
      path + ".schema_version"),
    arch_id: spp_str(spp_field(j, path, "arch_id"), path + ".arch_id"),
    tree_path: spp_str_array(spp_field(j, path, "tree_path"), path + ".tree_path"),
    common,
    schedule: spp_schedule(spp_field(j, path, "schedule"), path + ".schedule"),
    attention: spp_attention(spp_field(j, path, "attention"), path + ".attention"),
    state: spp_state(spp_field(j, path, "state"), path + ".state"),
    ffn: spp_ffn(spp_field(j, path, "ffn"), path + ".ffn"),
    residual: spp_residual(spp_field(j, path, "residual"), path + ".residual"),
    embedding: spp_embedding(spp_field(j, path, "embedding"), path + ".embedding"),
    extras: spp_extras(spp_field(j, path, "extras"), path + ".extras"),
    tokenizer: spp_str(spp_field(j, path, "tokenizer"), path + ".tokenizer"),
    tensor_roles: spp_roles(spp_field(j, path, "tensor_roles"),
      path + ".tensor_roles"),
  }
  spec
}

///| Parse and validate a schema v1 ModelSpec JSON string.
pub fn parse_model_spec_json(text : String) -> Result[@engine.ModelSpec, String] {
  let j = @json.parse(text) catch {
    (_ : @json.ParseError) => return Err("invalid JSON syntax")
  }
  let spec = spp_spec_root(j) catch {
    SpecParseError(msg) => return Err(msg)
  }
  let errs = @engine.validate_model_spec(spec)
  if errs.length() > 0 {
    return Err("validation failed: " + errs[0].path + ": " + errs[0].message)
  }
  Ok(spec)
}

///| Read `<path>.spec.json` if present. None when the sidecar does not exist;
///| Some(Err) when it exists but cannot be parsed/validated.
pub fn read_spec_sidecar(path : String) -> Result[@engine.ModelSpec, String]? {
  let side = path + ".spec.json"
  guard lw_read_all(side, 2 * 1024 * 1024) is Some((buf, len)) else {
    return None
  }
  let text = lw_ascii(buf, 0, len)
  Some(parse_model_spec_json(text))
}

///| Sidecar lookup for a loaded snapshot. The caller-visible source path
///| (GIDX `.gidx` / MKW1 `.bin`) takes priority over the weight read path
///| (`snap.path`, which for GIDX points at the original GGUF).
pub fn snapshot_spec_sidecar_path(snap : LazySnapshot) -> String? {
  let src = snap.source_path + ".spec.json"
  if lw_read_all(src, 2 * 1024 * 1024) is Some(_) { return Some(src) }
  if snap.path != snap.source_path {
    let dst = snap.path + ".spec.json"
    if lw_read_all(dst, 2 * 1024 * 1024) is Some(_) { return Some(dst) }
  }
  None
}

pub fn read_spec_sidecar_for_snapshot(snap : LazySnapshot)
  -> Result[@engine.ModelSpec, String]? {
  match read_spec_sidecar(snap.source_path) {
    Some(r) => Some(r)
    None =>
      if snap.path != snap.source_path {
        read_spec_sidecar(snap.path)
      } else {
        None
      }
  }
}

///| Human-readable source label for specdump (sidecar path or "legacy").
pub fn spec_meta_source(path : String, snap : LazySnapshot) -> String {
  match lw_read_all(path + ".spec.json", 2 * 1024 * 1024) {
    Some(_) => path + ".spec.json"
    None =>
      if snap.source_path != path {
        match lw_read_all(snap.source_path + ".spec.json", 2 * 1024 * 1024) {
          Some(_) => snap.source_path + ".spec.json"
          None =>
            if snap.path != path {
              match lw_read_all(snap.path + ".spec.json", 2 * 1024 * 1024) {
                Some(_) => snap.path + ".spec.json"
                None => "legacy resolver"
              }
            } else {
              "legacy resolver"
            }
        }
      } else if snap.path != path {
        match lw_read_all(snap.path + ".spec.json", 2 * 1024 * 1024) {
          Some(_) => snap.path + ".spec.json"
          None => "legacy resolver"
        }
      } else {
        "legacy resolver"
      }
  }
}

///| Whitebox test: roundtrip ModelSpec JSON and sidecar lookup on tiny fixture.
test "L42 spec JSON: parse roundtrip and sidecar uses converter metadata" {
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
  let js = @engine.spec_to_json(spec)
  let parsed = match parse_model_spec_json(js) {
    Ok(s) => s
    Err(e) => {
      println("parse err: " + e)
      assert_eq("parse", "failed")
      return
    }
  }
  assert_eq(@engine.spec_to_json(parsed), js)
  // Tiny converter emits context=max_position_embeddings=64; legacy resolver
  // has context=0. Seeing 64 proves the sidecar path was used.
  assert_eq(spec.common.context, 64)
  assert_eq(read_spec_sidecar("tests/fixtures/nanbeige_tiny.bin") is Some(Ok(_)), true)
}

test "L43 spec sidecar: snapshot source_path lookup and fallback" {
  guard load_lazy("tests/fixtures/nanbeige_tiny.bin") is Some(snap) else {
    assert_eq("load tiny snapshot", "failed")
    return
  }
  assert_eq(snapshot_spec_sidecar_path(snap) is Some(_), true)
  let src_hit = {
    ..snap,
    source_path: "tests/fixtures/nanbeige_tiny.bin",
    path: "tests/fixtures/__missing_weight__.bin",
  }
  assert_eq(read_spec_sidecar_for_snapshot(src_hit) is Some(Ok(_)), true)
  assert_eq(snapshot_spec_sidecar_path(src_hit) is Some(_), true)
  let fallback = {
    ..snap,
    source_path: "tests/fixtures/__missing_source__.gidx",
  }
  assert_eq(read_spec_sidecar_for_snapshot(fallback) is Some(Ok(_)), true)
  assert_eq(snapshot_spec_sidecar_path(fallback) is Some(_), true)
}
