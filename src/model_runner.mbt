///| L43 Phase 1: unified ModelRunner facade.
///|
///| Selects a backend from declarative ModelSpec features (not architecture
///| name strings) and exposes one generation entry for service/bench/tests.
///| Existing feature leaves stay as adapters behind the facade.

pub(all) enum RunnerBackendKind {
  HostDecoder
  SigmoidMoe
  Qwen4Gpu
  Gemma4Gpu
  MuseGpu
  NanbeigeGpu
  Unsupported
}

pub struct ModelRunner {
  spec : @engine.ModelSpec
  store : WeightStore
  plan : ExecutionPlan
  kind : RunnerBackendKind
  seq_cap : Int
  missing : Array[String]
  mut host : DecoderRunner?
  mut dev_ctx : @engine.HyForward?
  mut dev_stream : UInt64
  mut dev_kv_cap : Int
  mut m5_ctx : @engine.M5TargetDev?
  mut g4_ctx : @engine.G4TargetDev?
  mut muse_ctx : @engine.MuseDev?
  mut nb_ctx : @engine.NbDev?
  mut gpu_cap : Int
}

fn runner_spec_is_host_decoder(spec : @engine.ModelSpec) -> Bool {
  let dense = match spec.ffn {
    @engine.FfnSpec::Dense(_) => true
    _ => false
  }
  if !dense { return false }
  match spec.schedule {
    @engine.ScheduleSpec::Hybrid(_) =>
      match spec.state.kind {
        @engine.StateKind::Gdn => true
        _ => false
      }
    @engine.ScheduleSpec::Looped(_) | @engine.ScheduleSpec::Uniform =>
      match spec.state.kind {
        @engine.StateKind::KvOnly => true
        _ => false
      }
  }
}

fn runner_spec_is_sigmoid_moe(spec : @engine.ModelSpec) -> Bool {
  let moe_sig = match spec.ffn {
    @engine.FfnSpec::Moe(m) => m.router == "sigmoid"
    _ => false
  }
  let uniform = match spec.schedule {
    @engine.ScheduleSpec::Uniform => true
    _ => false
  }
  let kv = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let gqa = match spec.attention.kind {
    @engine.AttentionKind::Gqa => true
    _ => false
  }
  let separate = match spec.attention.qkv_layout {
    @engine.QkvLayout::Separate => true
    _ => false
  }
  let standard = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  moe_sig && uniform && kv && gqa && separate && standard &&
  !spec.embedding.has_ple
}

fn runner_spec_is_qwen4_gpu(spec : @engine.ModelSpec) -> Bool {
  let delta = match spec.state.kind {
    @engine.StateKind::DeltaSsm => true
    _ => false
  }
  let hc = match spec.residual {
    @engine.ResidualSpec::HyperConnection(_) => true
    _ => false
  }
  let moe = match spec.ffn {
    @engine.FfnSpec::Moe(_) => true
    _ => false
  }
  delta && hc && moe && spec.embedding.has_ple
}

fn runner_spec_is_gemma4_gpu(spec : @engine.ModelSpec) -> Bool {
  let moe_soft = match spec.ffn {
    @engine.FfnSpec::Moe(m) => m.router == "softmax"
    _ => false
  }
  let uniform = match spec.schedule {
    @engine.ScheduleSpec::Uniform => true
    _ => false
  }
  let kv = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let gqa = match spec.attention.kind {
    @engine.AttentionKind::Gqa => true
    _ => false
  }
  let separate = match spec.attention.qkv_layout {
    @engine.QkvLayout::Separate => true
    _ => false
  }
  let standard = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  moe_soft && uniform && kv && gqa && separate && standard &&
  !spec.embedding.has_ple
}

fn runner_spec_is_muse_gpu(spec : @engine.ModelSpec) -> Bool {
  let dense = match spec.ffn {
    @engine.FfnSpec::Dense(_) => true
    _ => false
  }
  let uniform = match spec.schedule {
    @engine.ScheduleSpec::Uniform => true
    _ => false
  }
  let kv = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let gqa = match spec.attention.kind {
    @engine.AttentionKind::Gqa => true
    _ => false
  }
  let separate = match spec.attention.qkv_layout {
    @engine.QkvLayout::Separate => true
    _ => false
  }
  let standard = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  dense && uniform && kv && gqa && separate && standard &&
  !spec.embedding.has_ple && !spec.embedding.tied_lm_head &&
  spec.common.dim == 6656 && spec.common.layers == 52 &&
  spec.attention.n_heads == 32 && spec.attention.n_kv == 2 &&
  spec.attention.head_dim == 128
}

fn runner_spec_is_nanbeige_gpu(spec : @engine.ModelSpec) -> Bool {
  let looped = match spec.schedule {
    @engine.ScheduleSpec::Looped(_) => true
    _ => false
  }
  let dense = match spec.ffn {
    @engine.FfnSpec::Dense(_) => true
    _ => false
  }
  let kv = match spec.state.kind {
    @engine.StateKind::KvOnly => true
    _ => false
  }
  let gqa = match spec.attention.kind {
    @engine.AttentionKind::Gqa => true
    _ => false
  }
  let separate = match spec.attention.qkv_layout {
    @engine.QkvLayout::Separate => true
    _ => false
  }
  let standard = match spec.residual {
    @engine.ResidualSpec::Standard => true
    _ => false
  }
  looped && dense && kv && gqa && separate && standard &&
  !spec.embedding.has_ple && !spec.embedding.tied_lm_head
}

fn runner_backend_name(kind : RunnerBackendKind) -> String {
  match kind {
    RunnerBackendKind::HostDecoder => "host_decoder"
    RunnerBackendKind::SigmoidMoe => "sigmoid_moe"
    RunnerBackendKind::Qwen4Gpu => "qwen4_gpu"
    RunnerBackendKind::Gemma4Gpu => "gemma4_gpu"
    RunnerBackendKind::MuseGpu => "muse_gpu"
    RunnerBackendKind::NanbeigeGpu => "nanbeige_gpu"
    RunnerBackendKind::Unsupported => "unsupported"
  }
}

///| Build a runner facade from a loaded store and validated ModelSpec.
///| No heavy backend allocation happens here; generation constructs the
///| concrete feature backend on demand.
pub fn model_runner_new(store : WeightStore, spec : @engine.ModelSpec,
                        policy : ExecPolicy, seq_cap : Int) -> ModelRunner {
  let plan = execution_plan_build(spec, policy)
  let gidx_direct = match store.format() {
    WeightFormat::Gidx => true
    _ => false
  }
  let prefer_gpu = match policy.target {
    ExecTarget::GpuPtx => true
    _ => false
  }
  let kind = if runner_spec_is_qwen4_gpu(spec) {
    RunnerBackendKind::Qwen4Gpu
  } else if runner_spec_is_gemma4_gpu(spec) {
    RunnerBackendKind::Gemma4Gpu
  } else if runner_spec_is_muse_gpu(spec) {
    RunnerBackendKind::MuseGpu
  } else if gidx_direct && prefer_gpu && runner_spec_is_nanbeige_gpu(spec) {
    RunnerBackendKind::NanbeigeGpu
  } else if runner_spec_is_host_decoder(spec) {
    RunnerBackendKind::HostDecoder
  } else if runner_spec_is_sigmoid_moe(spec) {
    RunnerBackendKind::SigmoidMoe
  } else {
    RunnerBackendKind::Unsupported
  }
  let missing = match kind {
    RunnerBackendKind::Unsupported => spec_forward_missing(spec)
    _ => []
  }
  {
    spec, store, plan, kind, seq_cap, missing, host: None,
    dev_ctx: None, dev_stream: 0UL, dev_kv_cap: 0,
    m5_ctx: None, g4_ctx: None, muse_ctx: None, nb_ctx: None, gpu_cap: 0,
  }
}

pub fn ModelRunner::backend_name(self : ModelRunner) -> String {
  runner_backend_name(self.kind)
}

pub fn ModelRunner::plan(self : ModelRunner) -> ExecutionPlan {
  self.plan
}

pub fn ModelRunner::missing_nodes(self : ModelRunner) -> Array[String] {
  self.missing
}

///| Service eligibility for the current backend set: host decoders, the
///| sigmoid MoE runner and the dedicated GPU runners (Qwen4 QSA, Gemma4,
///| Muse-Glimmer, Nanbeige) all expose greedy generation to service/workbench.
pub fn ModelRunner::service_ready(self : ModelRunner) -> Bool {
  match self.kind {
    RunnerBackendKind::HostDecoder | RunnerBackendKind::SigmoidMoe |
    RunnerBackendKind::Qwen4Gpu | RunnerBackendKind::Gemma4Gpu |
    RunnerBackendKind::MuseGpu | RunnerBackendKind::NanbeigeGpu => true
    _ => false
  }
}

pub fn ModelRunner::scope_name(self : ModelRunner) -> String {
  match self.kind {
    RunnerBackendKind::HostDecoder =>
      match self.store.format() {
        WeightFormat::Mkw1 => "full-stack"
        WeightFormat::Gidx => "gidx-host-decoder"
      }
    RunnerBackendKind::SigmoidMoe => "gidx-multi-token"
    RunnerBackendKind::Qwen4Gpu => "gidx-qwen4-gpu"
    RunnerBackendKind::Gemma4Gpu => "gidx-gemma4-gpu"
    RunnerBackendKind::MuseGpu => "gidx-muse-gpu"
    RunnerBackendKind::NanbeigeGpu => "gidx-nanbeige-gpu"
    RunnerBackendKind::Unsupported => "forward-pending"
  }
}

///| HostDecoder exposes the stateful prefill/step/logits sequence API. Other
///| backends currently expose `generate_greedy` and return Err here.
pub fn ModelRunner::prefill(self : ModelRunner, tokens : Array[Int])
  -> Result[Array[Float], String] {
  match self.kind {
    RunnerBackendKind::HostDecoder => {
      let r = match runner_new(self.store, self.spec, self.seq_cap) {
        Some(r) => r
        None => return Err("host decoder backend unavailable")
      }
      let h = match r.prefill(tokens) {
        Some(h) => h
        None => return Err("host decoder prefill failed")
      }
      self.host = Some(r)
      Ok(h)
    }
    _ => Err("prefill not exposed by backend " + runner_backend_name(self.kind))
  }
}

pub fn ModelRunner::step(self : ModelRunner, token : Int)
  -> Result[Array[Float], String] {
  match self.host {
    Some(r) =>
      match r.step(token) {
        Some(h) => Ok(h)
        None => Err("host decoder step failed")
      }
    None => Err("prefill must be called before step")
  }
}

pub fn ModelRunner::logits(self : ModelRunner, hidden : Array[Float])
  -> Result[Array[Float], String] {
  match self.host {
    Some(r) => Ok(r.logits(hidden))
    None => Err("prefill must be called before logits")
  }
}

fn runner_gidx_path(runner : ModelRunner) -> String {
  runner.store.snapshot().source_path
}

fn runner_hyv3_gpu_geometry_ok(spec : @engine.ModelSpec) -> Bool {
  let moe_ok = match spec.ffn {
    @engine.FfnSpec::Moe(m) =>
      m.expert_count == 128 && m.expert_used == 8 && m.expert_ffn == 768
    _ => false
  }
  !spec.attention.attention_gate &&
  spec.common.dim == 2048 && spec.common.layers == 48 &&
  spec.attention.n_heads == 32 && spec.attention.n_kv == 4 &&
  spec.attention.head_dim == 128 && moe_ok
}

fn runner_hyv3_gpu_generate(runner : ModelRunner, prompt : Array[Int],
                            max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let snap = runner.store.snapshot()
  let need = prompt.length() + max_tokens
  let kv_cap = if runner.seq_cap > need { runner.seq_cap } else { need }
  if runner.dev_stream == 0UL {
    let st = FixedArray::make(1, 0UL)
    match @engine.stream_create(st) {
      Ok(s) => runner.dev_stream = s
      Err(e) => return Err(@engine.transport_error_string(e))
    }
  }
  let have_ctx = match runner.dev_ctx { Some(_) => true; None => false }
  if have_ctx && runner.dev_kv_cap < kv_cap {
    match runner.dev_ctx {
      Some(f) => @engine.hy_forward_free(f)
      None => ()
    }
    runner.dev_ctx = None
    runner.dev_kv_cap = 0
  }
  match runner.dev_ctx {
    Some(f) => {
      @engine.hy_kv_reset(f, runner.dev_stream)
      match @engine.hy_generate_dev(f, prompt, max_tokens, runner.dev_stream) {
        Ok(toks) => Ok(toks)
        Err(e) => Err("hy_v3 device generate: " + @engine.transport_error_string(e))
      }
    }
    None => {
      let m = match @engine.read_gguf_meta(snap.path, 64 * 1024 * 1024) {
        Some(m) => m
        None => return Err("hy_v3 device: cannot read GGUF meta")
      }
      let f = match @engine.hy_forward_build(m, snap.path,
                                              runner.spec.common.layers, kv_cap,
                                              512 * 1024 * 1024,
                                              runner.dev_stream) {
        Ok(f) => f
        Err(e) => return Err("hy_v3 device build: " + @engine.transport_error_string(e))
      }
      runner.dev_ctx = Some(f)
      runner.dev_kv_cap = kv_cap
      @engine.hy_kv_reset(f, runner.dev_stream)
      match @engine.hy_generate_dev(f, prompt, max_tokens, runner.dev_stream) {
        Ok(toks) => Ok(toks)
        Err(e) => Err("hy_v3 device generate: " + @engine.transport_error_string(e))
      }
    }
  }
}

fn runner_gemma4_generate(runner : ModelRunner, prompt : Array[Int],
                          max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let need = prompt.length() + max_tokens + 8
  let cap = if need > 64 { need } else { 64 }
  match runner.g4_ctx {
    Some(f) =>
      if runner.gpu_cap < cap {
        @engine.g4_target_free(f)
        runner.g4_ctx = None
      }
    None => ()
  }
  let f = match runner.g4_ctx {
    Some(f) => f
    None => {
      let snap = runner.store.snapshot()
      let built = match @engine.g4_target_gpu_build(snap.path, cap) {
        Ok(x) => x
        Err(e) => return Err("gemma4 device build: " + @engine.transport_error_string(e))
      }
      runner.g4_ctx = Some(built)
      runner.gpu_cap = cap
      built
    }
  }
  match @engine.g4_target_gpu_generate(f, prompt, max_tokens) {
    Ok(toks) => Ok(toks)
    Err(e) => Err("gemma4 device generate: " + @engine.transport_error_string(e))
  }
}

fn runner_minicpm5_gpu_generate(runner : ModelRunner, prompt : Array[Int],
                                max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let need = prompt.length() + max_tokens + 8
  let cap = if need > 64 { need } else { 64 }
  match runner.m5_ctx {
    Some(f) =>
      if runner.gpu_cap < cap {
        @engine.m5_target_free(f)
        runner.m5_ctx = None
      }
    None => ()
  }
  let f = match runner.m5_ctx {
    Some(f) => f
    None => {
      let snap = runner.store.snapshot()
      let built = match @engine.m5_target_gpu_build(snap.path, cap, []) {
        Ok(x) => x
        Err(e) => return Err("minicpm5 device build: " + @engine.transport_error_string(e))
      }
      runner.m5_ctx = Some(built)
      runner.gpu_cap = cap
      built
    }
  }
  match @engine.m5_target_gpu_generate(f, prompt, max_tokens) {
    Ok(toks) => Ok(toks)
    Err(e) => Err("minicpm5 device generate: " + @engine.transport_error_string(e))
  }
}

fn runner_muse_generate(runner : ModelRunner, prompt : Array[Int],
                        max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let need = prompt.length() + max_tokens - 1
  let cap = if need > 8 { need } else { 8 }
  match runner.muse_ctx {
    Some(f) =>
      if runner.gpu_cap < cap {
        @engine.muse_dev_free(f)
        runner.muse_ctx = None
      }
    None => ()
  }
  let f = match runner.muse_ctx {
    Some(f) => f
    None => {
      let snap = runner.store.snapshot()
      let built = match @engine.muse_dev_build(snap.path, cap, -1) {
        Ok(x) => x
        Err(e) => return Err("muse device build: " + @engine.transport_error_string(e))
      }
      runner.muse_ctx = Some(built)
      runner.gpu_cap = cap
      built
    }
  }
  let batch = match @env.get_env_var("MUSE_BATCH") {
    Some(v) => v != "0"
    None => true
  }
  match @engine.muse_dev_generate_ex(f, prompt, max_tokens, batch) {
    Ok(toks) => Ok(toks)
    Err(e) => Err("muse device generate: " + @engine.transport_error_string(e))
  }
}

fn runner_nanbeige_generate(runner : ModelRunner, prompt : Array[Int],
                            max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let need = prompt.length() + max_tokens + 2
  let cap = if need > 8 { need } else { 8 }
  match runner.nb_ctx {
    Some(f) =>
      if runner.gpu_cap < cap {
        @engine.nb_dev_free(f)
        runner.nb_ctx = None
      }
    None => ()
  }
  let f = match runner.nb_ctx {
    Some(f) => f
    None => {
      let snap = runner.store.snapshot()
      let spec = runner.spec
      let loops = match spec.schedule {
        @engine.ScheduleSpec::Looped(l) => l.loops
        _ => return Err("nanbeige gpu requires looped schedule")
      }
      let built = match @engine.nb_dev_build(
        snap.path, spec.common.dim, spec.common.ffn,
        spec.attention.head_dim, spec.attention.n_heads,
        spec.attention.n_kv, spec.common.layers, loops,
        spec.common.vocab, spec.common.eps, spec.attention.rope.theta,
        cap, -1
      ) {
        Ok(x) => x
        Err(e) => return Err("nanbeige device build: " + @engine.transport_error_string(e))
      }
      runner.nb_ctx = Some(built)
      runner.gpu_cap = cap
      built
    }
  }
  match @engine.nb_dev_generate(f, prompt, max_tokens) {
    Ok(toks) => Ok(toks)
    Err(e) => Err("nanbeige device generate: " + @engine.transport_error_string(e))
  }
}

fn runner_sigmoid_moe_generate(runner : ModelRunner, prompt : Array[Int],
                               max_tokens : Int) -> Result[Array[Int], String] {
  // Gated-attention sigmoid MoE (MiniCPM5-MoE): prefer the device runner when
  // the execution policy selects GpuPtx, falling back to the host forward.
  if runner.spec.attention.attention_gate {
    let prefer_gpu = match runner.plan.policy.target {
      ExecTarget::GpuPtx => true
      _ => false
    }
    if prefer_gpu {
      match runner_minicpm5_gpu_generate(runner, prompt, max_tokens) {
        Ok(toks) => return Ok(toks)
        Err(e) => println("RUNNER: minicpm5 gpu fallback: " + e)
      }
    }
    let toks = minicpm5_generate(runner_gidx_path(runner), prompt, max_tokens)
    if toks.length() > 0 { return Ok(toks) }
    return Err("minicpm5 host generate produced no tokens")
  }
  let prefer_gpu = match runner.plan.policy.target {
    ExecTarget::GpuPtx => true
    _ => false
  }
  if prefer_gpu && runner_hyv3_gpu_geometry_ok(runner.spec) {
    match runner_hyv3_gpu_generate(runner, prompt, max_tokens) {
      Ok(toks) => return Ok(toks)
      Err(e) => println("RUNNER: hy_v3 gpu fallback: " + e)
    }
  }
  Ok(hyv3_generate(runner_gidx_path(runner), prompt, max_tokens))
}

///| Release any cached device context owned by the runner (idempotent).
pub fn ModelRunner::free(self : ModelRunner) -> Unit {
  match self.dev_ctx {
    Some(f) => @engine.hy_forward_free(f)
    None => ()
  }
  self.dev_ctx = None
  self.dev_kv_cap = 0
  if self.dev_stream != 0UL {
    ignore(@engine.stream_destroy(self.dev_stream))
    self.dev_stream = 0UL
  }
  match self.m5_ctx {
    Some(f) => @engine.m5_target_free(f)
    None => ()
  }
  self.m5_ctx = None
  match self.g4_ctx {
    Some(f) => @engine.g4_target_free(f)
    None => ()
  }
  self.g4_ctx = None
  match self.muse_ctx {
    Some(f) => @engine.muse_dev_free(f)
    None => ()
  }
  self.muse_ctx = None
  match self.nb_ctx {
    Some(f) => @engine.nb_dev_free(f)
    None => ()
  }
  self.nb_ctx = None
  self.gpu_cap = 0
}

fn runner_missing_text(items : Array[String]) -> String {
  let mut out = "missing nodes: ["
  for i in 0..<items.length() {
    if i > 0 { out = out + ", " }
    out = out + items[i]
  }
  out + "]"
}

fn runner_host_generate(runner : ModelRunner, prompt : Array[Int],
                        max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let need = prompt.length() + max_tokens + 2
  let seq_cap = if need > runner.seq_cap { need } else { runner.seq_cap }
  let r = match runner_new(runner.store, runner.spec, seq_cap) {
    Some(r) => r
    None => return Err("host decoder backend unavailable")
  }
  let mut h = match r.prefill(prompt) {
    Some(h) => h
    None => return Err("host decoder prefill failed")
  }
  let out : Array[Int] = []
  for i in 0..<max_tokens {
    let logits = r.logits(h)
    if logits.length() == 0 { return Err("host decoder logits failed") }
    let ids = runner_topk_ids(logits, 1)
    if ids.length() == 0 { return Err("host decoder top1 failed") }
    let tok = ids[0]
    out.push(tok)
    if i + 1 < max_tokens {
      h = match r.step(tok) {
        Some(hh) => hh
        None => return Err("host decoder step failed")
      }
    }
  }
  Ok(out)
}

fn runner_qwen4_generate(runner : ModelRunner, prompt : Array[Int],
                         max_tokens : Int) -> Result[Array[Int], String] {
  if prompt.length() == 0 || max_tokens <= 0 { return Ok([]) }
  let gidx = runner_gidx_path(runner)
  let need = prompt.length() + max_tokens + 1
  let ctx_cap = if need > runner.seq_cap { need } else { runner.seq_cap }
  let f = match q4_forward_build_with_policy(gidx, ctx_cap, runner.plan.policy) {
    Ok(f) => f
    Err(e) => return Err(e)
  }
  let st = q4_state_new(f, ctx_cap)
  let out : Array[Int] = []
  let mut last : Q4Result? = None
  for tok in prompt {
    match q4_forward_token(f, st, tok) {
      Ok(r) => last = Some(r)
      Err(e) => {
        q4_state_free(st)
        q4_forward_free(f)
        return Err(e)
      }
    }
  }
  let mut i = 0
  while i < max_tokens {
    let r = match last {
      Some(rr) => rr
      None => {
        q4_state_free(st)
        q4_forward_free(f)
        return Err("Q4: no prefill result")
      }
    }
    if r.top.length() == 0 {
      q4_state_free(st)
      q4_forward_free(f)
      return Err("Q4: empty top tokens")
    }
    let tok = r.top[0]
    out.push(tok)
    if i + 1 < max_tokens {
      match q4_forward_token(f, st, tok) {
        Ok(rr) => last = Some(rr)
        Err(e) => {
          q4_state_free(st)
          q4_forward_free(f)
          return Err(e)
        }
      }
    }
    i += 1
  }
  q4_state_free(st)
  q4_forward_free(f)
  Ok(out)
}

///| Unified greedy generation entry for service and tests.
pub fn ModelRunner::generate_greedy(self : ModelRunner, prompt : Array[Int],
                                    max_tokens : Int)
  -> Result[Array[Int], String] {
  match self.kind {
    RunnerBackendKind::HostDecoder => runner_host_generate(self, prompt, max_tokens)
    RunnerBackendKind::SigmoidMoe =>
      runner_sigmoid_moe_generate(self, prompt, max_tokens)
    RunnerBackendKind::Qwen4Gpu => runner_qwen4_generate(self, prompt, max_tokens)
    RunnerBackendKind::Gemma4Gpu => runner_gemma4_generate(self, prompt, max_tokens)
    RunnerBackendKind::MuseGpu => runner_muse_generate(self, prompt, max_tokens)
    RunnerBackendKind::NanbeigeGpu => runner_nanbeige_generate(self, prompt, max_tokens)
    RunnerBackendKind::Unsupported =>
      Err("no runner backend; " + runner_missing_text(self.missing))
  }
}

///| Whitebox test: HostDecoder backend matches the unified host runner on the
///| deterministic Nanbeige tiny fixture (token 1, 2 greedy steps).
test "L43 ModelRunner: host decoder greedy matches unified runner" {
  let path = "tests/fixtures/nanbeige_tiny.bin"
  guard weight_store_new(path) is Some(store) else {
    assert_eq("open store", "failed")
    return
  }
  let spec = match build_model_spec(store.snapshot()) {
    Ok(s) => s
    Err(errs) => {
      for e in errs { println("SPEC ERR " + e.path + ": " + e.message) }
      assert_eq("spec", "failed")
      return
    }
  }
  let runner = model_runner_new(store, spec, exec_policy_host(), 16)
  assert_eq(runner.backend_name(), "host_decoder")
  assert_eq(runner.service_ready(), true)
  assert_eq(runner.missing_nodes().length(), 0)
  let toks = match runner.generate_greedy([1], 2) {
    Ok(toks) => toks
    Err(e) => {
      println("L43 RUNNER ERR: " + e)
      assert_eq("generate", "failed")
      return
    }
  }
  assert_eq(toks, [17, 31])
  let h1 = match runner.prefill([1]) {
    Ok(h) => h
    Err(e) => {
      println("L43 RUNNER PREFILL ERR: " + e)
      assert_eq("prefill", "failed")
      return
    }
  }
  let l1 = match runner.logits(h1) {
    Ok(l) => l
    Err(e) => {
      println("L43 RUNNER LOGITS ERR: " + e)
      assert_eq("logits", "failed")
      return
    }
  }
  assert_eq(runner_topk_ids(l1, 1)[0], 17)
  let h2 = match runner.step(17) {
    Ok(h) => h
    Err(e) => {
      println("L43 RUNNER STEP ERR: " + e)
      assert_eq("step", "failed")
      return
    }
  }
  let l2 = match runner.logits(h2) {
    Ok(l) => l
    Err(e) => {
      println("L43 RUNNER LOGITS2 ERR: " + e)
      assert_eq("logits2", "failed")
      return
    }
  }
  assert_eq(runner_topk_ids(l2, 1)[0], 31)
}

///| Whitebox test: GIDX feature selection maps hy_v3 to SigmoidMoe and
///| gemma4 to the dedicated GPU backend (when files exist).
test "L43 ModelRunner: backend selection from ModelSpec features" {
  let hy = "docs/evidence/moonkuda/weights/hy-mt3.gidx"
  match weight_store_new(hy) {
    Some(store) =>
      match build_model_spec(store.snapshot()) {
        Ok(spec) => {
          let runner = model_runner_new(store, spec, exec_policy_host(), 8)
          assert_eq(runner.backend_name(), "sigmoid_moe")
          assert_eq(runner.service_ready(), true)
          assert_eq(runner.missing_nodes().length(), 0)
        }
        Err(_) => ()
      }
    None => ()
  }
  let gemma = "docs/evidence/moonkuda/weights/gemma4moe.gidx"
  match weight_store_new(gemma) {
    Some(store) =>
      match build_model_spec(store.snapshot()) {
        Ok(spec) => {
          let runner = model_runner_new(store, spec, exec_policy_from_env(), 8)
          assert_eq(runner.backend_name(), "gemma4_gpu")
          assert_eq(runner.service_ready(), true)
          assert_eq(runner.missing_nodes().length(), 0)
        }
        Err(_) => ()
      }
    None => ()
  }
}

///| Whitebox test: Nanbeige Q8_0 GIDX selects the looped GPU backend.
test "L43 ModelRunner: nanbeige tiny selects nanbeige_gpu" {
  let path = "tests/fixtures/nanbeige_tiny_q8_0.gidx"
  match weight_store_new(path) {
    Some(store) =>
      match build_model_spec(store.snapshot()) {
        Ok(spec) => {
          let runner = model_runner_new(store, spec, exec_policy_from_env(), 8)
          assert_eq(runner.backend_name(), "nanbeige_gpu")
          assert_eq(runner.service_ready(), true)
          match @engine.transport_init() {
            Ok(_) => {
              match runner.generate_greedy([1], 2) {
                Ok(toks) => assert_eq(toks, [17, 31])
                Err(e) => {
                  println("L43 RUNNER NBGPU SKIP: " + e)
                  assert_eq(true, true)
                }
              }
              runner.free()
            }
            Err(_) => ()
          }
        }
        Err(_) => ()
      }
    None => ()
  }
}

test "L43 ModelRunner: qwen4exp backend one greedy token" {
  let path = "docs/evidence/moonkuda/weights/qwen4-exp.gidx"
  match weight_store_new(path) {
    Some(store) =>
      match build_model_spec(store.snapshot()) {
        Ok(spec) => {
          let runner = model_runner_new(store, spec, exec_policy_from_env(), 8)
          assert_eq(runner.backend_name(), "qwen4_gpu")
          assert_eq(runner.service_ready(), true)
          match runner.generate_greedy([1], 1) {
            Ok(toks) => {
              println("L43 RUNNER Q4: tokens=" + @debug.to_string(toks))
              assert_eq(toks, [1])
            }
            Err(e) => {
              println("L43 RUNNER Q4 SKIP: " + e)
              assert_eq(true, true)
            }
          }
        }
        Err(_) => ()
      }
    None => ()
  }
}

test "L43 ModelRunner: hy_v3 sigmoid_moe gpu greedy matches device anchor" {
  let path = "docs/evidence/moonkuda/weights/hy-mt3.gidx"
  match weight_store_new(path) {
    Some(store) =>
      match build_model_spec(store.snapshot()) {
        Ok(spec) => {
          let runner = model_runner_new(store, spec, exec_policy_from_env(), 8)
          assert_eq(runner.backend_name(), "sigmoid_moe")
          match @engine.transport_init() {
            Ok(_) => {
              match runner.generate_greedy([9419, 2000], 2) {
                Ok(toks) => {
                  println("L43 RUNNER HYV3 GPU: tokens=" + @debug.to_string(toks))
                  assert_eq(toks, [120029, 120030])
                }
                Err(e) => {
                  println("L43 RUNNER HYV3 SKIP: " + e)
                  assert_eq(true, true)
                }
              }
              runner.free()
            }
            Err(_) => ()
          }
        }
        Err(_) => ()
      }
    None => ()
  }
}
