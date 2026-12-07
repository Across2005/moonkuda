///| ModelRunner + engine loop: the layer-2/3/4 glue that turns the verified
///| decoder block into a closed autoregressive generation loop.
///| step(): schedule -> forward(hidden_step) -> lm_head -> sample -> writeback ->
///| stop-check. The same code runs on GPU (PTX) and CPU sim.
///| With MOONKUDA_WEIGHTS set, embedding / LM head / block weights come from a
///| real GGUF-derived MKW1 snapshot; otherwise deterministic synthetic
///| stand-ins keep the GPU-free tests self-contained (see L5 blueprint).

///| Minimal scheduler: single active sequence, waiting queue, step budget.
struct Scheduler {
  waiting : Array[Sequence]
  mut active : Sequence?
  token_budget : Int
}

fn Scheduler::new(budget : Int) -> Scheduler {
  { waiting: [], active: None, token_budget: budget }
}

fn Scheduler::add(self : Scheduler, s : Sequence) -> Unit { self.waiting.push(s) }

///| Pick the next runnable sequence: resume active, else pop from waiting.
fn Scheduler::schedule(self : Scheduler) -> Sequence? {
  match self.active {
    Some(_) => self.active
    None => {
      if self.waiting.length() == 0 { None } else {
        let s = self.waiting.remove(0)
        s.phase = Running
        self.active = Some(s)
        self.active
      }
    }
  }
}

fn Scheduler::release(self : Scheduler) -> Unit { self.active = None }

///| Step result captured for observability.
struct StepRecord {
  step : Int
  token : Int
  finished : Bool
}

///| One request submitted to the batch engine.
pub struct BatchRequest {
  id : Int
  prompt : Array[Int]
  sp : SamplingParams
}

///| Generated tokens for one request.
pub struct BatchResult {
  id : Int
  tokens : Array[Int]
}

fn find_seq_index(seqs : Array[Sequence], id : Int) -> Int {
  let mut idx = -1
  for i in 0..<seqs.length() {
    if idx == -1 && seqs[i].id == id { idx = i }
  }
  idx
}

fn find_request_index(reqs : Array[BatchRequest], id : Int) -> Int {
  let mut idx = -1
  for i in 0..<reqs.length() {
    if idx == -1 && reqs[i].id == id { idx = i }
  }
  idx
}

///| Continuous batching scheduler: running sequences are resumed each step,
///| waiting sequences are admitted when the per-step token budget allows.
struct BatchScheduler {
  waiting : Array[Sequence]
  running : Array[Sequence]
  finished : Array[Sequence]
  token_budget : Int
}

fn BatchScheduler::new(budget : Int) -> BatchScheduler {
  { waiting: [], running: [], finished: [], token_budget: budget }
}

fn BatchScheduler::add(self : BatchScheduler, s : Sequence) -> Unit {
  self.waiting.push(s)
}

fn BatchScheduler::pending(self : BatchScheduler) -> Int {
  self.running.length() + self.waiting.length()
}

fn BatchScheduler::schedule(self : BatchScheduler, budget : Int) -> Array[Sequence] {
  let picked : Array[Sequence] = []
  let mut used = 0
  let limit = if budget > 0 && budget < self.token_budget { budget } else { self.token_budget }
  while used < limit && used < self.running.length() {
    picked.push(self.running[used])
    used = used + 1
  }
  while used < limit && self.waiting.length() > 0 {
    let s = self.waiting.remove(0)
    s.phase = Running
    self.running.push(s)
    picked.push(s)
    used = used + 1
  }
  picked
}

fn BatchScheduler::retire(self : BatchScheduler, ids : Array[Int]) -> Unit {
  for id in ids {
    let idx = find_seq_index(self.running, id)
    if idx >= 0 {
      let s = self.running.remove(idx)
      s.phase = Finished
      self.finished.push(s)
    }
  }
}

fn same_prefix(a : Array[Int], b : Array[Int], n : Int) -> Bool {
  if a.length() < n || b.length() < n { return false }
  for i in 0..<n {
    if a[i] != b[i] { return false }
  }
  true
}

///| Seeded scheduler plus per-request samplers, shared by the public batch
///| entry and the GPU-free whitebox tests.
struct BatchSeed {
  sched : BatchScheduler
  samplers : Array[Sampler]
}

///| Build one sequence per request. Requests with the same whole-block prompt
///| prefix share those KV blocks (refcount > 1); partial blocks are never
///| shared so the block table stays exact.
fn seed_batch(el : EngineLoop, runtime : RuntimeConfig,
              requests : Array[BatchRequest]) -> BatchSeed {
  let sched = BatchScheduler::new(runtime.max_tokens)
  let samplers : Array[Sampler] = []
  let seeded_tables : Array[Array[Int]] = []
  let seeded_lens : Array[Int] = []
  for req in requests {
    let seq = Sequence::new(req.id, req.prompt, req.sp.max_tokens,
                            req.sp.eos_token, req.sp.ignore_eos)
    let full = req.prompt.length() / runtime.block_size
    let shared_len = full * runtime.block_size
    var src = -1
    if shared_len > 0 {
      for k in 0..<seeded_tables.length() {
        if src == -1 && seeded_lens[k] >= shared_len &&
           same_prefix(requests[k].prompt, req.prompt, shared_len) {
          src = k
        }
      }
    }
    if src >= 0 {
      seq.kv_table = el.kvs.build_table(req.prompt.length(),
                                        seeded_tables[src], shared_len)
      seq.cow_shared = true
    } else {
      seq.kv_table = el.kvs.build_table(req.prompt.length(), [], 0)
    }
    seq.cached = seq.kv_table.length() * runtime.block_size
    if seq.cached > req.prompt.length() { seq.cached = req.prompt.length() }
    let snap : Array[Int] = []
    for b in seq.kv_table { snap.push(b) }
    seeded_tables.push(snap)
    seeded_lens.push(req.prompt.length())
    sched.add(seq)
    samplers.push(Sampler::new(runtime.seed + req.id.to_uint64()))
  }
  { sched: sched, samplers: samplers }
}

///| Engine loop holding the cached kernels, runtime config and sampler.
struct EngineLoop {
  e : Engine
  cfg : ModelConfig
  runtime : RuntimeConfig
  sampler : Sampler
  kvs : KVStore
  vocab : Int
  mut kv_exhausted : Bool
}

fn EngineLoop::new(cfg : ModelConfig, runtime : RuntimeConfig) -> EngineLoop {
  {
    e: engine_init(),
    cfg: cfg,
    runtime: runtime,
    sampler: Sampler::new(runtime.seed),
    kvs: KVStore::new(runtime.block_size, runtime.max_blocks),
    vocab: 16, // synthetic vocab proxy; real vocab from GGUF is a boundary
    kv_exhausted: false,
  }
}

///| Test-only construction: no PTX JIT, no driver calls. Scheduling and KV
///| bookkeeping can be verified without a GPU or an initialized context.
fn EngineLoop::new_stub(cfg : ModelConfig, runtime : RuntimeConfig) -> EngineLoop {
  {
    e: {
      f_add: 0UL, f_mul: 0UL, f_scale: 0UL, f_silu: 0UL,
      f_rope: 0UL, f_rms: 0UL, f_sm: 0UL, f_gemv: 0UL,
    },
    cfg: cfg,
    runtime: runtime,
    sampler: Sampler::new(runtime.seed),
    kvs: KVStore::new(runtime.block_size, runtime.max_blocks),
    vocab: 16,
    kv_exhausted: false,
  }
}

///| Grow the sequence's KV block table to cover all current tokens.
fn EngineLoop::allocate_kv(self : EngineLoop, seq : Sequence) -> Unit {
  let need = self.kvs.blocks_for(seq.tokens.length())
  while seq.kv_table.length() < need {
    let b = self.kvs.alloc()
    if b < 0 {
      // Never let a request keep generating without cache capacity.
      self.kv_exhausted = true
      break
    }
    seq.kv_table.push(b)
  }
  seq.cached = seq.kv_table.length() * self.kvs.block_size
  if seq.cached > seq.tokens.length() { seq.cached = seq.tokens.length() }
}

///| Return all KV blocks held by a finished sequence.
fn EngineLoop::release_kv(self : EngineLoop, seq : Sequence) -> Unit {
  self.kvs.free_table(seq.kv_table)
  while seq.kv_table.length() > 0 { ignore(seq.kv_table.remove(0)) }
  seq.cached = 0
}

///| Before writing the newest token, break a shared KV block so two sequences
///| never mutate the same physical cache slot.
fn EngineLoop::touch_kv(self : EngineLoop, seq : Sequence) -> Unit {
  if seq.kv_table.length() == 0 { return }
  let pos = seq.tokens.length() - 1
  if pos < 0 { return }
  let bi = pos / self.kvs.block_size
  if bi >= seq.kv_table.length() { return }
  let b = seq.kv_table[bi]
  if b < 0 || b >= self.kvs.capacity { return }
  if self.kvs.refcount[b] > 1 {
    let nb = self.kvs.cow(b)
    if nb >= 0 { seq.kv_table[bi] = nb }
  }
}

///| Writeback and stop logic shared by real forward and stub tests.
fn EngineLoop::step_with_logits(self : EngineLoop, seq : Sequence,
                                sampler : Sampler, logits : FixedArray[Float],
                                sp : SamplingParams, step_no : Int) -> StepRecord {
  let next = sampler.sample(logits, sp)
  if next < 0 {
    // Empty logits or invalid vocab: stop this sequence instead of appending -1.
    seq.finish()
    return { step: step_no, token: -1, finished: true }
  }
  seq.append(next)
  self.allocate_kv(seq)
  self.touch_kv(seq)

  let finished = self.kv_exhausted || seq.can_stop()
  if finished {
    seq.finish()
    self.release_kv(seq)
  }
  { step: step_no, token: next, finished: finished }
}

///| One decode step with an explicit sampler — used by the batch loop so each
///| request keeps an independent PRNG state and batch order cannot change tokens.
fn EngineLoop::step_with(self : EngineLoop, seq : Sequence, sampler : Sampler,
                         sp : SamplingParams, step_no : Int) -> StepRecord {
  let tok = seq.last_token()
  let h0 = embed_token(tok, self.cfg.dim)
  let hidden = hidden_step(self.e, self.cfg, h0)
  let logits = lm_head(hidden, self.vocab)
  self.step_with_logits(seq, sampler, logits, sp, step_no)
}

///| One decode step for a sequence: embed last token -> block forward ->
///| synthetic LM head -> sample -> append next token -> stop check.
fn EngineLoop::step(self : EngineLoop, seq : Sequence,
                    sp : SamplingParams, step_no : Int) -> StepRecord {
  self.step_with(seq, self.sampler, sp, step_no)
}

///| Full generation for one prompt: create sequence, loop step until stop or
///| the runtime token budget, release KV blocks, return generated tokens.
pub fn generate(cfg : ModelConfig, runtime : RuntimeConfig,
                prompt : Array[Int], sp : SamplingParams) -> Array[Int] {
  if validate_runtime(runtime) != 0 || validate_sampling(sp) != 0 { return [] }
  let engine_loop = EngineLoop::new(cfg, runtime)
  let seq = Sequence::new(0, prompt, sp.max_tokens, sp.eos_token, sp.ignore_eos)
  seq.phase = Running
  let sched = Scheduler::new(runtime.max_tokens)
  sched.active = Some(seq)

  let mut steps = 0
  while steps < runtime.max_tokens {
    match sched.schedule() {
      None => break
      Some(s) => {
        let rec = engine_loop.step(s, sp, steps)
        steps = steps + 1
        if rec.finished { sched.release(); break }
      }
    }
  }
  engine_loop.release_kv(seq)
  seq.completion()
}

///| Generate several requests in one continuous batch. Each request owns its
///| sampler, so token streams are independent of admission order.
pub fn generate_batch(cfg : ModelConfig, runtime : RuntimeConfig,
                      requests : Array[BatchRequest]) -> Array[BatchResult] {
  // Reject the whole batch on invalid config/params so callers never receive
  // a partially sampled batch with NaN logits or zero-length budgets.
  var bad = validate_runtime(runtime) != 0
  for req in requests {
    if validate_sampling(req.sp) != 0 { bad = true }
  }
  if bad {
    let rejected : Array[BatchResult] = []
    for req in requests { rejected.push({ id: req.id, tokens: [] }) }
    return rejected
  }
  let engine_loop = EngineLoop::new(cfg, runtime)
  let seed = seed_batch(engine_loop, runtime, requests)
  let sched = seed.sched
  let samplers = seed.samplers

  let max_steps = runtime.max_tokens * requests.length()
  let mut steps = 0
  while steps < max_steps && sched.pending() > 0 {
    let batch = sched.schedule(runtime.max_tokens)
    let finished_ids : Array[Int] = []
    for seq in batch {
      let ri = find_request_index(requests, seq.id)
      if ri >= 0 {
        let rec = engine_loop.step_with(seq, samplers[ri], requests[ri].sp, steps)
        if rec.finished { finished_ids.push(seq.id) }
      }
    }
    sched.retire(finished_ids)
    steps = steps + 1
  }

  let results : Array[BatchResult] = []
  for req in requests {
    let si = find_seq_index(sched.finished, req.id)
    if si >= 0 {
      results.push({ id: req.id, tokens: sched.finished[si].completion() })
    } else {
      results.push({ id: req.id, tokens: [] })
    }
  }
  results
}

///| Determinism check entry: run generate twice with the same seed/config and
///| verify identical token sequences. Prints a compact trace.
pub fn run_generate(cfg : ModelConfig, label : String) -> Bool {
  println("=== MoonKUDA engine loop (generate) ===")
  println("model=\{cfg.label} backend_sim=\{using_sim()} seed=\{12345UL}")
  let runtime = RuntimeConfig::{
    max_tokens: 6,
    block_size: 4,
    max_blocks: 64,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 12345UL,
  }
  let sp = greedy_params(6)
  let prompt : Array[Int] = [1, 2, 3]
  let out1 = generate(cfg, runtime, prompt, sp)
  let out2 = generate(cfg, runtime, prompt, sp)
  println("\{label}: tokens=\{out1}")
  let mut ok = out1.length() == out2.length()
  for i in 0..<out1.length() {
    if out1[i] != out2[i] { ok = false }
  }
  println("\{label}: deterministic=\{if ok { "PASS" } else { "FAIL" }}")
  ok
}

///| Batch determinism check: three requests with independent stop lengths.
pub fn run_generate_batch(cfg : ModelConfig, label : String) -> Bool {
  println("=== MoonKUDA continuous batch (generate_batch) ===")
  println("model=\{cfg.label} backend_sim=\{using_sim()} requests=3")
  let runtime : RuntimeConfig = {
    max_tokens: 6,
    block_size: 4,
    max_blocks: 64,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 12345UL,
  }
  let sp0 = greedy_params(2)
  let sp1 = greedy_params(3)
  let sp2 = greedy_params(2)
  let r0 : BatchRequest = { id: 0, prompt: [1, 2], sp: sp0 }
  let r1 : BatchRequest = { id: 1, prompt: [3, 4, 5], sp: sp1 }
  let r2 : BatchRequest = { id: 2, prompt: [6], sp: sp2 }
  let reqs : Array[BatchRequest] = [r0, r1, r2]
  let out1 = generate_batch(cfg, runtime, reqs)
  let out2 = generate_batch(cfg, runtime, reqs)

  let mut ok = out1.length() == out2.length()
  for i in 0..<out1.length() {
    let a = out1[i].tokens
    let b = out2[i].tokens
    println("\{label} req \{i}: tokens=\{a}")
    if a.length() != b.length() {
      ok = false
    } else {
      for j in 0..<a.length() {
        if a[j] != b[j] { ok = false }
      }
    }
  }
  println("\{label}: deterministic=\{if ok { "PASS" } else { "FAIL" }}")
  ok
}

// ---- whitebox tests (pure scheduling / no GPU needed) ----

test "scheduler resumes active before waiting" {
  let s = Scheduler::new(10)
  let a = Sequence::new(0, [1], 4, -1, false)
  let b = Sequence::new(1, [2], 4, -1, false)
  s.add(a)
  s.add(b)
  match s.schedule() {
    Some(x) => assert_eq(x.id, 0)
    None => assert_eq(true, false)
  }
  match s.schedule() {
    Some(x) => assert_eq(x.id, 0)
    None => assert_eq(true, false)
  }
  s.release()
  match s.schedule() {
    Some(x) => assert_eq(x.id, 1)
    None => assert_eq(true, false)
  }
}

test "step records and completion exclude prompt" {
  let s = Sequence::new(0, [1, 2], 3, -1, false)
  s.append(9)
  s.append(8)
  let c = s.completion()
  assert_eq(c.length(), 2)
  assert_eq(c[0], 9)
  assert_eq(c[1], 8)
}

test "batch scheduler resumes running then admits waiting" {
  let s = BatchScheduler::new(10)
  let a = Sequence::new(0, [1], 4, -1, false)
  let b = Sequence::new(1, [2], 4, -1, false)
  s.add(a)
  s.add(b)
  let first = s.schedule(1)
  assert_eq(first.length(), 1)
  assert_eq(first[0].id, 0)
  let second = s.schedule(2)
  assert_eq(second.length(), 2)
  assert_eq(second[0].id, 0)
  assert_eq(second[1].id, 1)
  s.retire([0])
  assert_eq(s.pending(), 1)
  let third = s.schedule(1)
  assert_eq(third.length(), 1)
  assert_eq(third[0].id, 1)
}

// ---- GPU-free scheduling test helpers ----

fn fixed_logits() -> FixedArray[Float] {
  [0.1, 0.9, 0.3, 0.2]
}

fn stub_run_one(cfg : ModelConfig, runtime : RuntimeConfig,
                prompt : Array[Int], sp : SamplingParams) -> Array[Int] {
  let el = EngineLoop::new_stub(cfg, runtime)
  let s = Sequence::new(0, prompt, sp.max_tokens, sp.eos_token, sp.ignore_eos)
  s.phase = Running
  let sampler = Sampler::new(runtime.seed)
  let mut steps = 0
  while steps < sp.max_tokens {
    let rec = el.step_with_logits(s, sampler, fixed_logits(), sp, steps)
    steps = steps + 1
    if rec.finished { break }
  }
  el.release_kv(s)
  s.completion()
}

fn stub_run_batch(cfg : ModelConfig, runtime : RuntimeConfig,
                  reqs : Array[BatchRequest]) -> Array[Array[Int]] {
  let el = EngineLoop::new_stub(cfg, runtime)
  let seed = seed_batch(el, runtime, reqs)
  let sched = seed.sched
  let samplers = seed.samplers
  let mut steps = 0
  while steps < runtime.max_tokens * reqs.length() && sched.pending() > 0 {
    let batch = sched.schedule(runtime.max_tokens)
    let finished_ids : Array[Int] = []
    for seq in batch {
      let ri = find_request_index(reqs, seq.id)
      if ri >= 0 {
        let rec = el.step_with_logits(seq, samplers[ri], fixed_logits(),
                                      reqs[ri].sp, steps)
        if rec.finished { finished_ids.push(seq.id) }
      }
    }
    sched.retire(finished_ids)
    steps = steps + 1
  }
  let outs : Array[Array[Int]] = []
  for req in reqs {
    let si = find_seq_index(sched.finished, req.id)
    if si >= 0 {
      outs.push(sched.finished[si].completion())
    } else {
      outs.push([])
    }
  }
  outs
}

test "engine loop releases kv blocks after finish" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 8,
    block_size: 4,
    max_blocks: 64,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 1UL,
  }
  let el = EngineLoop::new_stub(cfg, runtime)
  let s = Sequence::new(0, [1], 2, -1, false)
  s.phase = Running
  let sampler = Sampler::new(1UL)
  ignore(el.step_with_logits(s, sampler, fixed_logits(), greedy_params(2), 0))
  assert_eq(s.kv_table.length(), el.kvs.blocks_for(s.tokens.length()))
  let rec = el.step_with_logits(s, sampler, fixed_logits(), greedy_params(2), 1)
  assert_eq(rec.finished, true)
  assert_eq(s.kv_table.length(), 0)
  let mut used = 0
  for rc in el.kvs.refcount { used = used + rc }
  assert_eq(used, 0)
}

test "kv exhaustion stops generation and releases held blocks" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 12,
    block_size: 4,
    max_blocks: 1,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 1UL,
  }
  let el = EngineLoop::new_stub(cfg, runtime)
  // 5 prompt tokens + 1 generated = 6 tokens -> needs 2 blocks, only 1 exists.
  let s = Sequence::new(0, [1, 2, 3, 4, 5], 12, -1, false)
  s.phase = Running
  let sampler = Sampler::new(1UL)
  let rec = el.step_with_logits(s, sampler, fixed_logits(), greedy_params(12), 0)
  assert_eq(rec.finished, true)
  assert_eq(el.kv_exhausted, true)
  assert_eq(s.kv_table.length(), 0)
  let mut used = 0
  for rc in el.kvs.refcount { used = used + rc }
  assert_eq(used, 0)
}

test "invalid params are rejected at public entry points" {
  let cfg = select("qwen08b")
  let runtime = default_runtime()
  let bad_sp = SamplingParams::{ max_tokens: 0, temperature: 0.0, top_p: 1.0,
                                 eos_token: -1, ignore_eos: false }
  assert_eq(generate(cfg, runtime, [1, 2], bad_sp).length(), 0)
  let r0 : BatchRequest = { id: 0, prompt: [1], sp: bad_sp }
  let r1 : BatchRequest = { id: 1, prompt: [2], sp: greedy_params(2) }
  let out = generate_batch(cfg, runtime, [r0, r1])
  assert_eq(out.length(), 2)
  assert_eq(out[0].tokens.length(), 0)
  assert_eq(out[1].tokens.length(), 0)
}

test "eos stops the main loop and ignore_eos continues" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 6, block_size: 4, max_blocks: 16,
    temperature: 0.0, top_p: 1.0, eos_token: -1, seed: 3UL,
  }
  let el = EngineLoop::new_stub(cfg, runtime)
  let sampler = Sampler::new(3UL)
  // fixed_logits peaks at index 1, so token 1 is the EOS token here.
  let stop_sp = SamplingParams::{ max_tokens: 6, temperature: 0.0, top_p: 1.0,
                                  eos_token: 1, ignore_eos: false }
  let s = Sequence::new(0, [2], 6, 1, false)
  s.phase = Running
  let rec = el.step_with_logits(s, sampler, fixed_logits(), stop_sp, 0)
  assert_eq(rec.token, 1)
  assert_eq(rec.finished, true)
  assert_eq(s.phase, Finished)
  assert_eq(s.kv_table.length(), 0)

  let keep_sp = SamplingParams::{ max_tokens: 3, temperature: 0.0, top_p: 1.0,
                                  eos_token: 1, ignore_eos: true }
  let s2 = Sequence::new(1, [2], 3, 1, true)
  s2.phase = Running
  let rec2 = el.step_with_logits(s2, sampler, fixed_logits(), keep_sp, 0)
  assert_eq(rec2.token, 1)
  assert_eq(rec2.finished, false)
  assert_eq(s2.tokens.length(), 2)
}

fn output_for(reqs : Array[BatchRequest], outs : Array[Array[Int]], id : Int) -> Array[Int] {
  let idx = find_request_index(reqs, id)
  if idx < 0 || idx >= outs.length() { [] } else { outs[idx] }
}

test "batch output is invariant to request arrival order" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 6, block_size: 4, max_blocks: 32,
    temperature: 0.0, top_p: 1.0, eos_token: -1, seed: 99UL,
  }
  let a : BatchRequest = { id: 10, prompt: [1, 2], sp: greedy_params(2) }
  let b : BatchRequest = { id: 20, prompt: [3, 4, 5], sp: greedy_params(3) }
  let c : BatchRequest = { id: 30, prompt: [6], sp: greedy_params(2) }
  let in_order : Array[BatchRequest] = [a, b, c]
  let reversed : Array[BatchRequest] = [c, b, a]
  let out1 = stub_run_batch(cfg, runtime, in_order)
  let out2 = stub_run_batch(cfg, runtime, reversed)
  for id in [10, 20, 30] {
    let x = output_for(in_order, out1, id)
    let y = output_for(reversed, out2, id)
    assert_eq(x.length(), y.length())
    for i in 0..<x.length() { assert_eq(x[i], y[i]) }
  }
}

test "batch shares prompt prefix blocks and cows on write" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 4,
    block_size: 4,
    max_blocks: 16,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 11UL,
  }
  let el = EngineLoop::new_stub(cfg, runtime)
  let r0 : BatchRequest = { id: 0, prompt: [1, 2, 3, 4], sp: greedy_params(2) }
  let r1 : BatchRequest = { id: 1, prompt: [1, 2, 3, 4], sp: greedy_params(2) }
  let r2 : BatchRequest = { id: 2, prompt: [9, 8, 7, 6], sp: greedy_params(2) }
  let reqs : Array[BatchRequest] = [r0, r1, r2]
  let seed = seed_batch(el, runtime, reqs)
  let s0 = seed.sched.waiting[0]
  let s1 = seed.sched.waiting[1]
  let s2 = seed.sched.waiting[2]
  assert_eq(s0.kv_table.length(), 1)
  assert_eq(s1.kv_table.length(), 1)
  assert_eq(s0.kv_table[0], s1.kv_table[0])
  assert_eq(s1.cow_shared, true)
  assert_eq(el.kvs.refcount[s0.kv_table[0]], 2)
  assert_eq(s2.cow_shared, false)
  assert_eq(s2.kv_table[0] == s0.kv_table[0], false)
  el.touch_kv(s1)
  assert_eq(s1.kv_table[0] == s0.kv_table[0], false)
  assert_eq(el.kvs.refcount[s0.kv_table[0]], 1)
  assert_eq(el.kvs.refcount[s1.kv_table[0]], 1)
}

test "continuous batch tokens match sequential generation" {
  let cfg = select("qwen08b")
  let runtime : RuntimeConfig = {
    max_tokens: 8,
    block_size: 4,
    max_blocks: 64,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 777UL,
  }
  let r0 : BatchRequest = { id: 0, prompt: [1, 2], sp: greedy_params(2) }
  let r1 : BatchRequest = { id: 1, prompt: [3, 4, 5], sp: greedy_params(3) }
  let reqs : Array[BatchRequest] = [r0, r1]
  let batched = stub_run_batch(cfg, runtime, reqs)
  let seq0 = stub_run_one(cfg, runtime, r0.prompt, r0.sp)
  let seq1 = stub_run_one(cfg, runtime, r1.prompt, r1.sp)
  assert_eq(batched.length(), 2)
  assert_eq(batched[0].length(), seq0.length())
  for i in 0..<seq0.length() { assert_eq(batched[0][i], seq0[i]) }
  assert_eq(batched[1].length(), seq1.length())
  for i in 0..<seq1.length() { assert_eq(batched[1][i], seq1[i]) }
}
