///| Runtime configuration, sampling parameters, deterministic PRNG and sampler.
///| Pure MoonBit, backend-independent: used by the engine loop on both GPU and sim.

///| Global runtime constraints (mirrors nano-vllm Config, trimmed to M0).
struct RuntimeConfig {
  max_tokens : Int       // default max generation length per sequence
  block_size : Int       // KV cache tokens per block
  max_blocks : Int       // total KV blocks available
  temperature : Float    // default sampling temperature; 0 = greedy
  top_p : Float          // nucleus threshold; 1 = disabled
  eos_token : Int        // stop token id
  seed : UInt64          // PRNG seed for reproducibility
}

fn default_runtime() -> RuntimeConfig {
  {
    max_tokens: 32,
    block_size: 4,
    max_blocks: 64,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    seed: 12345UL,
  }
}

///| Per-request sampling override (mirrors SamplingParams).
struct SamplingParams {
  max_tokens : Int
  temperature : Float
  top_p : Float
  eos_token : Int
  ignore_eos : Bool
}

fn greedy_params(max_tokens : Int) -> SamplingParams {
  {
    max_tokens: max_tokens,
    temperature: 0.0,
    top_p: 1.0,
    eos_token: -1,
    ignore_eos: false,
  }
}

///| Validate per-request sampling params before they reach the sampler.
///| 0 = ok, -1 = max_tokens <= 0, -2 = temperature < 0,
///| -3 = top_p outside (0, 1].
pub fn validate_sampling(p : SamplingParams) -> Int {
  if p.max_tokens <= 0 { return -1 }
  if p.temperature < 0.0 { return -2 }
  if p.top_p <= 0.0 || p.top_p > 1.0 { return -3 }
  0
}

///| Validate global runtime constraints before an engine loop is created.
///| 0 = ok, -1 = max_tokens <= 0, -2 = block_size <= 0,
///| -3 = max_blocks <= 0, -4 = temperature < 0, -5 = top_p outside (0, 1].
pub fn validate_runtime(c : RuntimeConfig) -> Int {
  if c.max_tokens <= 0 { return -1 }
  if c.block_size <= 0 { return -2 }
  if c.max_blocks <= 0 { return -3 }
  if c.temperature < 0.0 { return -4 }
  if c.top_p <= 0.0 || c.top_p > 1.0 { return -5 }
  0
}

///| xorshift64* PRNG: deterministic across backends (no platform RNG).
struct Prng {
  mut state : UInt64
}

fn Prng::new(seed : UInt64) -> Prng {
  { state: if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed } }
}

fn Prng::next_u64(self : Prng) -> UInt64 {
  let mut s = self.state
  s = s ^ (s << 13)
  s = s ^ (s >> 7)
  s = s ^ (s << 17)
  self.state = s
  s * 2685821657736338717UL
}

///| Uniform f32 in [0, 1): 24-bit mantissa from the high bits of next_u64.
fn Prng::next_f32(self : Prng) -> Float {
  let v = self.next_u64() >> 40
  Float::from_int(v.to_int()) / 16777216.0
}

///| Sampler: greedy (argmax) or temperature + top-p nucleus sampling.
///| Deterministic given the same logits, params and PRNG state.
struct Sampler {
  rng : Prng
}

fn Sampler::new(seed : UInt64) -> Sampler { { rng: Prng::new(seed) } }

fn argmax(logits : FixedArray[Float]) -> Int {
  if logits.length() == 0 { return -1 }
  let mut best = 0
  let mut bv = logits[0]
  for i in 1..<logits.length() {
    if logits[i] > bv { bv = logits[i]; best = i }
  }
  best
}

///| Sample one token. Greedy when temperature <= 0; otherwise softmax over
///| temperature-scaled logits with optional top-p filtering.
fn Sampler::sample(self : Sampler, logits : FixedArray[Float],
                   p : SamplingParams) -> Int {
  let n = logits.length()
  if n == 0 { return -1 }
  if p.temperature <= 0.0 { return argmax(logits) }
  let scaled : FixedArray[Float] = FixedArray::make(n, 0.0)
  var mx : Float = logits[0]
  for i in 1..<n { if logits[i] > mx { mx = logits[i] } }
  for i in 0..<n { scaled[i] = (logits[i] - mx) / p.temperature }

  let probs : FixedArray[Float] = FixedArray::make(n, 0.0)
  var den : Float = 0.0
  for i in 0..<n {
    let e = @math.expf(scaled[i])
    probs[i] = e
    den = den + e
  }
  for i in 0..<n { probs[i] = probs[i] / den }

  // An invalid threshold (<= 0) must not enter nucleus filtering: an empty
  // candidate set would divide by zero and poison every logit with NaN.
  if p.top_p > 0.0 && p.top_p < 1.0 {
    let idx : Array[Int] = []
    for i in 0..<n { idx.push(i) }
    // insertion sort by descending probability (n is small: a vocab proxy here)
    var a = 0
    while a < idx.length() {
      var b = a + 1
      while b < idx.length() {
        if probs[idx[b]] > probs[idx[a]] {
          let t = idx[a]; idx[a] = idx[b]; idx[b] = t
        }
        b = b + 1
      }
      a = a + 1
    }
    var acc : Float = 0.0
    var cut = idx.length()
    for k in 0..<idx.length() {
      acc = acc + probs[idx[k]]
      if acc >= p.top_p { cut = k + 1; break }
    }
    let valid : FixedArray[Bool] = FixedArray::make(n, false)
    for k in 0..<cut { valid[idx[k]] = true }
    var vden : Float = 0.0
    for i in 0..<n {
      if !valid[i] { probs[i] = 0.0 } else { vden = vden + probs[i] }
    }
    for i in 0..<n { probs[i] = probs[i] / vden }
  }

  let r = self.rng.next_f32()
  var cum : Float = 0.0
  for i in 0..<n {
    cum = cum + probs[i]
    if r < cum { return i }
  }
  n - 1
}

// ---- whitebox tests ----

test "prng deterministic for same seed" {
  let a = Prng::new(42UL)
  let b = Prng::new(42UL)
  for _ in 0..<8 { assert_eq(a.next_u64(), b.next_u64()) }
}

test "prng different seeds diverge" {
  let a = Prng::new(1UL)
  let b = Prng::new(2UL)
  assert_eq(a.next_u64() == b.next_u64(), false)
}

test "argmax picks maximum" {
  let l : FixedArray[Float] = [0.1, 0.9, 0.3, 0.2]
  assert_eq(argmax(l), 1)
}

test "greedy sampler ignores rng" {
  let s = Sampler::new(7UL)
  let l : FixedArray[Float] = [0.1, 0.9, 0.3]
  assert_eq(s.sample(l, greedy_params(8)), 1)
}

test "temperature sampler deterministic with fixed seed" {
  let a = Sampler::new(99UL)
  let b = Sampler::new(99UL)
  let l : FixedArray[Float] = [0.2, 0.5, 0.3]
  let p = SamplingParams::{ max_tokens: 8, temperature: 0.8, top_p: 1.0, eos_token: -1, ignore_eos: false }
  assert_eq(a.sample(l, p), b.sample(l, p))
}

test "top_p narrows to top token when threshold tiny" {
  let s = Sampler::new(3UL)
  let l : FixedArray[Float] = [0.0, 10.0, 0.0]
  let p = SamplingParams::{ max_tokens: 8, temperature: 1.0, top_p: 0.01, eos_token: -1, ignore_eos: false }
  assert_eq(s.sample(l, p), 1)
}

test "validate_sampling accepts valid params" {
  assert_eq(validate_sampling(greedy_params(4)), 0)
  let p = SamplingParams::{ max_tokens: 4, temperature: 0.8, top_p: 0.9,
                            eos_token: -1, ignore_eos: false }
  assert_eq(validate_sampling(p), 0)
}

test "validate_sampling rejects invalid params" {
  let p0 = SamplingParams::{ max_tokens: 0, temperature: 0.0, top_p: 1.0,
                             eos_token: -1, ignore_eos: false }
  assert_eq(validate_sampling(p0), -1)
  let p1 = SamplingParams::{ max_tokens: 4, temperature: -0.1, top_p: 1.0,
                             eos_token: -1, ignore_eos: false }
  assert_eq(validate_sampling(p1), -2)
  let p2 = SamplingParams::{ max_tokens: 4, temperature: 0.8, top_p: 0.0,
                             eos_token: -1, ignore_eos: false }
  assert_eq(validate_sampling(p2), -3)
  let p3 = SamplingParams::{ max_tokens: 4, temperature: 0.8, top_p: 1.5,
                             eos_token: -1, ignore_eos: false }
  assert_eq(validate_sampling(p3), -3)
}

test "validate_runtime rejects degenerate config" {
  assert_eq(validate_runtime(default_runtime()), 0)
  let bad_block : RuntimeConfig = {
    max_tokens: 8, block_size: 0, max_blocks: 4, temperature: 0.0,
    top_p: 1.0, eos_token: -1, seed: 1UL,
  }
  assert_eq(validate_runtime(bad_block), -2)
  let bad_blocks : RuntimeConfig = {
    max_tokens: 8, block_size: 4, max_blocks: 0, temperature: 0.0,
    top_p: 1.0, eos_token: -1, seed: 1UL,
  }
  assert_eq(validate_runtime(bad_blocks), -3)
}

test "sampler survives empty logits and zero top_p" {
  let s = Sampler::new(5UL)
  let empty : FixedArray[Float] = []
  assert_eq(s.sample(empty, greedy_params(2)), -1)
  let l : FixedArray[Float] = [0.1, 0.9, 0.3]
  let p = SamplingParams::{ max_tokens: 4, temperature: 1.0, top_p: 0.0,
                            eos_token: -1, ignore_eos: false }
  let t = s.sample(l, p)
  assert_eq(t >= 0 && t < l.length(), true)
}

///| Public constructors for the HTTP service layer.
pub fn service_runtime(max_tokens : Int, eos_token : Int, seed : UInt64) -> RuntimeConfig {
  {
    max_tokens, block_size: 4, max_blocks: 64,
    temperature: 0.0, top_p: 1.0, eos_token, seed,
  }
}

pub fn service_params(max_tokens : Int, temperature : Float, top_p : Float,
                      eos_token : Int) -> SamplingParams {
  { max_tokens, temperature, top_p, eos_token, ignore_eos: false }
}
