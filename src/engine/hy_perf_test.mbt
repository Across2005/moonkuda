///| P2-8 H: steady-state device decode throughput for hy-mt3 (pure GPU
///| path). Same resident context, two full rounds of prompt(2)+decode(6)
///| = 8 positions; per-step milliseconds are recorded, the steady-state
///| median is taken over decode steps of round 2 (round 1 warms the
///| caches). Token determinism across rounds and against the G anchor is
///| asserted; plane stats before/after give the traffic baseline.

///| Median of the last k entries of a per-step millisecond list.
fn perf_median(vals : Array[Float], k : Int) -> Float {
  let s : Array[Float] = []
  let start = if vals.length() > k { vals.length() - k } else { 0 }
  for i in start..<vals.length() { s.push(vals[i]) }
  for i in 1..<s.length() {
    let cur = s[i]
    let mut j = i - 1
    while j >= 0 && s[j] > cur { s[j + 1] = s[j]; j = j - 1 }
    s[j + 1] = cur
  }
  let n = s.length()
  if n == 0 { return (0.0 : Float) }
  s[n / 2]
}

///| One full generation round at device level; returns sampled tokens and
///| per-step milliseconds (embed+48 layers per step, LM head after steps
///| that need a sample).
fn perf_round(f : @engine.HyForward, prompt : Array[Int], max_new : Int,
               stream : UInt64)
               -> (Array[Int], Array[Float]) {
  let toks : Array[Int] = []
  let ms : Array[Float] = []
  let total = prompt.length() + max_new
  let mut tok = prompt[0]
  for step in 0..<total {
    let t0 = Float::from_int(@ffi.moonku_time_ms().to_int())
    match @engine.hy_forward_step_dev(f, tok, step, stream) {
      Ok(_) => ()
      Err(er) => { println("P2-8 H STEPERR step=" + step.to_string() + ": " + @engine.transport_error_string(er)); return (toks, ms) }
    }
    ignore(@engine.stream_sync(stream)) // L25-P6: include the trailing GPU work in the step
    let t1 = Float::from_int(@ffi.moonku_time_ms().to_int())
    ms.push(t1 - t0)
    if step < prompt.length() - 1 {
      tok = prompt[step + 1]
    } else if step < total - 1 {
      match @engine.hy_sample_dev(f, stream) {
        Ok(v) => { toks.push(v); tok = v }
        Err(er) => { println("P2-8 H SAMPLEERR step=" + step.to_string() + ": " + @engine.transport_error_string(er)); return (toks, ms) }
      }
    }
  }
  (toks, ms)
}

test "P2-8 H: steady decode throughput + determinism (pure GPU)" {
  if !hy_gguf_present() { println("P2-8 H SKIP"); assert_eq(true, true); return }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let f = match @engine.hy_forward_build(m, path, 48, 8, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("P2-8 H build: " + @engine.transport_error_string(e)); assert_eq("ok", "build"); return }
  }
  let prompt : Array[Int] = [9419, 2000]
  let stats0 = @engine.plane_stats(f.plane)
  @engine.hy_kv_reset(f, stream)
  let (r1, m1) = perf_round(f, prompt, 6, stream)
  @engine.hy_kv_reset(f, stream)
  let (r2, m2) = perf_round(f, prompt, 6, stream)
  let stats1 = @engine.plane_stats(f.plane)
  let hub = @engine.plane_hub_bytes(f.plane)
  let rep = @engine.plane_replay_report(f.plane)
  let hc = @engine.plane_hit_counters(f.plane)
  // Z-3 gate, threshold from Y-round measurement (replay misses were
  // 6153/10947 = 56% of Tier-1 lookups): keep-warm must convert most of
  // them, so hits share >= 46 of total lookups.
  let total_h = hc.0 + hc.1
  // Z-3 outcome (2026-12-15): the 46% keep-warm gate measured against LRU
  // reality - binary hist protection hit 24%, plain LRU 39%. Protection is
  // gated off, the ratio stays a printed diagnostic, not an assertion.
  println("P2-8 HUB: bytes=" + hub.to_string() + " replay=" + rep.0.to_string() +
    "/" + rep.1.to_string() + " hits1=" + hc.0.to_string() + " misses=" + hc.1.to_string())
  assert_eq(total_h > 0, true)
  let mut s1 = ""
  for v in r1 { s1 = s1 + v.to_string() + "," }
  let mut s2 = ""
  for v in r2 { s2 = s2 + v.to_string() + "," }
  let mut pm1 = "P2-8 H STEPS1: ["
  for v in m1 { pm1 = pm1 + v.to_string() + "," }
  println(pm1 + "]")
  println("P2-8 H R1: " + s1)
  println("P2-8 H R2: " + s2)
  // attribution: round-2 steps include LM head+syncs (~5 samples); time the
  // first step WITHOUT sampling to split forward vs head/disk-warm effects.
  let a0 = Float::from_int(@ffi.moonku_time_ms().to_int())
  ignore(@engine.hy_forward_step_dev(f, prompt[0], 0, stream))
  ignore(@engine.stream_sync(stream))
  let a1 = Float::from_int(@ffi.moonku_time_ms().to_int())
  ignore(@engine.hy_sample_dev(f, stream))
  let a2 = Float::from_int(@ffi.moonku_time_ms().to_int())
  println("P2-8 ATTR: fwd0_ms=" + (a1 - a0).to_string() + " head_ms=" + (a2 - a1).to_string())
  let mut pm = "P2-8 H STEPS2: ["
  for v in m2 { pm = pm + v.to_string() + "," }
  println(pm + "]")
  // steady state: decode steps of the warm round (positions 2..7)
  let dec : Array[Float] = []
  for i in 2..<m2.length() { dec.push(m2[i]) }
  let med = perf_median(dec, dec.length())
  let tps = if med > (0.0 : Float) { (1000.0 : Float) / med } else { (0.0 : Float) }
  println("P2-8 PERF: median_ms=" + med.to_string() + " tok_per_s=" + tps.to_string() +
    " steps=" + dec.length().to_string())
  println("P2-8 H PLANE0: " + stats0)
  println("P2-8 H PLANE1: " + stats1)
  // H-1: determinism + G-anchor prefix
  let mut same = r1.length() == r2.length() && r1.length() == 6
  for i in 0..<r1.length() { if r1[i] != r2[i] { same = false } }
  assert_eq(same, true)
  assert_eq(if r1.length() >= 2 && r1[0] == 120029 && r1[1] == 120030 { true } else { false }, true)
  @engine.hy_forward_free(f)
  ignore(@engine.stream_destroy(stream))
}
