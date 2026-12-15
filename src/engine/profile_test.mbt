///| L25 O1: EngineProfile auto-derivation. The expected values come from the
///| recorded reconciliations: P1-0 ARCH (qwen35), P2-1 reconcile (hy_v3), and
///| the qwen4exp C1-META line — never from the profile code itself.

const QWEN4EXP_GGUF : String = "E:/A3.8/release/moonkuda/models/moe/qwen4-35b-a3b-iq1s-00001-of-00002.gguf"

test "L25 O1: hy_v3 profile matches the P2-1 reconciliation" {
  if !hy_gguf_present() { println("L25 O1-hy SKIP"); assert_eq(true, true); return }
  let m = match @engine.read_gguf_meta(HY_MT3_GGUF, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let p = match @engine.profile_from_gguf(m) {
    Ok(x) => x
    Err(e) => { println("L25 O1-hy err: " + e); assert_eq("ok", "profile"); return }
  }
  assert_eq(p.arch, "hy_v3")
  assert_eq(p.dim, 2048)
  assert_eq(p.n_heads, 32)
  assert_eq(p.n_kv, 4)
  assert_eq(p.head_dim, 128)
  assert_eq(p.ffn, 6912)
  assert_eq(p.ffn_expert, 768)
  assert_eq(p.n_experts, 128)
  assert_eq(p.topk, 8)
  assert_eq(p.vocab, 120832)
  assert_eq(p.rope_base > (11158839.0 : Float) && p.rope_base < (11158841.0 : Float), true)
  assert_eq(p.scale > (2.8259 : Float) && p.scale < (2.8261 : Float), true)
  assert_eq(p.tied, false)
  assert_eq(p.n_layers, 48)
  let mut n_moe = 0
  let mut d12 = 0
  let mut d14 = 0
  for i in 0..<p.n_layers {
    if @engine.profile_is_moe(p, i) {
      n_moe = n_moe + 1
      if p.moe[i].down_type == 12 { d12 = d12 + 1 }
      if p.moe[i].down_type == 14 { d14 = d14 + 1 }
    }
  }
  assert_eq(@engine.profile_is_moe(p, 0), false)
  assert_eq(n_moe, 47)
  println("L25 O1-hy: down dtypes q4k=" + d12.to_string() + " q6k=" + d14.to_string() +
    " max_slice=" + p.max_slice_bytes.to_string() + " bytes_per_token=" + p.bytes_per_token.to_string())
  assert_eq(d12 + d14, 47)
  assert_eq(p.max_slice_bytes, 1290240)
  assert_eq(p.bytes_per_token > 1050000000L && p.bytes_per_token < 1200000000L, true)
}

test "L25 O1: qwen35 profile matches the P1-0 ARCH line" {
  if !@engine.qwen08b_gguf_present() { println("L25 O1-q35 SKIP"); assert_eq(true, true); return }
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let p = match @engine.profile_from_gguf(m) {
    Ok(x) => x
    Err(e) => { println("L25 O1-q35 err: " + e); assert_eq("ok", "profile"); return }
  }
  assert_eq(p.arch, "qwen35")
  assert_eq(p.dim, 1024)
  assert_eq(p.n_heads, 8)
  assert_eq(p.n_kv, 2)
  assert_eq(p.head_dim, 256)
  assert_eq(p.ffn, 3584)
  assert_eq(p.n_experts, 0)
  assert_eq(p.vocab, 248320)
  assert_eq(p.tied, true)
  assert_eq(p.n_layers, 24)
  let mut n_rec = 0
  for i in 0..<p.n_layers { if p.recurrent[i] { n_rec = n_rec + 1 } }
  assert_eq(n_rec, 18)
  let mut n_moe = 0
  for i in 0..<p.n_layers { if @engine.profile_is_moe(p, i) { n_moe = n_moe + 1 } }
  assert_eq(n_moe, 0)
  assert_eq(p.bytes_per_token, 0L)
}

test "L25 O1: qwen4exp profile metadata-only (no forward yet)" {
  let pb = FixedArray::make(QWEN4EXP_GGUF.length(), (0 : Byte))
  for i in 0..<QWEN4EXP_GGUF.length() { pb[i] = QWEN4EXP_GGUF[i].to_byte() }
  if @ffi.moonku_file_size(pb, QWEN4EXP_GGUF.length()) <= 0L {
    println("L25 O1-q4 SKIP"); assert_eq(true, true); return
  }
  let m = match @engine.read_gguf_meta(QWEN4EXP_GGUF, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let p = match @engine.profile_from_gguf(m) {
    Ok(x) => x
    Err(e) => { println("L25 O1-q4 err: " + e); assert_eq("ok", "profile"); return }
  }
  assert_eq(p.arch, "qwen4exp")
  assert_eq(p.dim, 2048)
  assert_eq(p.n_heads, 16)
  assert_eq(p.n_kv, 2)
  assert_eq(p.vocab, 248320)
  assert_eq(p.n_experts, 256)
  assert_eq(p.topk, 8)
  assert_eq(p.n_layers, 40)
  let mut n_rec = 0
  for i in 0..<p.n_layers { if p.recurrent[i] { n_rec = n_rec + 1 } }
  println("L25 O1-q4: recurrent=" + n_rec.to_string() + " max_slice=" + p.max_slice_bytes.to_string() +
    " bpt=" + p.bytes_per_token.to_string())
  assert_eq(n_rec, 30)
  assert_eq(p.max_slice_bytes > 0, true)
  // shard-1 mixed quant map (L25 O1): gate/up = IQ1_S(19)x24 + IQ1_M(29)x8
  // + IQ2_XXS(16)x8; down = IQ2_XXS x32 + IQ2_XS(17)x8. The Q4_K triple the
  // python audit counted is blk.40 (MTP draft block, out of the trunk).
  // Types 29/16/17 lack C
  // dequant geometry (P2-04 list) so 16 layers record slice 0; dtypes are
  // recorded for ALL layers regardless - the P3 forward-phase asset.
  let mut t19 = 0
  let mut t29 = 0
  let mut t16 = 0
  let mut t12 = 0
  let mut d17 = 0
  let mut s0 = 0
  for i in 0..<p.n_layers {
    let mi = p.moe[i]
    if mi.gate_type == 19 { t19 = t19 + 1 }
    if mi.gate_type == 29 { t29 = t29 + 1 }
    if mi.gate_type == 16 { t16 = t16 + 1 }
    if mi.gate_type == 12 { t12 = t12 + 1 }
    if mi.down_type == 17 { d17 = d17 + 1 }
    if mi.gate_slice == 0 { s0 = s0 + 1 }
  }
  println("L25 O1-q4: qmap=" + t19.to_string() + "/" + t29.to_string() + "/" + t16.to_string() +
    "/" + t12.to_string() + " down17=" + d17.to_string() + " slice0=" + s0.to_string() +
    " bpt=" + p.bytes_per_token.to_string())
  assert_eq(t19, 24)
  assert_eq(t29, 8)
  assert_eq(t16, 8)
  assert_eq(t12, 0)
  assert_eq(d17, 8)
  assert_eq(s0, 16)
  assert_eq(p.moe[0].gate_slice, 204800)
  assert_eq(p.max_slice_bytes, 204800)
}

test "L25 O1: unknown arch is rejected" {
  assert_eq(@engine.profile_arch_supported("hy_v3"), true)
  assert_eq(@engine.profile_arch_supported("qwen35"), true)
  assert_eq(@engine.profile_arch_supported("qwen4exp"), true)
  assert_eq(@engine.profile_arch_supported("llama"), false)
  assert_eq(@engine.profile_arch_supported(""), false)
}
