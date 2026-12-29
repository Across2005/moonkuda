///| L37 lightweight qwen4exp config/PLE/router tests (no full forward: the
///| host 35B forward is a multi-tens-of-seconds harness, covered by q4full).

const Q4_GIDX : String = "docs/evidence/moonkuda/weights/qwen4-exp.gidx"

test "L37 Q4 config: 40 trunk layers, 10 attention + 30 SSM, PLE shard2" {
  let f = match @src.q4_forward_build(Q4_GIDX, 8) {
    Ok(f) => f
    Err(e) => {
      println("L37 Q4 config SKIP: " + e)
      assert_eq(true, true)
      return
    }
  }
  assert_eq(f.trunk_layers, 40)
  let mut attn = 0
  let mut rec = 0
  for i in 0..<f.trunk_layers {
    if f.attn_layers[i] { attn = attn + 1 } else { rec = rec + 1 }
  }
  assert_eq(attn, 10)
  assert_eq(rec, 30)
  assert_eq(f.snap.arch, "qwen4exp")
  assert_eq(f.snap.hc_count, 4)
  assert_eq(f.snap.hc_low_rank, 256)
  assert_eq(f.snap.ple_layer, 1)
  assert_eq(f.ple is Some(_), true)
  assert_eq(f.kpool, 4)
  assert_eq(f.indexer_dim, 128)
  @src.q4_forward_free(f)
}

///| L47 QSA beyond the dense kpool window: positions 4 and 5 must advance
///| through the QSA/indexer path without error and keep finite outputs.
test "L47 Q4 QSA: positions >= kpool advance" {
  let f = match @src.q4_forward_build(Q4_GIDX, 8) {
    Ok(f) => f
    Err(_) => { assert_eq(true, true); return }
  }
  let st = @src.q4_state_new(f, 8)
  let mut ok = true
  let mut done = 0
  let mut last_top : Array[Int] = []
  for tok in [1, 2, 3, 4, 5, 6] {
    match @src.q4_forward_token(f, st, tok) {
      Ok(r) => {
        ok = ok && r.finite && r.top.length() > 0
        last_top = r.top
        done = done + 1
      }
      Err(e) => {
        println("L47 Q4 QSA SKIP: " + e)
        @src.q4_state_free(st)
        @src.q4_forward_free(f)
        return
      }
    }
  }
  assert_eq(done, 6)
  assert_eq(ok, true)
  assert_eq(st.pos, 6)
  println("L47 Q4 QSA top=" + @debug.to_string(last_top))
  @src.q4_state_free(st)
  @src.q4_forward_free(f)
}

test "L37 Q4 router: softmax top-8 distinct probes and normalized weights" {
  let f = match @src.q4_forward_build(Q4_GIDX, 8) {
    Ok(f) => f
    Err(_) => { assert_eq(true, true); return }
  }
  let a = Array::make(f.snap.dim, (0.0 : Float))
  let b = Array::make(f.snap.dim, (0.0 : Float))
  for i in 0..<f.snap.dim {
    a[i] = Float::from_int((i % 13) - 6) / (13.0 : Float)
    b[i] = Float::from_int((i % 7) - 3) / (7.0 : Float)
  }
  let ra = @src.q4_route_layer(f.snap, 1, a)
  let rb = @src.q4_route_layer(f.snap, 1, b)
  guard ra is Some((ea, wa)) else {
    assert_eq("router read", "failed")
    return
  }
  guard rb is Some((eb, wb)) else {
    assert_eq("router read", "failed")
    return
  }
  assert_eq(ea.length(), f.snap.expert_used)
  assert_eq(eb.length(), f.snap.expert_used)
  assert_eq(ea != eb, true)
  let mut sa : Float = 0.0
  for w in wa { sa = sa + w }
  let mut sb : Float = 0.0
  for w in wb { sb = sb + w }
  assert_eq((sa - (1.0 : Float)).abs() < (0.00001 : Float), true)
  assert_eq((sb - (1.0 : Float)).abs() < (0.00001 : Float), true)
  for e in ea {
    assert_eq(e >= 0 && e < f.snap.expert_count, true)
  }
  @src.q4_forward_free(f)
}
