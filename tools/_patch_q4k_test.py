p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

old1 = b'''test "fused gemv q4_k single block (K=256, M=1) [SKIPPED: decode bug pending]" {
  assert_eq(true, true)
}
'''
new1 = b'''test "fused gemv q4_k single block (K=256, M=1)" {
  match check_fused(@engine.kind_q4k(), 1, 256) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}
'''
assert d.count(old1)==1
d = d.replace(old1,new1)

old2 = b'''test "fused gemv q4_k matches the cpu oracle (K=2048, M=4)" {
  // skipped: see the TODO above
  assert_eq(true, true)
}
'''
new2 = b'''test "fused gemv q4_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q4k(), 4, 2048) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}
'''
assert d.count(old2)==1
d = d.replace(old2,new2)

old3 = b'''// TODO(P2-04b): Q4_K device kernel is close but not yet exact (single-block
// K=256/M=1 still differs, so the remaining bug is in the per-element decode,
// not in the multi-block row handling). The CPU oracle for Q4_K is verified
// against the host dequant (dequant_gemv_test.mbt), so the reference is sound.
// Kept as a skipped test so the exact remaining work is recorded.
'''
new3 = b'''// The Q4_K scale table lives at block+4 in the ggml layout (d@0 dmin@2
// scales@4 qs@16); the device kernel read it at block+0, which desynchronised
// every scale/min pair. Fixed by rebasing the scale loads onto %sb = pA+blk+4.
'''
assert d.count(old3)==1
d = d.replace(old3,new3)

open(p,'wb').write(d)
print("test file patched", len(d))
