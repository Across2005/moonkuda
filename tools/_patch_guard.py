p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

# non-vacuity guard inside check_fused: a zero reference would make rel==0 vacuous
old = b"""      let dev_w = FixedArray::make(1, 0UL)"""
new = b"""      // Non-vacuity: a zero reference would make maxrel==0 meaningless.
      let mut nonzero = 0
      for i in 0..<m { if want[i].abs() > (0.000001 : Float) { nonzero = nonzero + 1 } }
      if nonzero == 0 { return Some((99.0 : Float)) }
      let dev_w = FixedArray::make(1, 0UL)"""
assert d.count(old)==1
d = d.replace(old,new)

# non-vacuity guard in the real-block test
old = b"""      let want_arr = FixedArray::make(1, (0.0 : Float))"""
new = b"""      assert_eq(want.abs() > (0.000001 : Float), true)
      let want_arr = FixedArray::make(1, (0.0 : Float))"""
assert d.count(old)==1
d = d.replace(old,new)

open(p,'wb').write(d)
print("guards added")
