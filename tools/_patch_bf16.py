p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

old = b"""    @engine.FusedKind::BF16 => {
      // bf16 values themselves: keep the exponent small so magnitudes stay sane
      let pairs = nbytes / 2
      for i in 0..<pairs {
        b[i * 2] = (0 : Byte)
        b[i * 2 + 1] = (0x24 : Byte)
      }
    }"""
new = b"""    @engine.FusedKind::BF16 => {
      // Realistic bf16 magnitudes.  The old pattern (0x2400) decodes to ~2^-55,
      // which made the reference output ~0 and the relative-error check
      // vacuous.  0x3F00 -> 0.5 and 0x4000 -> 2.0 in bf16.
      let pairs = nbytes / 2
      for i in 0..<pairs {
        b[i * 2] = (0 : Byte)
        if i % 2 == 0 {
          b[i * 2 + 1] = (0x3F : Byte)
        } else {
          b[i * 2 + 1] = (0x40 : Byte)
        }
      }
    }"""
assert d.count(old)==1
d = d.replace(old,new)
open(p,'wb').write(d)
print("bf16 magnitudes fixed")
