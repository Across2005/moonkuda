p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

# 1) Q4_K synthetic blocks must have a NONZERO dmin, otherwise the -dmin*min
#    term (the very thing the scale-base fix touches) is multiplied by zero.
old = b"""    @engine.FusedKind::Q4K => {
      for bi in 0..<(nbytes / 144) {
        b[bi * 144] = (0 : Byte)
        b[bi * 144 + 1] = (0x24 : Byte)
        b[bi * 144 + 2] = (0 : Byte)
        b[bi * 144 + 3] = (0 : Byte)
      }
    }"""
new = b"""    @engine.FusedKind::Q4K => {
      // d = 2^-6 at +0, dmin = 2^-6 at +2.  dmin MUST be nonzero: with dmin=0
      // the whole -dmin*min branch is multiplied by zero and a wrong (min)
      // decoding would still pass.
      for bi in 0..<(nbytes / 144) {
        b[bi * 144] = (0 : Byte)
        b[bi * 144 + 1] = (0x24 : Byte)
        b[bi * 144 + 2] = (0 : Byte)
        b[bi * 144 + 3] = (0x24 : Byte)
      }
    }"""
assert d.count(old)==1
d = d.replace(old,new)

# 2) allow an explicit weight payload so a real GGUF block can be tested
old = b"fn check_fused(kind : @engine.FusedKind, m : Int, k : Int) -> Float? {"
new = b"fn check_fused(kind : @engine.FusedKind, m : Int, k : Int,\n                   w_override : FixedArray[Byte]?) -> Float? {"
assert d.count(old)==1
d = d.replace(old,new)

old = b"""      let w = synth_bytes(kind, wbytes)"""
new = b"""      let w = match w_override {
        Some(b) => b
        None => synth_bytes(kind, wbytes)
      }"""
assert d.count(old)==1
d = d.replace(old,new)

# 3) existing call sites pass None
for kind in ["kind_bf16", "kind_q8_0", "kind_q6k", "kind_q4k"]:
    for args in [", 4, 2048)", ", 1, 256)"]:
        old = ("@engine.%s(), 4, 2048)" % kind).encode()
        new = ("@engine.%s(), 4, 2048, None)" % kind).encode()
        if d.count(old)==1:
            d = d.replace(old,new)
        old = ("@engine.%s(), 1, 256)" % kind).encode()
        new = ("@engine.%s(), 1, 256, None)" % kind).encode()
        if d.count(old)==1:
            d = d.replace(old,new)

assert d.count(b"2048, None)")==4, d.count(b"2048, None)")
assert d.count(b"256, None)")==2, d.count(b"256, None)")

open(p,'wb').write(d)
print("refactored", len(d))
