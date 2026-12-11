p = r"E:/A3.8/release/moonkuda/src/engine/kernels_ptx_test.mbt"
d = open(p,'rb').read()

# 1) check_fused: print the real error, and make "no GPU" a hard failure instead of a silent pass.
old = b"""      let mut maxrel = (0.0 : Float)
      for i in 0..<m {
        let d = (got[i] - want[i]).abs()
        let scale = if want[i].abs() > (1.0 : Float) { want[i].abs() } else { (1.0 : Float) }
        let rel = d / scale
        if rel > maxrel { maxrel = rel }
      }
"""
new = b"""      let mut maxrel = (0.0 : Float)
      for i in 0..<m {
        let d = (got[i] - want[i]).abs()
        let scale = if want[i].abs() > (1.0 : Float) { want[i].abs() } else { (1.0 : Float) }
        let rel = d / scale
        if rel > maxrel { maxrel = rel }
      }
      // The measured error is part of the evidence: a silent pass is not a pass.
      println("FUSEDREL kind=" + kind_label(kind) + " m=" + m.to_string() +
              " k=" + k.to_string() + " maxrel=" + maxrel.to_string())
"""
assert d.count(old)==1
d = d.replace(old,new)

# 2) kind_label helper
old = b"""///| Run one fused GEMV on the device and compare with the CPU oracle.
"""
new = b"""///| Human-readable label for a fused kind, used in the printed evidence line.
fn kind_label(kind : @engine.FusedKind) -> String {
  match kind {
    @engine.FusedKind::Q6K => "Q6K"
    @engine.FusedKind::Q4K => "Q4K"
    @engine.FusedKind::BF16 => "BF16"
    @engine.FusedKind::Q8_0 => "Q8_0"
  }
}

///| Run one fused GEMV on the device and compare with the CPU oracle.
"""
assert d.count(old)==1
d = d.replace(old,new)

# 3) every per-kind test must FAIL when the GPU path is unavailable (None),
#    so a driver-less run cannot masquerade as a verified kernel.
old = b"""test "fused gemv bf16 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_bf16(), 4, 2048) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv bf16 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_bf16(), 4, 2048) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

old = b"""test "fused gemv q8_0 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q8_0(), 4, 2048) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv q8_0 matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q8_0(), 4, 2048) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

old = b"""test "fused gemv q6_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q6k(), 4, 2048) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv q6_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q6k(), 4, 2048) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

old = b"""test "fused gemv q4_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q4k(), 4, 2048) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv q4_k matches the cpu oracle (K=2048, M=4)" {
  match check_fused(@engine.kind_q4k(), 4, 2048) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

old = b"""test "fused gemv q4_k single block (K=256, M=1)" {
  match check_fused(@engine.kind_q4k(), 1, 256) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv q4_k single block (K=256, M=1)" {
  match check_fused(@engine.kind_q4k(), 1, 256) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

old = b"""test "fused gemv bf16 small case (K=256, M=1)" {
  match check_fused(@engine.kind_bf16(), 1, 256) {
    None => assert_eq(true, true)
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
new = b"""test "fused gemv bf16 small case (K=256, M=1)" {
  match check_fused(@engine.kind_bf16(), 1, 256) {
    None => assert_eq("GPU path unavailable: the fused kernel was NOT verified", "GPU path verified")
    Some(rel) => {
      assert_eq(rel < (0.00001 : Float), true)
    }
  }
}"""
assert d.count(old)==1
d = d.replace(old,new)

open(p,'wb').write(d)
print("hardened", len(d))
