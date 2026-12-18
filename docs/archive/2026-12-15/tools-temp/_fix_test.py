p = r"E:/A3.8/release/moonkuda/src/engine/attn_dev_test.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
# remove the accidental pipeline garbage block
bad = """  for i in 0..<(kv_dim * seq) {
    // k cache bytes laid out [kh][t][d]
    K[i] = kv_k_bytes[i * 4].to_int().reinterpret_as_uint() |> ignore
  }
  // decode the F32 caches from the byte arrays properly
"""
good = "  // decode the F32 caches from the byte arrays\n"
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("cleaned")