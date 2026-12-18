p = r"E:/A3.8/release/moonkuda/src/engine/attn_dev_test.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
# uppercase single-letter locals appear to conflict with MoonBit parsing;
# rename to lowercase cache names
s = s.replace("let K = FixedArray::make", "let kcache = FixedArray::make")
s = s.replace("let V = FixedArray::make", "let vcache = FixedArray::make")
s = s.replace("K[i] = ", "kcache[i] = ")
s = s.replace("V[i] = ", "vcache[i] = ")
s = s.replace("K[kh * seq * head_dim + pos * head_dim + d] = kv[kh * head_dim + d]",
              "kcache[kh * seq * head_dim + pos * head_dim + d] = kv[kh * head_dim + d]")
s = s.replace("V[kh * head_dim * seq + d * seq + pos] = vv[kh * head_dim + d]",
              "vcache[kh * head_dim * seq + d * seq + pos] = vv[kh * head_dim + d]")
s = s.replace("K[kh * seq * head_dim + t * head_dim + d]",
              "kcache[kh * seq * head_dim + t * head_dim + d]")
s = s.replace("V[kh * head_dim * seq + d * seq + t]",
              "vcache[kh * head_dim * seq + d * seq + t]")
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("renamed")