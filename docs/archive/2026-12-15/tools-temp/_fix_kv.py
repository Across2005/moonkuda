p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
bad = "mul.lo.u32 %o1,%kh,%seq; mad.lo.u32 %o1,%o1,%hd,%pos; mul.lo.u32 %o1,%o1,%hd; add.u32 %o1,%o1,%d;"
good = "mul.lo.u32 %o1,%kh,%seq; mul.lo.u32 %o1,%o1,%hd; mad.lo.u32 %o1,%pos,%hd,%o1; add.u32 %o1,%o1,%d;"
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("kv K index fixed")