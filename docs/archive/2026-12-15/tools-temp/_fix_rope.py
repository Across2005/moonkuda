p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx3.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
bad = ('  ".reg .f32 %x0,%x1,%c,%s,%y0,%y1;\\n" +')
good = ('  ".reg .f32 %x0,%x1,%c,%s,%y0,%y1,%tf;\\n" +')
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
bad2 = ('  " mul.f32 %y1,%x1,%c; mul.f32 %t,%x0,%s; add.f32 %y1,%y1,%t;\\n" +')
good2 = ('  " mul.f32 %y1,%x1,%c; mul.f32 %tf,%x0,%s; add.f32 %y1,%y1,%tf;\\n" +')
assert s.count(bad2) == 1, s.count(bad2)
s = s.replace(bad2, good2)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("rope f32 temp fixed")