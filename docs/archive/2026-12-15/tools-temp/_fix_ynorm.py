p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
# the y store in rmsnorm_rows must include the row base
bad = ('  " mul.f32 %v,%x,%w; mul.f32 %v,%v,%mean;\\n" +\n'
       '  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\\n" +')
good = ('  " mul.f32 %v,%x,%w; mul.f32 %v,%v,%mean;\\n" +\n'
       '  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\\n" +\n'
       '  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\\n" +')
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("rmsnorm_rows y-base fixed")