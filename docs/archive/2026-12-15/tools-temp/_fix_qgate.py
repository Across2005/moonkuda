p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx2.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
bad1 = "  \".visible .entry qgate_split(.param .u64 p_qf,.param .u64 p_q,.param .u64 p_g,\" +\n"
good1 = "  \".visible .entry qgate_split(.param .u64 p_qf,.param .u64 p_q,.param .u64 p_g,\" +\n"
# kernel body: replace the three address lines
b1 = "  \" mad.lo.u32 %o1,%h,2,%d; mul.lo.u32 %o1,%o1,%hd; mul.lo.u32 %o1,%o1,4;\\n\" +\n"
g1 = "  \" mad.lo.u32 %o1,%h,%s2,%d; mul.lo.u32 %o1,%o1,4;\\n\" +\n"
assert s.count(b1) == 1, s.count(b1)
s = s.replace(b1, g1)
b2 = "  \" mad.lo.u32 %o1,%h,2,%hd; add.u32 %o1,%o1,%d; mul.lo.u32 %o1,%o1,4;\\n\" +\n"
g2 = "  \" mad.lo.u32 %o1,%h,%s2,%hd; add.u32 %o1,%o1,%d; mul.lo.u32 %o1,%o1,4;\\n\" +\n"
assert s.count(b2) == 1, s.count(b2)
s = s.replace(b2, g2)
# param list: add p_s2 and its load; register list: add %s2
b3 = "'.param .u32 p_hd){\\n" +'
g3 = "'.param .u32 p_hd,.param .u32 p_s2){\\n" +'
assert s.count(b3) == 1, s.count(b3)
s = s.replace(b3, g3)
b4 = "'.reg .pred %p; .reg .u32 %hd,%h,%d,%o1,%o2; \" +'
g4 = "'.reg .pred %p; .reg .u32 %hd,%s2,%h,%d,%o1,%o2; \" +'
assert s.count(b4) == 1, s.count(b4)
s = s.replace(b4, g4)
b5 = "  \" ld.param.u32 %hd,[p_hd];\\n" +\n" +\n  \" mov.u32 %h,%ctaid.x; mov.u32 %d,%tid.x;\\n" +\n" +\n  " ret;\\n}\""
# simpler: add the s2 load right after the hd load (first occurrence only)
b6 = "  \" ld.param.u32 %hd,[p_hd];\\n\" +\n"
g6 = "  \" ld.param.u32 %hd,[p_hd]; ld.param.u32 %s2,[p_s2];\\n\" +\n"
assert s.count(b6) == 1, s.count(b6)
s = s.replace(b6, g6)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("qgate addressing fixed")