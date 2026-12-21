///| Fused elementwise and batched kernels for the MiniCPM5 / DSpark path.
///|
///| These cut kernel launch counts and repeated weight reads that otherwise
///| dominate the per-token forward on the launch-limited GPU path.

///| Fused SiLU-GLU activation: out[i] = (g[i] * sigmoid(g[i])) * u[i].
///| One thread per element (grid = grid_for(n, 256)); arithmetic order matches
///| the previous sigmoid_k + vec_mul + vec_mul launch sequence.
pub const PTX_SILU_MUL : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry silu_mul_k(.param .u64 p_g,.param .u64 p_u," +
  ".param .u64 p_o,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt;\n" +
  " .reg .u64 %pg,%pu,%po,%ro;\n" +
  " .reg .f32 %g,%u,%e,%d,%s,%a;\n" +
  " ld.param.u64 %pg,[p_g]; ld.param.u64 %pu,[p_u]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pg,%pg,%ro; add.u64 %pu,%pu,%ro; add.u64 %po,%po,%ro;\n" +
  " ld.global.f32 %g,[%pg]; ld.global.f32 %u,[%pu];\n" +
  " neg.f32 %e,%g; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %s,%d;\n" +
  " mul.f32 %a,%g,%s; mul.f32 %a,%a,%u;\n" +
  " st.global.f32 [%po],%a;\n" +
  "DONE: ret;\n}\n"

///| Fused scaled accumulate: out[i] = out[i] + e[i] * w.
///| Matches the previous vec_scale (t = e * w) + vec_add (out + t) pair.
pub const PTX_SCALE_ADD : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry scale_add_k(.param .u64 p_e,.param .u64 p_o," +
  ".param .f32 p_w,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt;\n" +
  " .reg .u64 %pe,%po,%ro;\n" +
  " .reg .f32 %e,%o,%w,%t;\n" +
  " ld.param.u64 %pe,[p_e]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.f32 %w,[p_w]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pe,%pe,%ro; add.u64 %po,%po,%ro;\n" +
  " ld.global.f32 %e,[%pe]; ld.global.f32 %o,[%po];\n" +
  " mul.f32 %t,%e,%w; add.f32 %o,%o,%t;\n" +
  " st.global.f32 [%po],%o;\n" +
  "DONE: ret;\n}\n"

///| Non-causal multi-head GQA attention over a draft noise block.
///|
///| grid = bsz * nh blocks, one warp per (block token b, head h); block index
///| bid = b*nh + h. Every query sees m in [0, seq_total) (context + block):
///|   Q    [bsz*nh][hd]       (q offset = bid*hd)
///|   K    [nkv][cap][hd]     (K[kh][t][d])
///|   V    [nkv][hd][cap]     (V[kh][d][t])
///|   out  [bsz*nh][hd]
///|   scores/probs [bsz*nh][cap]
///| hd <= 128. No output gate (Qwen3-style draft backbone).
pub const PTX_ATTN_BLOCK : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_block_mh(.param .u64 p_q,.param .u64 p_k," +
  ".param .u64 p_v,.param .u64 p_o,.param .u64 p_sc,.param .u64 p_pr," +
  ".param .u32 p_seq,.param .u32 p_cap,.param .u32 p_hd," +
  ".param .u32 p_group,.param .u32 p_nh,.param .f32 p_scale){\n" +
  " .reg .pred %p,%pl,%pz;\n" +
  " .reg .u32 %bid,%h,%kh,%lane,%d,%m,%seq,%cap,%hd,%group,%nh,%t,%off;\n" +
  " .reg .u64 %pq,%pk,%pv,%po,%psc,%ppr,%a0,%a1,%ro;\n" +
  " .reg .f32 %q0,%q1,%q2,%q3,%x,%acc,%tf,%score,%mx,%e,%sum,%inv,%pv0,%o0,%o1,%o2,%o3,%scale;\n" +
  " ld.param.u64 %pq,[p_q]; ld.param.u64 %pk,[p_k]; ld.param.u64 %pv,[p_v];\n" +
  " ld.param.u64 %po,[p_o]; ld.param.u64 %psc,[p_sc]; ld.param.u64 %ppr,[p_pr];\n" +
  " ld.param.u32 %seq,[p_seq]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %group,[p_group];\n" +
  " ld.param.u32 %nh,[p_nh]; ld.param.f32 %scale,[p_scale];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " rem.u32 %h,%bid,%nh;\n" +
  " div.u32 %kh,%h,%group;\n" +
  " mul.lo.u32 %t,%bid,%hd; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pq,%pq,%ro; add.u64 %po,%po,%ro;\n" +
  " mul.lo.u32 %t,%bid,%cap; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %psc,%psc,%ro; add.u64 %ppr,%ppr,%ro;\n" +
  " mul.lo.u32 %t,%kh,%cap; mul.lo.u32 %t,%t,%hd; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pk,%pk,%ro;\n" +
  " mul.lo.u32 %t,%kh,%hd; mul.lo.u32 %t,%t,%cap; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pv,%pv,%ro;\n" +
  " mov.f32 %q0,0f00000000; mov.f32 %q1,0f00000000;\n" +
  " mov.f32 %q2,0f00000000; mov.f32 %q3,0f00000000;\n" +
  " mov.u32 %d,%lane; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%pq,%ro;\n" +
  " @%pl ld.global.f32 %q0,[%a0];\n" +
  " add.u32 %d,%lane,32; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%pq,%ro;\n" +
  " @%pl ld.global.f32 %q1,[%a0];\n" +
  " add.u32 %d,%lane,64; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%pq,%ro;\n" +
  " @%pl ld.global.f32 %q2,[%a0];\n" +
  " add.u32 %d,%lane,96; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%pq,%ro;\n" +
  " @%pl ld.global.f32 %q3,[%a0];\n" +
  " mov.f32 %mx,0fFF7FFFFF; mov.u32 %m,0;\n" +
  "SCORE_LOOP:\n" +
  " setp.ge.u32 %p,%m,%seq; @%p bra SCORE_DONE;\n" +
  " mov.f32 %acc,0f00000000;\n" +
  " mul.lo.u32 %t,%m,%hd;\n" +
  " mov.u32 %d,%lane; setp.lt.u32 %pl,%d,%hd;\n" +
  " add.u32 %off,%t,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pk,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %acc,%x,%q0,%acc;\n" +
  " add.u32 %d,%lane,32; setp.lt.u32 %pl,%d,%hd;\n" +
  " add.u32 %off,%t,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pk,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %acc,%x,%q1,%acc;\n" +
  " add.u32 %d,%lane,64; setp.lt.u32 %pl,%d,%hd;\n" +
  " add.u32 %off,%t,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pk,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %acc,%x,%q2,%acc;\n" +
  " add.u32 %d,%lane,96; setp.lt.u32 %pl,%d,%hd;\n" +
  " add.u32 %off,%t,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pk,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %acc,%x,%q3,%acc;\n" +
  " shfl.sync.down.b32 %tf,%acc,16,31,0xffffffff; add.f32 %acc,%acc,%tf;\n" +
  " shfl.sync.down.b32 %tf,%acc,8,31,0xffffffff; add.f32 %acc,%acc,%tf;\n" +
  " shfl.sync.down.b32 %tf,%acc,4,31,0xffffffff; add.f32 %acc,%acc,%tf;\n" +
  " shfl.sync.down.b32 %tf,%acc,2,31,0xffffffff; add.f32 %acc,%acc,%tf;\n" +
  " shfl.sync.down.b32 %tf,%acc,1,31,0xffffffff; add.f32 %acc,%acc,%tf;\n" +
  " shfl.sync.idx.b32 %acc,%acc,0,31,0xffffffff;\n" +
  " setp.eq.u32 %pz,%lane,0;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%psc,%ro;\n" +
  " @%pz st.global.f32 [%a0],%acc;\n" +
  " mul.f32 %score,%acc,%scale;\n" +
  " max.f32 %mx,%mx,%score;\n" +
  " add.u32 %m,%m,1; bra SCORE_LOOP;\n" +
  "SCORE_DONE:\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %m,0;\n" +
  "EXP_LOOP:\n" +
  " setp.ge.u32 %p,%m,%seq; @%p bra EXP_DONE;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%psc,%ro; ld.global.f32 %x,[%a0];\n" +
  " mul.f32 %e,%x,%scale; sub.f32 %e,%e,%mx;\n" +
  " mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " setp.eq.u32 %pz,%lane,0;\n" +
  " add.u64 %a1,%ppr,%ro; @%pz st.global.f32 [%a1],%e;\n" +
  " add.f32 %sum,%sum,%e;\n" +
  " add.u32 %m,%m,1; bra EXP_LOOP;\n" +
  "EXP_DONE:\n" +
  " rcp.approx.f32 %inv,%sum;\n" +
  " mov.f32 %o0,0f00000000; mov.f32 %o1,0f00000000;\n" +
  " mov.f32 %o2,0f00000000; mov.f32 %o3,0f00000000;\n" +
  " mov.u32 %m,0;\n" +
  "OUT_LOOP:\n" +
  " setp.ge.u32 %p,%m,%seq; @%p bra OUT_DONE;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a0,%ppr,%ro;\n" +
  " ld.global.f32 %pv0,[%a0];\n" +
  " mov.u32 %d,%lane; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %t,%d,%cap; add.u32 %t,%t,%m; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a0,%pv,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %o0,%pv0,%x,%o0;\n" +
  " add.u32 %d,%lane,32; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %t,%d,%cap; add.u32 %t,%t,%m; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a0,%pv,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %o1,%pv0,%x,%o1;\n" +
  " add.u32 %d,%lane,64; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %t,%d,%cap; add.u32 %t,%t,%m; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a0,%pv,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %o2,%pv0,%x,%o2;\n" +
  " add.u32 %d,%lane,96; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %t,%d,%cap; add.u32 %t,%t,%m; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a0,%pv,%ro; mov.f32 %x,0f00000000;\n" +
  " @%pl ld.global.f32 %x,[%a0]; fma.rn.f32 %o3,%pv0,%x,%o3;\n" +
  " add.u32 %m,%m,1; bra OUT_LOOP;\n" +
  "OUT_DONE:\n" +
  " mov.u32 %d,%lane; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a1,%po,%ro;\n" +
  " mul.f32 %o0,%o0,%inv; @%pl st.global.f32 [%a1],%o0;\n" +
  " add.u32 %d,%lane,32; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a1,%po,%ro;\n" +
  " mul.f32 %o1,%o1,%inv; @%pl st.global.f32 [%a1],%o1;\n" +
  " add.u32 %d,%lane,64; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a1,%po,%ro;\n" +
  " mul.f32 %o2,%o2,%inv; @%pl st.global.f32 [%a1],%o2;\n" +
  " add.u32 %d,%lane,96; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a1,%po,%ro;\n" +
  " mul.f32 %o3,%o3,%inv; @%pl st.global.f32 [%a1],%o3;\n" +
  " ret;\n}\n"

///| Batched BF16 GEMV (up to 8 tokens) with weight reuse:
///|   Y[n][m] = sum_k bf16(A[m][k]) * X[n][k]
///| grid.x = M rows, one warp per row; A bytes are loaded ONCE per (row,k)
///| and applied to all N tokens (X token-major [N][K], Y token-major [N][M]).
///| params: p_A, p_x, p_y, p_k, p_m, p_n (n <= 8).
pub const PTX_GEMV_BF16_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_bf16_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%u32,%m,%n,%t,%st;\n" +
  " .reg .u64 %pA,%py,%pa,%pb,%ro,%st64,%a0,%a1,%a2,%a3,%a4,%a5,%a6,%a7,%l0,%l1,%l2,%l3,%l4,%l5,%l6,%l7;\n" +
  " .reg .u16 %u16;\n" +
  " .reg .b32 %bits;\n" +
  " .reg .f32 %a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf;\n" +
  " .reg .u32 %c32,%c65536;\n" +
  " mov.u32 %c32,32; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %py,[p_x]; ld.param.u64 %pa,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.u32 %m,[p_m]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " setp.gt.u32 %p1,%n,1; setp.gt.u32 %p2,%n,2; setp.gt.u32 %p3,%n,3;\n" +
  " setp.gt.u32 %p4,%n,4; setp.gt.u32 %p5,%n,5; setp.gt.u32 %p6,%n,6;\n" +
  " setp.gt.u32 %p7,%n,7;\n" +
  " mul.lo.u32 %t,%k,4; cvt.u64.u32 %ro,%t;\n" +
  " mov.u64 %a0,%py; add.u64 %a1,%a0,%ro; add.u64 %a2,%a1,%ro;\n" +
  " add.u64 %a3,%a2,%ro; add.u64 %a4,%a3,%ro; add.u64 %a5,%a4,%ro;\n" +
  " add.u64 %a6,%a5,%ro; add.u64 %a7,%a6,%ro;\n" +
  " mov.f32 %x1,0f00000000; mov.f32 %x2,0f00000000; mov.f32 %x3,0f00000000;\n" +
  " mov.f32 %x4,0f00000000; mov.f32 %x5,0f00000000; mov.f32 %x6,0f00000000;\n" +
  " mov.f32 %x7,0f00000000;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000; mov.f32 %s2,0f00000000;\n" +
  " mov.f32 %s3,0f00000000; mov.f32 %s4,0f00000000; mov.f32 %s5,0f00000000;\n" +
  " mov.f32 %s6,0f00000000; mov.f32 %s7,0f00000000;\n" +
  " mul.lo.u32 %row,%bid,%k;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT:\n" +
  " setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " add.u32 %off,%row,%i; mul.lo.u32 %off,%off,2; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %l0,%pA,%ro; ld.global.u16 %u16,[%l0];\n" +
  " cvt.u32.u16 %u32,%u16; mul.lo.u32 %u32,%u32,%c65536;\n" +
  " mov.b32 %bits,%u32; mov.b32 %a,%bits;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %l0,%a0,%ro; ld.global.f32 %x0,[%l0];\n" +
  " add.u64 %l1,%a1,%ro; @%p1 ld.global.f32 %x1,[%l1];\n" +
  " add.u64 %l2,%a2,%ro; @%p2 ld.global.f32 %x2,[%l2];\n" +
  " add.u64 %l3,%a3,%ro; @%p3 ld.global.f32 %x3,[%l3];\n" +
  " add.u64 %l4,%a4,%ro; @%p4 ld.global.f32 %x4,[%l4];\n" +
  " add.u64 %l5,%a5,%ro; @%p5 ld.global.f32 %x5,[%l5];\n" +
  " add.u64 %l6,%a6,%ro; @%p6 ld.global.f32 %x6,[%l6];\n" +
  " add.u64 %l7,%a7,%ro; @%p7 ld.global.f32 %x7,[%l7];\n" +
  " fma.rn.f32 %s0,%a,%x0,%s0; fma.rn.f32 %s1,%a,%x1,%s1;\n" +
  " fma.rn.f32 %s2,%a,%x2,%s2; fma.rn.f32 %s3,%a,%x3,%s3;\n" +
  " fma.rn.f32 %s4,%a,%x4,%s4; fma.rn.f32 %s5,%a,%x5,%s5;\n" +
  " fma.rn.f32 %s6,%a,%x6,%s6; fma.rn.f32 %s7,%a,%x7,%s7;\n" +
  " add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
  " shfl.sync.down.b32 %tf,%s0,16,31,0xffffffff; add.f32 %s0,%s0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s0,8,31,0xffffffff; add.f32 %s0,%s0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s0,4,31,0xffffffff; add.f32 %s0,%s0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s0,2,31,0xffffffff; add.f32 %s0,%s0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s0,1,31,0xffffffff; add.f32 %s0,%s0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s1,16,31,0xffffffff; add.f32 %s1,%s1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s1,8,31,0xffffffff; add.f32 %s1,%s1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s1,4,31,0xffffffff; add.f32 %s1,%s1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s1,2,31,0xffffffff; add.f32 %s1,%s1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s1,1,31,0xffffffff; add.f32 %s1,%s1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s2,16,31,0xffffffff; add.f32 %s2,%s2,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s2,8,31,0xffffffff; add.f32 %s2,%s2,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s2,4,31,0xffffffff; add.f32 %s2,%s2,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s2,2,31,0xffffffff; add.f32 %s2,%s2,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s2,1,31,0xffffffff; add.f32 %s2,%s2,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s3,16,31,0xffffffff; add.f32 %s3,%s3,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s3,8,31,0xffffffff; add.f32 %s3,%s3,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s3,4,31,0xffffffff; add.f32 %s3,%s3,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s3,2,31,0xffffffff; add.f32 %s3,%s3,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s3,1,31,0xffffffff; add.f32 %s3,%s3,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s4,16,31,0xffffffff; add.f32 %s4,%s4,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s4,8,31,0xffffffff; add.f32 %s4,%s4,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s4,4,31,0xffffffff; add.f32 %s4,%s4,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s4,2,31,0xffffffff; add.f32 %s4,%s4,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s4,1,31,0xffffffff; add.f32 %s4,%s4,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s5,16,31,0xffffffff; add.f32 %s5,%s5,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s5,8,31,0xffffffff; add.f32 %s5,%s5,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s5,4,31,0xffffffff; add.f32 %s5,%s5,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s5,2,31,0xffffffff; add.f32 %s5,%s5,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s5,1,31,0xffffffff; add.f32 %s5,%s5,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s6,16,31,0xffffffff; add.f32 %s6,%s6,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s6,8,31,0xffffffff; add.f32 %s6,%s6,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s6,4,31,0xffffffff; add.f32 %s6,%s6,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s6,2,31,0xffffffff; add.f32 %s6,%s6,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s6,1,31,0xffffffff; add.f32 %s6,%s6,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s7,16,31,0xffffffff; add.f32 %s7,%s7,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s7,8,31,0xffffffff; add.f32 %s7,%s7,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s7,4,31,0xffffffff; add.f32 %s7,%s7,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s7,2,31,0xffffffff; add.f32 %s7,%s7,%tf;\n" +
  " shfl.sync.down.b32 %tf,%s7,1,31,0xffffffff; add.f32 %s7,%s7,%tf;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pa,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%m,4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"
