///| Fused multi-head causal GQA attention + sigmoid output gate (MiniCPM5).
///|
///| Replaces the per-head launch loop (scores gemv + softmaxz + weighted-sum
///| gemv, 3*n_heads launches per layer) with ONE launch (grid = n_heads, one
///| warp per head). Layout matches the existing KV cache and scratch buffers:
///|   Q    [nh][hd]            (already NeoX-roped)
///|   K    [nkv][cap][hd]      (K[kh][t][d])
///|   V    [nkv][hd][cap]      (V[kh][d][t])
///|   gate [nh][hd]            (pre-sigmoid attention gate)
///|   out  [nh][hd]            (sigmoid(gate) * attention)
///|   scores/probs [nh][cap]   (per-head scratch)
///| Supports hd <= 128 (lane strides by 32, four accumulators).
pub const PTX_ATTN_GQA_GATE : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_gqa_gate(.param .u64 p_q,.param .u64 p_k," +
  ".param .u64 p_v,.param .u64 p_g,.param .u64 p_o,.param .u64 p_sc," +
  ".param .u64 p_pr,.param .u32 p_seq,.param .u32 p_cap," +
  ".param .u32 p_hd,.param .u32 p_group,.param .f32 p_scale){\n" +
  " .reg .pred %p,%pl,%pz;\n" +
  " .reg .u32 %h,%kh,%lane,%d,%m,%seq,%cap,%hd,%group,%t,%off;\n" +
  " .reg .u64 %pq,%pk,%pv,%pg,%po,%psc,%ppr,%a0,%a1,%ro;\n" +
  " .reg .f32 %q0,%q1,%q2,%q3,%x,%acc,%tf,%score,%mx,%e,%sum,%inv,%pv0,%o0,%o1,%o2,%o3,%gv,%sg,%scale;\n" +
  " ld.param.u64 %pq,[p_q]; ld.param.u64 %pk,[p_k]; ld.param.u64 %pv,[p_v];\n" +
  " ld.param.u64 %pg,[p_g]; ld.param.u64 %po,[p_o]; ld.param.u64 %psc,[p_sc];\n" +
  " ld.param.u64 %ppr,[p_pr];\n" +
  " ld.param.u32 %seq,[p_seq]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %group,[p_group];\n" +
  " ld.param.f32 %scale,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " div.u32 %kh,%h,%group;\n" +
  // head-relative base pointers
  " mul.lo.u32 %t,%h,%hd; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pq,%pq,%ro; add.u64 %pg,%pg,%ro; add.u64 %po,%po,%ro;\n" +
  " mul.lo.u32 %t,%h,%cap; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %psc,%psc,%ro; add.u64 %ppr,%ppr,%ro;\n" +
  " mul.lo.u32 %t,%kh,%cap; mul.lo.u32 %t,%t,%hd; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pk,%pk,%ro;\n" +
  " mul.lo.u32 %t,%kh,%hd; mul.lo.u32 %t,%t,%cap; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pv,%pv,%ro;\n" +
  // q0..q3 = Q[lane + 32*j] (0 outside hd)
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
  // pass 1: scores[m] = dot(K[m], Q), track scaled max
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
  // pass 2: e[m] = exp(score[m]*scale - max), sum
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
  // pass 3: out[d] = (sum_m e[m] * V[d][m]) * inv_sum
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
  // gate + normalize + store
  " mov.u32 %d,%lane; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pg,%ro; add.u64 %a1,%po,%ro;\n" +
  " mov.f32 %gv,0f00000000; @%pl ld.global.f32 %gv,[%a0];\n" +
  " neg.f32 %e,%gv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %sg,%e,0f3F800000; rcp.approx.f32 %sg,%sg;\n" +
  " mul.f32 %o0,%o0,%inv; mul.f32 %o0,%o0,%sg;\n" +
  " @%pl st.global.f32 [%a1],%o0;\n" +
  " add.u32 %d,%lane,32; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pg,%ro; add.u64 %a1,%po,%ro;\n" +
  " mov.f32 %gv,0f00000000; @%pl ld.global.f32 %gv,[%a0];\n" +
  " neg.f32 %e,%gv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %sg,%e,0f3F800000; rcp.approx.f32 %sg,%sg;\n" +
  " mul.f32 %o1,%o1,%inv; mul.f32 %o1,%o1,%sg;\n" +
  " @%pl st.global.f32 [%a1],%o1;\n" +
  " add.u32 %d,%lane,64; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pg,%ro; add.u64 %a1,%po,%ro;\n" +
  " mov.f32 %gv,0f00000000; @%pl ld.global.f32 %gv,[%a0];\n" +
  " neg.f32 %e,%gv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %sg,%e,0f3F800000; rcp.approx.f32 %sg,%sg;\n" +
  " mul.f32 %o2,%o2,%inv; mul.f32 %o2,%o2,%sg;\n" +
  " @%pl st.global.f32 [%a1],%o2;\n" +
  " add.u32 %d,%lane,96; setp.lt.u32 %pl,%d,%hd;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a0,%pg,%ro; add.u64 %a1,%po,%ro;\n" +
  " mov.f32 %gv,0f00000000; @%pl ld.global.f32 %gv,[%a0];\n" +
  " neg.f32 %e,%gv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %sg,%e,0f3F800000; rcp.approx.f32 %sg,%sg;\n" +
  " mul.f32 %o3,%o3,%inv; mul.f32 %o3,%o3,%sg;\n" +
  " @%pl st.global.f32 [%a1],%o3;\n" +
  " ret;\n" +
  "}\n"
