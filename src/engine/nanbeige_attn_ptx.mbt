///| Nanbeige plain-GQA attention kernels (L44 optimization).
///|
///| The first GPU slice launched four kernels per attention head (scores
///| gemv, scale, softmax, weighted-sum gemv), i.e. 48*4 launches per layer.
///| These two kernels fuse the whole attention half into two launches per
///| layer: one block per head.
///|
///| Layout (same as the existing attention kernels):
///|   K cache [kh][seq_cap][head_dim] (K contiguous over d per t)
///|   V cache [kh][head_dim][seq_cap] (V contiguous over t per d)
///|   scores/probs slices are [n_heads][seq_cap], zero-padded past `seq`.
///|
///| PTX subset constraints honored: no div.u32 (head->kv group computed by
///| repeated subtraction), rem-free, scalar f32 math, warp shuffles.

///| One block per query head (grid = n_heads, block = 32 lanes):
///| score[t] = dot(q_head, K[kh][t]) * scale; softmax over t in 0..seq;
///| probs[h][t] written for t < seq (tail stays zero).
pub const PTX_NB_SCORES_SOFTMAX : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry nb_scores_softmax(.param .u64 p_q,.param .u64 p_k," +
  ".param .u64 p_s,.param .u64 p_p,.param .u32 p_seq,.param .u32 p_cap," +
  ".param .u32 p_hd,.param .u32 p_grp,.param .f32 p_scale){\n" +
  " .reg .pred %p; .reg .u32 %h,%kh,%r,%grp,%seq,%cap,%hd,%lane,%t,%d,%off,%idx; " +
  ".reg .u64 %pq,%pk,%ps,%pp,%a,%ro; " +
  ".reg .f32 %mx,%sum,%dot,%q,%kv,%x,%e,%s,%v,%sc,%tmp;\n" +
  " ld.param.u64 %pq,[p_q]; ld.param.u64 %pk,[p_k]; " +
  "ld.param.u64 %ps,[p_s]; ld.param.u64 %pp,[p_p];\n" +
  " ld.param.u32 %seq,[p_seq]; ld.param.u32 %cap,[p_cap]; " +
  "ld.param.u32 %hd,[p_hd]; ld.param.u32 %grp,[p_grp]; ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  // kh = h / grp via repeated subtraction (n_heads <= 64, grp >= 1)
  " mov.u32 %kh,0; mov.u32 %r,%h;\n" +
  "KHD: setp.lt.u32 %p,%r,%grp; @%p bra KHDONE;\n" +
  " sub.u32 %r,%r,%grp; add.u32 %kh,%kh,1; bra KHD;\n" +
  "KHDONE:\n" +
  // q base += h*hd*4
  " mul.lo.u32 %off,%h,%hd; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; " +
  "add.u64 %pq,%pq,%ro;\n" +
  // k base += kh*cap*hd*4
  " mul.lo.u32 %idx,%kh,%cap; mul.lo.u32 %off,%idx,%hd; mul.lo.u32 %off,%off,4; " +
  "cvt.u64.u32 %ro,%off; add.u64 %pk,%pk,%ro;\n" +
  // scores/probs base += h*cap*4
  " mul.lo.u32 %off,%h,%cap; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; " +
  "add.u64 %ps,%ps,%ro; add.u64 %pp,%pp,%ro;\n" +
  // Pass 1: scores and lane max
  " mov.f32 %mx,0fFF7FFFFF; mov.u32 %t,%lane;\n" +
  "T1: setp.ge.u32 %p,%t,%seq; @%p bra T1END;\n" +
  " mov.f32 %dot,0f00000000; mov.u32 %d,0;\n" +
  "D1: setp.ge.u32 %p,%d,%hd; @%p bra D1END;\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %ro,%off; add.u64 %a,%pq,%ro; " +
  "ld.global.f32 %q,[%a];\n" +
  " mul.lo.u32 %idx,%t,%hd; add.u32 %idx,%idx,%d; mul.lo.u32 %off,%idx,4; " +
  "cvt.u64.u32 %ro,%off; add.u64 %a,%pk,%ro; ld.global.f32 %kv,[%a];\n" +
  " fma.rn.f32 %dot,%q,%kv,%dot; add.u32 %d,%d,1; bra D1;\n" +
  "D1END:\n" +
  " mul.f32 %x,%dot,%sc;\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %a,%ps,%ro; " +
  "st.global.f32 [%a],%x;\n" +
  " max.f32 %mx,%mx,%x; add.u32 %t,%t,32; bra T1;\n" +
  "T1END:\n" +
  " shfl.sync.down.b32 %tmp,%mx,16,31,0xffffffff; max.f32 %mx,%mx,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%mx,8,31,0xffffffff; max.f32 %mx,%mx,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%mx,4,31,0xffffffff; max.f32 %mx,%mx,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%mx,2,31,0xffffffff; max.f32 %mx,%mx,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%mx,1,31,0xffffffff; max.f32 %mx,%mx,%tmp;\n" +
  " shfl.sync.idx.b32 %mx,%mx,0,31,0xffffffff;\n" +
  // Pass 2: exp(score - max), store into probs, lane sum
  " mov.f32 %sum,0f00000000; mov.u32 %t,%lane;\n" +
  "T2: setp.ge.u32 %p,%t,%seq; @%p bra T2END;\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %a,%ps,%ro; " +
  "ld.global.f32 %x,[%a];\n" +
  " sub.f32 %e,%x,%mx; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.u64 %a,%pp,%ro; st.global.f32 [%a],%e;\n" +
  " add.f32 %sum,%sum,%e; add.u32 %t,%t,32; bra T2;\n" +
  "T2END:\n" +
  " shfl.sync.down.b32 %tmp,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tmp;\n" +
  " shfl.sync.down.b32 %tmp,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tmp;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " rcp.approx.f32 %sum,%sum;\n" +
  // Pass 3: normalize
  " mov.u32 %t,%lane;\n" +
  "T3: setp.ge.u32 %p,%t,%seq; @%p bra T3END;\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %a,%pp,%ro; " +
  "ld.global.f32 %x,[%a]; mul.f32 %v,%x,%sum; st.global.f32 [%a],%v;\n" +
  " add.u32 %t,%t,32; bra T3;\n" +
  "T3END:\n" +
  " ret;\n}"

///| Weighted sum for all query heads: grid = n_heads, block = head_dim.
///| Each thread d computes attn[h][d] = sum_{t<seq} probs[h][t]*V[kh][d][t].
pub const PTX_NB_WEIGHTED_SUM : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry nb_weighted_sum(.param .u64 p_o,.param .u64 p_v," +
  ".param .u64 p_p,.param .u32 p_seq,.param .u32 p_cap,.param .u32 p_hd," +
  ".param .u32 p_grp){\n" +
  " .reg .pred %p; .reg .u32 %h,%kh,%r,%grp,%seq,%cap,%hd,%d,%t,%off,%idx; " +
  ".reg .u64 %po,%pv,%pp,%a,%ro; .reg .f32 %acc,%x,%pr;\n" +
  " ld.param.u64 %po,[p_o]; ld.param.u64 %pv,[p_v]; ld.param.u64 %pp,[p_p];\n" +
  " ld.param.u32 %seq,[p_seq]; ld.param.u32 %cap,[p_cap]; " +
  "ld.param.u32 %hd,[p_hd]; ld.param.u32 %grp,[p_grp];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %d,%tid.x;\n" +
  " setp.ge.u32 %p,%d,%hd; @%p bra WDONE;\n" +
  " mov.u32 %kh,0; mov.u32 %r,%h;\n" +
  "KHD: setp.lt.u32 %p,%r,%grp; @%p bra KHDONE;\n" +
  " sub.u32 %r,%r,%grp; add.u32 %kh,%kh,1; bra KHD;\n" +
  "KHDONE:\n" +
  // po += (h*hd + d)*4
  " mul.lo.u32 %idx,%h,%hd; add.u32 %idx,%idx,%d; mul.lo.u32 %off,%idx,4; " +
  "cvt.u64.u32 %ro,%off; add.u64 %po,%po,%ro;\n" +
  // pp += h*cap*4
  " mul.lo.u32 %off,%h,%cap; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; " +
  "add.u64 %pp,%pp,%ro;\n" +
  // pv += (kh*hd*cap + d*cap)*4
  " mul.lo.u32 %idx,%kh,%hd; mul.lo.u32 %idx,%idx,%cap; " +
  "mul.lo.u32 %off,%d,%cap; add.u32 %idx,%idx,%off; mul.lo.u32 %off,%idx,4; " +
  "cvt.u64.u32 %ro,%off; add.u64 %pv,%pv,%ro;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %t,0;\n" +
  "T: setp.ge.u32 %p,%t,%seq; @%p bra TDONE;\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %a,%pp,%ro; " +
  "ld.global.f32 %pr,[%a];\n" +
  " add.u64 %a,%pv,%ro; ld.global.f32 %x,[%a];\n" +
  " fma.rn.f32 %acc,%pr,%x,%acc; add.u32 %t,%t,1; bra T;\n" +
  "TDONE:\n" +
  " st.global.f32 [%po],%acc;\n" +
  "WDONE: ret;\n}"
