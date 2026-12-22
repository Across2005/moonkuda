///| Gemma4 attention kernels for the [kh][cap][hd] K/V layout (L45 WP4).
///|
///| K and V are both stored token-major per kv head: K[kh][t][d],
///| V[kh][t][d]. This makes the V row of one position contiguous across d,
///| so the prefill flash kernel reads Q/K/V/O fully coalesced and keeps its
///| online-softmax accumulators in one thread per head dimension.
///|
///| PTX_ATTN_G4_V is the decode (n_tok = 1) two-pass kernel: same math and
///| summation order as PTX_ATTN_G4 (scores -> softmax -> weighted sum over m
///| ascending per output d), only the V read index changes from [d][cap]
///| to [m][hd], so decode outputs are unchanged.
///
///| Windowed causal GQA attention, decode layout V[kh][cap][hd].
///| One warp per head (grid = n_heads, block = 32).
///|   Q [nh][hd], K [nkv][cap][hd], V [nkv][cap][hd], out [nh][hd],
///|   scores/probs [nh][cap]
///| params: p_q,p_k,p_v,p_o,p_sc,p_pr,p_npos,p_cap,p_hd,p_group,p_start,
///|         p_scale (f32).
pub const PTX_ATTN_G4_V : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_g4_v(.param .u64 p_q,.param .u64 p_k," +
  ".param .u64 p_v,.param .u64 p_o,.param .u64 p_sc,.param .u64 p_pr," +
  ".param .u32 p_npos,.param .u32 p_cap,.param .u32 p_hd," +
  ".param .u32 p_group,.param .u32 p_start,.param .f32 p_scale){\n" +
  " .reg .pred %p,%pl;\n" +
  " .reg .u32 %h,%kh,%lane,%m,%d,%j,%npos,%cap,%hd,%group,%start,%t,%off,%tmp;\n" +
  " .reg .u64 %qbase,%kbase,%vbase,%obase,%scbase,%prbase,%a,%ro,%off64;\n" +
  " .reg .f32 %acc,%qv,%kv,%score,%mx,%e,%sum,%inv,%x,%v,%out,%sc;\n" +
  " ld.param.u64 %qbase,[p_q]; ld.param.u64 %kbase,[p_k];\n" +
  " ld.param.u64 %vbase,[p_v]; ld.param.u64 %obase,[p_o];\n" +
  " ld.param.u64 %scbase,[p_sc]; ld.param.u64 %prbase,[p_pr];\n" +
  " ld.param.u32 %npos,[p_npos]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %group,[p_group];\n" +
  " ld.param.u32 %start,[p_start]; ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " div.u32 %kh,%h,%group;\n" +
  " mul.lo.u32 %t,%h,%hd; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %qbase,%qbase,%ro; add.u64 %obase,%obase,%ro;\n" +
  " mul.lo.u32 %t,%h,%cap; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %scbase,%scbase,%ro; add.u64 %prbase,%prbase,%ro;\n" +
  " mul.lo.u32 %t,%kh,%cap; mul.lo.u32 %t,%t,%hd; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %kbase,%kbase,%ro;\n" +
  " mul.lo.u32 %t,%kh,%cap; mul.lo.u32 %t,%t,%hd; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %vbase,%vbase,%ro;\n" +
  " setp.ge.u32 %p,%start,%npos; mov.u32 %tmp,%npos;\n" +
  " selp.u32 %start,%tmp,%start,%p;\n" +
  // scores + max
  " mov.f32 %mx,0fFF7FFFFF; mov.u32 %m,%start;\n" +
  "SL: setp.ge.u32 %p,%m,%npos; @%p bra SD;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %j,%lane;\n" +
  "JL: setp.ge.u32 %p,%j,%hd; @%p bra JD;\n" +
  " mul.lo.u32 %off,%j,4; cvt.u64.u32 %ro,%off; add.u64 %a,%qbase,%ro;\n" +
  " ld.global.f32 %qv,[%a];\n" +
  " mul.lo.u32 %t,%m,%hd; add.u32 %t,%t,%j; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a,%kbase,%ro; ld.global.f32 %kv,[%a];\n" +
  " fma.rn.f32 %acc,%qv,%kv,%acc;\n" +
  " add.u32 %j,%j,32; bra JL;\n" +
  "JD:\n" +
  " shfl.sync.down.b32 %score,%acc,16,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,8,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,4,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,2,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,1,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.idx.b32 %acc,%acc,0,31,0xffffffff;\n" +
  " mul.f32 %score,%acc,%sc;\n" +
  " setp.eq.u32 %pl,%lane,0;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%scbase,%ro;\n" +
  " @%pl st.global.f32 [%a],%score;\n" +
  " max.f32 %mx,%mx,%score;\n" +
  " add.u32 %m,%m,1; bra SL;\n" +
  "SD:\n" +
  // exp + sum
  " mov.f32 %sum,0f00000000; mov.u32 %m,%start;\n" +
  "EL: setp.ge.u32 %p,%m,%npos; @%p bra ED;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%scbase,%ro;\n" +
  " ld.global.f32 %x,[%a]; sub.f32 %e,%x,%mx;\n" +
  " mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " setp.eq.u32 %pl,%lane,0;\n" +
  " add.u64 %a,%prbase,%ro; @%pl st.global.f32 [%a],%e;\n" +
  " add.f32 %sum,%sum,%e;\n" +
  " add.u32 %m,%m,1; bra EL;\n" +
  "ED:\n" +
  " rcp.approx.f32 %inv,%sum;\n" +
  " mov.u32 %j,%lane;\n" +
  "OD: setp.ge.u32 %p,%j,%hd; @%p bra ODONE;\n" +
  " mov.f32 %out,0f00000000; mov.u32 %m,%start;\n" +
  "OM: setp.ge.u32 %p,%m,%npos; @%p bra OMDONE;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%prbase,%ro;\n" +
  " ld.global.f32 %e,[%a];\n" +
  " mul.lo.u32 %t,%m,%hd; add.u32 %t,%t,%j; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a,%vbase,%ro; ld.global.f32 %v,[%a];\n" +
  " fma.rn.f32 %out,%e,%v,%out;\n" +
  " add.u32 %m,%m,1; bra OM;\n" +
  "OMDONE:\n" +
  " mul.f32 %out,%out,%inv;\n" +
  " mul.lo.u32 %off,%j,4; cvt.u64.u32 %ro,%off; add.u64 %a,%obase,%ro;\n" +
  " st.global.f32 [%a],%out;\n" +
  " add.u32 %j,%j,32; bra OD;\n" +
  "ODONE: ret;\n}\n"

///| FlashAttention prefill for Gemma4 (causal + SWA window + GQA, online
///| softmax, no global scores/probs). One block per (head, token) with
///| blockDim = head_dim (256 or 512); thread d owns output dimension d.
///| K/V layout [nkv][cap][hd], Q/O token-major [n_tok][nh][hd].
///| The dot product is reduced inside each warp and across warps through a
///| ping-pong shared buffer; exp is the same ex2.approx formulation as the
///| decode kernel. params:
///|   p_q,p_k,p_v,p_o (u64),
///|   p_base,p_cap,p_hd,p_group,p_nh,p_is_swa,p_window (u32), p_scale (f32).
pub const PTX_ATTN_G4_FLASH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_g4_flash(.param .u64 p_q,.param .u64 p_k," +
  ".param .u64 p_v,.param .u64 p_o,.param .u32 p_base,.param .u32 p_cap," +
  ".param .u32 p_hd,.param .u32 p_group,.param .u32 p_nh," +
  ".param .u32 p_is_swa,.param .u32 p_window,.param .f32 p_scale){\n" +
  " .reg .pred %p,%pl,%pg,%pnew;\n" +
  " .reg .u32 %h,%kh,%t,%pos,%npos,%start,%base,%cap,%hd,%group,%nh;\n" +
  " .reg .u32 %is_swa,%window,%m,%d,%lane,%wid,%nwarp,%w,%tmp,%slot,%sbase;\n" +
  " .reg .u32 %c0,%c1,%c4,%c5,%c32;\n" +
  " .reg .u64 %qbase,%kbase,%vbase,%obase,%a,%ro;\n" +
  " .reg .f32 %qv,%acc,%mx,%lsum,%score,%part,%tf,%kv,%vv,%e,%sc,%inv,%out,%sum,%redv;\n" +
  " .shared .align 4 .f32 red[64];\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c32,32;\n" +
  " ld.param.u64 %qbase,[p_q]; ld.param.u64 %kbase,[p_k];\n" +
  " ld.param.u64 %vbase,[p_v]; ld.param.u64 %obase,[p_o];\n" +
  " ld.param.u32 %base,[p_base]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %group,[p_group];\n" +
  " ld.param.u32 %nh,[p_nh]; ld.param.u32 %is_swa,[p_is_swa];\n" +
  " ld.param.u32 %window,[p_window]; ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %t,%ctaid.y; mov.u32 %d,%tid.x;\n" +
  " setp.ge.u32 %p,%d,%hd; @%p bra DONE;\n" +
  " div.u32 %kh,%h,%group;\n" +
  " mov.u32 %lane,%laneid;\n" +
  " shr.u32 %wid,%d,%c5;\n" +
  " mov.u32 %nwarp,%hd; shr.u32 %nwarp,%nwarp,%c5;\n" +
  " mov.u32 %sbase,red;\n" +
  // q pointer: ((t*nh + h)*hd + d)*4
  " mul.lo.u32 %tmp,%t,%nh; add.u32 %tmp,%tmp,%h; mul.lo.u32 %tmp,%tmp,%hd;\n" +
  " add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%qbase,%ro; ld.global.f32 %qv,[%a];\n" +
  // k/v bases: kh*cap*hd*4
  " mul.lo.u32 %tmp,%kh,%cap; mul.lo.u32 %tmp,%tmp,%hd;\n" +
  " mul.lo.u32 %tmp,%tmp,%c4; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %kbase,%kbase,%ro; add.u64 %vbase,%vbase,%ro;\n" +
  // out pointer: ((t*nh + h)*hd + d)*4
  " mul.lo.u32 %tmp,%t,%nh; add.u32 %tmp,%tmp,%h; mul.lo.u32 %tmp,%tmp,%hd;\n" +
  " add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %obase,%obase,%ro;\n" +
  " add.u32 %pos,%base,%t;\n" +
  " add.u32 %npos,%pos,%c1;\n" +
  " mov.u32 %start,%c0;\n" +
  " setp.ne.u32 %p,%is_swa,%c0;\n" +
  " setp.gt.u32 %pg,%npos,%window;\n" +
  " and.pred %p,%p,%pg;\n" +
  " @%p sub.u32 %start,%npos,%window;\n" +
  " mov.f32 %mx,0fFF7FFFFF;\n" +
  " mov.f32 %lsum,0f00000000;\n" +
  " mov.f32 %acc,0f00000000;\n" +
  " mov.u32 %m,%start;\n" +
  "LOOP: setp.ge.u32 %p,%m,%npos; @%p bra ENDLOOP;\n" +
  " mul.lo.u32 %tmp,%m,%hd; add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4;\n" +
  " cvt.u64.u32 %ro,%tmp; add.u64 %a,%kbase,%ro; ld.global.f32 %kv,[%a];\n" +
  " mul.f32 %part,%qv,%kv;\n" +
  " shfl.sync.down.b32 %tf,%part,16,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,8,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,4,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,2,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,1,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " setp.eq.u32 %pl,%lane,%c0;\n" +
  " and.b32 %slot,%m,%c1; mul.lo.u32 %slot,%slot,%c32; add.u32 %slot,%slot,%wid;\n" +
  " mul.lo.u32 %tmp,%slot,%c4; add.u32 %tmp,%tmp,%sbase;\n" +
  " @%pl st.shared.f32 [%tmp],%part;\n" +
  " bar.sync 0;\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %w,%c0;\n" +
  "RLOOP: setp.ge.u32 %p,%w,%nwarp; @%p bra REND;\n" +
  " and.b32 %slot,%m,%c1; mul.lo.u32 %slot,%slot,%c32; add.u32 %slot,%slot,%w;\n" +
  " mul.lo.u32 %tmp,%slot,%c4; add.u32 %tmp,%tmp,%sbase;\n" +
  " ld.shared.f32 %redv,[%tmp]; add.f32 %sum,%sum,%redv;\n" +
  " add.u32 %w,%w,%c1; bra RLOOP;\n" +
  "REND:\n" +
  " mul.f32 %score,%sum,%sc;\n" +
  " mul.lo.u32 %tmp,%m,%hd; add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4;\n" +
  " cvt.u64.u32 %ro,%tmp; add.u64 %a,%vbase,%ro; ld.global.f32 %vv,[%a];\n" +
  " setp.gt.f32 %pnew,%score,%mx;\n" +
  " @%pnew bra NEWMAX;\n" +
  " sub.f32 %e,%score,%mx; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %lsum,%lsum,%e;\n" +
  " fma.rn.f32 %acc,%e,%vv,%acc;\n" +
  " bra NEXTM;\n" +
  "NEWMAX:\n" +
  " sub.f32 %e,%mx,%score; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " mul.f32 %lsum,%lsum,%e; add.f32 %lsum,%lsum,0f3F800000;\n" +
  " mul.f32 %acc,%acc,%e; add.f32 %acc,%acc,%vv;\n" +
  " mov.f32 %mx,%score;\n" +
  "NEXTM:\n" +
  " add.u32 %m,%m,%c1; bra LOOP;\n" +
  "ENDLOOP:\n" +
  " rcp.approx.f32 %inv,%lsum;\n" +
  " mul.f32 %out,%acc,%inv;\n" +
  " st.global.f32 [%obase],%out;\n" +
  "DONE: ret;\n}\n"
