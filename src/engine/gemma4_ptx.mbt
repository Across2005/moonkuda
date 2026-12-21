///| Gemma4 GPU kernels: fused Q4_0 / Q5_0 GEMV, GEGLU activation, adjacent
///| pair RoPE (cos/sin table per position), and windowed causal GQA
///| attention without an output gate.
///|
///| Q4_0 / Q5_0 block layouts follow ggml (32 values per block; low nibbles
///| are elements 0..15, high nibbles elements 16..31).

///| Fused Q4_0 GEMV: y[m] = sum_k dequant_q4_0(A[m,k]) * x[k].
///| Block = 18 bytes: d(fp16)@0 + qs[16]@2, 32 values.
///| params: p_A, p_x, p_y, p_k. grid.x = M rows, blockDim = 32.
pub const PTX_GEMV_Q4_0 : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q4_0(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p,%ph;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%rb,%blk,%j,%ubyte,%q,%half,%t;\n" +
  " .reg .u32 %c2,%c4,%c5,%c16,%c18,%c32;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%ro,%off64;\n" +
  " .reg .f32 %d,%a,%x,%sum,%tf,%qf;\n" +
  " mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c16,16; mov.u32 %c18,18; mov.u32 %c32,32;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " setp.ge.u32 %ph,%lane,%c16;\n" +
  " rem.u32 %j,%lane,%c16;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %rb,%nb,%c18;\n" +
  " mul.lo.u32 %row,%bid,%rb;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " shr.u32 %blk,%i,%c5; mul.lo.u32 %blk,%blk,%c18; add.u32 %blk,%blk,%row;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %bb,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%bb]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %off,%blk,%c2; add.u32 %off,%off,%j; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %ubyte,%ub;\n" +
  " rem.u32 %q,%ubyte,%c16; shr.u32 %half,%ubyte,%c4;\n" +
  " selp.u32 %q,%half,%q,%ph;\n" +
  " cvt.rn.f32.u32 %qf,%q; sub.f32 %a,%qf,0f41000000; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64;\n" +
  " ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pa,%py,%ro;\n" +
  " st.global.f32 [%pa],%sum;\n" +
  "ENDWR: ret;\n}\n"

///| Fused Q5_0 GEMV: y[m] = sum_k dequant_q5_0(A[m,k]) * x[k].
///| Block = 22 bytes: d(fp16)@0 + qh[4]@2 + qs[16]@6, 32 values.
///| params: p_A, p_x, p_y, p_k. grid.x = M rows, blockDim = 32.
pub const PTX_GEMV_Q5_0 : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q5_0(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p,%ph;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%rb,%blk,%j,%ubyte,%q,%half,%t,%qh,%hb;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c16,%c22,%c24,%c32;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%ro,%off64;\n" +
  " .reg .f32 %d,%a,%x,%sum,%tf,%qf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c16,16; mov.u32 %c22,22; mov.u32 %c24,24; mov.u32 %c32,32;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " setp.ge.u32 %ph,%lane,%c16;\n" +
  " rem.u32 %j,%lane,%c16;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %rb,%nb,%c22;\n" +
  " mul.lo.u32 %row,%bid,%rb;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " shr.u32 %blk,%i,%c5; mul.lo.u32 %blk,%blk,%c22; add.u32 %blk,%blk,%row;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %bb,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%bb]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %off,%blk,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qh,%ub;\n" +
  " add.u32 %off,%off,%c1; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %t,%ub; shl.b32 %t,%t,%c8; or.b32 %qh,%qh,%t;\n" +
  " add.u32 %off,%off,%c1; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %t,%ub; shl.b32 %t,%t,%c16; or.b32 %qh,%qh,%t;\n" +
  " add.u32 %off,%off,%c1; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %t,%ub; shl.b32 %t,%t,%c24; or.b32 %qh,%qh,%t;\n" +
  " add.u32 %off,%blk,%c6; add.u32 %off,%off,%j; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %ubyte,%ub;\n" +
  " rem.u32 %q,%ubyte,%c16; shr.u32 %half,%ubyte,%c4;\n" +
  " selp.u32 %q,%half,%q,%ph;\n" +
  " shr.u32 %hb,%qh,%lane; rem.u32 %hb,%hb,%c2; shl.b32 %hb,%hb,%c4;\n" +
  " or.b32 %q,%q,%hb;\n" +
  " cvt.rn.f32.u32 %qf,%q; sub.f32 %a,%qf,0f41800000; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64;\n" +
  " ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pa,%py,%ro;\n" +
  " st.global.f32 [%pa],%sum;\n" +
  "ENDWR: ret;\n}\n"

///| GEGLU: out[i] = gelu_tanh(gate[i]) * up[i].
///| One thread per element (grid = grid_for(n, 256)).
pub const PTX_GELU_MUL : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gelu_mul_k(.param .u64 p_g,.param .u64 p_u," +
  ".param .u64 p_o,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt;\n" +
  " .reg .u64 %pg,%pu,%po,%ro;\n" +
  " .reg .f32 %g,%u,%x2,%kx2,%s,%t,%e,%r,%a;\n" +
  " ld.param.u64 %pg,[p_g]; ld.param.u64 %pu,[p_u]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pg,%pg,%ro; add.u64 %pu,%pu,%ro; add.u64 %po,%po,%ro;\n" +
  " ld.global.f32 %g,[%pg]; ld.global.f32 %u,[%pu];\n" +
  " mul.f32 %x2,%g,%g;\n" +
  " mul.f32 %kx2,%x2,0f3D372713;\n" +
  " add.f32 %s,%kx2,0f3F800000;\n" +
  " mul.f32 %t,%g,%s;\n" +
  " mul.f32 %t,%t,0f3F4C422A;\n" +
  " tanh.approx.f32 %e,%t;\n" +
  " add.f32 %t,%e,0f3F800000;\n" +
  " mul.f32 %r,%g,0f3F000000;\n" +
  " mul.f32 %a,%r,%t;\n" +
  " mul.f32 %a,%a,%u;\n" +
  " st.global.f32 [%po],%a;\n" +
  "DONE: ret;\n}\n"

///| Windowed causal multi-head GQA attention (no output gate, hd up to 1024
///| via lane-strided loops). One warp per head (grid = n_heads, block = 32).
///|   Q   [nh][hd]           K [nkv][cap][hd]     V [nkv][hd][cap]
///|   out [nh][hd]           scores/probs [nh][cap]
///| params: p_q,p_k,p_v,p_o,p_sc,p_pr,p_npos,p_cap,p_hd,p_group,p_start,
///|         p_scale (f32).
pub const PTX_ATTN_G4 : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_g4(.param .u64 p_q,.param .u64 p_k," +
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
  " mul.lo.u32 %t,%kh,%hd; mul.lo.u32 %t,%t,%cap; mul.lo.u32 %off,%t,4;\n" +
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
  " mul.lo.u32 %t,%j,%cap; add.u32 %t,%t,%m; mul.lo.u32 %off,%t,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a,%vbase,%ro; ld.global.f32 %v,[%a];\n" +
  " fma.rn.f32 %out,%e,%v,%out;\n" +
  " add.u32 %m,%m,1; bra OM;\n" +
  "OMDONE:\n" +
  " mul.f32 %out,%out,%inv;\n" +
  " mul.lo.u32 %off,%j,4; cvt.u64.u32 %ro,%off; add.u64 %a,%obase,%ro;\n" +
  " st.global.f32 [%a],%out;\n" +
  " add.u32 %j,%j,32; bra OD;\n" +
  "ODONE: ret;\n}\n"
