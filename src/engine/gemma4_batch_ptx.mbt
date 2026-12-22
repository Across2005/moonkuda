///| Token-major batch kernels for Gemma4/MedGemma prefill (L45 P3).
///|
///| Layout convention shared with the batched Q4_K/Q6_K/BF16 kernels:
///|   X [n][k] token-major, Y [n][m] token-major, n <= 8.
///| One warp per output row (grid.x = m), blockDim = 32. The weight value
///| for (row m, k index) is decoded ONCE and applied to all n tokens, so the
///| weight bytes are read once per <=8-token group instead of once per token.
///| Per-token accumulation order matches the single-token kernels (lane
///| stride 32 over k), so n=1 reproduces the single-token GEMV result.
///| params: p_A, p_x, p_y, p_k, p_m, p_n.

///| Batched Q4_0 fused GEMV (block = 18 bytes: d@0, qs[16]@2, 32 values).
pub const PTX_GEMV_Q4_0_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q4_0_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%ph,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%rb,%blk,%j,%ubyte,%q,%half,%t,%pm,%pn,%st;\n" +
  " .reg .u32 %c2,%c4,%c5,%c16,%c18,%c32;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%bb,%ro,%off64,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %d,%a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf,%qf;\n" +
  " mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c16,16; mov.u32 %c18,18; mov.u32 %c32,32;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %pX,[p_x]; ld.param.u64 %pY,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.u32 %pm,[p_m]; ld.param.u32 %pn,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " setp.gt.u32 %p1,%pn,1; setp.gt.u32 %p2,%pn,2; setp.gt.u32 %p3,%pn,3;\n" +
  " setp.gt.u32 %p4,%pn,4; setp.gt.u32 %p5,%pn,5; setp.gt.u32 %p6,%pn,6;\n" +
  " setp.gt.u32 %p7,%pn,7;\n" +
  " mul.lo.u32 %t,%k,4; cvt.u64.u32 %ro,%t;\n" +
  " mov.u64 %b0,%pX; add.u64 %b1,%b0,%ro; add.u64 %b2,%b1,%ro;\n" +
  " add.u64 %b3,%b2,%ro; add.u64 %b4,%b3,%ro; add.u64 %b5,%b4,%ro;\n" +
  " add.u64 %b6,%b5,%ro; add.u64 %b7,%b6,%ro;\n" +
  " mov.f32 %x1,0f00000000; mov.f32 %x2,0f00000000; mov.f32 %x3,0f00000000;\n" +
  " mov.f32 %x4,0f00000000; mov.f32 %x5,0f00000000; mov.f32 %x6,0f00000000;\n" +
  " mov.f32 %x7,0f00000000;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000; mov.f32 %s2,0f00000000;\n" +
  " mov.f32 %s3,0f00000000; mov.f32 %s4,0f00000000; mov.f32 %s5,0f00000000;\n" +
  " mov.f32 %s6,0f00000000; mov.f32 %s7,0f00000000;\n" +
  " setp.ge.u32 %ph,%lane,%c16;\n" +
  " rem.u32 %j,%lane,%c16;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %rb,%nb,%c18;\n" +
  " mul.lo.u32 %row,%bid,%rb;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c5; mul.lo.u32 %blk,%blk,%c18; add.u32 %blk,%blk,%row;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %bb,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%bb]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %off,%blk,%c2; add.u32 %off,%off,%j; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %ubyte,%ub;\n" +
  " rem.u32 %q,%ubyte,%c16; shr.u32 %half,%ubyte,%c4;\n" +
  " selp.u32 %q,%half,%q,%ph;\n" +
  " cvt.rn.f32.u32 %qf,%q; sub.f32 %a,%qf,0f41000000; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %l0,%b0,%off64; ld.global.f32 %x0,[%l0];\n" +
  " add.u64 %l0,%b1,%off64; @%p1 ld.global.f32 %x1,[%l0];\n" +
  " add.u64 %l0,%b2,%off64; @%p2 ld.global.f32 %x2,[%l0];\n" +
  " add.u64 %l0,%b3,%off64; @%p3 ld.global.f32 %x3,[%l0];\n" +
  " add.u64 %l0,%b4,%off64; @%p4 ld.global.f32 %x4,[%l0];\n" +
  " add.u64 %l0,%b5,%off64; @%p5 ld.global.f32 %x5,[%l0];\n" +
  " add.u64 %l0,%b6,%off64; @%p6 ld.global.f32 %x6,[%l0];\n" +
  " add.u64 %l0,%b7,%off64; @%p7 ld.global.f32 %x7,[%l0];\n" +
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
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,%c4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"

///| Batched Q5_0 fused GEMV (block = 22 bytes: d@0, qh[4]@2, qs[16]@6).
pub const PTX_GEMV_Q5_0_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q5_0_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%ph,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%rb,%blk,%j,%ubyte,%q,%half,%t,%qh,%hb,%pm,%pn,%st;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c16,%c22,%c24,%c32;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%bb,%ro,%off64,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %d,%a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf,%qf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6;\n" +
  " mov.u32 %c8,8; mov.u32 %c16,16; mov.u32 %c22,22; mov.u32 %c24,24; mov.u32 %c32,32;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %pX,[p_x]; ld.param.u64 %pY,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.u32 %pm,[p_m]; ld.param.u32 %pn,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " setp.gt.u32 %p1,%pn,1; setp.gt.u32 %p2,%pn,2; setp.gt.u32 %p3,%pn,3;\n" +
  " setp.gt.u32 %p4,%pn,4; setp.gt.u32 %p5,%pn,5; setp.gt.u32 %p6,%pn,6;\n" +
  " setp.gt.u32 %p7,%pn,7;\n" +
  " mul.lo.u32 %t,%k,4; cvt.u64.u32 %ro,%t;\n" +
  " mov.u64 %b0,%pX; add.u64 %b1,%b0,%ro; add.u64 %b2,%b1,%ro;\n" +
  " add.u64 %b3,%b2,%ro; add.u64 %b4,%b3,%ro; add.u64 %b5,%b4,%ro;\n" +
  " add.u64 %b6,%b5,%ro; add.u64 %b7,%b6,%ro;\n" +
  " mov.f32 %x1,0f00000000; mov.f32 %x2,0f00000000; mov.f32 %x3,0f00000000;\n" +
  " mov.f32 %x4,0f00000000; mov.f32 %x5,0f00000000; mov.f32 %x6,0f00000000;\n" +
  " mov.f32 %x7,0f00000000;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000; mov.f32 %s2,0f00000000;\n" +
  " mov.f32 %s3,0f00000000; mov.f32 %s4,0f00000000; mov.f32 %s5,0f00000000;\n" +
  " mov.f32 %s6,0f00000000; mov.f32 %s7,0f00000000;\n" +
  " setp.ge.u32 %ph,%lane,%c16;\n" +
  " rem.u32 %j,%lane,%c16;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %rb,%nb,%c22;\n" +
  " mul.lo.u32 %row,%bid,%rb;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c5; mul.lo.u32 %blk,%blk,%c22; add.u32 %blk,%blk,%row;\n" +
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
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %l0,%b0,%off64; ld.global.f32 %x0,[%l0];\n" +
  " add.u64 %l0,%b1,%off64; @%p1 ld.global.f32 %x1,[%l0];\n" +
  " add.u64 %l0,%b2,%off64; @%p2 ld.global.f32 %x2,[%l0];\n" +
  " add.u64 %l0,%b3,%off64; @%p3 ld.global.f32 %x3,[%l0];\n" +
  " add.u64 %l0,%b4,%off64; @%p4 ld.global.f32 %x4,[%l0];\n" +
  " add.u64 %l0,%b5,%off64; @%p5 ld.global.f32 %x5,[%l0];\n" +
  " add.u64 %l0,%b6,%off64; @%p6 ld.global.f32 %x6,[%l0];\n" +
  " add.u64 %l0,%b7,%off64; @%p7 ld.global.f32 %x7,[%l0];\n" +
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
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,%c4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"

///| Batched Q8_0 fused GEMV, token-major output [n][m] (block = 34 bytes:
///| d(fp16)@0 + 32 int8 @2, 32 values).
pub const PTX_GEMV_Q8_0_BATCH_TOK : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q8_0_tok(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%pm,%pn,%st;\n" +
  " .reg .u32 %c2,%c4,%c5,%c32,%c34;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%bb,%ro,%off64,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %d,%a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf;\n" +
  " mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c32,32; mov.u32 %c34,34;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %pX,[p_x]; ld.param.u64 %pY,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.u32 %pm,[p_m]; ld.param.u32 %pn,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " setp.gt.u32 %p1,%pn,1; setp.gt.u32 %p2,%pn,2; setp.gt.u32 %p3,%pn,3;\n" +
  " setp.gt.u32 %p4,%pn,4; setp.gt.u32 %p5,%pn,5; setp.gt.u32 %p6,%pn,6;\n" +
  " setp.gt.u32 %p7,%pn,7;\n" +
  " mul.lo.u32 %t,%k,4; cvt.u64.u32 %ro,%t;\n" +
  " mov.u64 %b0,%pX; add.u64 %b1,%b0,%ro; add.u64 %b2,%b1,%ro;\n" +
  " add.u64 %b3,%b2,%ro; add.u64 %b4,%b3,%ro; add.u64 %b5,%b4,%ro;\n" +
  " add.u64 %b6,%b5,%ro; add.u64 %b7,%b6,%ro;\n" +
  " mov.f32 %x1,0f00000000; mov.f32 %x2,0f00000000; mov.f32 %x3,0f00000000;\n" +
  " mov.f32 %x4,0f00000000; mov.f32 %x5,0f00000000; mov.f32 %x6,0f00000000;\n" +
  " mov.f32 %x7,0f00000000;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000; mov.f32 %s2,0f00000000;\n" +
  " mov.f32 %s3,0f00000000; mov.f32 %s4,0f00000000; mov.f32 %s5,0f00000000;\n" +
  " mov.f32 %s6,0f00000000; mov.f32 %s7,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c34;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c5; mul.lo.u32 %blk,%blk,%c34; add.u32 %blk,%blk,%row;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %bb,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%bb]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off,%i; rem.u32 %off,%off,%c32; add.u32 %off,%off,%c2;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.s8 %sb,[%pa];\n" +
  " cvt.rn.f32.s8 %a,%sb; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %l0,%b0,%off64; ld.global.f32 %x0,[%l0];\n" +
  " add.u64 %l0,%b1,%off64; @%p1 ld.global.f32 %x1,[%l0];\n" +
  " add.u64 %l0,%b2,%off64; @%p2 ld.global.f32 %x2,[%l0];\n" +
  " add.u64 %l0,%b3,%off64; @%p3 ld.global.f32 %x3,[%l0];\n" +
  " add.u64 %l0,%b4,%off64; @%p4 ld.global.f32 %x4,[%l0];\n" +
  " add.u64 %l0,%b5,%off64; @%p5 ld.global.f32 %x5,[%l0];\n" +
  " add.u64 %l0,%b6,%off64; @%p6 ld.global.f32 %x6,[%l0];\n" +
  " add.u64 %l0,%b7,%off64; @%p7 ld.global.f32 %x7,[%l0];\n" +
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
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,%c4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"

///| Batched F32 GEMV (e.g. router logits): Y[n][m] = A[m][k] * X[n][k].
pub const PTX_GEMV_F32_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_f32_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%t,%pm,%pn,%st;\n" +
  " .reg .u32 %c4,%c32;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%ro,%off64,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf;\n" +
  " mov.u32 %c4,4; mov.u32 %c32,32;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %pX,[p_x]; ld.param.u64 %pY,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.u32 %pm,[p_m]; ld.param.u32 %pn,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " setp.gt.u32 %p1,%pn,1; setp.gt.u32 %p2,%pn,2; setp.gt.u32 %p3,%pn,3;\n" +
  " setp.gt.u32 %p4,%pn,4; setp.gt.u32 %p5,%pn,5; setp.gt.u32 %p6,%pn,6;\n" +
  " setp.gt.u32 %p7,%pn,7;\n" +
  " mul.lo.u32 %t,%k,%c4; cvt.u64.u32 %ro,%t;\n" +
  " mov.u64 %b0,%pX; add.u64 %b1,%b0,%ro; add.u64 %b2,%b1,%ro;\n" +
  " add.u64 %b3,%b2,%ro; add.u64 %b4,%b3,%ro; add.u64 %b5,%b4,%ro;\n" +
  " add.u64 %b6,%b5,%ro; add.u64 %b7,%b6,%ro;\n" +
  " mov.f32 %x1,0f00000000; mov.f32 %x2,0f00000000; mov.f32 %x3,0f00000000;\n" +
  " mov.f32 %x4,0f00000000; mov.f32 %x5,0f00000000; mov.f32 %x6,0f00000000;\n" +
  " mov.f32 %x7,0f00000000;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000; mov.f32 %s2,0f00000000;\n" +
  " mov.f32 %s3,0f00000000; mov.f32 %s4,0f00000000; mov.f32 %s5,0f00000000;\n" +
  " mov.f32 %s6,0f00000000; mov.f32 %s7,0f00000000;\n" +
  " mul.lo.u32 %row,%bid,%k;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " add.u32 %t,%row,%i; mul.lo.u32 %t,%t,%c4; cvt.u64.u32 %off64,%t;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.f32 %a,[%pa];\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %l0,%b0,%off64; ld.global.f32 %x0,[%l0];\n" +
  " add.u64 %l0,%b1,%off64; @%p1 ld.global.f32 %x1,[%l0];\n" +
  " add.u64 %l0,%b2,%off64; @%p2 ld.global.f32 %x2,[%l0];\n" +
  " add.u64 %l0,%b3,%off64; @%p3 ld.global.f32 %x3,[%l0];\n" +
  " add.u64 %l0,%b4,%off64; @%p4 ld.global.f32 %x4,[%l0];\n" +
  " add.u64 %l0,%b5,%off64; @%p5 ld.global.f32 %x5,[%l0];\n" +
  " add.u64 %l0,%b6,%off64; @%p6 ld.global.f32 %x6,[%l0];\n" +
  " add.u64 %l0,%b7,%off64; @%p7 ld.global.f32 %x7,[%l0];\n" +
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
  " mul.lo.u32 %off,%bid,%c4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,%c4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"

///| Expert GEGLU over token-major rows of 2*fe: row r holds gate[fe] at
///| offset 0 and up[fe] at offset fe; out is [rows][fe]. Same math as
///| PTX_GELU_MUL. params: p_g, p_o, p_rows, p_fe.
pub const PTX_GELU_MUL_ROWS : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gelu_mul_rows(.param .u64 p_g,.param .u64 p_o," +
  ".param .u32 p_rows,.param .u32 p_fe){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %i,%n,%rows,%fe,%row,%col,%bid,%nt,%off,%fe2,%t;\n" +
  " .reg .u64 %pg,%po,%a,%b,%ro;\n" +
  " .reg .f32 %g,%u,%x2,%kx2,%s,%tt,%e,%r,%av;\n" +
  " ld.param.u64 %pg,[p_g]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.u32 %rows,[p_rows]; ld.param.u32 %fe,[p_fe];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " mul.lo.u32 %n,%rows,%fe;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " div.u32 %row,%i,%fe; rem.u32 %col,%i,%fe;\n" +
  " mul.lo.u32 %fe2,%fe,2;\n" +
  " mul.lo.u32 %off,%row,%fe2; add.u32 %off,%off,%col; mul.lo.u32 %off,%off,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %a,%pg,%ro; ld.global.f32 %g,[%a];\n" +
  " mul.lo.u32 %t,%fe,4; add.u32 %off,%off,%t; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a,%pg,%ro; ld.global.f32 %u,[%a];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %b,%po,%ro;\n" +
  " mul.f32 %x2,%g,%g;\n" +
  " mul.f32 %kx2,%x2,0f3D372713;\n" +
  " add.f32 %s,%kx2,0f3F800000;\n" +
  " mul.f32 %tt,%g,%s;\n" +
  " mul.f32 %tt,%tt,0f3F4C422A;\n" +
  " tanh.approx.f32 %e,%tt;\n" +
  " add.f32 %tt,%e,0f3F800000;\n" +
  " mul.f32 %r,%g,0f3F000000;\n" +
  " mul.f32 %av,%r,%tt;\n" +
  " mul.f32 %av,%av,%u;\n" +
  " st.global.f32 [%b],%av;\n" +
  "DONE: ret;\n}\n"

///| Row-wise vector multiply y[r][i] = x[r][i] * w[i] (w shared by rows).
///| One warp per row (grid = rows, block = 32). params: p_x,p_w,p_y,n,rows.
pub const PTX_VEC_MUL_ROWS : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry vec_mul_rows(.param .u64 p_x,.param .u64 p_w," +
  ".param .u64 p_y,.param .u32 p_n,.param .u32 p_rows){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %i,%n,%row,%lane,%off,%base;\n" +
  " .reg .u64 %px,%pw,%py,%ro,%a;\n" +
  " .reg .f32 %x,%w,%v;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pw,[p_w]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %row,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " mul.lo.u32 %base,%row,%n; mov.u32 %i,%lane;\n" +
  "LOOP: setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a,%px,%ro; ld.global.f32 %x,[%a];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a,%pw,%ro; ld.global.f32 %w,[%a];\n" +
  " mul.f32 %v,%x,%w;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %a,%py,%ro; st.global.f32 [%a],%v;\n" +
  " add.u32 %i,%i,32; bra LOOP;\n" +
  "DONE: ret;\n}\n"

///| Batched NeoX rope: grid = (nheads, n_tok), block = half threads.
///| Token t sits at ((t*nheads)+h)*hd; position = base_pos + t.
///| params: p_x,p_y,p_cos,p_sin,p_base,p_hd,p_half,p_nh.
pub const PTX_ROPE_NEOX_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry rope_neox_batch(.param .u64 p_x,.param .u64 p_y," +
  ".param .u64 p_cos,.param .u64 p_sin,.param .u32 p_base," +
  ".param .u32 p_hd,.param .u32 p_half,.param .u32 p_nh){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %h,%nh,%base,%t,%pos,%hd,%half,%i,%i0,%i1,%tab,%u;\n" +
  " .reg .u64 %px,%py,%pc,%ps,%ax0,%ax1,%ac,%px0,%px1,%py0,%py1;\n" +
  " .reg .f32 %x0,%x1,%c,%s,%y0,%y1;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u64 %pc,[p_cos];\n" +
  " ld.param.u64 %ps,[p_sin]; ld.param.u32 %base,[p_base];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %half,[p_half]; ld.param.u32 %nh,[p_nh];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %t,%ctaid.y; mov.u32 %i,%tid.x;\n" +
  " setp.ge.u32 %p,%i,%half; @%p bra DONE;\n" +
  " add.u32 %pos,%base,%t;\n" +
  " mul.lo.u32 %u,%t,%nh; add.u32 %u,%u,%h; mul.lo.u32 %u,%u,%hd;\n" +
  " add.u32 %i0,%u,%i; add.u32 %i1,%i0,%half;\n" +
  " mul.lo.u32 %u,%i0,4; cvt.u64.u32 %ax0,%u;\n" +
  " mul.lo.u32 %u,%i1,4; cvt.u64.u32 %ax1,%u;\n" +
  " mul.lo.u32 %tab,%pos,%half; add.u32 %tab,%tab,%i; mul.lo.u32 %u,%tab,4;\n" +
  " cvt.u64.u32 %ac,%u;\n" +
  " add.u64 %px0,%px,%ax0; add.u64 %px1,%px,%ax1;\n" +
  " add.u64 %py0,%py,%ax0; add.u64 %py1,%py,%ax1;\n" +
  " add.u64 %pc,%pc,%ac; add.u64 %ps,%ps,%ac;\n" +
  " ld.global.f32 %x0,[%px0]; ld.global.f32 %x1,[%px1];\n" +
  " ld.global.f32 %c,[%pc]; ld.global.f32 %s,[%ps];\n" +
  " mul.f32 %y0,%x0,%c; mul.f32 %y1,%x1,%s; sub.f32 %y0,%y0,%y1;\n" +
  " mul.f32 %y1,%x1,%c; fma.rn.f32 %y1,%x0,%s,%y1;\n" +
  " st.global.f32 [%py0],%y0; st.global.f32 [%py1],%y1;\n" +
  "DONE: ret;\n}\n"

///| Batched KV write: grid = (nkv, n_tok), block = hd threads.
///| K and V caches are both [kh][cap][hd] (L45 WP4 layout change); k/v inputs
///| are token-major [t][nkv][hd] (nkv = gridDim.x).
///| params: p_kk,p_kv,p_k,p_v,p_base,p_cap,p_hd.
pub const PTX_KV_WRITE_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry kv_write_batch(.param .u64 p_kk,.param .u64 p_kv," +
  ".param .u64 p_k,.param .u64 p_v,.param .u32 p_base,.param .u32 p_cap," +
  ".param .u32 p_hd){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %kh,%nkv,%t,%d,%pos,%base,%cap,%hd,%o1,%o2;\n" +
  " .reg .u64 %pkk,%pkv,%pk,%pv,%a0,%a1;\n" +
  " .reg .f32 %x,%y;\n" +
  " ld.param.u64 %pkk,[p_kk]; ld.param.u64 %pkv,[p_kv]; ld.param.u64 %pk,[p_k];\n" +
  " ld.param.u64 %pv,[p_v]; ld.param.u32 %base,[p_base];\n" +
  " ld.param.u32 %cap,[p_cap]; ld.param.u32 %hd,[p_hd];\n" +
  " mov.u32 %kh,%ctaid.x; mov.u32 %t,%ctaid.y; mov.u32 %d,%tid.x;\n" +
  " mov.u32 %nkv,%nctaid.x;\n" +
  " setp.ge.u32 %p,%d,%hd; @%p bra DONE;\n" +
  " add.u32 %pos,%base,%t;\n" +
  " mul.lo.u32 %o1,%t,%nkv; add.u32 %o1,%o1,%kh; mul.lo.u32 %o1,%o1,%hd;\n" +
  " add.u32 %o1,%o1,%d; mul.lo.u32 %o1,%o1,4;\n" +
  " cvt.u64.u32 %a0,%o1; add.u64 %pk,%pk,%a0; add.u64 %pv,%pv,%a0;\n" +
  " ld.global.f32 %x,[%pk]; ld.global.f32 %y,[%pv];\n" +
  " mul.lo.u32 %o1,%kh,%cap; add.u32 %o1,%o1,%pos; mul.lo.u32 %o1,%o1,%hd;\n" +
  " add.u32 %o1,%o1,%d; mul.lo.u32 %o1,%o1,4;\n" +
  " cvt.u64.u32 %a1,%o1; add.u64 %pkk,%pkk,%a1; st.global.f32 [%pkk],%x;\n" +
  " mul.lo.u32 %o2,%kh,%cap; add.u32 %o2,%o2,%pos; mul.lo.u32 %o2,%o2,%hd;\n" +
  " add.u32 %o2,%o2,%d; mul.lo.u32 %o2,%o2,4;\n" +
  " cvt.u64.u32 %a1,%o2; add.u64 %pkv,%pkv,%a1; st.global.f32 [%pkv],%y;\n" +
  "DONE: ret;\n}\n"

///| Gather up to 8 token rows into contiguous [rows][dim] scratch.
///| grid = (ceil(dim/256), rows), block = 256.
///| params: p_src,p_dst,p_dim,p_t0..p_t7.
pub const PTX_GATHER_ROWS : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gather_rows(.param .u64 p_src,.param .u64 p_dst," +
  ".param .u32 p_dim,.param .u32 p_t0,.param .u32 p_t1,.param .u32 p_t2," +
  ".param .u32 p_t3,.param .u32 p_t4,.param .u32 p_t5,.param .u32 p_t6," +
  ".param .u32 p_t7){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %col,%row,%dim,%t,%tk,%o1,%o2,%bid,%nt;\n" +
  " .reg .u32 %c1,%c2,%c3,%c4,%c6,%c5,%c7;\n" +
  " .reg .u64 %psrc,%pdst,%ro,%a;\n" +
  " .reg .f32 %y;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4;\n" +
  " mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7;\n" +
  " ld.param.u64 %psrc,[p_src]; ld.param.u64 %pdst,[p_dst];\n" +
  " ld.param.u32 %dim,[p_dim];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %col,%tid.x;\n" +
  " mad.lo.u32 %col,%bid,%nt,%col; mov.u32 %row,%ctaid.y;\n" +
  " setp.ge.u32 %p,%col,%dim; @%p bra DONE;\n" +
  " ld.param.u32 %t,[p_t0];\n" +
  " ld.param.u32 %tk,[p_t1]; setp.ge.u32 %p,%row,%c1; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t2]; setp.ge.u32 %p,%row,%c2; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t3]; setp.ge.u32 %p,%row,%c3; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t4]; setp.ge.u32 %p,%row,%c4; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t5]; setp.ge.u32 %p,%row,%c5; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t6]; setp.ge.u32 %p,%row,%c6; selp.u32 %t,%tk,%t,%p;\n" +
  " ld.param.u32 %tk,[p_t7]; setp.ge.u32 %p,%row,%c7; selp.u32 %t,%tk,%t,%p;\n" +
  " mul.lo.u32 %o1,%t,%dim; add.u32 %o1,%o1,%col; mul.lo.u32 %o1,%o1,4;\n" +
  " cvt.u64.u32 %ro,%o1; add.u64 %a,%psrc,%ro; ld.global.f32 %y,[%a];\n" +
  " mul.lo.u32 %o2,%row,%dim; add.u32 %o2,%o2,%col; mul.lo.u32 %o2,%o2,4;\n" +
  " cvt.u64.u32 %ro,%o2; add.u64 %a,%pdst,%ro; st.global.f32 [%a],%y;\n" +
  "DONE: ret;\n}\n"

///| Weighted accumulate of up to 8 expert output rows into the token-major
///| routed accumulator at selected token rows.
///| grid = (ceil(dim/256), rows), block = 256.
///| params: p_y,p_acc,p_dim, p_t0..p_t7, p_w0..p_w7, p_f0..p_f7.
pub const PTX_SCATTER_ACC : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry scatter_acc(.param .u64 p_y,.param .u64 p_acc," +
  ".param .u32 p_dim,.param .u32 p_t0,.param .u32 p_t1,.param .u32 p_t2," +
  ".param .u32 p_t3,.param .u32 p_t4,.param .u32 p_t5,.param .u32 p_t6," +
  ".param .u32 p_t7,.param .f32 p_w0,.param .f32 p_w1,.param .f32 p_w2," +
  ".param .f32 p_w3,.param .f32 p_w4,.param .f32 p_w5,.param .f32 p_w6," +
  ".param .f32 p_w7,.param .u32 p_f0,.param .u32 p_f1,.param .u32 p_f2," +
  ".param .u32 p_f3,.param .u32 p_f4,.param .u32 p_f5,.param .u32 p_f6," +
  ".param .u32 p_f7){\n" +
  " .reg .pred %p,%q;\n" +
  " .reg .u32 %col,%row,%dim,%t,%tk,%ff,%fk,%o1,%o2,%bid,%nt;\n" +
  " .reg .u32 %c0,%c1,%c2,%c3,%c4,%c5,%c6,%c7;\n" +
  " .reg .u64 %py,%pacc,%ro,%a;\n" +
  " .reg .f32 %w,%wk,%y,%acc,%tmp;\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3;\n" +
  " mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7;\n" +
  " ld.param.u64 %py,[p_y]; ld.param.u64 %pacc,[p_acc];\n" +
  " ld.param.u32 %dim,[p_dim];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %col,%tid.x;\n" +
  " mad.lo.u32 %col,%bid,%nt,%col; mov.u32 %row,%ctaid.y;\n" +
  " setp.ge.u32 %p,%col,%dim; @%p bra DONE;\n" +
  " ld.param.u32 %t,[p_t0]; ld.param.f32 %w,[p_w0]; ld.param.u32 %ff,[p_f0];\n" +
  " ld.param.u32 %tk,[p_t1]; ld.param.f32 %wk,[p_w1]; ld.param.u32 %fk,[p_f1];\n" +
  " setp.ge.u32 %p,%row,%c1; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t2]; ld.param.f32 %wk,[p_w2]; ld.param.u32 %fk,[p_f2];\n" +
  " setp.ge.u32 %p,%row,%c2; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t3]; ld.param.f32 %wk,[p_w3]; ld.param.u32 %fk,[p_f3];\n" +
  " setp.ge.u32 %p,%row,%c3; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t4]; ld.param.f32 %wk,[p_w4]; ld.param.u32 %fk,[p_f4];\n" +
  " setp.ge.u32 %p,%row,%c4; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t5]; ld.param.f32 %wk,[p_w5]; ld.param.u32 %fk,[p_f5];\n" +
  " setp.ge.u32 %p,%row,%c5; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t6]; ld.param.f32 %wk,[p_w6]; ld.param.u32 %fk,[p_f6];\n" +
  " setp.ge.u32 %p,%row,%c6; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " ld.param.u32 %tk,[p_t7]; ld.param.f32 %wk,[p_w7]; ld.param.u32 %fk,[p_f7];\n" +
  " setp.ge.u32 %p,%row,%c7; selp.u32 %t,%tk,%t,%p;\n" +
  " selp.f32 %w,%wk,%w,%p; selp.u32 %ff,%fk,%ff,%p;\n" +
  " mul.lo.u32 %o1,%row,%dim; add.u32 %o1,%o1,%col; mul.lo.u32 %o1,%o1,4;\n" +
  " cvt.u64.u32 %ro,%o1; add.u64 %a,%py,%ro; ld.global.f32 %y,[%a];\n" +
  " mul.f32 %tmp,%y,%w;\n" +
  " mul.lo.u32 %o2,%t,%dim; add.u32 %o2,%o2,%col; mul.lo.u32 %o2,%o2,4;\n" +
  " cvt.u64.u32 %ro,%o2; add.u64 %a,%pacc,%ro;\n" +
  " setp.ne.u32 %q,%ff,%c0; @%q bra STORE;\n" +
  " ld.global.f32 %acc,[%a]; add.f32 %tmp,%acc,%tmp;\n" +
  "STORE: st.global.f32 [%a],%tmp;\n" +
  "DONE: ret;\n}\n"
