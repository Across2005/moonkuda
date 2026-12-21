///| Batched Q4_K / Q6_K fused GEMV kernels with weight reuse across tokens.
///|
///| Y[n][m] = sum_k dequant(A[m][k]) * X[n][k], n <= 8.
///| grid.x = M (one warp per output row), blockDim = 32. The dequantized
///| weight value for (row m, k index) is computed ONCE and applied to all N
///| token vectors X[n][k] (token-major [N][K]); outputs are token-major
///| [N][M]. params: p_A, p_x, p_y, p_k, p_m, p_n.
pub const PTX_GEMV_Q4K_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q4k_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%j,%qoff,%s,%mval,%u,%q,%uby,%off2,%off3,%off4,%off5,%off6,%off7,%pm,%pn,%st;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c7,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16,%dm16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%bb,%sb,%off64,%ro,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf,%d,%dm,%sf,%mf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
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
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c144;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c144;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %bb,%blk; add.u64 %bb,%pA,%bb; add.u32 %off,%blk,%c4; cvt.u64.u32 %off64,%off; add.u64 %sb,%pA,%off64;\n" +
  " mov.u32 %t,%i; rem.u32 %t,%t,%c256; shr.u32 %t,%t,%c5;\n" +
  " mov.u32 %grp,%t; shr.u32 %grp,%grp,%c1; mov.u32 %j,%t;\n" +
  " mov.u32 %qoff,%lane; mul.lo.u32 %u,%grp,%c32; add.u32 %qoff,%qoff,%u; add.u32 %qoff,%qoff,%c16;\n" +
  " cvt.u64.u32 %off64,%qoff; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %uby,%ub;\n" +
  " rem.u32 %u,%t,%c2; setp.ne.u32 %p,%u,0; @%p bra QLOW;\n" +
  " rem.u32 %q,%uby,%c16; bra QNIB;\n" +
  "QLOW: shr.u32 %q,%uby,%c4; rem.u32 %q,%q,%c16;\n" +
  "QNIB: mov.u32 %off,%j; cvt.u64.u32 %off64,%off; add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub;\n" +
  " mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %mval,%ub;\n" +
  " setp.ge.u32 %p,%j,%c4; @%p bra QHI2;\n" +
  " rem.u32 %s,%s,%c64; rem.u32 %mval,%mval,%c64; bra QSC;\n" +
  "QHI2: mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub; rem.u32 %s,%s,%c16;\n" +
  " mov.u32 %off3,%j; sub.u32 %off3,%off3,%c4; cvt.u64.u32 %off64,%off3;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %s,%s,%u;\n" +
  " mov.u32 %off4,%j; add.u32 %off4,%off4,%c4; cvt.u64.u32 %off64,%off4;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %mval,%ub; shr.u32 %mval,%mval,%c4;\n" +
  " mov.u32 %off5,%j; cvt.u64.u32 %off64,%off5; add.u64 %pa,%sb,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %mval,%mval,%u;\n" +
  "QSC: mov.u32 %off6,%blk; cvt.u64.u32 %off64,%off6; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off7,%blk; add.u32 %off7,%off7,%c2; cvt.u64.u32 %off64,%off7; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %dm16,%b16; cvt.f32.f16 %dm,%dm16;\n" +
  " cvt.rn.f32.u32 %sf,%s; cvt.rn.f32.u32 %mf,%mval; cvt.rn.f32.u32 %qm,%q;\n" +
  " mul.f32 %d,%d,%sf; mul.f32 %dm,%dm,%mf;\n" +
  " mul.f32 %a,%d,%qm; sub.f32 %a,%a,%dm;\n" +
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
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"

///| Batched Q6_K fused GEMV (up to 8 tokens) with weight reuse.
///| Same layout and params as PTX_GEMV_Q4K_BATCH.
pub const PTX_GEMV_Q6K_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q6k_batch(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .u32 p_m,.param .u32 p_n){\n" +
  " .reg .pred %p,%p1,%p2,%p3,%p4,%p5,%p6,%p7;\n" +
  " .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%sub,%u,%h,%q,%nib,%pm,%pn,%st;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%bb,%pd,%off64,%ro,%st64,%b0,%b1,%b2,%b3,%b4,%b5,%b6,%b7,%l0;\n" +
  " .reg .f32 %a,%x0,%x1,%x2,%x3,%x4,%x5,%x6,%x7,%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7,%tf,%qf,%c32f,%d,%sf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.f32 %c32f,0f42000000; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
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
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c210;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c210;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %bb,%blk; add.u64 %bb,%pA,%bb;\n" +
  " mov.u32 %t,%i; rem.u32 %t,%t,%c256; shr.u32 %t,%t,%c5;\n" +
  " mov.u32 %grp,%t; rem.u32 %grp,%grp,%c4; mov.u32 %sub,%t; shr.u32 %sub,%sub,%c2;\n" +
  " mov.u32 %off,%lane; rem.u32 %u,%grp,%c2; mul.lo.u32 %u,%u,%c32; add.u32 %off,%off,%u;\n" +
  " mul.lo.u32 %u,%sub,%c64; add.u32 %off,%off,%u;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " setp.ge.u32 %p,%grp,%c2; @%p bra QHI; rem.u32 %nib,%u,%c16; bra QNIB;\n" +
  "QHI: shr.u32 %nib,%u,%c4; rem.u32 %nib,%nib,%c16;\n" +
  "QNIB: mov.u32 %off,%lane; mul.lo.u32 %u,%sub,%c32; add.u32 %off,%off,%u; add.u32 %off,%off,%c128;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %h,%ub;\n" +
  " mov.u32 %u,%grp; mul.lo.u32 %u,%u,%c2; shr.u32 %h,%h,%u; rem.u32 %h,%h,%c4;\n" +
  " mul.lo.u32 %h,%h,%c16; add.u32 %q,%nib,%h;\n" +
  " mov.u32 %off,%lane; shr.u32 %off,%off,%c4;\n" +
  " mov.u32 %u,%grp; mul.lo.u32 %u,%u,%c2; add.u32 %off,%off,%u;\n" +
  " mul.lo.u32 %u,%sub,%c8; add.u32 %off,%off,%u; add.u32 %off,%off,%c192;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.s8 %sb,[%pa];\n" +
  " add.u32 %off,%blk,%c208; cvt.u64.u32 %off64,%off; add.u64 %pd,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pd]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " cvt.rn.f32.s8 %sf,%sb; mul.f32 %d,%d,%sf;\n" +
  " cvt.rn.f32.u32 %qf,%q; sub.f32 %qm,%qf,%c32f;\n" +
  " mul.f32 %a,%d,%qm;\n" +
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
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off; add.u64 %pb,%pY,%ro;\n" +
  " st.global.f32 [%pb],%s0;\n" +
  " mul.lo.u32 %st,%pm,4; cvt.u64.u32 %st64,%st;\n" +
  " add.u64 %pb,%pb,%st64; @%p1 st.global.f32 [%pb],%s1;\n" +
  " add.u64 %pb,%pb,%st64; @%p2 st.global.f32 [%pb],%s2;\n" +
  " add.u64 %pb,%pb,%st64; @%p3 st.global.f32 [%pb],%s3;\n" +
  " add.u64 %pb,%pb,%st64; @%p4 st.global.f32 [%pb],%s4;\n" +
  " add.u64 %pb,%pb,%st64; @%p5 st.global.f32 [%pb],%s5;\n" +
  " add.u64 %pb,%pb,%st64; @%p6 st.global.f32 [%pb],%s6;\n" +
  " add.u64 %pb,%pb,%st64; @%p7 st.global.f32 [%pb],%s7;\n" +
  "ENDWR: ret;\n}\n"
