///| Fused MoE expert kernels for the MiniCPM5 path.
///|
///| `gemv_q4k_dual` runs the gate and up Q4_K projections in one launch
///| (one warp per output row, dequantizing both weight rows against the same
///| input vector x). `gemv_q6k_scaled_add` fuses the Q6_K down projection
///| with the expert-weight scale + accumulate into the MoE output row:
///|   y[m] += w * sum_k dequant(A[m,k]) * x[k]
///| Both preserve the arithmetic order of the single-projection path
///| (same lane stride, same shfl reduction order, scale then add).
pub const PTX_GEMV_Q4K_DUAL : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q4k_dual(.param .u64 p_A0,.param .u64 p_A1," +
  ".param .u64 p_x,.param .u64 p_y0,.param .u64 p_y1,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%j,%qoff,%s,%mval,%u,%q,%uby,%off2,%off3,%off4,%off5,%off6,%off7;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c7,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16,%dm16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA0,%pA1,%px,%py0,%py1,%pa,%pb,%bb,%sb,%off64,%ro;\n" +
  " .reg .f32 %a,%x,%s0,%s1,%tf,%d,%dm,%sf,%mf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA0,[p_A0]; ld.param.u64 %pA1,[p_A1];\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py0,[p_y0]; ld.param.u64 %py1,[p_y1];\n" +
  " ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " mov.f32 %s0,0f00000000; mov.f32 %s1,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c144;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  // ---- A0 (gate) dequant -> %a ----
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c144;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %bb,%blk; add.u64 %bb,%pA0,%bb; add.u32 %off,%blk,%c4; cvt.u64.u32 %off64,%off; add.u64 %sb,%pA0,%off64;\n" +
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
  "QSC: mov.u32 %off6,%blk; cvt.u64.u32 %off64,%off6; add.u64 %pa,%pA0,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off7,%blk; add.u32 %off7,%off7,%c2; cvt.u64.u32 %off64,%off7; add.u64 %pa,%pA0,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %dm16,%b16; cvt.f32.f16 %dm,%dm16;\n" +
  " cvt.rn.f32.u32 %sf,%s; cvt.rn.f32.u32 %mf,%mval; cvt.rn.f32.u32 %qm,%q;\n" +
  " mul.f32 %d,%d,%sf; mul.f32 %dm,%dm,%mf;\n" +
  " mul.f32 %a,%d,%qm; sub.f32 %a,%a,%dm;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64;\n" +
  " ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %s0,%a,%x,%s0;\n" +
  // ---- A1 (up) dequant -> %a ----
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c144;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %bb,%blk; add.u64 %bb,%pA1,%bb; add.u32 %off,%blk,%c4; cvt.u64.u32 %off64,%off; add.u64 %sb,%pA1,%off64;\n" +
  " mov.u32 %t,%i; rem.u32 %t,%t,%c256; shr.u32 %t,%t,%c5;\n" +
  " mov.u32 %grp,%t; shr.u32 %grp,%grp,%c1; mov.u32 %j,%t;\n" +
  " mov.u32 %qoff,%lane; mul.lo.u32 %u,%grp,%c32; add.u32 %qoff,%qoff,%u; add.u32 %qoff,%qoff,%c16;\n" +
  " cvt.u64.u32 %off64,%qoff; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %uby,%ub;\n" +
  " rem.u32 %u,%t,%c2; setp.ne.u32 %p,%u,0; @%p bra QLOW1;\n" +
  " rem.u32 %q,%uby,%c16; bra QNIB1;\n" +
  "QLOW1: shr.u32 %q,%uby,%c4; rem.u32 %q,%q,%c16;\n" +
  "QNIB1: mov.u32 %off,%j; cvt.u64.u32 %off64,%off; add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub;\n" +
  " mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %mval,%ub;\n" +
  " setp.ge.u32 %p,%j,%c4; @%p bra QHI21;\n" +
  " rem.u32 %s,%s,%c64; rem.u32 %mval,%mval,%c64; bra QSC1;\n" +
  "QHI21: mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub; rem.u32 %s,%s,%c16;\n" +
  " mov.u32 %off3,%j; sub.u32 %off3,%off3,%c4; cvt.u64.u32 %off64,%off3;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %s,%s,%u;\n" +
  " mov.u32 %off4,%j; add.u32 %off4,%off4,%c4; cvt.u64.u32 %off64,%off4;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %mval,%ub; shr.u32 %mval,%mval,%c4;\n" +
  " mov.u32 %off5,%j; cvt.u64.u32 %off64,%off5; add.u64 %pa,%sb,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %mval,%mval,%u;\n" +
  "QSC1: mov.u32 %off6,%blk; cvt.u64.u32 %off64,%off6; add.u64 %pa,%pA1,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off7,%blk; add.u32 %off7,%off7,%c2; cvt.u64.u32 %off64,%off7; add.u64 %pa,%pA1,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %dm16,%b16; cvt.f32.f16 %dm,%dm16;\n" +
  " cvt.rn.f32.u32 %sf,%s; cvt.rn.f32.u32 %mf,%mval; cvt.rn.f32.u32 %qm,%q;\n" +
  " mul.f32 %d,%d,%sf; mul.f32 %dm,%dm,%mf;\n" +
  " mul.f32 %a,%d,%qm; sub.f32 %a,%a,%dm;\n" +
  " fma.rn.f32 %s1,%a,%x,%s1;\n" +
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
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%py0,%ro; st.global.f32 [%pa],%s0;\n" +
  " add.u64 %pa,%py1,%ro; st.global.f32 [%pa],%s1;\n" +
  "ENDWR: ret;\n}\n"

///| Q6_K down projection fused with expert-weight scale + accumulate:
///| y[m] = y[m] + w * sum_k dequant_q6k(A[m,k]) * x[k].
///| params: p_A, p_x, p_y, p_k, p_w (f32).
pub const PTX_GEMV_Q6K_SCALED_ADD : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q6k_scaled_add(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .f32 p_w){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%sub,%u,%h,%q,%nib;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%pd,%off64,%ro;\n" +
  " .reg .f32 %a,%x,%sum,%tf,%qf,%c32f,%d,%sf,%qm,%w,%old,%scaled;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.f32 %c32f,0f42000000; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.f32 %w,[p_w];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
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
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%py,%ro;\n" +
  " ld.global.f32 %old,[%pa]; mul.f32 %scaled,%sum,%w; add.f32 %old,%old,%scaled;\n" +
  " st.global.f32 [%pa],%old;\n" +
  "ENDWR: ret;\n}\n"
