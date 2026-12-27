///| Q3_K fused GEMV kernel: y[m] = sum_k dequant_q3k(A[m,k]) * x[k].
///| Block = 110 bytes: hmask[32]@0 qs[64]@32 scales[12]@96 d(fp16)@108,
///| 256 values. Layout follows ggml dequantize_row_q3_K:
///|   lane handles element e = block*256 + t*32 + lane (t = 0..7)
///|   hm byte = lane, bit = t; q byte = qs[32 + (t>>2)*32 + lane],
///|   2-bit field at shift 2*(t&3); scale index is = 2*t + (lane>>4):
///|     low4  = scale[is & 7]      (low nibble if is < 8 else high nibble)
///|     high2 = (scale[8 + (is & 3)] >> (2*(is >> 2))) & 3
///|     s = (low4 | (high2 << 4)) - 32
///|   value = (d * s) * (q - (hm bit ? 0 : 4))
pub const PTX_GEMV_Q3K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q3k(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p,%plo,%pnoh;\n" +
  " .reg .u32 %k,%lane,%bid,%nb,%row,%b,%t,%h,%is,%u,%v,%off,%idxa,%idxb,%sh,%scbyte,%low,%high,%s6,%qb,%qbyte,%q,%hm,%hmb;\n" +
  " .reg .u32 %c0,%c1,%c2,%c3,%c4,%c5,%c7,%c8,%c15,%c32,%c96,%c104,%c110,%c108;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%bb,%pa,%pb,%pd,%off64;\n" +
  " .reg .f32 %d,%scf,%qf,%adjf,%x,%val,%sum,%tf,%c0f,%c4f,%c32f;\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c32,32; mov.u32 %c96,96; mov.u32 %c104,104; mov.u32 %c108,108; mov.u32 %c110,110;\n" +
  " mov.f32 %c0f,0f00000000; mov.f32 %c4f,0f40800000; mov.f32 %c32f,0f42000000;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c110;\n" +
  " shr.u32 %h,%lane,%c4;\n" +
  " mov.u32 %b,%c0;\n" +
  "BLOOP: setp.ge.u32 %p,%b,%nb; @%p bra ENDBLOOP;\n" +
  " mul.lo.u32 %off,%b,%c110; add.u32 %off,%off,%row; cvt.u64.u32 %off64,%off; add.u64 %bb,%pA,%off64;\n" +
  " mov.u32 %off,%lane; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %hm,%ub;\n" +
  " mov.u32 %off,%c108; cvt.u64.u32 %off64,%off; add.u64 %pd,%bb,%off64; ld.global.b16 %b16,[%pd]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %t,%c0;\n" +
  "TLOOP: setp.ge.u32 %p,%t,%c8; @%p bra ENDT;\n" +
  " mul.lo.u32 %is,%t,%c2; add.u32 %is,%is,%h;\n" +
  " and.b32 %idxa,%is,%c7; and.b32 %idxb,%is,%c3;\n" +
  " add.u32 %off,%idxa,%c96; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " setp.lt.u32 %plo,%is,%c8;\n" +
  " and.b32 %low,%scbyte,%c15; shr.u32 %u,%scbyte,%c4;\n" +
  " selp.u32 %low,%low,%u,%plo;\n" +
  " add.u32 %off,%idxb,%c104; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " shr.u32 %sh,%is,%c2; shl.b32 %sh,%sh,%c1;\n" +
  " shr.u32 %high,%scbyte,%sh; and.b32 %high,%high,%c3; shl.b32 %high,%high,%c4;\n" +
  " or.b32 %s6,%low,%high;\n" +
  " shr.u32 %qb,%t,%c2; shl.b32 %qb,%qb,%c5; add.u32 %qb,%qb,%lane; add.u32 %qb,%qb,%c32;\n" +
  " cvt.u64.u32 %off64,%qb; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qbyte,%ub;\n" +
  " and.b32 %sh,%t,%c3; shl.b32 %sh,%sh,%c1;\n" +
  " shr.u32 %q,%qbyte,%sh; and.b32 %q,%q,%c3;\n" +
  " shr.u32 %hmb,%hm,%t; and.b32 %hmb,%hmb,%c1;\n" +
  " cvt.rn.f32.u32 %scf,%s6; sub.f32 %scf,%scf,%c32f;\n" +
  " cvt.rn.f32.u32 %qf,%q;\n" +
  " setp.eq.u32 %pnoh,%hmb,%c0;\n" +
  " selp.f32 %adjf,%c4f,%c0f,%pnoh; sub.f32 %qf,%qf,%adjf;\n" +
  " mul.f32 %val,%scf,%qf; mul.f32 %val,%val,%d;\n" +
  " shl.b32 %u,%b,%c8; shl.b32 %v,%t,%c5; add.u32 %u,%u,%v; add.u32 %u,%u,%lane; shl.b32 %u,%u,%c2;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%val,%x,%sum;\n" +
  " add.u32 %t,%t,%c1; bra TLOOP;\n" +
  "ENDT:\n" +
  " add.u32 %b,%b,%c1; bra BLOOP;\n" +
  "ENDBLOOP:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %off64,%off; add.u64 %pa,%py,%off64;\n" +
  " st.global.f32 [%pa],%sum;\n" +
  "ENDWR: ret;\n" +
  "}\n"

///| Q3_K gate+up dual GEMV: y0 = A0*x, y1 = A1*x in one launch.
///| Same block/lane mapping as PTX_GEMV_Q3K; x is loaded once per element.
pub const PTX_GEMV_Q3K_DUAL : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q3k_dual(.param .u64 p_A0,.param .u64 p_A1," +
  ".param .u64 p_x,.param .u64 p_y0,.param .u64 p_y1,.param .u32 p_k){\n" +
  " .reg .pred %p,%plo,%pnoh;\n" +
  " .reg .u32 %k,%lane,%bid,%nb,%row,%b,%t,%h,%is,%u,%v,%off,%idxa,%idxb,%shs,%shq,%scbyte,%low,%high,%s6,%qbyte,%q,%hm0,%hm1,%hmb,%qcol;\n" +
  " .reg .u32 %c0,%c1,%c2,%c3,%c4,%c5,%c7,%c8,%c15,%c32,%c96,%c104,%c108,%c110;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA0,%pA1,%px,%py0,%py1,%bb0,%bb1,%pa,%pb,%pd,%off64;\n" +
  " .reg .f32 %d0,%d1,%scf,%qf,%adjf,%x,%val,%sum0,%sum1,%tf,%c0f,%c4f,%c32f;\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c32,32; mov.u32 %c96,96; mov.u32 %c104,104; mov.u32 %c108,108; mov.u32 %c110,110;\n" +
  " mov.f32 %c0f,0f00000000; mov.f32 %c4f,0f40800000; mov.f32 %c32f,0f42000000;\n" +
  " ld.param.u64 %pA0,[p_A0]; ld.param.u64 %pA1,[p_A1];\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py0,[p_y0]; ld.param.u64 %py1,[p_y1];\n" +
  " ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x;\n" +
  " mov.f32 %sum0,0f00000000; mov.f32 %sum1,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c110;\n" +
  " shr.u32 %h,%lane,%c4;\n" +
  " mov.u32 %b,%c0;\n" +
  "BLOOP: setp.ge.u32 %p,%b,%nb; @%p bra ENDBLOOP;\n" +
  " mul.lo.u32 %off,%b,%c110; add.u32 %off,%off,%row; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %bb0,%pA0,%off64; add.u64 %bb1,%pA1,%off64;\n" +
  " mov.u32 %off,%lane; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%bb0,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %hm0,%ub;\n" +
  " add.u64 %pa,%bb1,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %hm1,%ub;\n" +
  " mov.u32 %off,%c108; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pd,%bb0,%off64; ld.global.b16 %b16,[%pd]; mov.b16 %d16,%b16; cvt.f32.f16 %d0,%d16;\n" +
  " add.u64 %pd,%bb1,%off64; ld.global.b16 %b16,[%pd]; mov.b16 %d16,%b16; cvt.f32.f16 %d1,%d16;\n" +
  " mov.u32 %t,%c0;\n" +
  "TLOOP: setp.ge.u32 %p,%t,%c8; @%p bra ENDT;\n" +
  " mul.lo.u32 %is,%t,%c2; add.u32 %is,%is,%h;\n" +
  " and.b32 %idxa,%is,%c7; and.b32 %idxb,%is,%c3;\n" +
  " shr.u32 %shs,%is,%c2; shl.b32 %shs,%shs,%c1;\n" +
  " and.b32 %shq,%t,%c3; shl.b32 %shq,%shq,%c1;\n" +
  " shr.u32 %qcol,%t,%c2; shl.b32 %qcol,%qcol,%c5; add.u32 %qcol,%qcol,%lane; add.u32 %qcol,%qcol,%c32;\n" +
  " shl.b32 %u,%b,%c8; shl.b32 %v,%t,%c5; add.u32 %u,%u,%v; add.u32 %u,%u,%lane; shl.b32 %u,%u,%c2;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  // A0
  " add.u32 %off,%idxa,%c96; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb0,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " setp.lt.u32 %plo,%is,%c8;\n" +
  " and.b32 %low,%scbyte,%c15; shr.u32 %u,%scbyte,%c4; selp.u32 %low,%low,%u,%plo;\n" +
  " add.u32 %off,%idxb,%c104; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb0,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " shr.u32 %high,%scbyte,%shs; and.b32 %high,%high,%c3; shl.b32 %high,%high,%c4; or.b32 %s6,%low,%high;\n" +
  " cvt.u64.u32 %off64,%qcol; add.u64 %pa,%bb0,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qbyte,%ub;\n" +
  " shr.u32 %q,%qbyte,%shq; and.b32 %q,%q,%c3;\n" +
  " shr.u32 %hmb,%hm0,%t; and.b32 %hmb,%hmb,%c1;\n" +
  " cvt.rn.f32.u32 %scf,%s6; sub.f32 %scf,%scf,%c32f;\n" +
  " cvt.rn.f32.u32 %qf,%q; setp.eq.u32 %pnoh,%hmb,%c0; selp.f32 %adjf,%c4f,%c0f,%pnoh; sub.f32 %qf,%qf,%adjf;\n" +
  " mul.f32 %val,%scf,%qf; mul.f32 %val,%val,%d0; fma.rn.f32 %sum0,%val,%x,%sum0;\n" +
  // A1
  " add.u32 %off,%idxa,%c96; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb1,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " setp.lt.u32 %plo,%is,%c8;\n" +
  " and.b32 %low,%scbyte,%c15; shr.u32 %u,%scbyte,%c4; selp.u32 %low,%low,%u,%plo;\n" +
  " add.u32 %off,%idxb,%c104; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb1,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " shr.u32 %high,%scbyte,%shs; and.b32 %high,%high,%c3; shl.b32 %high,%high,%c4; or.b32 %s6,%low,%high;\n" +
  " cvt.u64.u32 %off64,%qcol; add.u64 %pa,%bb1,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qbyte,%ub;\n" +
  " shr.u32 %q,%qbyte,%shq; and.b32 %q,%q,%c3;\n" +
  " shr.u32 %hmb,%hm1,%t; and.b32 %hmb,%hmb,%c1;\n" +
  " cvt.rn.f32.u32 %scf,%s6; sub.f32 %scf,%scf,%c32f;\n" +
  " cvt.rn.f32.u32 %qf,%q; setp.eq.u32 %pnoh,%hmb,%c0; selp.f32 %adjf,%c4f,%c0f,%pnoh; sub.f32 %qf,%qf,%adjf;\n" +
  " mul.f32 %val,%scf,%qf; mul.f32 %val,%val,%d1; fma.rn.f32 %sum1,%val,%x,%sum1;\n" +
  " add.u32 %t,%t,%c1; bra TLOOP;\n" +
  "ENDT:\n" +
  " add.u32 %b,%b,%c1; bra BLOOP;\n" +
  "ENDBLOOP:\n" +
  " shfl.sync.down.b32 %tf,%sum0,16,31,0xffffffff; add.f32 %sum0,%sum0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum0,8,31,0xffffffff; add.f32 %sum0,%sum0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum0,4,31,0xffffffff; add.f32 %sum0,%sum0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum0,2,31,0xffffffff; add.f32 %sum0,%sum0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum0,1,31,0xffffffff; add.f32 %sum0,%sum0,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum1,16,31,0xffffffff; add.f32 %sum1,%sum1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum1,8,31,0xffffffff; add.f32 %sum1,%sum1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum1,4,31,0xffffffff; add.f32 %sum1,%sum1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum1,2,31,0xffffffff; add.f32 %sum1,%sum1,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum1,1,31,0xffffffff; add.f32 %sum1,%sum1,%tf;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%py0,%off64; st.global.f32 [%pa],%sum0;\n" +
  " add.u64 %pa,%py1,%off64; st.global.f32 [%pa],%sum1;\n" +
  "ENDWR: ret;\n" +
  "}\n"

///| Q3_K down projection fused with expert-weight scale + accumulate:
///| y[m] = y[m] + w * sum_k dequant_q3k(A[m,k]) * x[k].
///| params: p_A, p_x, p_y, p_k, p_w (f32).
pub const PTX_GEMV_Q3K_SCALED_ADD : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q3k_scaled_add(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k,.param .f32 p_w){\n" +
  " .reg .pred %p,%plo,%pnoh;\n" +
  " .reg .u32 %k,%lane,%bid,%nb,%row,%b,%t,%h,%is,%u,%v,%off,%idxa,%idxb,%shs,%shq,%scbyte,%low,%high,%s6,%qbyte,%q,%hm,%hmb,%qcol;\n" +
  " .reg .u32 %c0,%c1,%c2,%c3,%c4,%c5,%c7,%c8,%c15,%c32,%c96,%c104,%c108,%c110;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%bb,%pa,%pb,%pd,%off64;\n" +
  " .reg .f32 %d,%scf,%qf,%adjf,%x,%val,%sum,%tf,%c0f,%c4f,%c32f,%w,%old,%scaled;\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c32,32; mov.u32 %c96,96; mov.u32 %c104,104; mov.u32 %c108,108; mov.u32 %c110,110;\n" +
  " mov.f32 %c0f,0f00000000; mov.f32 %c4f,0f40800000; mov.f32 %c32f,0f42000000;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %k,[p_k]; ld.param.f32 %w,[p_w];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c110;\n" +
  " shr.u32 %h,%lane,%c4;\n" +
  " mov.u32 %b,%c0;\n" +
  "BLOOP: setp.ge.u32 %p,%b,%nb; @%p bra ENDBLOOP;\n" +
  " mul.lo.u32 %off,%b,%c110; add.u32 %off,%off,%row; cvt.u64.u32 %off64,%off; add.u64 %bb,%pA,%off64;\n" +
  " mov.u32 %off,%lane; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %hm,%ub;\n" +
  " mov.u32 %off,%c108; cvt.u64.u32 %off64,%off; add.u64 %pd,%bb,%off64; ld.global.b16 %b16,[%pd]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %t,%c0;\n" +
  "TLOOP: setp.ge.u32 %p,%t,%c8; @%p bra ENDT;\n" +
  " mul.lo.u32 %is,%t,%c2; add.u32 %is,%is,%h;\n" +
  " and.b32 %idxa,%is,%c7; and.b32 %idxb,%is,%c3;\n" +
  " shr.u32 %shs,%is,%c2; shl.b32 %shs,%shs,%c1;\n" +
  " and.b32 %shq,%t,%c3; shl.b32 %shq,%shq,%c1;\n" +
  " shr.u32 %qcol,%t,%c2; shl.b32 %qcol,%qcol,%c5; add.u32 %qcol,%qcol,%lane; add.u32 %qcol,%qcol,%c32;\n" +
  " add.u32 %off,%idxa,%c96; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " setp.lt.u32 %plo,%is,%c8;\n" +
  " and.b32 %low,%scbyte,%c15; shr.u32 %u,%scbyte,%c4; selp.u32 %low,%low,%u,%plo;\n" +
  " add.u32 %off,%idxb,%c104; cvt.u64.u32 %off64,%off; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %scbyte,%ub;\n" +
  " shr.u32 %high,%scbyte,%shs; and.b32 %high,%high,%c3; shl.b32 %high,%high,%c4; or.b32 %s6,%low,%high;\n" +
  " cvt.u64.u32 %off64,%qcol; add.u64 %pa,%bb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qbyte,%ub;\n" +
  " shr.u32 %q,%qbyte,%shq; and.b32 %q,%q,%c3;\n" +
  " shr.u32 %hmb,%hm,%t; and.b32 %hmb,%hmb,%c1;\n" +
  " cvt.rn.f32.u32 %scf,%s6; sub.f32 %scf,%scf,%c32f;\n" +
  " cvt.rn.f32.u32 %qf,%q; setp.eq.u32 %pnoh,%hmb,%c0; selp.f32 %adjf,%c4f,%c0f,%pnoh; sub.f32 %qf,%qf,%adjf;\n" +
  " mul.f32 %val,%scf,%qf; mul.f32 %val,%val,%d;\n" +
  " shl.b32 %u,%b,%c8; shl.b32 %v,%t,%c5; add.u32 %u,%u,%v; add.u32 %u,%u,%lane; shl.b32 %u,%u,%c2;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%val,%x,%sum;\n" +
  " add.u32 %t,%t,%c1; bra TLOOP;\n" +
  "ENDT:\n" +
  " add.u32 %b,%b,%c1; bra BLOOP;\n" +
  "ENDBLOOP:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %off64,%off; add.u64 %pa,%py,%off64;\n" +
  " ld.global.f32 %old,[%pa]; mul.f32 %scaled,%sum,%w; add.f32 %old,%old,%scaled;\n" +
  " st.global.f32 [%pa],%old;\n" +
  "ENDWR: ret;\n" +
  "}\n"
