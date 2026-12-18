///| IQ1_S fused GEMV kernel: y[m] = sum_k dequant_iq1s(A[m,k]) * x[k].
///| Block = 50 bytes: d(fp16)@0, qs[32]@2, qh[8] u16@34. 256 values.
///| Element i: ib=(i&255)>>5, l=(i&31)>>3, j=i&7;
///|   idx = qs[ib*4+l] | (((qh[ib] >> (3*l)) & 7) << 8);
///|   dl = d * (2*((qh[ib] >> 12) & 7) + 1);
///|   delta = (qh[ib] & 0x8000) ? -0.125 : 0.125;
///|   value = dl * (iq1s_grid[idx*8+j] + delta).
///| p_tab points at the device table blob (iq1s_grid at +0).
///| One warp per output row; grid.x = M, blockDim = 32.
pub const PTX_GEMV_IQ1S : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_iq1s(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k,.param .u64 p_tab){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%ib,%l,%j,%u,%idx,%uby,%qh32,%sh;\n" +
  " .reg .u32 %c1,%c2,%c3,%c4,%c5,%c7,%c8,%c12,%c31,%c32,%c34,%c50,%c255,%c32768;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u16 %qh16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %gb;\n" +
  " .reg .u64 %pA,%px,%py,%pTA,%pa,%pb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%dl,%dlc,%delta,%gf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c12,12; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c50,50; mov.u32 %c255,255; mov.u32 %c32768,32768;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k]; ld.param.u64 %pTA,[p_tab];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c50;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c50; add.u32 %blk,%blk,%row;\n" +
  " mov.u32 %ib,%i; and.b32 %ib,%ib,%c255; shr.u32 %ib,%ib,%c5;\n" +
  " mov.u32 %u,%i; and.b32 %u,%u,%c31; mov.u32 %l,%u; shr.u32 %l,%l,%c3; and.b32 %j,%u,%c7;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %pa,%pA,%off64; ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %off,%blk,%c2; shl.b32 %u,%ib,%c2; add.u32 %off,%off,%u; add.u32 %off,%off,%l;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %uby,%ub;\n" +
  " add.u32 %off,%blk,%c34; shl.b32 %u,%ib,%c1; add.u32 %off,%off,%u;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %qh16,[%pa]; cvt.u32.u16 %qh32,%qh16;\n" +
  " mul.lo.u32 %sh,%l,%c3; shr.u32 %u,%qh32,%sh; and.b32 %u,%u,%c7; shl.b32 %u,%u,%c8; or.b32 %idx,%uby,%u;\n" +
  " shr.u32 %u,%qh32,%c12; and.b32 %u,%u,%c7; shl.b32 %u,%u,%c1; add.u32 %u,%u,%c1;\n" +
  " cvt.rn.f32.u32 %dlc,%u; mul.f32 %dl,%d,%dlc;\n" +
  " and.b32 %u,%qh32,%c32768; setp.ne.u32 %p,%u,0; selp.f32 %delta,0fbe000000,0f3e000000,%p;\n" +
  " shl.b32 %u,%idx,%c3; add.u32 %u,%u,%j;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.s8 %gb,[%pa]; cvt.rn.f32.s8 %gf,%gb;\n" +
  " add.f32 %tf,%gf,%delta; mul.f32 %a,%dl,%tf;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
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

///| IQ2_XXS fused GEMV kernel: y[m] = sum_k dequant_iq2xxs(A[m,k]) * x[k].
///| Block = 66 bytes: d(fp16)@0, qs[32]@2. For element i:
///|   ib=(i&255)>>5, l=(i&31)>>3, j=i&7;
///|   aux1 = u32 at qs + 4*ib + 4 (assembled from bytes);
///|   db = d * (0.5 + (aux1 >> 28)) * 0.25;
///|   idx = qs[4*ib + l]; signs = ksigns_iq2xs[(aux1 >> (7*l)) & 127];
///|   value = db * iq2xxs_grid[idx*8+j] * sign(signs,j).
///| p_tab: +16384 signs[128], +16512 iq2xxs_grid[256] (u64).
pub const PTX_GEMV_IQ2XXS : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_iq2xxs(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k,.param .u64 p_tab){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%ib,%l,%j,%u,%idx,%b0,%b1,%b2,%b3,%aux1,%grididx,%signs,%mask,%sh,%qoff;\n" +
  " .reg .u32 %c1,%c2,%c3,%c4,%c5,%c7,%c8,%c16,%c24,%c28,%c31,%c32,%c66,%c127,%c255,%c16384,%c16512;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %gb;\n" +
  " .reg .u64 %pA,%px,%py,%pTA,%pa,%pb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%db,%sf,%gf,%sg;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c28,28; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c66,66; mov.u32 %c127,127; mov.u32 %c255,255; mov.u32 %c16384,16384; mov.u32 %c16512,16512;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k]; ld.param.u64 %pTA,[p_tab];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c66;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c66; add.u32 %blk,%blk,%row;\n" +
  " mov.u32 %ib,%i; and.b32 %ib,%ib,%c255; shr.u32 %ib,%ib,%c5;\n" +
  " mov.u32 %u,%i; and.b32 %u,%u,%c31; mov.u32 %l,%u; shr.u32 %l,%l,%c3; and.b32 %j,%u,%c7;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %pa,%pA,%off64; ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %qoff,%blk,%c2; shl.b32 %u,%ib,%c2; add.u32 %qoff,%qoff,%u;\n" +
  " add.u32 %off,%qoff,%c4; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %b0,%ub;\n" +
  " add.u32 %off,%qoff,%c5; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %b1,%ub;\n" +
  " add.u32 %off,%qoff,%c4; add.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %b2,%ub;\n" +
  " add.u32 %off,%qoff,%c7; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %b3,%ub;\n" +
  " shl.b32 %u,%b1,%c8; or.b32 %aux1,%b0,%u;\n" +
  " shl.b32 %u,%b2,%c16; or.b32 %aux1,%aux1,%u;\n" +
  " shl.b32 %u,%b3,%c24; or.b32 %aux1,%aux1,%u;\n" +
  " shr.u32 %u,%aux1,%c28; cvt.rn.f32.u32 %sf,%u; add.f32 %sf,%sf,0f3f000000; mul.f32 %db,%d,%sf; mul.f32 %db,%db,0f3e800000;\n" +
  " add.u32 %off,%qoff,%l; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %grididx,%ub;\n" +
  " mul.lo.u32 %sh,%l,%c7; shr.u32 %u,%aux1,%sh; and.b32 %u,%u,%c127; add.u32 %u,%u,%c16384;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %signs,%ub;\n" +
  " shl.b32 %u,%grididx,%c3; add.u32 %u,%u,%j; add.u32 %u,%u,%c16512;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.s8 %gb,[%pa]; cvt.rn.f32.s8 %gf,%gb;\n" +
  " shl.b32 %mask,%c1,%j; and.b32 %u,%signs,%mask; setp.ne.u32 %p,%u,0; selp.f32 %sg,0fbf800000,0f3f800000,%p;\n" +
  " mul.f32 %a,%db,%gf; mul.f32 %a,%a,%sg;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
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

///| IQ2_XS fused GEMV kernel: y[m] = sum_k dequant_iq2xs(A[m,k]) * x[k].
///| Block = 74 bytes: d(fp16)@0, qs[16] u16@2, scales[8]@66. Element i:
///|   ib=(i&255)>>5, l=(i&31)>>3, j=i&7;
///|   q = u16 at 2 + 8*ib + 2*l;
///|   db0 = d*(0.5+(scales[ib]&0xf))*0.25; db1 = d*(0.5+(scales[ib]>>4))*0.25;
///|   value = (l<2 ? db0 : db1) * iq2xs_grid[(q&511)*8+j] * sign(ksigns[q>>9], j).
///| p_tab: +16384 signs[128], +18560 iq2xs_grid[512] (u64).
pub const PTX_GEMV_IQ2XS : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_iq2xs(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k,.param .u64 p_tab){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%ib,%l,%j,%u,%gidx,%sc,%signs,%mask,%q32;\n" +
  " .reg .u32 %c1,%c2,%c3,%c4,%c5,%c7,%c8,%c9,%c15,%c31,%c32,%c66,%c74,%c255,%c511,%c16384,%c18560;\n" +
  " .reg .u16 %q16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %gb;\n" +
  " .reg .u64 %pA,%px,%py,%pTA,%pa,%pb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%db0,%db1,%db,%sf,%gf,%sg;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c9,9; mov.u32 %c15,15; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c66,66; mov.u32 %c74,74; mov.u32 %c255,255; mov.u32 %c511,511; mov.u32 %c16384,16384; mov.u32 %c18560,18560;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k]; ld.param.u64 %pTA,[p_tab];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c74;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c74; add.u32 %blk,%blk,%row;\n" +
  " mov.u32 %ib,%i; and.b32 %ib,%ib,%c255; shr.u32 %ib,%ib,%c5;\n" +
  " mov.u32 %u,%i; and.b32 %u,%u,%c31; mov.u32 %l,%u; shr.u32 %l,%l,%c3; and.b32 %j,%u,%c7;\n" +
  " cvt.u64.u32 %off64,%blk; add.u64 %pa,%pA,%off64; ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " add.u32 %off,%blk,%c2; shl.b32 %u,%ib,%c3; add.u32 %off,%off,%u; shl.b32 %u,%l,%c1; add.u32 %off,%off,%u;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %q32,%q16;\n" +
  " add.u32 %off,%blk,%c66; add.u32 %off,%off,%ib; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %sc,%ub;\n" +
  " and.b32 %u,%sc,%c15; cvt.rn.f32.u32 %sf,%u; add.f32 %sf,%sf,0f3f000000; mul.f32 %db0,%d,%sf; mul.f32 %db0,%db0,0f3e800000;\n" +
  " shr.u32 %u,%sc,%c4; cvt.rn.f32.u32 %sf,%u; add.f32 %sf,%sf,0f3f000000; mul.f32 %db1,%d,%sf; mul.f32 %db1,%db1,0f3e800000;\n" +
  " setp.ge.u32 %p,%l,%c2; selp.f32 %db,%db1,%db0,%p;\n" +
  " and.b32 %gidx,%q32,%c511;\n" +
  " shr.u32 %u,%q32,%c9; add.u32 %u,%u,%c16384; cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %signs,%ub;\n" +
  " shl.b32 %u,%gidx,%c3; add.u32 %u,%u,%j; add.u32 %u,%u,%c18560;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.s8 %gb,[%pa]; cvt.rn.f32.s8 %gf,%gb;\n" +
  " shl.b32 %mask,%c1,%j; and.b32 %u,%signs,%mask; setp.ne.u32 %p,%u,0; selp.f32 %sg,0fbf800000,0f3f800000,%p;\n" +
  " mul.f32 %a,%db,%gf; mul.f32 %a,%a,%sg;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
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

///| IQ1_M fused GEMV kernel: y[m] = sum_k dequant_iq1m(A[m,k]) * x[k].
///| Block = 56 bytes: qs[32]@0, qh[16]@32, sc[4] u16@48. Element i:
///|   ib=(i&255)>>5, l=(i&31)>>3, j=i&7;
///|   su16 = (sc0>>12)|((sc1>>8)&0xf0)|((sc2>>4)&0xf00)|(sc3&0xf000);
///|   d = fp16(su16);
///|   idx = qs[ib*4+l] | ((qhbyte << ((l&1)?4:8)) & 0x700);
///|   dl = (l<2) ? d*(2*((sc[ib/2]>>(6*(ib&1)))&7)+1)
///|               : d*(2*((sc[ib/2]>>(6*(ib&1)+3))&7)+1);
///|   delta = (qhbyte & ((l&1)?0x80:0x08)) ? -0.125 : 0.125;
///|   value = dl * (iq1s_grid[idx*8+j] + delta).
///| p_tab starts at iq1s_grid (+0).
pub const PTX_GEMV_IQ1M : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_iq1m(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k,.param .u64 p_tab){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%ib,%l,%j,%u,%idx,%su,%s0,%s1,%s2,%s3,%scv,%sh,%qb,%qhb,%mask;\n" +
  " .reg .u32 %c1,%c2,%c3,%c4,%c5,%c6,%c7,%c8,%c12,%c31,%c32,%c48,%c56,%c255,%c128,%c240,%c3840,%c61440,%c1792;\n" +
  " .reg .u16 %q16,%h16;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %gb;\n" +
  " .reg .u64 %pA,%px,%py,%pTA,%pa,%pb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%dl1,%dl2,%dl,%dlf,%delta,%gf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c3,3; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c12,12; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c48,48; mov.u32 %c56,56; mov.u32 %c255,255; mov.u32 %c128,128; mov.u32 %c240,240; mov.u32 %c3840,3840; mov.u32 %c61440,61440; mov.u32 %c1792,1792;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k]; ld.param.u64 %pTA,[p_tab];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c56;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c56; add.u32 %blk,%blk,%row;\n" +
  " mov.u32 %ib,%i; and.b32 %ib,%ib,%c255; shr.u32 %ib,%ib,%c5;\n" +
  " mov.u32 %u,%i; and.b32 %u,%u,%c31; mov.u32 %l,%u; shr.u32 %l,%l,%c3; and.b32 %j,%u,%c7;\n" +
  " add.u32 %off,%blk,%c48; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %s0,%q16;\n" +
  " add.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %s1,%q16;\n" +
  " add.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %s2,%q16;\n" +
  " add.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %s3,%q16;\n" +
  " shr.u32 %su,%s0,%c12;\n" +
  " shr.u32 %u,%s1,%c8; and.b32 %u,%u,%c240; or.b32 %su,%su,%u;\n" +
  " shr.u32 %u,%s2,%c4; and.b32 %u,%u,%c3840; or.b32 %su,%su,%u;\n" +
  " and.b32 %u,%s3,%c61440; or.b32 %su,%su,%u;\n" +
  " cvt.u16.u32 %h16,%su; mov.b16 %b16,%h16; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " shr.u32 %u,%ib,%c1; shl.b32 %u,%u,%c1; add.u32 %off,%blk,%c48; add.u32 %off,%off,%u;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u16 %q16,[%pa]; cvt.u32.u16 %scv,%q16;\n" +
  " and.b32 %u,%ib,%c1; mul.lo.u32 %sh,%u,%c6;\n" +
  " shr.u32 %u,%scv,%sh; and.b32 %u,%u,%c7; shl.b32 %u,%u,%c1; add.u32 %u,%u,%c1;\n" +
  " cvt.rn.f32.u32 %dlf,%u; mul.f32 %dl1,%d,%dlf;\n" +
  " add.u32 %u,%sh,%c3; shr.u32 %u,%scv,%u; and.b32 %u,%u,%c7; shl.b32 %u,%u,%c1; add.u32 %u,%u,%c1;\n" +
  " cvt.rn.f32.u32 %dlf,%u; mul.f32 %dl2,%d,%dlf;\n" +
  " setp.lt.u32 %p,%l,%c2; selp.f32 %dl,%dl1,%dl2,%p;\n" +
  " shl.b32 %off,%ib,%c2; add.u32 %off,%off,%blk; add.u32 %off,%off,%l;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qb,%ub;\n" +
  " shl.b32 %off,%ib,%c1; add.u32 %off,%off,%blk; add.u32 %off,%off,%c32; shr.u32 %u,%l,%c1; add.u32 %off,%off,%u;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qhb,%ub;\n" +
  " and.b32 %u,%l,%c1; setp.ne.u32 %p,%u,0; selp.u32 %sh,%c4,%c8,%p;\n" +
  " shl.b32 %u,%qhb,%sh; and.b32 %u,%u,%c1792; or.b32 %idx,%qb,%u;\n" +
  " selp.u32 %mask,%c128,%c8,%p; and.b32 %u,%qhb,%mask; setp.ne.u32 %p,%u,0; selp.f32 %delta,0fbe000000,0f3e000000,%p;\n" +
  " shl.b32 %u,%idx,%c3; add.u32 %u,%u,%j;\n" +
  " cvt.u64.u32 %off64,%u; add.u64 %pa,%pTA,%off64; ld.global.s8 %gb,[%pa]; cvt.rn.f32.s8 %gf,%gb;\n" +
  " add.f32 %tf,%gf,%delta; mul.f32 %a,%dl,%tf;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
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
