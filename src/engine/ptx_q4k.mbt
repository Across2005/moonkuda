///| Q4_K fused GEMV kernel: y[m] = sum_k dequant_q4k(A[m,k]) * x[k].
///| Block = 144 bytes: d(fp16)@0 dmin(fp16)@2 scales[12]@4 qs[128]@16, 256 values.
///| Block index = i >> 8; inside a block t = (i & 255) >> 5, grp = t >> 1,
///| half = t & 1, scale-pair index j = t.
///| Per ggml dequantize_row_q4_K: q byte = 16 + grp*32 + lane, nibble = low
///| if half == 0 else high. The (scale,min) pair comes from get_scale_min_k4(j):
///|   j < 4  -> s = sc[j] & 63,                m = sc[j+4] & 63
///|   j >= 4 -> s = (sc[j+4] & 0xF) | ((sc[j-4] >> 6) << 4),
///|             m = (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
///| value = (d * s) * q - (dmin * m).
pub const PTX_GEMV_Q4K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q4k(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%j,%qoff,%s,%m,%u,%q,%uby,%off2,%off3,%off4,%off5,%off6,%off7;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c7,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16,%dm16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%sb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%dm,%sf,%mf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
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
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub;\n" +
  " setp.ge.u32 %p,%j,%c4; @%p bra QHI2;\n" +
  " rem.u32 %s,%s,%c64; rem.u32 %m,%m,%c64; bra QSC;\n" +
  "QHI2: mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub; rem.u32 %s,%s,%c16;\n" +
  " mov.u32 %off3,%j; sub.u32 %off3,%off3,%c4; cvt.u64.u32 %off64,%off3;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %s,%s,%u;\n" +
  " mov.u32 %off4,%j; add.u32 %off4,%off4,%c4; cvt.u64.u32 %off64,%off4;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub; shr.u32 %m,%m,%c4;\n" +
  " mov.u32 %off5,%j; cvt.u64.u32 %off64,%off5; add.u64 %pa,%sb,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16; add.u32 %m,%m,%u;\n" +
  "QSC: mov.u32 %off6,%blk; cvt.u64.u32 %off64,%off6; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off7,%blk; add.u32 %off7,%off7,%c2; cvt.u64.u32 %off64,%off7; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %dm16,%b16; cvt.f32.f16 %dm,%dm16;\n" +
  " cvt.rn.f32.u32 %sf,%s; cvt.rn.f32.u32 %mf,%m; cvt.rn.f32.u32 %qm,%q;\n" +
  " mul.f32 %d,%d,%sf; mul.f32 %dm,%dm,%mf;\n" +
  " mul.f32 %a,%d,%qm; sub.f32 %a,%a,%dm;\n" +
  " mul.lo.u32 %off,%i,%c4; cvt.u64.u32 %off64,%off; add.u64 %pb,%px,%off64;\n" +
  " ld.global.f32 %x,[%pb];\n" +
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
