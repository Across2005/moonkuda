///| Q5_K fused GEMV kernel: y[m] = sum_k dequant_q5k(A[m,k]) * x[k].
///| Block = 176 bytes: d(fp16)@0 dmin(fp16)@2 scales[12]@4 qh[32]@16
///| qs[128]@48, 256 values. Element index i:
///|   block = i >> 8, t = (i & 255) >> 5, group = t >> 1, half = t & 1,
///|   l = i & 31.
///|   qs byte = block_base + 48 + group*32 + l (low nibble if half==0 else high)
///|   qh byte = block_base + 16 + l; 5th bit = (qh >> t) & 1
///|   q = nibble + 16 * qhbit
///|   (scale,min) from get_scale_min_k4(t) (same packing as Q4_K)
///|   value = (d*scale)*q - (dmin*min).
///| One warp per output row; grid.x = M, blockDim = 32.
pub const PTX_GEMV_Q5K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q5k(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%u,%j,%qoff,%hoff,%s,%m,%q,%uby,%qhb,%off2,%off3,%off4,%off5,%off6,%off7;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c31,%c32,%c48,%c63,%c64,%c176,%c255,%c256;\n" +
  " .reg .f16 %d16,%dm16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%sb,%off64; .reg .f32 %a,%x,%sum,%tf,%d,%dm,%sf,%mf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c48,48; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c176,176; mov.u32 %c255,255; mov.u32 %c256,256;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c176;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c176; add.u32 %blk,%blk,%row;\n" +
  " add.u32 %off,%blk,%c4; cvt.u64.u32 %off64,%off; add.u64 %sb,%pA,%off64;\n" +
  " mov.u32 %t,%i; and.b32 %t,%t,%c255; shr.u32 %t,%t,%c5;\n" +
  " mov.u32 %qoff,%i; and.b32 %qoff,%qoff,%c31;\n" +
  " mov.u32 %u,%t; shr.u32 %u,%u,%c1; mul.lo.u32 %u,%u,%c32; add.u32 %qoff,%qoff,%u; add.u32 %qoff,%qoff,%c48;\n" +
  " add.u32 %qoff,%qoff,%blk; cvt.u64.u32 %off64,%qoff; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %uby,%ub;\n" +
  " and.b32 %u,%t,%c1; setp.ne.u32 %p,%u,0; @%p bra QLOW;\n" +
  " and.b32 %q,%uby,%c15; bra QNIB;\n" +
  "QLOW: shr.u32 %q,%uby,%c4; and.b32 %q,%q,%c15;\n" +
  "QNIB: mov.u32 %hoff,%i; and.b32 %hoff,%hoff,%c31; add.u32 %hoff,%hoff,%c16; add.u32 %hoff,%hoff,%blk;\n" +
  " cvt.u64.u32 %off64,%hoff; add.u64 %pa,%pA,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %qhb,%ub;\n" +
  " shr.u32 %u,%qhb,%t; and.b32 %u,%u,%c1; shl.b32 %u,%u,%c4; add.u32 %q,%q,%u;\n" +
  " mov.u32 %j,%t;\n" +
  " mov.u32 %off,%j; cvt.u64.u32 %off64,%off; add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub;\n" +
  " mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub;\n" +
  " setp.ge.u32 %p,%j,%c4; @%p bra QHI2;\n" +
  " and.b32 %s,%s,%c63; and.b32 %m,%m,%c63; bra QSC;\n" +
  "QHI2: mov.u32 %off2,%j; add.u32 %off2,%off2,%c4; cvt.u64.u32 %off64,%off2;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub; and.b32 %s,%s,%c15;\n" +
  " mov.u32 %off3,%j; sub.u32 %off3,%off3,%c4; cvt.u64.u32 %off64,%off3;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; shl.b32 %u,%u,%c4; add.u32 %s,%s,%u;\n" +
  " mov.u32 %off4,%j; add.u32 %off4,%off4,%c4; cvt.u64.u32 %off64,%off4;\n" +
  " add.u64 %pa,%sb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub; shr.u32 %m,%m,%c4;\n" +
  " mov.u32 %off5,%j; cvt.u64.u32 %off64,%off5; add.u64 %pa,%sb,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " shr.u32 %u,%u,%c6; shl.b32 %u,%u,%c4; add.u32 %m,%m,%u;\n" +
  "QSC: cvt.u64.u32 %off64,%blk; add.u64 %pa,%pA,%off64;\n" +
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
