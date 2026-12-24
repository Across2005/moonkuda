///| Q4_K device dequantization kernel: writes F32 values of a quantized
///| weight matrix into an F32 buffer, one thread per element.
///| grid.x = M rows, blockDim = 256 (one thread per element of a 256-value
///| block). Per ggml dequantize_row_q4_K: q byte = 16 + grp*32 + l,
///| nibble = low if half == 0 else high, scale pair j = (e & 255) >> 5,
///| value = (d * s) * q - (dmin * m).
pub const PTX_DEQUANT_Q4K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry dequant_q4k(.param .u64 p_A,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%e,%tid,%bid,%blk,%row,%nb,%off,%grp,%l,%half,%j,%qoff,%scoff,%scoff2,%scoff3,%q,%s,%m,%u,%w;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16,%dm16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .u64 %pA,%py,%pa,%pb,%off64; .reg .f32 %a,%d,%sf,%qm,%dm,%mf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %tid,%laneid; mov.u32 %w,%warpid; mul.lo.u32 %w,%w,%c32; add.u32 %tid,%tid,%w;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c144;\n" +
  " mov.u32 %e,%tid;\n" +
  "LOOP: setp.ge.u32 %p,%e,%k; @%p bra DONE;\n" +
  " mov.u32 %blk,%e; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c144;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %off64,%blk; add.u64 %pb,%pA,%off64;\n" +
  " mov.u32 %off,%e; rem.u32 %off,%off,%c256;\n" +
  " mov.u32 %grp,%off; shr.u32 %grp,%grp,%c6;\n" +
  " mov.u32 %l,%off; rem.u32 %l,%l,%c32;\n" +
  " mov.u32 %half,%off; shr.u32 %half,%half,%c5; rem.u32 %half,%half,%c2;\n" +
  " mov.u32 %j,%off; shr.u32 %j,%j,%c5;\n" +
  " mov.u32 %qoff,%l; mul.lo.u32 %u,%grp,%c32; add.u32 %qoff,%qoff,%u; add.u32 %qoff,%qoff,%c16;\n" +
  " cvt.u64.u32 %off64,%qoff; add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " setp.ne.u32 %p,%half,0; @%p bra QHI; rem.u32 %q,%u,%c16; bra QNIB;\n" +
  "QHI: shr.u32 %q,%u,%c4; rem.u32 %q,%q,%c16;\n" +
  "QNIB: mov.u32 %scoff,%j; add.u32 %scoff,%scoff,%c4;\n" +
  " setp.ge.u32 %p,%j,%c4; @%p bra QHI2;\n" +
  " cvt.u64.u32 %off64,%scoff; add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %s,%ub;\n" +
  " rem.u32 %s,%s,%c64;\n" +
  " mov.u32 %scoff2,%j; add.u32 %scoff2,%scoff2,%c4; cvt.u64.u32 %off64,%scoff2;\n" +
  " add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub; rem.u32 %m,%m,%c64; bra QSC;\n" +
  "QHI2: mov.u32 %scoff2,%j; add.u32 %scoff2,%scoff2,%c4; cvt.u64.u32 %off64,%scoff2;\n" +
  " add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %m,%ub;\n" +
  " shr.u32 %m,%m,%c4;\n" +
  " mov.u32 %scoff3,%j; cvt.u64.u32 %off64,%scoff3; add.u64 %pa,%pb,%off64;\n" +
  " ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub; shr.u32 %u,%u,%c6; mul.lo.u32 %u,%u,%c16;\n" +
  " add.u32 %m,%m,%u;\n" +
  "QSC: mov.u32 %off,%blk; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off,%blk; add.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %dm16,%b16; cvt.f32.f16 %dm,%dm16;\n" +
  " cvt.rn.f32.u32 %sf,%s; cvt.rn.f32.u32 %mf,%m; cvt.rn.f32.u32 %qm,%q;\n" +
  " mul.f32 %d,%d,%sf; mul.f32 %dm,%dm,%mf;\n" +
  " mul.f32 %a,%d,%qm; sub.f32 %a,%a,%dm;\n" +
  " mul.lo.u32 %off,%bid,%k; add.u32 %off,%off,%e; mul.lo.u32 %off,%off,%c4;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%py,%off64;\n" +
  " st.global.f32 [%pa],%a;\n" +
  " add.u32 %e,%e,%c256; bra LOOP;\n" +
  "DONE: bra END;\n" +
  "END: ret;\n" +
  "}\n"
