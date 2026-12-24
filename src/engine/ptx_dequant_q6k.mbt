///| Q6_K device dequantization kernel: writes the F32 values of a quantized
///| weight matrix into an F32 buffer. One warp per row: grid.x = M rows,
///| blockDim = 32, lane l handles the elements l, l+32, l+64, ... of its row.
///| Per ggml dequantize_row_q6_K: ql byte = 64*sub + l + 32*(grp & 1),
///| qh byte = 128 + 32*sub + l (2 bits at 2*grp), scale byte =
///| 192 + 8*sub + (l >> 4) + 2*grp, value = (d * scale) * (q - 32).
pub const PTX_DEQUANT_Q6K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry dequant_q6k(.param .u64 p_A,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%e,%lane,%bid,%blk,%row,%nb,%off,%sub,%r,%grp,%l,%qoff,%scoff,%nib,%q,%h,%u;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c7,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%py,%pa,%pb,%off64; .reg .f32 %a,%d,%sf,%qm,%dm,%mf,%qf,%c32f;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c7,7; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.f32 %c32f,0f42000000; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c8;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c210;\n" +
  " mov.u32 %i,%lane;\n" +
  "LOOP: setp.ge.u32 %p,%i,%k; @%p bra DONE;\n" +
  " mov.u32 %e,%i;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c8; mul.lo.u32 %blk,%blk,%c210;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %off64,%blk; add.u64 %pb,%pA,%off64;\n" +
  " mov.u32 %off,%e; rem.u32 %off,%off,%c256;\n" +
  " mov.u32 %sub,%off; shr.u32 %sub,%sub,%c7; mul.lo.u32 %sub,%sub,%c128;\n" +
  " mov.u32 %r,%off; sub.u32 %r,%off,%sub;\n" +
  " mov.u32 %grp,%r; shr.u32 %grp,%grp,%c5; mov.u32 %l,%r; rem.u32 %l,%l,%c32;\n" +
  " mov.u32 %qoff,%l; rem.u32 %u,%grp,%c2; mul.lo.u32 %u,%u,%c32; add.u32 %qoff,%qoff,%u;\n" +
  " mov.u32 %u,%sub; mul.lo.u32 %u,%u,%c64; add.u32 %qoff,%qoff,%u;\n" +
  " cvt.u64.u32 %off64,%qoff; add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %u,%ub;\n" +
  " setp.ge.u32 %p,%grp,%c2; @%p bra QHI; rem.u32 %nib,%u,%c16; bra QNIB;\n" +
  "QHI: shr.u32 %nib,%u,%c4; rem.u32 %nib,%nib,%c16;\n" +
  "QNIB: mov.u32 %qoff,%l; mov.u32 %u,%sub; mul.lo.u32 %u,%u,%c32;\n" +
  " add.u32 %qoff,%qoff,%u; add.u32 %qoff,%qoff,%c128;\n" +
  " cvt.u64.u32 %off64,%qoff; add.u64 %pa,%pb,%off64; ld.global.u8 %ub,[%pa]; cvt.u32.u8 %h,%ub;\n" +
  " mov.u32 %u,%grp; mul.lo.u32 %u,%u,%c2; shr.u32 %h,%h,%u; rem.u32 %h,%h,%c4;\n" +
  " mul.lo.u32 %h,%h,%c16; add.u32 %q,%nib,%h;\n" +
  " mov.u32 %scoff,%l; shr.u32 %scoff,%scoff,%c4;\n" +
  " mov.u32 %u,%grp; mul.lo.u32 %u,%u,%c2; add.u32 %scoff,%scoff,%u;\n" +
  " mov.u32 %u,%sub; mul.lo.u32 %u,%u,%c8; add.u32 %scoff,%scoff,%u;\n" +
  " add.u32 %scoff,%scoff,%c192;\n" +
  " cvt.u64.u32 %off64,%scoff; add.u64 %pa,%pb,%off64; ld.global.s8 %sb,[%pa];\n" +
  " mov.u32 %off,%blk; add.u32 %off,%off,%c208; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " cvt.rn.f32.s8 %sf,%sb; mul.f32 %d,%d,%sf;\n" +
  " cvt.rn.f32.u32 %qf,%q; sub.f32 %qm,%qf,%c32f;\n" +
  " mul.f32 %a,%d,%qm;\n" +
  " mul.lo.u32 %off,%bid,%k; add.u32 %off,%off,%e; mul.lo.u32 %off,%off,%c4;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pa,%py,%off64;\n" +
  " st.global.f32 [%pa],%a;\n" +
  " add.u32 %i,%i,%c32; bra LOOP;\n" +
  "DONE: bra END;\n" +
  "END: ret;\n" +
  "}\n"
