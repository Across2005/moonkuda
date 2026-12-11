///| Q6_K fused GEMV kernel: y[m] = sum_k dequant_q6k(A[m,k]) * x[k].
///| Block = 210 bytes: ql[128] qh[64] scales[16] d(fp16)@208, 256 values.
///| Block index = i >> 8; inside a block t = (i & 255) >> 5, grp = t & 3,
///| sub = t >> 2, lane = i & 31.
///| Per ggml dequantize_row_q6_K:
///|   ql byte  = 64*sub + lane + 32*(grp & 1)  (low nibble if grp < 2 else high)
///|   qh byte  = 128 + 32*sub + lane, 2 bits at shift 2*grp
///|   scale    = 192 + 8*sub + (lane >> 4) + 2*grp  (int8)
///|   value    = (d * scale) * (q - 32)
///| The fp16 scale is loaded as .b16 and converted with cvt.f32.f16.
pub const PTX_GEMV_Q6K : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q6k(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%nb,%blk,%t,%grp,%sub,%u,%h,%q,%nib;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .u8 %ub;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%pd,%off64; .reg .f32 %a,%x,%sum,%tf,%qf,%c32f,%d,%sf,%qm;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.f32 %c32f,0f42000000; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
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
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %off64,%off; add.u64 %pa,%py,%off64;\n" +
  " st.global.f32 [%pa],%sum;\n" +
  "ENDWR: ret;\n" +
  "}\n"
