///| BF16 fused GEMV kernel: y[m] = sum_k bf16(A[m*K+k]) * x[k].
///| bf16 -> f32 is the u16 bit pattern shifted into the high half of a 32-bit
///| word (there is no bf16 conversion instruction), so the bits travel
///| through a .b32 register.
pub const PTX_GEMV_BF16 : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_bf16(.param .u64 p_A,.param .u64 p_x,.param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%u32;\n" +
  " .reg .u32 %c1,%c2,%c4,%c5,%c6,%c8,%c15,%c16,%c24,%c31,%c32,%c34,%c63,%c64,%c128,%c144,%c192,%c208,%c210,%c255,%c256,%c65536;\n" +
  " .reg .u16 %u16;\n" +
  " .reg .b32 %bits;\n" +
  " .reg .u64 %pA,%px,%py,%pa,%pb,%bb,%off64; .reg .f32 %a,%x,%sum,%tf;\n" +
  " mov.u32 %c1,1; mov.u32 %c2,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c6,6; mov.u32 %c8,8; mov.u32 %c15,15; mov.u32 %c16,16; mov.u32 %c24,24; mov.u32 %c31,31; mov.u32 %c32,32; mov.u32 %c34,34; mov.u32 %c63,63; mov.u32 %c64,64; mov.u32 %c128,128; mov.u32 %c144,144; mov.u32 %c192,192; mov.u32 %c208,208; mov.u32 %c210,210; mov.u32 %c255,255; mov.u32 %c256,256; mov.u32 %c65536,65536;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mul.lo.u32 %row,%bid,%k;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " add.u32 %off,%row,%i; mul.lo.u32 %off,%off,%c2; cvt.u64.u32 %off64,%off;\n" +
  " add.u64 %pa,%pA,%off64; ld.global.u16 %u16,[%pa];\n" +
  " cvt.u32.u16 %u32,%u16; mul.lo.u32 %u32,%u32,%c65536; mov.b32 %bits,%u32; mov.b32 %a,%bits;\n" +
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
