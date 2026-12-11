///| F32 gemv, copied from src/kernels.mbt (the main package cannot be imported
///| by the engine package). One warp per output row, grid.x = M, blockDim = 32.
///| Used by the F32-intermediate path: device dequant -> F32 buffer -> this.
pub const PTX_GEMV_F32 : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry gemv_f32(.param .u64 p_A,.param .u64 p_x," +
  ".param .u64 p_y,.param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%off,%row,%tidx; " +
  ".reg .u64 %pA,%px,%py,%ro,%pa,%rb,%rowoff; " +
  ".reg .f32 %a,%x,%sum,%tf;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %px,[p_x]; " +
  "ld.param.u64 %py,[p_y]; ld.param.u32 %k,[p_k];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mul.lo.u32 %row,%bid,%k;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u32 %tidx,%row,%i; mul.lo.u32 %off,%tidx,4; cvt.u64.u32 %rowoff,%off;\n" +
  " add.u64 %pa,%pA,%rowoff; ld.global.f32 %a,[%pa];\n" +
  " add.u64 %rb,%px,%ro; ld.global.f32 %x,[%rb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,32; bra DOT;\n" +
  "ENDDOT:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%sum;\n" +
  "ENDWR: ret;\n}\n"
