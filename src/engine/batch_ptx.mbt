///| Batched Q8_0 GEMV kernel (P1-8 step 1).
///|
///| Y[m][n] = sum_k dequant(A[m,k]) * X[n][k], with A in ggml layout
///| [K, M] (K fastest), X row-major over the token dimension n and Y
///| row-major over the output row m (the N tokens of one output row are
///| contiguous).
///| grid.x is the output row m and grid.y the token n, so the N tokens
///| of one prefill share the same weight row and the weight bytes are
///| fetched once (the L2 cache serves the other N-1 blocks).
///| Addressing discipline (P1-5 lesson): param base + u32 byte offset
///| recomputed per access; no cached u64 base registers.

pub const PTX_GEMV_Q8_0_BATCH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry gemv_q8_0_batch(.param .u64 p_A,.param .u64 p_X,.param .u64 p_Y,.param .u32 p_k,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %k,%i,%lane,%bid,%row,%nb,%blk,%off,%c5,%c32,%c34,%c2,%nid,%nrow;\n" +
  " .reg .u32 %c1,%c2b,%c4;\n" +
  " .reg .f16 %d16;\n" +
  " .reg .b16 %b16;\n" +
  " .reg .s8 %sb;\n" +
  " .reg .u64 %pA,%pX,%pY,%pa,%pb,%off64; .reg .f32 %a,%x,%sum,%tf,%d;\n" +
  " mov.u32 %c1,1; mov.u32 %c2b,2; mov.u32 %c4,4; mov.u32 %c5,5; mov.u32 %c32,32; mov.u32 %c34,34;\n" +
  " ld.param.u64 %pA,[p_A]; ld.param.u64 %pX,[p_X]; ld.param.u64 %pY,[p_Y]; ld.param.u32 %k,[p_k]; ld.param.u32 %nid,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %bid,%ctaid.x; mov.u32 %nrow,%ctaid.y;\n" +
  " mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %nb,%k; shr.u32 %nb,%nb,%c5;\n" +
  " mul.lo.u32 %row,%bid,%nb; mul.lo.u32 %row,%row,%c34;\n" +
  " mov.u32 %i,%lane;\n" +
  "DOT: setp.ge.u32 %p,%i,%k; @%p bra ENDDOT;\n" +
  " mov.u32 %blk,%i; shr.u32 %blk,%blk,%c5; mul.lo.u32 %blk,%blk,%c34;\n" +
  " add.u32 %blk,%blk,%row; cvt.u64.u32 %off64,%blk; add.u64 %pa,%pA,%off64;\n" +
  " ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %off,%i; rem.u32 %off,%off,%c32; add.u32 %off,%off,%c2b;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pb,%pa,%off64; ld.global.s8 %sb,[%pb];\n" +
  " cvt.rn.f32.s8 %a,%sb; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %off,%nrow,%k; add.u32 %off,%off,%i; mul.lo.u32 %off,%off,%c4;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pb,%pX,%off64; ld.global.f32 %x,[%pb];\n" +
  " fma.rn.f32 %sum,%a,%x,%sum; add.u32 %i,%i,%c32; bra DOT;\n" +
  "ENDDOT:\n" +
  " shfl.sync.down.b32 %tf,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.down.b32 %tf,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%tf;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " setp.ne.u32 %p,%lane,0; @%p bra ENDWR;\n" +
  " mul.lo.u32 %off,%bid,%nid; add.u32 %off,%off,%nrow; mul.lo.u32 %off,%off,%c4;\n" +
  " cvt.u64.u32 %off64,%off; add.u64 %pb,%pY,%off64; st.global.f32 [%pb],%sum;\n" +
  "ENDWR: ret;\n" +
  "}\n"

///| Launch a kernel with a two-dimensional grid (grid.x = rows, grid.y = tokens).
pub fn launch2(kh : KernelHandle, params : FixedArray[UInt64], gx : UInt,
                gy : UInt, block : UInt, stream : UInt64)
                -> Result[Unit, TransportError] {
  let rc = @ffi.moonku_cu_launch(kh.func, gx, gy, 1U, block, 1U, 1U, 0U,
                                  stream, params, params.length())
  if rc != 0 { return Err(Unsupported("kernel launch failed rc=" + rc.to_string())) }
  Ok(())
}

///| Load the batched Q8_0 GEMV kernel.
pub fn load_fused_q8_batch() -> Result[KernelHandle, TransportError] {
  load_kernel(PTX_GEMV_Q8_0_BATCH, "gemv_q8_0_batch")
}
