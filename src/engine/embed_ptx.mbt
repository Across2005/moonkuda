///| Device-side embedding lookup (P1-7 step 1).
///|
///| token_embd.weight is Q8_0 with ggml layout [K=dim, M=vocab] (ne0 = dim
///| fastest varying), so the embedding of token t is one contiguous
///| 1088-byte row (32 blocks of 34 bytes: f16 scale + 32 int8).
///| This kernel dequantizes that row into F32 on the device so the
///| generation loop never has to bring the embedding back to the host.
///| Addressing discipline (P1-5 lesson): every address is
///| param_base + a single u32 byte offset recomputed per access.

pub const PTX_EMBED_Q8_0_ROW : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry embed_q8_0_row(.param .u64 p_emb,.param .u64 p_out,.param .u32 p_row){\n" +
  " .reg .pred %p; .reg .u32 %b,%i,%off,%so,%co,%row; " +
  " .reg .u64 %pe,%po,%ro,%pa; " +
  " .reg .f16 %d16; .reg .b16 %b16; .reg .s8 %sb; .reg .f32 %d,%a;\n" +
  " ld.param.u64 %pe,[p_emb]; ld.param.u64 %po,[p_out]; ld.param.u32 %row,[p_row];\n" +
  " mov.u32 %b,%tid.x; setp.ge.u32 %p,%b,32; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%b,34; add.u32 %off,%off,%row; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pe,%ro; ld.global.b16 %b16,[%pa]; mov.b16 %d16,%b16; cvt.f32.f16 %d,%d16;\n" +
  " mov.u32 %i,0;\n" +
  "L: setp.ge.u32 %p,%i,32; @%p bra EL;\n" +
  " mul.lo.u32 %co,%b,34; add.u32 %co,%co,%row; add.u32 %co,%co,%i; add.u32 %co,%co,2;\n" +
  " cvt.u64.u32 %ro,%co; add.u64 %pa,%pe,%ro; ld.global.s8 %sb,[%pa];\n" +
  " cvt.rn.f32.s8 %a,%sb; mul.f32 %a,%a,%d;\n" +
  " mul.lo.u32 %so,%b,32; add.u32 %so,%so,%i; mul.lo.u32 %so,%so,4; cvt.u64.u32 %ro,%so;\n" +
  " add.u64 %pa,%po,%ro; st.global.f32 [%pa],%a;\n" +
  " add.u32 %i,%i,1; bra L;\n" +
  "EL: ret;\n" +
  "DONE: ret;\n}"
