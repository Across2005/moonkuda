///| NeoX rotary over the first 2*half dims of each head, using a
///| per-position cos/sin table (row pos, entry p = the angle for pair p).
///| One block per head, head_dim threads: lane < half rotates the pair
///| (lane, lane+half); lane in [2*half, head_dim) copies the untouched
///| dims (without this copy the rope output kept zeros there). All
///| addresses are precomputed registers (no [reg+reg] addressing).
pub const PTX_ROPE_HEADS : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry rope_heads(.param .u64 p_x,.param .u64 p_y," +
  ".param .u64 p_cos,.param .u64 p_sin,.param .u32 p_pos," +
  ".param .u32 p_hd,.param .u32 p_half){\n" +
  " .reg .pred %p,%p2; .reg .u32 %h,%hd,%half,%pos,%i0,%i1,%tab,%lane,%t; " +
  ".reg .u64 %px,%py,%pc,%ps,%ax0,%ax1,%ac,%px0,%px1,%py0,%py1; " +
  ".reg .f32 %x0,%x1,%c,%s,%y0,%y1;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u64 %pc,[p_cos];\n" +
  " ld.param.u64 %ps,[p_sin]; ld.param.u32 %pos,[p_pos]; ld.param.u32 %hd,[p_hd];\n" +
  " ld.param.u32 %half,[p_half];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %lane,%tid.x;\n" +
  " setp.ge.u32 %p2,%lane,%hd; @%p2 bra DONE;\n" +
  " mul.lo.u32 %i0,%h,%hd; add.u32 %i0,%i0,%lane;\n" +
  " mul.lo.u32 %t,%i0,4; cvt.u64.u32 %ax0,%t;\n" +
  " setp.lt.u32 %p,%lane,%half; @%p bra ROT;\n" +
  " add.u64 %px0,%px,%ax0; ld.global.f32 %x0,[%px0];\n" +
  " add.u64 %py0,%py,%ax0; st.global.f32 [%py0],%x0;\n" +
  " bra DONE;\n" +
  "ROT:\n" +
  " add.u32 %i1,%i0,%half; mul.lo.u32 %t,%i1,4; cvt.u64.u32 %ax1,%t;\n" +
  " mul.lo.u32 %tab,%pos,%half; add.u32 %tab,%tab,%lane; mul.lo.u32 %t,%tab,4; cvt.u64.u32 %ac,%t;\n" +
  " add.u64 %px0,%px,%ax0; add.u64 %px1,%px,%ax1;\n" +
  " add.u64 %py0,%py,%ax0; add.u64 %py1,%py,%ax1;\n" +
  " add.u64 %pc,%pc,%ac; add.u64 %ps,%ps,%ac;\n" +
  " ld.global.f32 %x0,[%px0]; ld.global.f32 %x1,[%px1];\n" +
  " ld.global.f32 %c,[%pc]; ld.global.f32 %s,[%ps];\n" +
  " mul.f32 %y0,%x0,%c; mul.f32 %y1,%x1,%s; sub.f32 %y0,%y0,%y1;\n" +
  " mul.f32 %y1,%x1,%c; fma.rn.f32 %y1,%x0,%s,%y1;\n" +
  " add.u64 %py0,%py,%ax0; add.u64 %py1,%py,%ax1;\n" +
  " st.global.f32 [%py0],%y0; st.global.f32 [%py1],%y1;\n" +
  "DONE: ret;\n}"