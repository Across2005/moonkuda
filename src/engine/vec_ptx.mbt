///| Vector op PTX (copies of the main-package kernels: the engine package
///| cannot import the main package).
pub const PTX_VEC_ADD : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_add(.param .u64 p_a,.param .u64 p_b,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt; " +
  ".reg .u64 %pa,%pb,%py,%ro; .reg .f32 %a,%b,%r;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %pb,[p_b]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pa,%ro; add.u64 %pb,%pb,%ro; add.u64 %py,%py,%ro;\n" +
  " ld.global.f32 %a,[%pa]; ld.global.f32 %b,[%pb]; add.f32 %r,%a,%b;\n" +
  " st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}"

pub const PTX_VEC_MUL : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_mul(.param .u64 p_a,.param .u64 p_b,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt; " +
  ".reg .u64 %pa,%pb,%py,%ro; .reg .f32 %a,%b,%r;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %pb,[p_b]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pa,%ro; add.u64 %pb,%pb,%ro; add.u64 %py,%py,%ro;\n" +
  " ld.global.f32 %a,[%pa]; ld.global.f32 %b,[%pb]; mul.f32 %r,%a,%b;\n" +
  " st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}"

pub const PTX_VEC_SCALE : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_scale(.param .u64 p_a,.param .u64 p_y,.param .u32 p_n,.param .f32 p_alpha){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt; " +
  ".reg .u64 %pa,%py,%ro; .reg .f32 %a,%al,%r;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " ld.param.f32 %al,[p_alpha];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pa,%ro; add.u64 %py,%py,%ro;\n" +
  " ld.global.f32 %a,[%pa]; mul.f32 %r,%a,%al;\n" +
  " st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}"