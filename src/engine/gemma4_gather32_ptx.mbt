///| 32-row expert gather / weighted-accumulate kernels (L45 P3).
///|
///| One CTA handles 256 elements of one row (grid = (ceil(dim/256), rows)).
///| Thread 0 selects the row's token index / weight / first-flag from 32
///| scalar params through a uniform branch table and publishes it through
///| shared memory, so all threads avoid a long per-thread select chain.

///| Gather up to 32 token rows into contiguous [rows][dim] scratch.
///| params: p_src, p_dst, p_dim, p_t0..p_t31.
pub fn ptx_gather_rows32() -> String {
  let sb = StringBuilder()
  sb.write_string(".version 8.0\n.target sm_90\n.address_size 64\n")
  sb.write_string(".visible .entry gather_rows32(.param .u64 p_src," +
    ".param .u64 p_dst,.param .u32 p_dim")
  for r in 0..<32 {
    sb.write_string(",.param .u32 p_t" + r.to_string())
  }
  sb.write_string("){\n")
  sb.write_string(
    " .reg .pred %p,%pl;\n" +
    " .reg .u32 %col,%row,%dim,%t,%o1,%o2,%bid,%nt,%lane;\n" +
    " .reg .u64 %psrc,%pdst,%ro,%a;\n" +
    " .reg .f32 %y;\n" +
    " .shared .align 4 .u32 shu[1];\n" +
    " ld.param.u64 %psrc,[p_src]; ld.param.u64 %pdst,[p_dst];\n" +
    " ld.param.u32 %dim,[p_dim];\n" +
    " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %lane,%tid.x;\n" +
    " mad.lo.u32 %col,%bid,%nt,%lane; mov.u32 %row,%ctaid.y;\n")
  sb.write_string(" setp.ne.u32 %p,%lane,0; @%p bra AFTERSEL;\n")
  for r in 0..<32 {
    sb.write_string(" setp.eq.u32 %pl,%row," + r.to_string() +
      "; @%pl bra R" + r.to_string() + ";\n")
  }
  sb.write_string(" bra R31;\n")
  for r in 0..<32 {
    let rs = r.to_string()
    sb.write_string("R" + rs + ": ld.param.u32 %t,[p_t" + rs +
      "]; bra STORET;\n")
  }
  sb.write_string(
    "STORET: mov.u32 %o1,shu; st.shared.u32 [%o1],%t;\n" +
    "AFTERSEL:\n" +
    " bar.sync 0;\n" +
    " mov.u32 %o1,shu; ld.shared.u32 %t,[%o1];\n" +
    " setp.ge.u32 %p,%col,%dim; @%p bra DONE;\n" +
    " mul.lo.u32 %o1,%t,%dim; add.u32 %o1,%o1,%col; mul.lo.u32 %o1,%o1,4;\n" +
    " cvt.u64.u32 %ro,%o1; add.u64 %a,%psrc,%ro; ld.global.f32 %y,[%a];\n" +
    " mul.lo.u32 %o2,%row,%dim; add.u32 %o2,%o2,%col; mul.lo.u32 %o2,%o2,4;\n" +
    " cvt.u64.u32 %ro,%o2; add.u64 %a,%pdst,%ro; st.global.f32 [%a],%y;\n" +
    "DONE: ret;\n}\n")
  sb.to_string()
}

///| Weighted accumulate up to 32 expert output rows into the routed
///| accumulator at selected token rows (first flag => assign, else add).
///| params: p_y, p_acc, p_dim, p_t0..p_t31, p_w0..p_w31, p_f0..p_f31.
pub fn ptx_scatter_acc32() -> String {
  let sb = StringBuilder()
  sb.write_string(".version 8.0\n.target sm_90\n.address_size 64\n")
  sb.write_string(".visible .entry scatter_acc32(.param .u64 p_y," +
    ".param .u64 p_acc,.param .u32 p_dim")
  for r in 0..<32 {
    sb.write_string(",.param .u32 p_t" + r.to_string())
  }
  for r in 0..<32 {
    sb.write_string(",.param .f32 p_w" + r.to_string())
  }
  for r in 0..<32 {
    sb.write_string(",.param .u32 p_f" + r.to_string())
  }
  sb.write_string("){\n")
  sb.write_string(
    " .reg .pred %p,%pl,%pf;\n" +
    " .reg .u32 %col,%row,%dim,%t,%ff,%o1,%o2,%bid,%nt,%lane,%sbase,%sfbase;\n" +
    " .reg .u64 %py,%pacc,%ro,%a;\n" +
    " .reg .f32 %y,%w,%acc,%tmp;\n" +
    " .shared .align 4 .u32 shu[2];\n" +
    " .shared .align 4 .f32 shf[1];\n" +
    " ld.param.u64 %py,[p_y]; ld.param.u64 %pacc,[p_acc];\n" +
    " ld.param.u32 %dim,[p_dim];\n" +
    " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %lane,%tid.x;\n" +
    " mad.lo.u32 %col,%bid,%nt,%lane; mov.u32 %row,%ctaid.y;\n")
  sb.write_string(" setp.ne.u32 %p,%lane,0; @%p bra AFTERSEL;\n")
  for r in 0..<32 {
    sb.write_string(" setp.eq.u32 %pl,%row," + r.to_string() +
      "; @%pl bra R" + r.to_string() + ";\n")
  }
  sb.write_string(" bra R31;\n")
  for r in 0..<32 {
    let rs = r.to_string()
    sb.write_string("R" + rs + ": ld.param.u32 %t,[p_t" + rs +
      "]; ld.param.f32 %w,[p_w" + rs + "]; ld.param.u32 %ff,[p_f" + rs +
      "]; bra STORET;\n")
  }
  sb.write_string(
    "STORET:\n" +
    " mov.u32 %sbase,shu; st.shared.u32 [%sbase],%t;\n" +
    " st.shared.u32 [%sbase+4],%ff;\n" +
    " mov.u32 %sfbase,shf; st.shared.f32 [%sfbase],%w;\n" +
    "AFTERSEL:\n" +
    " bar.sync 0;\n" +
    " mov.u32 %sbase,shu; ld.shared.u32 %t,[%sbase];\n" +
    " ld.shared.u32 %ff,[%sbase+4];\n" +
    " mov.u32 %sfbase,shf; ld.shared.f32 %w,[%sfbase];\n" +
    " setp.ge.u32 %p,%col,%dim; @%p bra DONE;\n" +
    " mul.lo.u32 %o1,%row,%dim; add.u32 %o1,%o1,%col; mul.lo.u32 %o1,%o1,4;\n" +
    " cvt.u64.u32 %ro,%o1; add.u64 %a,%py,%ro; ld.global.f32 %y,[%a];\n" +
    " mul.lo.u32 %o2,%t,%dim; add.u32 %o2,%o2,%col; mul.lo.u32 %o2,%o2,4;\n" +
    " cvt.u64.u32 %ro,%o2; add.u64 %a,%pacc,%ro;\n" +
    " mul.f32 %tmp,%y,%w;\n" +
    " setp.ne.u32 %pf,%ff,0; @%pf bra STOREFIRST;\n" +
    " ld.global.f32 %acc,[%a]; add.f32 %tmp,%acc,%tmp;\n" +
    "STOREFIRST: st.global.f32 [%a],%tmp;\n" +
    "DONE: ret;\n}\n")
  sb.to_string()
}
