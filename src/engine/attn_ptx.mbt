///| Device-side attention kernels (Q0-1).
///|
///| Implements the qwen35 gated-attention semantics established from the
///| fork (docs/evidence/p1-3-followup-2026-12-12.log): the query projection
///| outputs 2*head_dim per head laid out as [q_h | gate_h]; the sigmoid gate
///| multiplies the attention output before the output projection; Q/K get a
///| per-head RMS norm before a NeoX rotary over the first n_rot dims (the
///| text case of the sectioned rope equals standard NeoX, pinned by host
///| tests, so the device uses a per-position cos/sin table).
///|
///| Everything stays on the device: weights are raw quantized bytes already
///| resident (fused GEMV dequantizes on the fly), and the KV cache is device
///| memory with K stored [kh][t][d] and V stored [kh][d][t] (transposed so
///| the weighted sum is a row-major GEMV).
///|
///| PTX subset constraints honored throughout: shifts take register operands
///| that are log2 of the divisor, masks use rem.u32, byte access goes
///| through f32 element offsets, and every kernel bounds-checks its index.

///| Elementwise sigmoid: y = x / (1 + exp(-x)).
pub const PTX_SIGMOID : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry sigmoid_k(.param .u64 p_x,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%off,%bid,%nt; " +
  ".reg .u64 %px,%py,%ro; .reg .f32 %x,%e,%d,%s,%r;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %px,%px,%ro; add.u64 %py,%py,%ro;\n" +
  " ld.global.f32 %x,[%px];\n" +
  " neg.f32 %e,%x; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %s,%d;\n" +
  " st.global.f32 [%py],%s;\n" +
  "DONE: ret;\n}"

///| RMS norm, one warp per row (grid = rows):
///| y[r][i] = x[r][i] * w[i] * rsqrt(mean(x[r][:]^2) + eps).
pub const PTX_RMSNORM_ROWS : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry rmsnorm_rows(.param .u64 p_x,.param .u64 p_w," +
  ".param .u64 p_y,.param .u32 p_n,.param .f32 p_eps){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%row,%lane,%off,%base; " +
  ".reg .u64 %px,%pw,%py,%ro,%pa; " +
  ".reg .f32 %x,%sq,%sum,%t,%scale,%w,%v,%mean;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pw,[p_w]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n]; ld.param.f32 %scale,[p_eps];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %row,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mul.lo.u32 %base,%row,%n; mov.u32 %i,%lane;\n" +
  "SUM: setp.ge.u32 %p,%i,%n; @%p bra ENDSUM;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; mul.f32 %sq,%x,%x;\n" +
  " add.f32 %sum,%sum,%sq; add.u32 %i,%i,32; bra SUM;\n" +
  "ENDSUM:\n" +
  " shfl.sync.down.b32 %t,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " cvt.rn.f32.u32 %mean,%n; div.rn.f32 %mean,%sum,%mean;\n" +
  " add.f32 %mean,%mean,%scale; rsqrt.approx.f32 %mean,%mean;\n" +
  " mov.u32 %i,%lane;\n" +
  "WR: setp.ge.u32 %p,%i,%n; @%p bra ENDWR;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pw,%ro; ld.global.f32 %w,[%pa];\n" +
  " mul.f32 %v,%x,%w; mul.f32 %v,%v,%mean;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}"

///| Softmax, one warp per row (grid = rows), numerically stable.
pub const PTX_SOFTMAX_ROWS : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry softmax_rows(.param .u64 p_x,.param .u64 p_y," +
  ".param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%row,%lane,%off,%base; " +
  ".reg .u64 %px,%py,%ro,%pa; " +
  ".reg .f32 %x,%mx,%t,%e,%sum,%v;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %row,%ctaid.x;\n" +
  " mul.lo.u32 %base,%row,%n; mov.f32 %mx,0fFF7FFFFF; mov.u32 %i,%lane;\n" +
  "MAX: setp.ge.u32 %p,%i,%n; @%p bra ENDMAX;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; max.f32 %mx,%mx,%x;\n" +
  " add.u32 %i,%i,32; bra MAX;\n" +
  "ENDMAX:\n" +
  " shfl.sync.down.b32 %t,%mx,16,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,8,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,4,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,2,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,1,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.idx.b32 %mx,%mx,0,31,0xffffffff;\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %i,%lane;\n" +
  "SUME: setp.ge.u32 %p,%i,%n; @%p bra ENDSUME;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; sub.f32 %e,%x,%mx;\n" +
  " mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e; add.f32 %sum,%sum,%e;\n" +
  " add.u32 %i,%i,32; bra SUME;\n" +
  "ENDSUME:\n" +
  " shfl.sync.down.b32 %t,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " rcp.approx.f32 %sum,%sum; mov.u32 %i,%lane;\n" +
  "WR: setp.ge.u32 %p,%i,%n; @%p bra ENDWR;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; sub.f32 %e,%x,%mx;\n" +
  " mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e; mul.f32 %v,%e,%sum;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}"

