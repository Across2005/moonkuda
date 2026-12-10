///| MoonKUDA kernel catalog: PTX sources (GPU) + scalar twins (CPU sim).
///| All PTX uses the portable 8.0 / sm_90 subset, JIT-compatible with sm_120
///| (verified in docs/evidence/moonkuda/ptx-jit-probe.md). EwokOS KUDA's
///| sm_87-specific kernels (IMMA/nvkuda::wmma) are intentionally not reused.

///| vec_add: c[i] = a[i] + b[i]
pub const PTX_VEC_ADD : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_add(" +
  ".param .u64 p_a,.param .u64 p_b,.param .u64 p_c,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%off,%n,%bid,%nt; " +
  ".reg .u64 %pa,%pb,%pc,%roff; .reg .f32 %a,%b,%s;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %pb,[p_b]; ld.param.u64 %pc,[p_c];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %roff,%off;\n" +
  " add.u64 %pa,%pa,%roff; add.u64 %pb,%pb,%roff; add.u64 %pc,%pc,%roff;\n" +
  " ld.global.f32 %a,[%pa]; ld.global.f32 %b,[%pb]; " +
  "add.f32 %s,%a,%b; st.global.f32 [%pc],%s;\n" +
  "DONE: ret;\n}\n"

///| vec_mul: c[i] = a[i] * b[i]
pub const PTX_VEC_MUL : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_mul(" +
  ".param .u64 p_a,.param .u64 p_b,.param .u64 p_c,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%off,%n,%bid,%nt; " +
  ".reg .u64 %pa,%pb,%pc,%roff; .reg .f32 %a,%b,%r;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %pb,[p_b]; ld.param.u64 %pc,[p_c];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %roff,%off;\n" +
  " add.u64 %pa,%pa,%roff; add.u64 %pb,%pb,%roff; add.u64 %pc,%pc,%roff;\n" +
  " ld.global.f32 %a,[%pa]; ld.global.f32 %b,[%pb]; " +
  "mul.f32 %r,%a,%b; st.global.f32 [%pc],%r;\n" +
  "DONE: ret;\n}\n"

///| vec_scale: y[i] = x[i] * alpha (scalar param as f32 bits in u64)
pub const PTX_VEC_SCALE : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry vec_scale(" +
  ".param .u64 p_x,.param .u64 p_y,.param .u32 p_n,.param .f32 p_alpha){\n" +
  " .reg .pred %p; .reg .u32 %i,%off,%n,%bid,%nt; " +
  ".reg .u64 %px,%py,%roff; .reg .f32 %x,%a,%r;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n]; ld.param.f32 %a,[p_alpha];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %roff,%off;\n" +
  " add.u64 %px,%px,%roff; add.u64 %py,%py,%roff;\n" +
  " ld.global.f32 %x,[%px]; mul.f32 %r,%x,%a; st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}\n"

///| silu: y[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i])).
///| Uses ex2.approx.f32 (exp = ex2(x*log2e)) and rcp.approx.f32.
pub const PTX_SILU : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry silu(.param .u64 p_x,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%off,%n,%bid,%nt; " +
  ".reg .u64 %px,%py,%roff; .reg .f32 %x,%e,%d,%sig,%r;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %roff,%off;\n" +
  " add.u64 %px,%px,%roff; add.u64 %py,%py,%roff;\n" +
  " ld.global.f32 %x,[%px];\n" +
  " neg.f32 %e,%x; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %sig,%d;\n" +
  " mul.f32 %r,%x,%sig; st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}\n"

///| rope: rotate half the vector per position.
///| For pairs (x[2k], x[2k+1]) and (cos[k], sin[k]):
///|   y[2k]   = x[2k]*cos[k] - x[2k+1]*sin[k]
///|   y[2k+1] = x[2k+1]*cos[k] + x[2k]*sin[k]
///| Params: p_x, p_cos, p_sin, p_y, p_npairs. Grid over pairs.
pub const PTX_ROPE : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry rope(.param .u64 p_x,.param .u64 p_cos," +
  ".param .u64 p_sin,.param .u64 p_y,.param .u32 p_np){\n" +
  " .reg .pred %p; .reg .u32 %k,%n,%bid,%nt,%t0,%t1,%tc; " +
  ".reg .u64 %px,%py,%pc,%ps,%rx,%ry,%rc,%rs,%px2,%py2; " +
  ".reg .f32 %a,%b,%c,%s,%y0,%y1,%tmp;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pc,[p_cos]; " +
  "ld.param.u64 %ps,[p_sin]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_np];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %k,%tid.x;\n" +
  " mad.lo.u32 %k,%bid,%nt,%k;\n" +
  " setp.ge.u32 %p,%k,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %t0,%k,2; mul.lo.u32 %t1,%t0,4; mul.lo.u32 %tc,%k,4;\n" +
  " cvt.u64.u32 %rx,%t1; cvt.u64.u32 %ry,%t1; " +
  "cvt.u64.u32 %rc,%tc; cvt.u64.u32 %rs,%tc;\n" +
  " add.u64 %px,%px,%rx; add.u64 %py,%py,%ry;\n" +
  " add.u64 %pc,%pc,%rc; add.u64 %ps,%ps,%rs;\n" +
  " add.u64 %px2,%px,4; add.u64 %py2,%py,4;\n" +
  " ld.global.f32 %a,[%px]; ld.global.f32 %b,[%px2];\n" +
  " ld.global.f32 %c,[%pc]; ld.global.f32 %s,[%ps];\n" +
  " mul.f32 %y0,%a,%c; mul.f32 %tmp,%b,%s; sub.f32 %y0,%y0,%tmp;\n" +
  " mul.f32 %y1,%b,%c; mul.f32 %tmp,%a,%s; add.f32 %y1,%y1,%tmp;\n" +
  " st.global.f32 [%py],%y0; st.global.f32 [%py2],%y1;\n" +
  "DONE: ret;\n}\n"

///| gelu approximate (sigmoid form): y = x * sigmoid(1.702*x).
///| Cheap approximation used in many quantized LLM FFNs; matches sim twin.
pub const PTX_GELU : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry gelu(.param .u64 p_x,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%off,%n,%bid,%nt; " +
  ".reg .u64 %px,%py,%roff; .reg .f32 %x,%e,%d,%sig,%r;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %roff,%off;\n" +
  " add.u64 %px,%px,%roff; add.u64 %py,%py,%roff;\n" +
  " ld.global.f32 %x,[%px];\n" +
  " mul.f32 %e,%x,0f3FD9DB23; neg.f32 %e,%e; " +
  "mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %sig,%d;\n" +
  " mul.f32 %r,%x,%sig; st.global.f32 [%py],%r;\n" +
  "DONE: ret;\n}\n"

///| rmsnorm (single warp per row): y[i] = x[i] * w[i] * rsqrt(mean(x^2)+eps).
///| 32 lanes each stride-stride over n elements; warp shfl.down tree reduce
///| sums x^2 into lane 0, which broadcasts the rms scale. No shared memory
///| needed, so this stays within the already-verified portable PTX subset.
///| Params: p_x, p_w, p_y, p_n(u32), p_eps(f32 bits in a u64 param slot).
pub const PTX_RMSNORM : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry rmsnorm(.param .u64 p_x,.param .u64 p_w," +
  ".param .u64 p_y,.param .u32 p_n,.param .f32 p_eps){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%lane,%off; " +
  ".reg .u64 %px,%pw,%py,%ro,%pa; " +
  ".reg .f32 %x,%sq,%sum,%t,%scale,%w,%v,%mean;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pw,[p_w]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %n,[p_n]; ld.param.f32 %scale,[p_eps];\n" +
  " mov.u32 %lane,%laneid; mov.f32 %sum,0f00000000;\n" +
  " mov.u32 %i,%lane;\n" +
  "SUM: setp.ge.u32 %p,%i,%n; @%p bra ENDSUM;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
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
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " add.u64 %pa,%pw,%ro; ld.global.f32 %w,[%pa];\n" +
  " mul.f32 %v,%x,%w; mul.f32 %v,%v,%mean;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}\n"

///| softmax (single warp per row): y[i] = exp(x[i]-max)/sum(exp(x-max)).
///| Two warp reductions (max then sum) via shfl.down with clamp=31, then
///| lane-0 broadcast via shfl.idx. Numerically stable (subtract max first).
///| Params: p_x, p_y, p_n(u32).
pub const PTX_SOFTMAX : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry softmax(.param .u64 p_x,.param .u64 p_y,.param .u32 p_n){\n" +
  " .reg .pred %p; .reg .u32 %i,%n,%lane,%off; " +
  ".reg .u64 %px,%py,%ro,%pa; " +
  ".reg .f32 %x,%mx,%t,%e,%sum,%v;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %lane,%laneid; mov.f32 %mx,0fFF7FFFFF;\n" +
  " mov.u32 %i,%lane;\n" +
  "MAX: setp.ge.u32 %p,%i,%n; @%p bra ENDMAX;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " max.f32 %mx,%mx,%x; add.u32 %i,%i,32; bra MAX;\n" +
  "ENDMAX:\n" +
  " shfl.sync.down.b32 %t,%mx,16,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,8,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,4,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,2,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.down.b32 %t,%mx,1,31,0xffffffff; max.f32 %mx,%mx,%t;\n" +
  " shfl.sync.idx.b32 %mx,%mx,0,31,0xffffffff;\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %i,%lane;\n" +
  "SUME: setp.ge.u32 %p,%i,%n; @%p bra ENDSUME;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " sub.f32 %x,%x,%mx; mul.f32 %x,%x,0f3FB8AA3B;\n" +
  " ex2.approx.f32 %e,%x; add.f32 %sum,%sum,%e;\n" +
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
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " sub.f32 %x,%x,%mx; mul.f32 %x,%x,0f3FB8AA3B;\n" +
  " ex2.approx.f32 %e,%x; mul.f32 %v,%e,%sum;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%v;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}\n"

///| gemv (single warp per output row): y[m] = sum_k A[m*K+k] * x[k].
///| Each warp handles one row (blockIdx.x = m), 32 lanes stride over K
///| accumulating A[m,k]*x[k], then warp-reduce sum into lane 0.
///| Params: p_A, p_x, p_y, p_k(u32). Grid = number of rows M.
pub const PTX_GEMV : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry gemv(.param .u64 p_A,.param .u64 p_x," +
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

///| Compute grid size for a 1D kernel with 256 threads per block.
pub fn grid_1d(n : Int, block : Int) -> UInt {
  let blocks = (n + block - 1) / block
  blocks.reinterpret_as_uint()
}

///| Kernel kind enum for catalog lookup.
#derive(Debug, Eq)
pub enum KernelKind {
  VecAdd
  VecMul
  VecScale
  Silu
  Rope
  Gelu
  Rmsnorm
  Softmax
  Gemv
}

///| Get PTX source for a kernel kind.
pub fn ptx_for(kind : KernelKind) -> String {
  match kind {
    VecAdd => PTX_VEC_ADD
    VecMul => PTX_VEC_MUL
    VecScale => PTX_VEC_SCALE
    Silu => PTX_SILU
    Rope => PTX_ROPE
    Gelu => PTX_GELU
    Rmsnorm => PTX_RMSNORM
    Softmax => PTX_SOFTMAX
    Gemv => PTX_GEMV
  }
}

///| Get kernel entry-point name for a kernel kind.
pub fn name_for(kind : KernelKind) -> String {
  match kind {
    VecAdd => "vec_add"
    VecMul => "vec_mul"
    VecScale => "vec_scale"
    Silu => "silu"
    Rope => "rope"
    Gelu => "gelu"
    Rmsnorm => "rmsnorm"
    Softmax => "softmax"
    Gemv => "gemv"
  }
}

///| Argument shape: how many host float arrays a kernel consumes.
///| 1 = unary (silu/gelu/vec_scale), 2 = binary (vec_add/vec_mul),
///| 3 = rope (x, cos, sin). Used by the e2e harness to size inputs.
pub fn arity(kind : KernelKind) -> Int {
  match kind {
    VecAdd | VecMul => 2
    VecScale | Silu | Gelu => 1
    Rope => 3
    Rmsnorm => 2
    Softmax => 1
    Gemv => 2
  }
}

///| CPU sim scalar twins — dispatch by kernel kind.
///| `a`, `b`, `c` are input0/input1/output; `alpha` carries scalar params
///| (vec_scale scale). For rope, `a`=x, `b`=cos, `c`=sin and `out` is separate.
pub fn sim_run(kind : KernelKind, a : FixedArray[Float],
               b : FixedArray[Float], c : FixedArray[Float],
               out : FixedArray[Float], n : Int, alpha : Float) -> Unit {
  match kind {
    VecAdd => sim_vec_add(a, b, out, n)
    VecMul => for i in 0..<n { out[i] = a[i] * b[i] }
    VecScale => for i in 0..<n { out[i] = a[i] * alpha }
    Silu => sim_silu(a, out, n)
    Gelu => sim_gelu(a, out, n)
    Rope => sim_rope(a, b, c, out, n)
    Rmsnorm => sim_rmsnorm(a, b, out, n, alpha)
    Softmax => sim_softmax(a, out, n)
    // gemv needs (M,K); generic dispatch only covers the single-row case.
    // Full matrix use sim_gemv directly (see e2e runner).
    Gemv => sim_gemv(a, b, out, 1, n)
  }
}

///| gemv sim twin: y[m] = sum_{k<K} A[m*K+k] * x[k], m in [0,M).
pub fn sim_gemv(mat : FixedArray[Float], x : FixedArray[Float],
                y : FixedArray[Float], m : Int, k : Int) -> Unit {
  for r in 0..<m {
    let mut sum : Float = 0.0
    for c in 0..<k {
      sum += mat[r * k + c] * x[c]
    }
    y[r] = sum
  }
}

///| softmax sim twin, numerically stable (subtract max).
pub fn sim_softmax(x : FixedArray[Float], y : FixedArray[Float], n : Int) -> Unit {
  let mut mx : Float = x[0]
  for i in 1..<n {
    if x[i] > mx { mx = x[i] }
  }
  let mut sum : Float = 0.0
  for i in 0..<n {
    sum += @math.expf(x[i] - mx)
  }
  for i in 0..<n {
    y[i] = @math.expf(x[i] - mx) / sum
  }
}

///| rmsnorm sim twin: out[i] = x[i]*w[i]*rsqrt(mean(x^2)+eps).
pub fn sim_rmsnorm(x : FixedArray[Float], w : FixedArray[Float],
                   y : FixedArray[Float], n : Int, eps : Float) -> Unit {
  let mut sum : Float = 0.0
  for i in 0..<n {
    sum += x[i] * x[i]
  }
  let mean : Float = sum / Float::from_int(n)
  let half : Float = 0.5
  let rms : Float = 1.0 / @math.powf(mean + eps, half)
  for i in 0..<n {
    y[i] = x[i] * w[i] * rms
  }
}

///| silu sim twin: x * (1 / (1 + exp(-x))), f32 math via @math.expf.
pub fn sim_silu(x : FixedArray[Float], y : FixedArray[Float], n : Int) -> Unit {
  for i in 0..<n {
    let e = @math.expf(-x[i])
    y[i] = x[i] / (1.0 + e)
  }
}

///| gelu sim twin: x * sigmoid(1.702*x), matching PTX_GELU's approximation.
pub fn sim_gelu(x : FixedArray[Float], y : FixedArray[Float], n : Int) -> Unit {
  for i in 0..<n {
    let e = @math.expf(-1.702 * x[i])
    y[i] = x[i] / (1.0 + e)
  }
}

///| rope sim twin: rotate (x[2k],x[2k+1]) by (cos[k],sin[k]), k in [0,np).
pub fn sim_rope(x : FixedArray[Float], cos : FixedArray[Float],
                sin : FixedArray[Float], y : FixedArray[Float], np : Int) -> Unit {
  for k in 0..<np {
    let a = x[2 * k]
    let b = x[2 * k + 1]
    let c = cos[k]
    let s = sin[k]
    y[2 * k] = a * c - b * s
    y[2 * k + 1] = b * c + a * s
  }
}

// ---- Whitebox tests: kernel catalog ----

test "grid_1d rounds up" {
  assert_eq(grid_1d(1024, 256), 4U)
  assert_eq(grid_1d(1025, 256), 5U)
  assert_eq(grid_1d(1, 256), 1U)
}

test "ptx sources carry portable target" {
  for k in [VecAdd, VecMul, VecScale] {
    let ptx = ptx_for(k)
    assert_eq(ptx.contains(".target sm_90"), true)
    assert_eq(ptx.contains(".version 8.0"), true)
  }
}

test "kernel names match entry points" {
  assert_eq(name_for(VecAdd), "vec_add")
  assert_eq(name_for(VecMul), "vec_mul")
  assert_eq(name_for(VecScale), "vec_scale")
}

test "sim dispatch vec_mul and vec_scale" {
  let a : FixedArray[Float] = FixedArray::make(4, 0.0)
  let b : FixedArray[Float] = FixedArray::make(4, 0.0)
  let out : FixedArray[Float] = FixedArray::make(4, 0.0)
  for i in 0..<4 { a[i] = Float::from_int(i + 1); b[i] = Float::from_int(2) }
  sim_run(VecMul, a, b, out, out, 4, 1.0)
  assert_eq(out[0], 2.0)
  assert_eq(out[3], 8.0)
  sim_run(VecScale, a, b, out, out, 4, 3.0)
  assert_eq(out[0], 3.0)
  assert_eq(out[3], 12.0)
}

test "kernel catalog covers LLM ops" {
  for k in [Silu, Rope, Gelu, Rmsnorm, Softmax, Gemv] {
    let ptx = ptx_for(k)
    assert_eq(ptx.contains(".target sm_90"), true)
    assert_eq(ptx.contains(".version 8.0"), true)
  }
  assert_eq(name_for(Silu), "silu")
  assert_eq(name_for(Rope), "rope")
  assert_eq(name_for(Gelu), "gelu")
  assert_eq(name_for(Rmsnorm), "rmsnorm")
  assert_eq(name_for(Softmax), "softmax")
  assert_eq(name_for(Gemv), "gemv")
  assert_eq(arity(Silu), 1)
  assert_eq(arity(Rope), 3)
  assert_eq(arity(Rmsnorm), 2)
}

test "sim rmsnorm normalizes unit variance" {
  let x : FixedArray[Float] = FixedArray::make(4, 0.0)
  let w : FixedArray[Float] = FixedArray::make(4, 1.0)
  let y : FixedArray[Float] = FixedArray::make(4, 0.0)
  x[0] = 1.0
  x[1] = -1.0
  x[2] = 1.0
  x[3] = -1.0
  sim_rmsnorm(x, w, y, 4, 0.0)
  // mean(x^2)=1, rms=1, y=x
  assert_eq(y[0], 1.0)
  assert_eq(y[1], -1.0)
  // with eps, rms<1 so magnitude shrinks
  sim_rmsnorm(x, w, y, 4, 1.0)
  assert_eq(y[0] < 1.0, true)
}

test "sim softmax sums to one and is shift invariant" {
  let x : FixedArray[Float] = FixedArray::make(4, 0.0)
  let y : FixedArray[Float] = FixedArray::make(4, 0.0)
  x[0] = 1.0
  x[1] = 2.0
  x[2] = 3.0
  x[3] = 4.0
  sim_softmax(x, y, 4)
  let mut s : Float = 0.0
  for i in 0..<4 { s += y[i] }
  assert_eq(s > 0.999 && s < 1.001, true)
  assert_eq(y[3] > y[0], true)
  for i in 0..<4 { x[i] += 100.0 }
  sim_softmax(x, y, 4)
  assert_eq(y[3] > y[0], true)
}

test "sim gemv multiplies rows by vector" {
  let mat : FixedArray[Float] = FixedArray::make(6, 0.0)
  let x : FixedArray[Float] = FixedArray::make(2, 0.0)
  let y : FixedArray[Float] = FixedArray::make(2, 0.0)
  mat[0] = 1.0; mat[1] = 2.0; mat[2] = 3.0; mat[3] = 4.0; mat[4] = 5.0; mat[5] = 6.0
  x[0] = 1.0; x[1] = 2.0
  sim_gemv(mat, x, y, 2, 2)
  assert_eq(y[0], 5.0)   // 1*1 + 2*2
  assert_eq(y[1], 11.0)  // 3*1 + 4*2
}

test "sim silu matches x*sigmoid(x)" {
  let x : FixedArray[Float] = FixedArray::make(3, 0.0)
  let y : FixedArray[Float] = FixedArray::make(3, 0.0)
  x[0] = 0.0
  x[1] = 1.0
  x[2] = -1.0
  sim_silu(x, y, 3)
  assert_eq(y[0], 0.0)
  assert_eq(y[1], 1.0 / (1.0 + @math.expf(-1.0)))
  assert_eq(y[2], -1.0 / (1.0 + @math.expf(1.0)))
}

test "sim rope rotates pairs" {
  let x : FixedArray[Float] = FixedArray::make(4, 0.0)
  let c : FixedArray[Float] = FixedArray::make(2, 0.0)
  let s : FixedArray[Float] = FixedArray::make(2, 0.0)
  let y : FixedArray[Float] = FixedArray::make(4, 0.0)
  x[0] = 1.0
  x[1] = 0.0
  x[2] = 1.0
  x[3] = 1.0
  c[0] = 1.0
  s[0] = 0.0
  c[1] = 0.0
  s[1] = 1.0
  sim_rope(x, c, s, y, 2)
  assert_eq(y[0], 1.0)   // 1*1 - 0*0
  assert_eq(y[1], 0.0)   // 0*1 + 1*0
  assert_eq(y[2], -1.0)  // 1*0 - 1*1
  assert_eq(y[3], 1.0)   // 1*0 + 1*1
}

test "sim gelu matches x*sigmoid(1.702x)" {
  let x : FixedArray[Float] = FixedArray::make(2, 0.0)
  let y : FixedArray[Float] = FixedArray::make(2, 0.0)
  x[0] = 0.0
  x[1] = 1.0
  sim_gelu(x, y, 2)
  assert_eq(y[0], 0.0)
  assert_eq(y[1], 1.0 / (1.0 + @math.expf(-1.702)))
}
