///| Device-side argmax kernels (P1-6): three global-memory stages over
///| separate value and index planes - no shared memory, no shfl, no
///| 64-bit key packing. Every construct is the proven strided-scan +
///| strict-greater compare of the earlier kernels.
///|
///| Tie semantics match the host argmax exactly: a candidate wins on a
///| strictly greater value, or on an equal value with a smaller index,
///| so ties resolve to the smallest token id regardless of scan order.
///|   stage1: one thread per logit writes val[g] (f32) and idx[g] (u32).
///|   stage2: 1024 threads strided-scan the planes, each keeps its best
///|           (val, idx) and writes it to ov[tid], oi[tid].
///|   stage3: 32 threads scan the 1024 winners; thread 0 writes the id.
///| Addressing discipline (P1-5 lesson): param_base + u64 byte offset
///| recomputed per access; no cached u64 base registers.

pub const PTX_ARGMAX_SCAN1 : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry argmax_scan1(.param .u64 p_x,.param .u64 p_val,.param .u64 p_idx,.param .u32 p_n){\n" +
  " .reg .pred %p; " +
  ".reg .u32 %g,%n,%off,%h; " +
  ".reg .u64 %px,%pv,%pi,%ro,%pa; " +
  " .reg .f32 %x;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pv,[p_val]; ld.param.u64 %pi,[p_idx]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %g,%tid.x; mov.u32 %h,%ctaid.x;\n" +
  " mad.lo.u32 %g,%h,256,%g; setp.ge.u32 %p,%g,%n; @%p bra DONE;\n" +
  " mul.lo.u32 %off,%g,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %off,%g,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pv,%ro; st.global.f32 [%pa],%x;\n" +
  " mul.lo.u32 %off,%g,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pi,%ro; st.global.u32 [%pa],%g;\n" +
  "DONE: ret;\n}"

pub const PTX_ARGMAX_SCAN2 : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry argmax_scan2(.param .u64 p_in_v,.param .u64 p_in_i,.param .u64 p_out_v,.param .u64 p_out_i,.param .u32 p_n){\n" +
  " .reg .pred %p,%pgt,%peq,%plt; " +
  ".reg .u32 %t,%n,%i,%off,%ci,%bi,%ti; " +
  ".reg .u64 %pv,%pi,%ov,%oi,%ro,%pa; " +
  " .reg .f32 %bv,%cv;\n" +
  " ld.param.u64 %pv,[p_in_v]; ld.param.u64 %pi,[p_in_i]; ld.param.u64 %ov,[p_out_v]; ld.param.u64 %oi,[p_out_i];\n" +
  " ld.param.u32 %n,[p_n]; mov.u32 %t,%tid.x;\n" +
  " mov.f32 %bv,0fFF7FFFFF; mov.u32 %bi,0xFFFFFFFF; mov.u32 %i,%t;\n" +
  "SC: setp.ge.u32 %p,%i,%n; @%p bra ESC;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pv,%ro; ld.global.f32 %cv,[%pa];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pi,%ro; ld.global.u32 %ci,[%pa];\n" +
  " setp.gt.f32 %pgt,%cv,%bv; @%pgt bra TAKE;\n" +
  " setp.eq.f32 %peq,%cv,%bv; @!%peq bra NEXT;\n" +
  " setp.lt.u32 %plt,%ci,%bi; @%plt bra TAKE;\n" +
  " bra NEXT;\n" +
  "TAKE: mov.f32 %bv,%cv; mov.u32 %bi,%ci;\n" +
  "NEXT: add.u32 %i,%i,1024; bra SC;\n" +
  "ESC:\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%ov,%ro; st.global.f32 [%pa],%bv;\n" +
  " mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%oi,%ro; st.global.u32 [%pa],%bi;\n" +

  " ret;\n}"

pub const PTX_ARGMAX_SCAN3 : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry argmax_scan3(.param .u64 p_in_v,.param .u64 p_in_i,.param .u64 p_out,.param .u32 p_n){\n" +
  " .reg .pred %p,%pgt,%peq,%plt; " +
  ".reg .u32 %t,%n,%i,%off,%ci,%bi; " +
  ".reg .u64 %pv,%pi,%po,%ro,%pa; " +
  " .reg .f32 %bv,%cv;\n" +
  " ld.param.u64 %pv,[p_in_v]; ld.param.u64 %pi,[p_in_i]; ld.param.u64 %po,[p_out]; ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %t,%tid.x;\n" +
  " setp.ne.u32 %p,%t,0; @%p bra DONE;\n" +
  " mov.f32 %bv,0fFF7FFFFF; mov.u32 %bi,0xFFFFFFFF; mov.u32 %i,0;\n" +
  "SC: setp.ge.u32 %p,%i,%n; @%p bra ESC;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pv,%ro; ld.global.f32 %cv,[%pa];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pi,%ro; ld.global.u32 %ci,[%pa];\n" +
  " setp.gt.f32 %pgt,%cv,%bv; @%pgt bra TAKE;\n" +
  " setp.eq.f32 %peq,%cv,%bv; @!%peq bra NEXT;\n" +
  " setp.lt.u32 %plt,%ci,%bi; @%plt bra TAKE;\n" +
  " bra NEXT;\n" +
  "TAKE: mov.f32 %bv,%cv; mov.u32 %bi,%ci;\n" +
  "NEXT: add.u32 %i,%i,1; bra SC;\n" +
  "ESC:\n" +
  " st.global.u32 [%po],%bi;\n" +
  "DONE: ret;\n}"

