///| L40 P3: small qwen4exp elementwise kernels (HC mix, SSM conv+SiLU,
///| SSM gated norm). Grid/block conventions are fixed by the host wrappers:
///|   q4_hc_mix:      grid=ceil(dim/256), block=256, one thread per output dim.
///|   q4_ssm_conv:    grid=ceil(conv_dim/256), block=256, one thread per channel.
///|   q4_ssm_gnorm:   grid=heads, block=1, one thread per head (sequential over seg).
///| All use ex2.approx for sigmoid (error ≤ ~1e-7 relative vs expf).

///| HC mix: out[d] = sum_{c=0..hc-1} xn[c*dim+d] * sigmoid(gate[c*dim+d]) * inv_hc.
pub const PTX_Q4_HC_MIX : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry q4_hc_mix(.param .u64 p_x,.param .u64 p_g,.param .u64 p_o,.param .u32 p_dim,.param .u32 p_hc,.param .f32 p_inv){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %dim,%hc,%i,%c,%u,%off,%row;\n" +
  " .reg .u64 %px,%pg,%po,%idx,%xp,%gp,%op;\n" +
  " .reg .f32 %acc,%xv,%gv,%ex,%sg,%t,%inv;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pg,[p_g]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.u32 %dim,[p_dim]; ld.param.u32 %hc,[p_hc]; ld.param.f32 %inv,[p_inv];\n" +
  " mov.u32 %u,%ctaid.x; shl.b32 %u,%u,8; mov.u32 %i,%tid.x; add.u32 %i,%u,%i;\n" +
  " setp.ge.u32 %p,%i,%dim; @%p bra DONE;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %c,0;\n" +
  "L: setp.ge.u32 %p,%c,%hc; @%p bra E;\n" +
  " mad.lo.u32 %row,%c,%dim,%i; mul.lo.u32 %off,%row,4; cvt.u64.u32 %idx,%off;\n" +
  " add.u64 %xp,%px,%idx; ld.global.f32 %xv,[%xp];\n" +
  " add.u64 %gp,%pg,%idx; ld.global.f32 %gv,[%gp];\n" +
  " mul.f32 %ex,%gv,0fBFB8AA3B; ex2.approx.f32 %ex,%ex; add.f32 %ex,%ex,0f3F800000;\n" +
  " rcp.approx.f32 %sg,%ex;\n" +
  " mul.f32 %t,%xv,%sg; mul.f32 %t,%t,%inv; add.f32 %acc,%acc,%t;\n" +
  " add.u32 %c,%c,1; bra L;\n" +
  "E: mul.lo.u32 %off,%i,4; cvt.u64.u32 %idx,%off; add.u64 %op,%po,%idx;\n" +
  " st.global.f32 [%op],%acc;\n" +
  "DONE: ret;\n" +
  "}\n"

///| SSM conv1d over the host-owned ring + SiLU: out[c] = silu(sum_t ring[tap(t),c] * w[t + c*k]).
pub const PTX_Q4_SSM_CONV : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry q4_ssm_conv(.param .u64 p_ring,.param .u64 p_w,.param .u64 p_out,.param .u32 p_n,.param .u32 p_k,.param .u32 p_pos){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %n,%k,%pos,%i,%t,%idx,%tmp,%widx,%off;\n" +
  " .reg .u64 %pr,%pw,%po,%ptr,%idx64;\n" +
  " .reg .f32 %acc,%rv,%wv,%x,%ex,%sg;\n" +
  " ld.param.u64 %pr,[p_ring]; ld.param.u64 %pw,[p_w]; ld.param.u64 %po,[p_out];\n" +
  " ld.param.u32 %n,[p_n]; ld.param.u32 %k,[p_k]; ld.param.u32 %pos,[p_pos];\n" +
  " mov.u32 %tmp,%ctaid.x; shl.b32 %tmp,%tmp,8; mov.u32 %i,%tid.x; add.u32 %i,%tmp,%i;\n" +
  " setp.ge.u32 %p,%i,%n; @%p bra DONE;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %t,0;\n" +
  "L: setp.ge.u32 %p,%t,%k; @%p bra E;\n" +
  " add.u32 %idx,%pos,1; add.u32 %idx,%idx,%t; rem.u32 %idx,%idx,%k;\n" +
  " mad.lo.u32 %idx,%idx,%n,%i; mul.lo.u32 %off,%idx,4; cvt.u64.u32 %idx64,%off;\n" +
  " add.u64 %ptr,%pr,%idx64; ld.global.f32 %rv,[%ptr];\n" +
  " mad.lo.u32 %widx,%i,%k,%t; mul.lo.u32 %off,%widx,4; cvt.u64.u32 %idx64,%off;\n" +
  " add.u64 %ptr,%pw,%idx64; ld.global.f32 %wv,[%ptr];\n" +
  " fma.rn.f32 %acc,%rv,%wv,%acc; add.u32 %t,%t,1; bra L;\n" +
  "E: mul.f32 %ex,%acc,0fBFB8AA3B; ex2.approx.f32 %ex,%ex; add.f32 %ex,%ex,0f3F800000;\n" +
  " rcp.approx.f32 %sg,%ex; mul.f32 %x,%acc,%sg;\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %idx64,%off; add.u64 %ptr,%po,%idx64;\n" +
  " st.global.f32 [%ptr],%x;\n" +
  "DONE: ret;\n" +
  "}\n"

///| SSM gated norm per head: y[d] = out[d] * rsqrt(mean(out^2)+eps) * w[d] * sigmoid(z[d]).
pub const PTX_Q4_SSM_GNORM : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry q4_ssm_gnorm(.param .u64 p_o,.param .u64 p_z,.param .u64 p_w,.param .u64 p_y,.param .u32 p_seg,.param .u32 p_heads,.param .f32 p_eps){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %h,%seg,%heads,%d,%base,%off;\n" +
  " .reg .u64 %po,%pz,%pw,%py,%idx,%ptr;\n" +
  " .reg .f32 %ss,%v,%mean,%inv,%zv,%wv,%ex,%sg,%y,%eps;\n" +
  " ld.param.u64 %po,[p_o]; ld.param.u64 %pz,[p_z]; ld.param.u64 %pw,[p_w]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u32 %seg,[p_seg]; ld.param.u32 %heads,[p_heads]; ld.param.f32 %eps,[p_eps];\n" +
  " mov.u32 %h,%ctaid.x;\n" +
  " setp.ge.u32 %p,%h,%heads; @%p bra DONE;\n" +
  " mul.lo.u32 %base,%h,%seg;\n" +
  " mov.f32 %ss,0f00000000; mov.u32 %d,0;\n" +
  "L1: setp.ge.u32 %p,%d,%seg; @%p bra E1;\n" +
  " add.u32 %off,%base,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %idx,%off;\n" +
  " add.u64 %ptr,%po,%idx; ld.global.f32 %v,[%ptr];\n" +
  " fma.rn.f32 %ss,%v,%v,%ss; add.u32 %d,%d,1; bra L1;\n" +
  "E1: cvt.rn.f32.u32 %mean,%seg; div.rn.f32 %mean,%ss,%mean; add.f32 %mean,%mean,%eps;\n" +
  " sqrt.rn.f32 %inv,%mean; div.rn.f32 %inv,0f3F800000,%inv;\n" +
  " mov.u32 %d,0;\n" +
  "L2: setp.ge.u32 %p,%d,%seg; @%p bra E2;\n" +
  " add.u32 %off,%base,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %idx,%off;\n" +
  " add.u64 %ptr,%po,%idx; ld.global.f32 %v,[%ptr];\n" +
  " add.u64 %ptr,%pz,%idx; ld.global.f32 %zv,[%ptr];\n" +
  " mul.lo.u32 %off,%d,4; cvt.u64.u32 %idx,%off;\n" +
  " add.u64 %ptr,%pw,%idx; ld.global.f32 %wv,[%ptr];\n" +
  " mul.f32 %ex,%zv,0fBFB8AA3B; ex2.approx.f32 %ex,%ex; add.f32 %ex,%ex,0f3F800000;\n" +
  " rcp.approx.f32 %sg,%ex;\n" +
  " mul.f32 %y,%v,%inv; mul.f32 %y,%y,%wv; mul.f32 %y,%y,%sg;\n" +
  " add.u32 %off,%base,%d; mul.lo.u32 %off,%off,4; cvt.u64.u32 %idx,%off;\n" +
  " add.u64 %ptr,%py,%idx; st.global.f32 [%ptr],%y;\n" +
  " add.u32 %d,%d,1; bra L2;\n" +
  "E2: ret;\n" +
  "DONE: ret;\n" +
  "}\n"
