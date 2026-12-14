///| Device-side SSM step kernels (P1-5).
///|
///| Implements the gated-delta-rule recurrent path of the qwen35
///| architecture with the exact semantics of the validated host reference
///| (src/ssm.mbt, llama.cpp-oracle-checked):
///|   * causal depthwise conv over a 4-slot ring, tap 0 = oldest sample,
///|     weights laid out w[c*kernel + t], silu applied after the conv;
///|   * the newest sample is written into the ring slot `pos` by the same
///|     kernel that reads it (per-channel, race-free);
///|   * q/k l2-normalized per 128-dim key-head segment (no mean, eps inside
///|     the sqrt, exactly like the host l2norm);
///|   * beta/decay scalars: beta = sigmoid(ba_raw),
///|     decay = exp(softplus(alpha_raw + dt_bias) * a_log);
///|   * gated delta rule per value head h (key head h % group):
///|     S *= decay; sk = S.k; d = (v - sk) * beta; S += k x d;
///|     out = S.q / sqrt(state_dim); thread j of a head owns row j of S,
///|     so no cross-thread synchronization is needed;
///|   * per-head RMS norm of the delta output, scaled by ssm_norm and the
///|     silu of the z gate.
///| PTX subset constraints honored: rem.u32 for masks/modulo, f32 element
///| offsets, precomputed addresses, no register type mixing.

///| Causal depthwise conv step + silu, one thread per channel.
///| ring layout: slot-major [slot][channel] (slot = ring position, newest
///| at `pos`); conv weights [channel][kernel] i.e. w[c*kernel + t];
///| writes the new sample (from `qkv_in`) into slot `pos` first.
pub const PTX_SSM_CONV_STEP : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry ssm_conv_step(.param .u64 p_ring,.param .u64 p_w," +
  ".param .u64 p_in,.param .u64 p_out,.param .u32 p_pos,.param .u32 p_cd," +
  ".param .u32 p_k){\n" +
  " .reg .pred %p; .reg .u32 %ci,%pos,%cd,%kk,%t,%slot,%ri,%r4,%wo,%io,%b,%nt; " +
  ".reg .u64 %pr,%pw,%pi,%po,%ro,%ra,%rb; .reg .f32 %x,%a,%wv,%acc,%e,%d,%s,%r;\n" +
  " ld.param.u64 %pr,[p_ring]; ld.param.u64 %pw,[p_w]; ld.param.u64 %pi,[p_in];\n" +
  " ld.param.u64 %po,[p_out]; ld.param.u32 %pos,[p_pos]; ld.param.u32 %cd,[p_cd];\n" +
  " ld.param.u32 %kk,[p_k];\n" +
  " mov.u32 %b,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %ci,%tid.x;\n" +
  " mad.lo.u32 %ci,%b,%nt,%ci;\n" +
  " setp.ge.u32 %p,%ci,%cd; @%p bra DONE;\n" +
  " mul.lo.u32 %io,%ci,4; cvt.u64.u32 %ro,%io; add.u64 %pi,%pi,%ro; add.u64 %po,%po,%ro;\n" +
  " ld.global.f32 %x,[%pi];\n" +
  " mad.lo.u32 %ri,%pos,%cd,%ci; mul.lo.u32 %r4,%ri,4; cvt.u64.u32 %ro,%r4; add.u64 %ra,%pr,%ro;\n" +
  " st.global.f32 [%ra],%x;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %t,0;\n" +
  "LP: setp.ge.u32 %p,%t,%kk; @%p bra EL;\n" +
  " add.u32 %slot,%t,1; add.u32 %slot,%slot,%pos; rem.u32 %slot,%slot,%kk;\n" +
  " mad.lo.u32 %ri,%slot,%cd,%ci; mul.lo.u32 %r4,%ri,4; cvt.u64.u32 %ro,%r4; add.u64 %ra,%pr,%ro;\n" +
  " ld.global.f32 %a,[%ra];\n" +
  " mad.lo.u32 %wo,%ci,%kk,%t; mul.lo.u32 %r4,%wo,4; cvt.u64.u32 %ro,%r4; add.u64 %rb,%pw,%ro;\n" +
  " ld.global.f32 %wv,[%rb]; fma.rn.f32 %acc,%a,%wv,%acc;\n" +
  " add.u32 %t,%t,1; bra LP;\n" +
  "EL:\n" +
  " neg.f32 %e,%acc; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %s,%d; mul.f32 %r,%acc,%s;\n" +
  " st.global.f32 [%po],%r;\n" +
  "DONE: ret;\n}"

///| L2 norm per 128-dim segment, one warp per segment (grid = segments),
///| in place over [segment][dim] buffers: y = x * rsqrt(sum(x^2) + eps).
///| Matches the host l2norm exactly: no mean, eps inside the sqrt.
pub const PTX_SSM_L2NORM_SEG : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry ssm_l2norm_seg(.param .u64 p_x,.param .u64 p_y," +
  ".param .u32 p_seg,.param .f32 p_eps){\n" +
  " .reg .pred %p; .reg .u32 %seg,%row,%lane,%i,%off,%base; " +
  ".reg .u64 %px,%py,%ro,%pa; .reg .f32 %x,%sum,%t,%eps,%inv;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y]; ld.param.u32 %seg,[p_seg];\n" +
  " ld.param.f32 %eps,[p_eps];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %row,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mul.lo.u32 %base,%row,%seg; mov.u32 %i,%lane;\n" +
  "SUM: setp.ge.u32 %p,%i,%seg; @%p bra ENDSUM;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; mul.f32 %x,%x,%x; add.f32 %sum,%sum,%x;\n" +
  " add.u32 %i,%i,32; bra SUM;\n" +
  "ENDSUM:\n" +
  " shfl.sync.down.b32 %t,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " add.f32 %sum,%sum,%eps; rsqrt.approx.f32 %inv,%sum;\n" +
  " mov.u32 %i,%lane;\n" +
  "WR: setp.ge.u32 %p,%i,%seg; @%p bra ENDWR;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; mul.f32 %x,%x,%inv;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%x;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}"

///| beta/decay scalars from the fused beta/alpha gemv output [b | a],
///| the f32 dt bias and a_log: beta = sigmoid(ba[i]),
///| decay = exp(softplus(ba[hv+i] + dt[i]) * a[i]). One block, hv threads.
pub const PTX_SSM_GATE : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry ssm_gate(.param .u64 p_ba,.param .u64 p_dt," +
  ".param .u64 p_a,.param .u64 p_beta,.param .u64 p_decay,.param .u32 p_hv){\n" +
  " .reg .pred %p; .reg .u32 %i,%hv,%b4; " +
  ".reg .u32 %t0; .reg .u64 %pba,%pdt,%pa,%pb,%pd,%ro; .reg .f32 %bv,%x,%dte,%ai,%e,%sp,%g,%dec;\n" +
  " ld.param.u64 %pba,[p_ba]; ld.param.u64 %pdt,[p_dt]; ld.param.u64 %pa,[p_a];\n" +
  " ld.param.u64 %pb,[p_beta]; ld.param.u64 %pd,[p_decay]; ld.param.u32 %hv,[p_hv];\n" +
  " mov.u32 %i,%tid.x; setp.ge.u32 %p,%i,%hv; @%p bra DONE;\n" +
  " mul.lo.u32 %b4,%i,4; cvt.u64.u32 %ro,%b4;\n" +
  " add.u64 %pa,%pba,%ro;\n" +
  " ld.global.f32 %bv,[%pa];\n" +
  " neg.f32 %e,%bv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %e,%e,0f3F800000; rcp.approx.f32 %bv,%e;\n" +
  " add.u64 %pb,%pb,%ro; st.global.f32 [%pb],%bv;\n" +
  " mul.lo.u32 %b4,%i,4; mul.lo.u32 %t0,%hv,4; add.u32 %b4,%b4,%t0; cvt.u64.u32 %ro,%b4;\n" +
  " add.u64 %pa,%pba,%ro; ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %b4,%i,4; cvt.u64.u32 %ro,%b4;\n" +
  " add.u64 %pa,%pdt,%ro; ld.global.f32 %dte,[%pa]; add.f32 %x,%x,%dte;\n" +
  " mul.f32 %e,%x,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " setp.gt.f32 %p,%x,0f41A00000; @%p bra BIG;\n" +
  " add.f32 %sp,%e,0f3F800000; lg2.approx.f32 %sp,%sp; mul.f32 %sp,%sp,0f3F317218;\n" +
  " bra ST;\n" +
  "BIG: mov.f32 %sp,%x;\n" +
  "ST: ld.param.u64 %pa,[p_a]; add.u64 %pa,%pa,%ro; ld.global.f32 %ai,[%pa]; mul.f32 %g,%sp,%ai;\n" +
  " mul.f32 %g,%g,0f3FB8AA3B; ex2.approx.f32 %dec,%g;\n" +
  " add.u64 %pa,%pd,%ro; st.global.f32 [%pa],%dec;\n" +
  "DONE: ret;\n}"

///| Gated delta rule step for all value heads, grid = hv heads,
///| blockDim = state_dim threads. Thread j owns row j of the head state
///| matrix [state_dim x state_dim] (row = value dim, col = key dim):
///|   S[j][:] *= decay;  sk = S[j][:].k;  d = (v[j] - sk) * beta;
///|   S[j][i] += k[i] * d;  out[j] = S[j][:].q * scale.
///| No inter-thread communication: each row is private to one thread.
pub const PTX_SSM_DELTA_STEP : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry ssm_delta_step(.param .u64 p_st,.param .u64 p_q," +
  ".param .u64 p_kk,.param .u64 p_v,.param .u64 p_beta,.param .u64 p_decay," +
  ".param .u64 p_out,.param .u32 p_s,.param .u32 p_g,.param .f32 p_scale){\n" +
  " .reg .pred %p; .reg .u32 %h,%j,%ss,%grp,%base,%rj,%kh,%i,%off,%koff; " +
  ".reg .u64 %pst,%pq,%pkk,%pv,%pb,%pd,%po,%ro,%pa; " +
  ".reg .f32 %dec,%bt,%x,%kvi,%sk,%vv,%dv,%n,%acc,%r,%sc;\n" +
  " ld.param.u64 %pst,[p_st]; ld.param.u64 %pq,[p_q]; ld.param.u64 %pkk,[p_kk];\n" +
  " ld.param.u64 %pv,[p_v]; ld.param.u64 %pb,[p_beta]; ld.param.u64 %pd,[p_decay];\n" +
  " ld.param.u64 %po,[p_out]; ld.param.u32 %ss,[p_s]; ld.param.u32 %grp,[p_g];\n" +
  " ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %j,%tid.x;\n" +
  " rem.u32 %kh,%h,%grp;\n" +
  " mul.lo.u32 %base,%h,%ss; mul.lo.u32 %base,%base,%ss; mad.lo.u32 %rj,%j,%ss,%base;\n" +
  " mul.lo.u32 %off,%h,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pd,%ro; ld.global.f32 %dec,[%pa];\n" +
  " add.u64 %pa,%pb,%ro; ld.global.f32 %bt,[%pa];\n" +
  " mov.u32 %i,0;\n" +
  "L1: setp.ge.u32 %p,%i,%ss; @%p bra E1;\n" +
  " add.u32 %off,%rj,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pst,%ro;\n" +
  " ld.global.f32 %x,[%pa]; mul.f32 %x,%x,%dec; st.global.f32 [%pa],%x;\n" +
  " add.u32 %i,%i,1; bra L1;\n" +
  "E1: mov.f32 %sk,0f00000000; mov.u32 %i,0;\n" +
  "L2: setp.ge.u32 %p,%i,%ss; @%p bra E2;\n" +
  " add.u32 %off,%rj,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pst,%ro;\n" +
  " ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %koff,%kh,%ss; add.u32 %koff,%koff,%i; mul.lo.u32 %off,%koff,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pa,%pkk,%ro; ld.global.f32 %kvi,[%pa];\n" +
  " fma.rn.f32 %sk,%x,%kvi,%sk; add.u32 %i,%i,1; bra L2;\n" +
  "E2: mul.lo.u32 %off,%h,%ss; add.u32 %off,%off,%j; mul.lo.u32 %off,%off,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pa,%pv,%ro; ld.global.f32 %vv,[%pa];\n" +
  " sub.f32 %dv,%vv,%sk; mul.f32 %dv,%dv,%bt;\n" +
  " mov.u32 %i,0;\n" +
  "L3: setp.ge.u32 %p,%i,%ss; @%p bra E3;\n" +
  " add.u32 %off,%rj,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pst,%ro;\n" +
  " ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %koff,%kh,%ss; add.u32 %koff,%koff,%i; mul.lo.u32 %off,%koff,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pa,%pkk,%ro; ld.global.f32 %kvi,[%pa];\n" +
  " fma.rn.f32 %n,%kvi,%dv,%x;\n" +
  " add.u32 %off,%rj,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pst,%ro;\n" +
  " st.global.f32 [%pa],%n;\n" +
  " add.u32 %i,%i,1; bra L3;\n" +
  "E3: mov.f32 %acc,0f00000000; mov.u32 %i,0;\n" +
  "L4: setp.ge.u32 %p,%i,%ss; @%p bra E4;\n" +
  " add.u32 %off,%rj,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%pst,%ro;\n" +
  " ld.global.f32 %x,[%pa];\n" +
  " mul.lo.u32 %koff,%kh,%ss; add.u32 %koff,%koff,%i; mul.lo.u32 %off,%koff,4;\n" +
  " cvt.u64.u32 %ro,%off; add.u64 %pa,%pq,%ro; ld.global.f32 %kvi,[%pa];\n" +
  " fma.rn.f32 %acc,%x,%kvi,%acc; add.u32 %i,%i,1; bra L4;\n" +
  "E4: mul.f32 %r,%acc,%sc; mul.lo.u32 %off,%h,%ss; add.u32 %off,%off,%j;\n" +
  " mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off; add.u64 %pa,%po,%ro; st.global.f32 [%pa],%r;\n" +
  " ret;\n}"
///| Per-head RMS norm of the delta output with the ssm_norm weight and the
///| silu-gated z: y = x * rsqrt(mean(x^2) + eps) * w[d] * z * sigmoid(z).
///| One warp per head (grid = hv), blockDim = 32, loop over head_v.
pub const PTX_SSM_GATED_NORM : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry ssm_gated_norm(.param .u64 p_x,.param .u64 p_z," +
  ".param .u64 p_w,.param .u64 p_y,.param .u32 p_seg,.param .f32 p_eps){\n" +
  " .reg .pred %p; .reg .u32 %seg,%row,%lane,%i,%off,%base; " +
  ".reg .u64 %px,%pz,%pw,%py,%ro,%pa; " +
  ".reg .f32 %x,%zv,%wv,%sum,%t,%mean,%inv,%e,%d,%si,%y,%eps;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %pz,[p_z]; ld.param.u64 %pw,[p_w];\n" +
  " ld.param.u64 %py,[p_y]; ld.param.u32 %seg,[p_seg]; ld.param.f32 %eps,[p_eps];\n" +
  " mov.u32 %lane,%laneid; mov.u32 %row,%ctaid.x; mov.f32 %sum,0f00000000;\n" +
  " mul.lo.u32 %base,%row,%seg; mov.u32 %i,%lane;\n" +
  "SUM: setp.ge.u32 %p,%i,%seg; @%p bra ENDSUM;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa]; mul.f32 %x,%x,%x; add.f32 %sum,%sum,%x;\n" +
  " add.u32 %i,%i,32; bra SUM;\n" +
  "ENDSUM:\n" +
  " shfl.sync.down.b32 %t,%sum,16,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,8,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,4,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,2,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.down.b32 %t,%sum,1,31,0xffffffff; add.f32 %sum,%sum,%t;\n" +
  " shfl.sync.idx.b32 %sum,%sum,0,31,0xffffffff;\n" +
  " cvt.rn.f32.u32 %mean,%seg; div.rn.f32 %mean,%sum,%mean;\n" +
  " add.f32 %mean,%mean,%eps; rsqrt.approx.f32 %inv,%mean;\n" +
  " mov.u32 %i,%lane;\n" +
  "WR: setp.ge.u32 %p,%i,%seg; @%p bra ENDWR;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%px,%ro; ld.global.f32 %x,[%pa];\n" +
  " add.u64 %pa,%pz,%ro; ld.global.f32 %zv,[%pa];\n" +
  " mul.lo.u32 %off,%i,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%pw,%ro; ld.global.f32 %wv,[%pa];\n" +
  " mul.f32 %y,%x,%inv; mul.f32 %y,%y,%wv;\n" +
  " neg.f32 %e,%zv; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %si,%d; mul.f32 %y,%y,%zv; mul.f32 %y,%y,%si;\n" +
  " add.u32 %off,%base,%i; mul.lo.u32 %off,%off,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %pa,%py,%ro; st.global.f32 [%pa],%y;\n" +
  " add.u32 %i,%i,32; bra WR;\n" +
  "ENDWR: ret;\n}"
