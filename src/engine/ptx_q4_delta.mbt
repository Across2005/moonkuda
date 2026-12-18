///| L39 T4: qwen4exp SSM delta-step kernel (device-resident 128x128 state).
///|
///| State is stored TRANSPOSED on device: T[head][i][j] = S_host[head][j][i],
///| so consecutive lanes j (threads in a block) touch consecutive floats of a
///| row for each key index i — coalesced global loads/stores.
///|
///| Grid.x = heads, blockDim.x = s. Thread j owns value row j of its head and
///| scans i = 0..s-1 in the same order as host q4_delta_step:
///|   pass1: a = T[i,j]*decay; T[i,j] = a; sk += a * k[i]
///|   d = (v[j] - sk) * beta
///|   pass2: upd = T[i,j] + k[i]*d; T[i,j] = upd; acc += upd * q[i]
///|   out[j] = acc * scale
///| Params: p_S (state, heads*s*s floats), p_q (hk*s), p_k (hk*s), p_v (heads*s),
///| p_bg ([beta[heads], decay[heads], scale]), p_out (heads*s), p_s, p_hk.
pub const PTX_Q4_DELTA_STEP : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry q4_delta_step(.param .u64 p_S,.param .u64 p_q,.param .u64 p_k,.param .u64 p_v,.param .u64 p_bg,.param .u64 p_out,.param .u32 p_s,.param .u32 p_hk){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %s,%hk,%heads,%head,%j,%kh,%i,%u,%c1,%c4;\n" +
  " .reg .u64 %pS,%pq,%pk,%pv,%pbg,%pout,%base,%ptr,%sp,%kp,%qp,%qptr,%kptr,%vptr,%opt,%off,%stride;\n" +
  " .reg .f32 %sk,%d,%decay,%beta,%scale,%a,%kv,%qv,%vv,%upd,%acc;\n" +
  " ld.param.u64 %pS,[p_S]; ld.param.u64 %pq,[p_q]; ld.param.u64 %pk,[p_k];\n" +
  " ld.param.u64 %pv,[p_v]; ld.param.u64 %pbg,[p_bg]; ld.param.u64 %pout,[p_out];\n" +
  " ld.param.u32 %s,[p_s]; ld.param.u32 %hk,[p_hk];\n" +
  " mov.u32 %c1,1; mov.u32 %c4,4;\n" +
  " mov.u32 %head,%ctaid.x; mov.u32 %j,%tid.x; mov.u32 %heads,%nctaid.x;\n" +
  " rem.u32 %kh,%head,%hk;\n" +
  " mul.lo.u32 %u,%head,%s; mul.lo.u32 %u,%u,%s; mul.lo.u32 %u,%u,%c4; cvt.u64.u32 %off,%u; add.u64 %base,%pS,%off;\n" +
  " mul.lo.u32 %u,%kh,%s; mul.lo.u32 %u,%u,%c4; cvt.u64.u32 %off,%u; add.u64 %qptr,%pq,%off; add.u64 %kptr,%pk,%off;\n" +
  " mul.lo.u32 %u,%head,%s; add.u32 %u,%u,%j; mul.lo.u32 %u,%u,%c4; cvt.u64.u32 %off,%u; add.u64 %vptr,%pv,%off; add.u64 %opt,%pout,%off;\n" +
  " mul.lo.u32 %u,%head,%c4; cvt.u64.u32 %off,%u; add.u64 %off,%off,%pbg; ld.global.f32 %beta,[%off];\n" +
  " add.u32 %u,%heads,%head; mul.lo.u32 %u,%u,%c4; cvt.u64.u32 %off,%u; add.u64 %off,%off,%pbg; ld.global.f32 %decay,[%off];\n" +
  " shl.b32 %u,%heads,%c1; mul.lo.u32 %u,%u,%c4; cvt.u64.u32 %off,%u; add.u64 %off,%off,%pbg; ld.global.f32 %scale,[%off];\n" +
  " mul.lo.u32 %u,%j,%c4; cvt.u64.u32 %off,%u; add.u64 %ptr,%base,%off;\n" +
  " mul.lo.u32 %u,%s,%c4; cvt.u64.u32 %stride,%u;\n" +
  " mov.f32 %sk,0f00000000; mov.u32 %i,0; mov.u64 %sp,%ptr; mov.u64 %kp,%kptr;\n" +
  "L1: setp.ge.u32 %p,%i,%s; @%p bra E1;\n" +
  " ld.global.f32 %a,[%sp]; mul.f32 %a,%a,%decay; st.global.f32 [%sp],%a;\n" +
  " ld.global.f32 %kv,[%kp]; fma.rn.f32 %sk,%a,%kv,%sk;\n" +
  " add.u64 %sp,%sp,%stride; add.u64 %kp,%kp,4; add.u32 %i,%i,%c1; bra L1;\n" +
  "E1: ld.global.f32 %vv,[%vptr]; sub.f32 %vv,%vv,%sk; mul.f32 %d,%vv,%beta;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %i,0; mov.u64 %sp,%ptr; mov.u64 %kp,%kptr; mov.u64 %qp,%qptr;\n" +
  "L2: setp.ge.u32 %p,%i,%s; @%p bra E2;\n" +
  " ld.global.f32 %a,[%sp]; ld.global.f32 %kv,[%kp]; fma.rn.f32 %upd,%kv,%d,%a;\n" +
  " st.global.f32 [%sp],%upd; ld.global.f32 %qv,[%qp]; fma.rn.f32 %acc,%upd,%qv,%acc;\n" +
  " add.u64 %sp,%sp,%stride; add.u64 %kp,%kp,4; add.u64 %qp,%qp,4; add.u32 %i,%i,%c1; bra L2;\n" +
  "E2: mul.f32 %acc,%acc,%scale; st.global.f32 [%opt],%acc;\n" +
  " ret;\n" +
  "}\n"
