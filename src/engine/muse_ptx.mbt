///| Muse Glimmer 1.5 (muse-glimmer) device kernels.
///|
///| The model uses interleaved (ggml NORM) RoPE on SWA layers only, a
///| sigmoid attention-output gate, and K/V cache layout [kv_head][cap][hd].

///| Interleaved Rotary over one 128-dim head. Pairs are adjacent
///| (2*p, 2*p+1); the cos/sin table row `pos` has `half` entries with the
///| same frequency progression as the NeoX tables (base^(-2/hd) per pair).
///| Grid = n_heads, block = half threads (one thread per pair).
///| params: p_x, p_y, p_cos, p_sin (u64); p_pos, p_hd, p_half (u32).
pub const PTX_MUSE_ROPE_INTERLEAVED : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry muse_rope_interleaved(.param .u64 p_x,.param .u64 p_y," +
  ".param .u64 p_cos,.param .u64 p_sin,.param .u32 p_pos," +
  ".param .u32 p_hd,.param .u32 p_half){\n" +
  " .reg .pred %q;\n" +
  " .reg .u32 %h,%pid,%pos,%hd,%half,%base,%idx0,%idx1,%tab,%o;\n" +
  " .reg .u64 %px,%py,%pc,%ps,%a0,%a1,%ac,%a;\n" +
  " .reg .f32 %x0,%x1,%c,%s,%y0,%y1;\n" +
  " ld.param.u64 %px,[p_x]; ld.param.u64 %py,[p_y];\n" +
  " ld.param.u64 %pc,[p_cos]; ld.param.u64 %ps,[p_sin];\n" +
  " ld.param.u32 %pos,[p_pos]; ld.param.u32 %hd,[p_hd];\n" +
  " ld.param.u32 %half,[p_half];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %pid,%tid.x;\n" +
  " setp.ge.u32 %q,%pid,%half; @%q bra DONE;\n" +
  " mul.lo.u32 %base,%h,%hd;\n" +
  " add.u32 %idx0,%pid,%pid; add.u32 %idx0,%base,%idx0;\n" +
  " add.u32 %idx1,%idx0,1;\n" +
  " mul.lo.u32 %o,%idx0,4; cvt.u64.u32 %a0,%o;\n" +
  " mul.lo.u32 %o,%idx1,4; cvt.u64.u32 %a1,%o;\n" +
  " mul.lo.u32 %tab,%pos,%half; add.u32 %tab,%tab,%pid;\n" +
  " mul.lo.u32 %o,%tab,4; cvt.u64.u32 %ac,%o;\n" +
  " add.u64 %a,%px,%a0; ld.global.f32 %x0,[%a];\n" +
  " add.u64 %a,%px,%a1; ld.global.f32 %x1,[%a];\n" +
  " add.u64 %a,%pc,%ac; ld.global.f32 %c,[%a];\n" +
  " add.u64 %a,%ps,%ac; ld.global.f32 %s,[%a];\n" +
  " mul.f32 %y0,%x0,%c; mul.f32 %y1,%x1,%s; sub.f32 %y0,%y0,%y1;\n" +
  " mul.f32 %y1,%x1,%c; fma.rn.f32 %y1,%x0,%s,%y1;\n" +
  " add.u64 %a,%py,%a0; st.global.f32 [%a],%y0;\n" +
  " add.u64 %a,%py,%a1; st.global.f32 [%a],%y1;\n" +
  "DONE: ret;\n}\n"

///| KV write into [kv_head][cap][hd] F32 caches (K and V same layout).
///| Grid = n_kv_heads, block = head_dim.
///| params: p_k, p_v, p_kk, p_kv (u64); p_pos, p_cap, p_hd (u32).
pub const PTX_MUSE_KV_WRITE : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry muse_kv_write(.param .u64 p_k,.param .u64 p_v," +
  ".param .u64 p_kk,.param .u64 p_kv,.param .u32 p_pos," +
  ".param .u32 p_cap,.param .u32 p_hd){\n" +
  " .reg .pred %q;\n" +
  " .reg .u32 %kh,%d,%pos,%cap,%hd,%o,%t;\n" +
  " .reg .u64 %pk,%pv,%pkk,%pkv,%ro,%a;\n" +
  " .reg .f32 %x,%y;\n" +
  " ld.param.u64 %pk,[p_k]; ld.param.u64 %pv,[p_v];\n" +
  " ld.param.u64 %pkk,[p_kk]; ld.param.u64 %pkv,[p_kv];\n" +
  " ld.param.u32 %pos,[p_pos]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %hd,[p_hd];\n" +
  " mov.u32 %kh,%ctaid.x; mov.u32 %d,%tid.x;\n" +
  " setp.ge.u32 %q,%d,%hd; @%q bra DONE;\n" +
  " mul.lo.u32 %o,%kh,%hd; add.u32 %o,%o,%d; mul.lo.u32 %o,%o,4;\n" +
  " cvt.u64.u32 %ro,%o;\n" +
  " add.u64 %a,%pk,%ro; ld.global.f32 %x,[%a];\n" +
  " add.u64 %a,%pv,%ro; ld.global.f32 %y,[%a];\n" +
  " mul.lo.u32 %t,%kh,%cap; add.u32 %t,%t,%pos; mul.lo.u32 %t,%t,%hd;\n" +
  " add.u32 %t,%t,%d; mul.lo.u32 %t,%t,4; cvt.u64.u32 %ro,%t;\n" +
  " add.u64 %a,%pkk,%ro; st.global.f32 [%a],%x;\n" +
  " add.u64 %a,%pkv,%ro; st.global.f32 [%a],%y;\n" +
  "DONE: ret;\n}\n"

///| Attention output gate: out[i] = attn[i] * sigmoid(gate[i]).
///| One thread per element (grid = grid_for(n, 256)).
///| params: p_a, p_g, p_o (u64); p_n (u32).
pub const PTX_MUSE_GATE_MUL : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry muse_gate_mul(.param .u64 p_a,.param .u64 p_g," +
  ".param .u64 p_o,.param .u32 p_n){\n" +
  " .reg .pred %q; .reg .u32 %i,%n,%o,%bid,%nt;\n" +
  " .reg .u64 %pa,%pg,%po,%ro;\n" +
  " .reg .f32 %a,%g,%e,%d,%s,%r;\n" +
  " ld.param.u64 %pa,[p_a]; ld.param.u64 %pg,[p_g]; ld.param.u64 %po,[p_o];\n" +
  " ld.param.u32 %n,[p_n];\n" +
  " mov.u32 %bid,%ctaid.x; mov.u32 %nt,%ntid.x; mov.u32 %i,%tid.x;\n" +
  " mad.lo.u32 %i,%bid,%nt,%i;\n" +
  " setp.ge.u32 %q,%i,%n; @%q bra DONE;\n" +
  " mul.lo.u32 %o,%i,4; cvt.u64.u32 %ro,%o;\n" +
  " add.u64 %pa,%pa,%ro; add.u64 %pg,%pg,%ro; add.u64 %po,%po,%ro;\n" +
  " ld.global.f32 %a,[%pa]; ld.global.f32 %g,[%pg];\n" +
  " neg.f32 %e,%g; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %d,%e,0f3F800000; rcp.approx.f32 %s,%d;\n" +
  " mul.f32 %r,%a,%s;\n" +
  " st.global.f32 [%po],%r;\n" +
  "DONE: ret;\n}\n"
