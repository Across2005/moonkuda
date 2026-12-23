///| Paged KV kernels for Gemma4/MedGemma (L45 P4).
///|
///| Page geometry: P = 16 tokens per page, one page pair holds K then V for
///| a layer in layout [nkv][P][hd] (plane_bytes = nkv*16*hd*4).
///| A per-layer u64 table maps a logical block index `b & (table_size-1)`
///| (table sizes are powers of two, >= ceil((window + prefill_chunk)/16) + 1
///| for SWA and >= ceil(kv_cap/16) for full) to the page-pair base pointer;
///| kernels index tables and 16-token page offsets with bit masks, avoiding
///| runtime divisions. Wrapped SWA blocks reuse the same physical page after
///| the old tokens leave the sliding window, and layer page buffers are
///| contiguous for flat-like cache locality.

///| Paged KV write: grid = (nkv, n_tok), block = hd threads.
///| params: p_tab, p_k, p_v, p_base, p_tsz, p_plane, p_hd.
pub const PTX_G4_KV_WRITE_PAGED : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry kv_write_paged_g4(.param .u64 p_tab,.param .u64 p_k," +
  ".param .u64 p_v,.param .u32 p_base,.param .u32 p_tsz," +
  ".param .u32 p_plane,.param .u32 p_hd){\n" +
  " .reg .pred %p;\n" +
  " .reg .u32 %kh,%nkv,%t,%d,%pos,%blk,%off,%idx,%tsz,%plane,%hd,%base,%o1,%o2,%tmp;\n" +
  " .reg .u32 %c1,%c4,%c8,%c16;\n" +
  " .reg .u64 %ptab,%pk,%pv,%pp,%a,%ro;\n" +
  " .reg .f32 %x,%y;\n" +
  " mov.u32 %c1,1; mov.u32 %c4,4; mov.u32 %c8,8; mov.u32 %c16,16;\n" +
  " ld.param.u64 %ptab,[p_tab]; ld.param.u64 %pk,[p_k]; ld.param.u64 %pv,[p_v];\n" +
  " ld.param.u32 %base,[p_base]; ld.param.u32 %tsz,[p_tsz];\n" +
  " ld.param.u32 %plane,[p_plane]; ld.param.u32 %hd,[p_hd];\n" +
  " mov.u32 %kh,%ctaid.x; mov.u32 %t,%ctaid.y; mov.u32 %d,%tid.x;\n" +
  " mov.u32 %nkv,%nctaid.x;\n" +
  " setp.ge.u32 %p,%d,%hd; @%p bra DONE;\n" +
  " add.u32 %pos,%base,%t;\n" +
  " shr.u32 %blk,%pos,%c4;\n" +
  " and.b32 %off,%pos,15;\n" +
  " sub.u32 %tmp,%tsz,%c1; and.b32 %idx,%blk,%tmp;\n" +
  " mul.lo.u32 %o1,%idx,%c8;\n" +
  " cvt.u64.u32 %ro,%o1; add.u64 %a,%ptab,%ro; ld.global.u64 %pp,[%a];\n" +
  " mul.lo.u32 %o1,%t,%nkv; add.u32 %o1,%o1,%kh; mul.lo.u32 %o1,%o1,%hd;\n" +
  " add.u32 %o1,%o1,%d; mul.lo.u32 %o1,%o1,%c4;\n" +
  " cvt.u64.u32 %ro,%o1;\n" +
  " add.u64 %a,%pk,%ro; ld.global.f32 %x,[%a];\n" +
  " add.u64 %a,%pv,%ro; ld.global.f32 %y,[%a];\n" +
  " mul.lo.u32 %o2,%kh,%c16; add.u32 %o2,%o2,%off; mul.lo.u32 %o2,%o2,%hd;\n" +
  " add.u32 %o2,%o2,%d; mul.lo.u32 %o2,%o2,%c4;\n" +
  " cvt.u64.u32 %ro,%o2; add.u64 %a,%pp,%ro; st.global.f32 [%a],%x;\n" +
  " add.u32 %o2,%o2,%plane; cvt.u64.u32 %ro,%o2; add.u64 %a,%pp,%ro;\n" +
  " st.global.f32 [%a],%y;\n" +
  "DONE: ret;\n}\n"

///| Paged FlashAttention prefill: causal + SWA window + GQA online softmax,
///| one block per (head, token), blockDim = head_dim.
///| Q/O token-major [n_tok][nh][hd]; KV page pairs via table p_tab.
///| params: p_q,p_o,p_tab (u64),
///|   p_base,p_tsz,p_hd,p_group,p_nh,p_is_swa,p_window,p_plane (u32),
///|   p_scale (f32).
pub const PTX_G4_ATTN_PAGED_FLASH : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_g4_paged_flash(.param .u64 p_q,.param .u64 p_o," +
  ".param .u64 p_tab,.param .u32 p_base,.param .u32 p_tsz," +
  ".param .u32 p_hd,.param .u32 p_group,.param .u32 p_nh," +
  ".param .u32 p_is_swa,.param .u32 p_window,.param .u32 p_plane," +
  ".param .f32 p_scale){\n" +
  " .reg .pred %p,%pl,%pg,%pnew;\n" +
  " .reg .u32 %h,%kh,%t,%pos,%npos,%start,%base,%hd,%group,%nh;\n" +
  " .reg .u32 %is_swa,%window,%m,%mend,%d,%lane,%wid,%nwarp,%w,%tmp,%slot,%sbase,%sptr;\n" +
  " .reg .u32 %tsz,%plane,%blk,%idx,%off,%pgoff;\n" +
  " .reg .u32 %c0,%c1,%c4,%c5,%c8,%c16,%c32;\n" +
  " .reg .u64 %qbase,%obase,%ptab,%pp,%a,%ro;\n" +
  " .reg .f32 %qv,%acc,%mx,%lsum,%score,%part,%tf,%kv,%vv,%e,%sc,%inv,%out,%sum,%redv;\n" +
  " .shared .align 4 .f32 red[64];\n" +
  " .shared .align 8 .u64 pps;\n" +
  " mov.u32 %c0,0; mov.u32 %c1,1; mov.u32 %c4,4; mov.u32 %c5,5;\n" +
  " mov.u32 %c8,8; mov.u32 %c16,16; mov.u32 %c32,32;\n" +
  " ld.param.u64 %qbase,[p_q]; ld.param.u64 %obase,[p_o];\n" +
  " ld.param.u64 %ptab,[p_tab];\n" +
  " ld.param.u32 %base,[p_base]; ld.param.u32 %tsz,[p_tsz];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %group,[p_group];\n" +
  " ld.param.u32 %nh,[p_nh]; ld.param.u32 %is_swa,[p_is_swa];\n" +
  " ld.param.u32 %window,[p_window]; ld.param.u32 %plane,[p_plane];\n" +
  " ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %t,%ctaid.y; mov.u32 %d,%tid.x;\n" +
  " setp.ge.u32 %p,%d,%hd; @%p bra DONE;\n" +
  " div.u32 %kh,%h,%group;\n" +
  " mov.u32 %lane,%laneid;\n" +
  " shr.u32 %wid,%d,%c5;\n" +
  " mov.u32 %nwarp,%hd; shr.u32 %nwarp,%nwarp,%c5;\n" +
  " mov.u32 %sbase,red;\n" +
  " mov.u32 %sptr,pps;\n" +
  " mul.lo.u32 %tmp,%t,%nh; add.u32 %tmp,%tmp,%h; mul.lo.u32 %tmp,%tmp,%hd;\n" +
  " add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%qbase,%ro; ld.global.f32 %qv,[%a];\n" +
  " mul.lo.u32 %tmp,%t,%nh; add.u32 %tmp,%tmp,%h; mul.lo.u32 %tmp,%tmp,%hd;\n" +
  " add.u32 %tmp,%tmp,%d; mul.lo.u32 %tmp,%tmp,%c4; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %obase,%obase,%ro;\n" +
  " add.u32 %pos,%base,%t;\n" +
  " add.u32 %npos,%pos,%c1;\n" +
  " mov.u32 %start,%c0;\n" +
  " setp.ne.u32 %p,%is_swa,%c0;\n" +
  " setp.gt.u32 %pg,%npos,%window;\n" +
  " and.pred %p,%p,%pg;\n" +
  " @%p sub.u32 %start,%npos,%window;\n" +
  " mov.f32 %mx,0fFF7FFFFF;\n" +
  " mov.f32 %lsum,0f00000000;\n" +
  " mov.f32 %acc,0f00000000;\n" +
  " mov.u32 %m,%start;\n" +
  // Page-table index starts at (start>>4) % tsz and advances by one per
  // page with wrap, so the inner loops contain no integer remainder.
  " mov.u32 %blk,%m; shr.u32 %blk,%blk,%c4;\n" +
  " sub.u32 %tmp,%tsz,%c1; and.b32 %idx,%blk,%tmp;\n" +
  "PLOOP: setp.ge.u32 %p,%m,%npos; @%p bra ENDLOOP;\n" +
  " mov.u32 %blk,%m; shr.u32 %blk,%blk,%c4;\n" +
  // Table lookup once per block per page: only thread 0 loads the entry and
  // broadcasts it through shared memory (all threads share the same pos).
  " setp.eq.u32 %pl,%d,%c0;\n" +
  " @!%pl bra PWAIT;\n" +
  " mul.lo.u32 %tmp,%idx,%c8; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%ptab,%ro; ld.global.u64 %pp,[%a];\n" +
  " st.shared.u64 [%sptr],%pp;\n" +
  "PWAIT:\n" +
  " bar.sync 0;\n" +
  " ld.shared.u64 %pp,[%sptr];\n" +
  " add.u32 %idx,%idx,%c1; setp.eq.u32 %pl,%idx,%tsz;\n" +
  " selp.u32 %idx,%c0,%idx,%pl;\n" +
  " add.u32 %mend,%blk,%c1; mul.lo.u32 %mend,%mend,%c16;\n" +
  " setp.gt.u32 %p,%mend,%npos; mov.u32 %tmp,%npos;\n" +
  " selp.u32 %mend,%tmp,%mend,%p;\n" +
  "LOOP: setp.ge.u32 %p,%m,%mend; @%p bra PLOOP;\n" +
  " and.b32 %off,%m,15;\n" +
  " mul.lo.u32 %pgoff,%kh,%c16; add.u32 %pgoff,%pgoff,%off;\n" +
  " mul.lo.u32 %pgoff,%pgoff,%hd; add.u32 %pgoff,%pgoff,%d;\n" +
  " mul.lo.u32 %pgoff,%pgoff,%c4;\n" +
  " cvt.u64.u32 %ro,%pgoff; add.u64 %a,%pp,%ro; ld.global.f32 %kv,[%a];\n" +
  " mul.f32 %part,%qv,%kv;\n" +
  " shfl.sync.down.b32 %tf,%part,16,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,8,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,4,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,2,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " shfl.sync.down.b32 %tf,%part,1,31,0xffffffff; add.f32 %part,%part,%tf;\n" +
  " setp.eq.u32 %pl,%lane,%c0;\n" +
  " and.b32 %slot,%m,%c1; mul.lo.u32 %slot,%slot,%c32; add.u32 %slot,%slot,%wid;\n" +
  " mul.lo.u32 %tmp,%slot,%c4; add.u32 %tmp,%tmp,%sbase;\n" +
  " @%pl st.shared.f32 [%tmp],%part;\n" +
  " bar.sync 0;\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %w,%c0;\n" +
  "RLOOP: setp.ge.u32 %p,%w,%nwarp; @%p bra REND;\n" +
  " and.b32 %slot,%m,%c1; mul.lo.u32 %slot,%slot,%c32; add.u32 %slot,%slot,%w;\n" +
  " mul.lo.u32 %tmp,%slot,%c4; add.u32 %tmp,%tmp,%sbase;\n" +
  " ld.shared.f32 %redv,[%tmp]; add.f32 %sum,%sum,%redv;\n" +
  " add.u32 %w,%w,%c1; bra RLOOP;\n" +
  "REND:\n" +
  " mul.f32 %score,%sum,%sc;\n" +
  " add.u32 %tmp,%pgoff,%plane; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%pp,%ro; ld.global.f32 %vv,[%a];\n" +
  " setp.gt.f32 %pnew,%score,%mx;\n" +
  " @%pnew bra NEWMAX;\n" +
  " sub.f32 %e,%score,%mx; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " add.f32 %lsum,%lsum,%e;\n" +
  " fma.rn.f32 %acc,%e,%vv,%acc;\n" +
  " bra NEXTM;\n" +
  "NEWMAX:\n" +
  " sub.f32 %e,%mx,%score; mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " mul.f32 %lsum,%lsum,%e; add.f32 %lsum,%lsum,0f3F800000;\n" +
  " mul.f32 %acc,%acc,%e; add.f32 %acc,%acc,%vv;\n" +
  " mov.f32 %mx,%score;\n" +
  "NEXTM:\n" +
  " add.u32 %m,%m,%c1; bra LOOP;\n" +
  "ENDLOOP:\n" +
  " rcp.approx.f32 %inv,%lsum;\n" +
  " mul.f32 %out,%acc,%inv;\n" +
  " st.global.f32 [%obase],%out;\n" +
  "DONE: ret;\n}\n"

///| Paged decode attention (single token): scores -> softmax -> weighted sum
///| with the same summation order as PTX_ATTN_G4_V, reading K/V through the
///| layer page table. Grid = n_heads, block = 32, one warp per head.
///| params: p_q,p_o,p_sc,p_pr,p_tab (u64),
///|   p_npos,p_cap,p_tsz,p_hd,p_group,p_start,p_plane (u32), p_scale (f32).
pub const PTX_G4_ATTN_PAGED_DECODE : String =
  ".version 8.0\n" +
  ".target sm_90\n" +
  ".address_size 64\n" +
  ".visible .entry attn_g4_paged_decode(.param .u64 p_q,.param .u64 p_o," +
  ".param .u64 p_sc,.param .u64 p_pr,.param .u64 p_tab," +
  ".param .u32 p_npos,.param .u32 p_cap,.param .u32 p_tsz," +
  ".param .u32 p_hd,.param .u32 p_group,.param .u32 p_start," +
  ".param .u32 p_plane,.param .f32 p_scale){\n" +
  " .reg .pred %p,%pl;\n" +
  " .reg .u32 %h,%kh,%lane,%m,%mend,%d,%j,%npos,%cap,%hd,%group,%start,%t,%off,%tmp;\n" +
  " .reg .u32 %tsz,%plane,%blk,%idx,%poff;\n" +
  " .reg .u32 %c1,%c4,%c8,%c16,%c32;\n" +
  " .reg .u64 %qbase,%obase,%scbase,%prbase,%tab,%pp,%a,%ro;\n" +
  " .reg .f32 %acc,%qv,%kv,%score,%mx,%e,%sum,%inv,%x,%v,%out,%sc;\n" +
  " mov.u32 %c1,1; mov.u32 %c4,4; mov.u32 %c8,8; mov.u32 %c16,16; mov.u32 %c32,32;\n" +
  " ld.param.u64 %qbase,[p_q]; ld.param.u64 %obase,[p_o];\n" +
  " ld.param.u64 %scbase,[p_sc]; ld.param.u64 %prbase,[p_pr];\n" +
  " ld.param.u64 %tab,[p_tab];\n" +
  " ld.param.u32 %npos,[p_npos]; ld.param.u32 %cap,[p_cap];\n" +
  " ld.param.u32 %tsz,[p_tsz]; ld.param.u32 %hd,[p_hd];\n" +
  " ld.param.u32 %group,[p_group]; ld.param.u32 %start,[p_start];\n" +
  " ld.param.u32 %plane,[p_plane]; ld.param.f32 %sc,[p_scale];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %lane,%laneid;\n" +
  " div.u32 %kh,%h,%group;\n" +
  " mul.lo.u32 %t,%h,%hd; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %qbase,%qbase,%ro; add.u64 %obase,%obase,%ro;\n" +
  " mul.lo.u32 %t,%h,%cap; mul.lo.u32 %off,%t,4; cvt.u64.u32 %ro,%off;\n" +
  " add.u64 %scbase,%scbase,%ro; add.u64 %prbase,%prbase,%ro;\n" +
  " setp.ge.u32 %p,%start,%npos; mov.u32 %tmp,%npos;\n" +
  " selp.u32 %start,%tmp,%start,%p;\n" +
  " mov.f32 %mx,0fFF7FFFFF; mov.u32 %m,%start;\n" +
  "SLP: setp.ge.u32 %p,%m,%npos; @%p bra SD;\n" +
  " mov.u32 %blk,%m; shr.u32 %blk,%blk,%c4;\n" +
  " sub.u32 %tmp,%tsz,%c1; and.b32 %idx,%blk,%tmp;\n" +
  " mul.lo.u32 %tmp,%idx,%c8; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%tab,%ro; ld.global.u64 %pp,[%a];\n" +
  " add.u32 %mend,%blk,%c1; mul.lo.u32 %mend,%mend,%c16;\n" +
  " setp.gt.u32 %p,%mend,%npos; mov.u32 %tmp,%npos;\n" +
  " selp.u32 %mend,%tmp,%mend,%p;\n" +
  "SL: setp.ge.u32 %p,%m,%mend; @%p bra SLP;\n" +
  " and.b32 %off,%m,15;\n" +
  " mul.lo.u32 %poff,%kh,%c16; add.u32 %poff,%poff,%off;\n" +
  " mul.lo.u32 %poff,%poff,%hd; mul.lo.u32 %poff,%poff,%c4;\n" +
  " mov.f32 %acc,0f00000000; mov.u32 %j,%lane;\n" +
  "JL: setp.ge.u32 %p,%j,%hd; @%p bra JD;\n" +
  " mul.lo.u32 %off,%j,4; cvt.u64.u32 %ro,%off; add.u64 %a,%qbase,%ro;\n" +
  " ld.global.f32 %qv,[%a];\n" +
  " add.u32 %tmp,%poff,%off; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%pp,%ro; ld.global.f32 %kv,[%a];\n" +
  " fma.rn.f32 %acc,%qv,%kv,%acc;\n" +
  " add.u32 %j,%j,%c32; bra JL;\n" +
  "JD:\n" +
  " shfl.sync.down.b32 %score,%acc,16,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,8,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,4,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,2,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.down.b32 %score,%acc,1,31,0xffffffff; add.f32 %acc,%acc,%score;\n" +
  " shfl.sync.idx.b32 %acc,%acc,0,31,0xffffffff;\n" +
  " mul.f32 %score,%acc,%sc;\n" +
  " setp.eq.u32 %pl,%lane,0;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%scbase,%ro;\n" +
  " @%pl st.global.f32 [%a],%score;\n" +
  " max.f32 %mx,%mx,%score;\n" +
  " add.u32 %m,%m,1; bra SL;\n" +
  "SD:\n" +
  " mov.f32 %sum,0f00000000; mov.u32 %m,%start;\n" +
  "EL: setp.ge.u32 %p,%m,%npos; @%p bra ED;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%scbase,%ro;\n" +
  " ld.global.f32 %x,[%a]; sub.f32 %e,%x,%mx;\n" +
  " mul.f32 %e,%e,0f3FB8AA3B; ex2.approx.f32 %e,%e;\n" +
  " setp.eq.u32 %pl,%lane,0;\n" +
  " add.u64 %a,%prbase,%ro; @%pl st.global.f32 [%a],%e;\n" +
  " add.f32 %sum,%sum,%e;\n" +
  " add.u32 %m,%m,1; bra EL;\n" +
  "ED:\n" +
  " rcp.approx.f32 %inv,%sum;\n" +
  " mov.u32 %j,%lane;\n" +
  "OD: setp.ge.u32 %p,%j,%hd; @%p bra ODONE;\n" +
  " mov.f32 %out,0f00000000; mov.u32 %m,%start;\n" +
  "OMP: setp.ge.u32 %p,%m,%npos; @%p bra OMDONE;\n" +
  " mov.u32 %blk,%m; shr.u32 %blk,%blk,%c4;\n" +
  " sub.u32 %tmp,%tsz,%c1; and.b32 %idx,%blk,%tmp;\n" +
  " mul.lo.u32 %tmp,%idx,%c8; cvt.u64.u32 %ro,%tmp;\n" +
  " add.u64 %a,%tab,%ro; ld.global.u64 %pp,[%a];\n" +
  " add.u32 %mend,%blk,%c1; mul.lo.u32 %mend,%mend,%c16;\n" +
  " setp.gt.u32 %p,%mend,%npos; mov.u32 %tmp,%npos;\n" +
  " selp.u32 %mend,%tmp,%mend,%p;\n" +
  "OM: setp.ge.u32 %p,%m,%mend; @%p bra OMP;\n" +
  " mul.lo.u32 %off,%m,4; cvt.u64.u32 %ro,%off; add.u64 %a,%prbase,%ro;\n" +
  " ld.global.f32 %e,[%a];\n" +
  " and.b32 %off,%m,15;\n" +
  " mul.lo.u32 %poff,%kh,%c16; add.u32 %poff,%poff,%off;\n" +
  " mul.lo.u32 %poff,%poff,%hd; mul.lo.u32 %poff,%poff,%c4;\n" +
  " add.u32 %poff,%poff,%plane;\n" +
  " mul.lo.u32 %tmp,%j,4; add.u32 %poff,%poff,%tmp;\n" +
  " cvt.u64.u32 %ro,%poff; add.u64 %a,%pp,%ro;\n" +
  " ld.global.f32 %v,[%a];\n" +
  " fma.rn.f32 %out,%e,%v,%out;\n" +
  " add.u32 %m,%m,1; bra OM;\n" +
  "OMDONE:\n" +
  " mul.f32 %out,%out,%inv;\n" +
  " mul.lo.u32 %off,%j,4; cvt.u64.u32 %ro,%off; add.u64 %a,%obase,%ro;\n" +
  " st.global.f32 [%a],%out;\n" +
  " add.u32 %j,%j,%c32; bra OD;\n" +
  "ODONE: ret;\n}\n"
