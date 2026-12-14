///| Split the interleaved [q_h | gate_h] query projection into two
///| contiguous per-head vectors. One block per head, block = head_dim
///| threads: h = blockIdx.x, d = threadIdx.x; s2 = 2*head_dim;
///|   q_out[h*hd+d] = qf[h*s2+d]      g_out[h*hd+d] = qf[h*s2+hd+d]
///| Each of the three accesses uses its own address register: the earlier
///| version accumulated one pointer register across loads and read the
///| gate half from the wrong element.
pub const PTX_QGATE_SPLIT : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry qgate_split(.param .u64 p_qf,.param .u64 p_q,.param .u64 p_g," +
  ".param .u32 p_hd,.param .u32 p_s2){\n" +
  " .reg .pred %p; .reg .u32 %hd,%s2,%h,%d,%o1,%o2,%o3; " +
  ".reg .u64 %pqf,%pqA,%pgA,%pq,%pg,%a1; .reg .f32 %vq,%vg;\n" +
  " ld.param.u64 %pqf,[p_qf]; ld.param.u64 %pq,[p_q]; ld.param.u64 %pg,[p_g];\n" +
  " ld.param.u32 %hd,[p_hd]; ld.param.u32 %s2,[p_s2];\n" +
  " mov.u32 %h,%ctaid.x; mov.u32 %d,%tid.x;\n" +
  " mad.lo.u32 %o1,%h,%s2,%d; mul.lo.u32 %o1,%o1,4;\n" +
  " mad.lo.u32 %o3,%h,%s2,%hd; add.u32 %o3,%o3,%d; mul.lo.u32 %o3,%o3,4;\n" +
  " mul.lo.u32 %o2,%h,%hd; add.u32 %o2,%o2,%d; mul.lo.u32 %o2,%o2,4;\n" +
  " mov.u64 %pqA,%pqf; cvt.u64.u32 %a1,%o1; add.u64 %pqA,%pqA,%a1; ld.global.f32 %vq,[%pqA];\n" +
  " mov.u64 %pgA,%pqf; cvt.u64.u32 %a1,%o3; add.u64 %pgA,%pgA,%a1; ld.global.f32 %vg,[%pgA];\n" +
  " cvt.u64.u32 %a1,%o2; add.u64 %pq,%pq,%a1; st.global.f32 [%pq],%vq;\n" +
  " add.u64 %pg,%pg,%a1; st.global.f32 [%pg],%vg;\n" +
  " ret;\n}"

///| Write the current token K/V into the cache. K layout [kh][t][d],
///| V layout [kh][d][t] (transposed so the weighted sum is a row-major GEMV).
///| One block per kv head, block = head_dim threads: kh = blockIdx.x,
///| d = threadIdx.x.
///|   K[kh][pos][d] = k[kh*hd+d]      V[kh][d][pos] = v[kh*hd+d]
pub const PTX_KV_WRITE : String =
  ".version 8.0\n.target sm_90\n.address_size 64\n" +
  ".visible .entry kv_write(.param .u64 p_kk,.param .u64 p_kv,.param .u64 p_k," +
  ".param .u64 p_v,.param .u32 p_pos,.param .u32 p_seq,.param .u32 p_hd){\n" +
  " .reg .pred %p; .reg .u32 %pos,%seq,%hd,%kh,%d,%o1,%o2; " +
  ".reg .u64 %pkk,%pkv,%pk,%pv,%a0,%a1; .reg .f32 %x,%y;\n" +
  " ld.param.u64 %pkk,[p_kk]; ld.param.u64 %pkv,[p_kv]; ld.param.u64 %pk,[p_k];\n" +
  " ld.param.u64 %pv,[p_v]; ld.param.u32 %pos,[p_pos]; ld.param.u32 %seq,[p_seq];\n" +
  " ld.param.u32 %hd,[p_hd];\n" +
  " mov.u32 %kh,%ctaid.x; mov.u32 %d,%tid.x;\n" +
  " mad.lo.u32 %o1,%kh,%hd,%d; mul.lo.u32 %o1,%o1,4;\n" +
  " cvt.u64.u32 %a0,%o1; add.u64 %pk,%pk,%a0; add.u64 %pv,%pv,%a0;\n" +
  " ld.global.f32 %x,[%pk]; ld.global.f32 %y,[%pv];\n" +
  " mul.lo.u32 %o1,%kh,%seq; mul.lo.u32 %o1,%o1,%hd; mad.lo.u32 %o1,%pos,%hd,%o1; add.u32 %o1,%o1,%d;\n" +
  " mul.lo.u32 %o1,%o1,4; cvt.u64.u32 %a1,%o1; add.u64 %pkk,%pkk,%a1;\n" +
  " st.global.f32 [%pkk],%x;\n" +
  " mul.lo.u32 %o2,%kh,%hd; mul.lo.u32 %o2,%o2,%seq; mad.lo.u32 %o2,%d,%seq,%o2; add.u32 %o2,%o2,%pos;\n" +
  " mul.lo.u32 %o2,%o2,4; cvt.u64.u32 %a1,%o2; add.u64 %pkv,%pkv,%a1;\n" +
  " st.global.f32 [%pkv],%y;\n" +
  " ret;\n}"