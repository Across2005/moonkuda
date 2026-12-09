///| MoonKUDA engine core: compose the verified operator catalog into a real
///| pre-norm decoder block forward (decode path, single token + KV-cache
///| attention). Every stage runs either as PTX kernels on GPU or as scalar
///| twins in sim mode. A separate pure-MoonBit reference forward is the golden
///| standard, so staged numerical agreement proves the composition itself.

// ---------------------------------------------------------------------------
// Engine: cached kernel functions + device tensor scheduling
// ---------------------------------------------------------------------------

pub struct Engine {
  f_add : UInt64
  f_mul : UInt64
  f_scale : UInt64
  f_silu : UInt64
  f_rope : UInt64
  f_rms : UInt64
  f_sm : UInt64
  f_gemv : UInt64
}

struct Tensor {
  id : UInt64
  host : FixedArray[Float]
  n : Int
}

struct Stage {
  name : String
  data : FixedArray[Float]
}

struct BlockInputs {
  h0 : FixedArray[Float]
  w_norm1 : FixedArray[Float]
  w_norm2 : FixedArray[Float]
  wq : FixedArray[Float]
  wk : FixedArray[Float]
  wv : FixedArray[Float]
  wo : FixedArray[Float]
  wg : FixedArray[Float]
  wu : FixedArray[Float]
  wd : FixedArray[Float]
  q_norm : FixedArray[Float]
  k_norm : FixedArray[Float]
  kc : FixedArray[Float]
  vct : FixedArray[Float]
  cos : FixedArray[Float]
  sin : FixedArray[Float]
  q_dim : Int
}

fn bcheck(label : String, rc : Int) -> Unit {
  if rc != 0 { println("\{label}: rc=\{rc}") }
}

fn zeros(n : Int) -> FixedArray[Float] { FixedArray::make(n, 0.0) }

fn copy_fa(a : FixedArray[Float]) -> FixedArray[Float] {
  let n = a.length()
  let r = zeros(n)
  for i in 0..<n { r[i] = a[i] }
  r
}

fn grid_i(n : Int) -> UInt { ((n + 255) / 256).reinterpret_as_uint() }

fn load_func(kind : KernelKind) -> UInt64 {
  let mo = FixedArray::make(1, 0UL)
  bcheck("load \{name_for(kind)}", ku_module_load_ptx(ptx_for(kind), mo))
  let fo = FixedArray::make(1, 0UL)
  bcheck("getfunc \{name_for(kind)}", ku_module_get_function(mo[0], name_for(kind), fo))
  fo[0]
}

pub fn engine_init() -> Engine {
  {
    f_add: load_func(VecAdd),
    f_mul: load_func(VecMul),
    f_scale: load_func(VecScale),
    f_silu: load_func(Silu),
    f_rope: load_func(Rope),
    f_rms: load_func(Rmsnorm),
    f_sm: load_func(Softmax),
    f_gemv: load_func(Gemv),
  }
}

fn keep(pool : Array[Tensor], host : FixedArray[Float]) -> Tensor {
  let ido = FixedArray::make(1, 0UL)
  bcheck("alloc", ku_mem_alloc((host.length() * 4).to_int64(), ido))
  if !using_sim() {
    bcheck("h2d", ku_memcpy_h2d(ido[0], host, (host.length() * 4).to_int64()))
  }
  let t : Tensor = { id: ido[0], host: host, n: host.length() }
  pool.push(t)
  t
}

fn free_pool(pool : Array[Tensor]) -> Unit {
  for t in pool { bcheck("free", ku_mem_free(t.id)) }
}

///| GPU path: launch one kernel then read its output back into the host mirror.
///| In sim mode this is a no-op — the e_* wrappers call the scalar twins.
fn dispatch(fid : UInt64, y : Tensor, params : Array[UInt64],
            gx : UInt, bx : UInt) -> Unit {
  if !using_sim() {
    let cfg : LaunchCfg = {
      gx: gx, gy: 1U, gz: 1U,
      bx: bx, by: 1U, bz: 1U,
      smem: 0U, params: pack_params(params),
    }
    bcheck("launch", ku_launch(fid, cfg))
    ignore(ku_ctx_sync())
    bcheck("d2h", ku_memcpy_d2h(y.host, y.id, (y.n * 4).to_int64()))
  }
}

// ---- execution primitives: identical host-mirror semantics on both backends ----

///| Push the host mirror back to device after host-side scatter/splice.
///| GPU path only; sim keeps host as the single source of truth.
fn upload(t : Tensor) -> Unit {
  if !using_sim() {
    bcheck("upload h2d", ku_memcpy_h2d(t.id, t.host, (t.n * 4).to_int64()))
  }
}

fn e_add(e : Engine, a : Tensor, b : Tensor, y : Tensor) -> Unit {
  if using_sim() {
    sim_vec_add(a.host, b.host, y.host, y.n)
  } else {
    dispatch(e.f_add, y,
      [ku_handle(a.id), ku_handle(b.id), ku_handle(y.id), y.n.to_uint64()],
      grid_i(y.n), 256U)
  }
}

fn e_mul(e : Engine, a : Tensor, b : Tensor, y : Tensor) -> Unit {
  if using_sim() {
    for i in 0..<y.n { y.host[i] = a.host[i] * b.host[i] }
  } else {
    dispatch(e.f_mul, y,
      [ku_handle(a.id), ku_handle(b.id), ku_handle(y.id), y.n.to_uint64()],
      grid_i(y.n), 256U)
  }
}

fn e_scale(e : Engine, a : Tensor, y : Tensor, alpha : Float) -> Unit {
  if using_sim() {
    for i in 0..<y.n { y.host[i] = a.host[i] * alpha }
  } else {
    let bits = alpha.reinterpret_as_uint().to_uint64()
    dispatch(e.f_scale, y,
      [ku_handle(a.id), ku_handle(y.id), y.n.to_uint64(), bits],
      grid_i(y.n), 256U)
  }
}

fn e_silu(e : Engine, a : Tensor, y : Tensor) -> Unit {
  if using_sim() {
    sim_silu(a.host, y.host, y.n)
  } else {
    dispatch(e.f_silu, y,
      [ku_handle(a.id), ku_handle(y.id), y.n.to_uint64()],
      grid_i(y.n), 256U)
  }
}

fn e_rope(e : Engine, x : Tensor, cos : Tensor, sin : Tensor, y : Tensor) -> Unit {
  let np = y.n / 2
  if using_sim() {
    sim_rope(x.host, cos.host, sin.host, y.host, np)
  } else {
    dispatch(e.f_rope, y,
      [ku_handle(x.id), ku_handle(cos.id), ku_handle(sin.id),
       ku_handle(y.id), np.to_uint64()],
      grid_i(np), 256U)
  }
}

fn e_rms(e : Engine, x : Tensor, w : Tensor, y : Tensor, eps : Float) -> Unit {
  if using_sim() {
    sim_rmsnorm(x.host, w.host, y.host, y.n, eps)
  } else {
    let bits = eps.reinterpret_as_uint().to_uint64()
    dispatch(e.f_rms, y,
      [ku_handle(x.id), ku_handle(w.id), ku_handle(y.id),
       y.n.to_uint64(), bits],
      1U, 32U)
  }
}

fn e_sm(e : Engine, x : Tensor, y : Tensor) -> Unit {
  if using_sim() {
    sim_softmax(x.host, y.host, y.n)
  } else {
    dispatch(e.f_sm, y,
      [ku_handle(x.id), ku_handle(y.id), y.n.to_uint64()],
      1U, 32U)
  }
}

fn e_gemv(e : Engine, mat : Tensor, x : Tensor, y : Tensor, k : Int) -> Unit {
  if using_sim() {
    sim_gemv(mat.host, x.host, y.host, y.n, k)
  } else {
    dispatch(e.f_gemv, y,
      [ku_handle(mat.id), ku_handle(x.id), ku_handle(y.id), k.to_uint64()],
      y.n.reinterpret_as_uint(), 32U)
  }
}

// ---------------------------------------------------------------------------
// Engine forward: pre-norm decoder block, decode path
// ---------------------------------------------------------------------------

fn stamp(trace : Array[Stage], name : String, data : FixedArray[Float]) -> Unit {
  trace.push({ name: name, data: copy_fa(data) })
}

///| Compose the operator catalog into one decoder block forward.
///| Returns the final hidden state; `trace` captures named intermediates.
fn engine_forward(e : Engine, inp : BlockInputs, dim : Int, ffn : Int, seq : Int,
                  eps : Float, n_heads : Int, n_kv_heads : Int, head_dim : Int,
                  trace : Array[Stage]) -> FixedArray[Float] {
  let pool : Array[Tensor] = []
  let q_dim = inp.q_dim
  let kv_dim = n_kv_heads * head_dim
  let group = n_heads / n_kv_heads

  // weights / caches (device-resident for the whole forward)
  let t_h0 = keep(pool, inp.h0)
  let t_wn1 = keep(pool, inp.w_norm1)
  let t_wn2 = keep(pool, inp.w_norm2)
  let t_wq = keep(pool, inp.wq)
  let t_wk = keep(pool, inp.wk)
  let t_wv = keep(pool, inp.wv)
  let t_wo = keep(pool, inp.wo)
  let t_qn = keep(pool, inp.q_norm)
  let t_kn = keep(pool, inp.k_norm)
  let t_wg = keep(pool, inp.wg)
  let t_wu = keep(pool, inp.wu)
  let t_wd = keep(pool, inp.wd)
  ignore(keep(pool, inp.kc))
  ignore(keep(pool, inp.vct))
  let t_cos = keep(pool, inp.cos)
  let t_sin = keep(pool, inp.sin)

  // intermediates
  let t_anorm = keep(pool, zeros(dim))
  let t_q = keep(pool, zeros(q_dim))
  let t_k = keep(pool, zeros(kv_dim))
  let t_v = keep(pool, zeros(kv_dim))
  let t_qr = keep(pool, zeros(q_dim))
  let t_kr = keep(pool, zeros(kv_dim))
  let t_attn = keep(pool, zeros(q_dim))
  let t_proj = keep(pool, zeros(dim))
  let t_h1 = keep(pool, zeros(dim))
  let t_mnorm = keep(pool, zeros(dim))
  let t_gate = keep(pool, zeros(ffn))
  let t_up = keep(pool, zeros(ffn))
  let t_ga = keep(pool, zeros(ffn))
  let t_gu = keep(pool, zeros(ffn))
  let t_ffn = keep(pool, zeros(dim))
  let t_out = keep(pool, zeros(dim))

  // 1. pre-attention norm + Q/K/V projection (K/V project to kv_dim for GQA)
  e_rms(e, t_h0, t_wn1, t_anorm, eps)
  stamp(trace, "attn_norm", t_anorm.host)
  e_gemv(e, t_wq, t_anorm, t_q, dim)
  e_gemv(e, t_wk, t_anorm, t_k, dim)
  e_gemv(e, t_wv, t_anorm, t_v, dim)
  stamp(trace, "q", t_q.host)
  stamp(trace, "k", t_k.host)
  stamp(trace, "v", t_v.host)

  // 2. RoPE applied per head (each head sees head_dim/2 shared frequencies).
  for h in 0..<n_heads {
    let qh = slice_vec(t_q.host, h * head_dim, head_dim)
    let qh_dev = keep(pool, qh)
    let qhn = keep(pool, zeros(head_dim))
    e_mul(e, qh_dev, t_qn, qhn)
    let qrh = keep(pool, zeros(head_dim))
    e_rope(e, qhn, t_cos, t_sin, qrh)
    scatter_vec(t_qr.host, h * head_dim, qrh.host)
  }
  for kh in 0..<n_kv_heads {
    let kseg = slice_vec(t_k.host, kh * head_dim, head_dim)
    let kseg_dev = keep(pool, kseg)
    let ksn = keep(pool, zeros(head_dim))
    e_mul(e, kseg_dev, t_kn, ksn)
    let krh = keep(pool, zeros(head_dim))
    e_rope(e, ksn, t_cos, t_sin, krh)
    scatter_vec(t_kr.host, kh * head_dim, krh.host)
  }
  upload(t_qr)
  upload(t_kr)
  stamp(trace, "q_rope", t_qr.host)
  stamp(trace, "k_rope", t_kr.host)

  // 3. GQA attention: each query head h attends over KV head (h/group).
  //    Score/softmax/weighted-sum are per-head, then concatenated — distinct
  //    from a merged single-stream softmax (the previous honest-boundary #1).
  let inv_sqrt_hd : Float = 1.0 / @math.powf(Float::from_int(head_dim), 0.5)
  let probs_all = zeros(n_heads * seq)
  for h in 0..<n_heads {
    let kh = h / group
    let qh = slice_vec(t_qr.host, h * head_dim, head_dim)
    let qh_dev = keep(pool, qh)
    let kcache = slice_vec(inp.kc, kh * seq * head_dim, seq * head_dim)
    let kcache_dev = keep(pool, kcache)
    let scores = keep(pool, zeros(seq))
    e_gemv(e, kcache_dev, qh_dev, scores, head_dim)
    let scaled = keep(pool, zeros(seq))
    e_scale(e, scores, scaled, inv_sqrt_hd)
    let probs = keep(pool, zeros(seq))
    e_sm(e, scaled, probs)
    scatter_vec(probs_all, h * seq, probs.host)
    let vcache = slice_vec(inp.vct, kh * head_dim * seq, head_dim * seq)
    let vcache_dev = keep(pool, vcache)
    let ah = keep(pool, zeros(head_dim))
    e_gemv(e, vcache_dev, probs, ah, seq)
    scatter_vec(t_attn.host, h * head_dim, ah.host)
  }
  upload(t_attn)
  stamp(trace, "attn_probs", probs_all)
  e_gemv(e, t_wo, t_attn, t_proj, q_dim)
  stamp(trace, "attn_proj", t_proj.host)
  e_add(e, t_h0, t_proj, t_h1)
  stamp(trace, "h1_residual", t_h1.host)

  // 4. SwiGLU FFN with pre-norm + residual
  e_rms(e, t_h1, t_wn2, t_mnorm, eps)
  e_gemv(e, t_wg, t_mnorm, t_gate, dim)
  e_gemv(e, t_wu, t_mnorm, t_up, dim)
  e_silu(e, t_gate, t_ga)
  e_mul(e, t_ga, t_up, t_gu)
  e_gemv(e, t_wd, t_gu, t_ffn, ffn)
  e_add(e, t_h1, t_ffn, t_out)
  stamp(trace, "out", t_out.host)

  let result = copy_fa(t_out.host)
  free_pool(pool)
  result
}

// ---------------------------------------------------------------------------
// Independent scalar reference forward (no ku* API, no sim twins)
// ---------------------------------------------------------------------------

fn ref_rmsnorm(x : FixedArray[Float], w : FixedArray[Float],
               y : FixedArray[Float], n : Int, eps : Float) -> Unit {
  let mut acc : Float = 0.0
  for i in 0..<n { acc = acc + x[i] * x[i] }
  let mean : Float = acc / Float::from_int(n)
  let half : Float = 0.5
  let rms : Float = 1.0 / @math.powf(mean + eps, half)
  for i in 0..<n { y[i] = x[i] * w[i] * rms }
}

fn ref_gemv(mat : FixedArray[Float], x : FixedArray[Float],
            y : FixedArray[Float], m : Int, k : Int) -> Unit {
  for r in 0..<m {
    let mut acc : Float = 0.0
    for c in 0..<k { acc = acc + mat[r * k + c] * x[c] }
    y[r] = acc
  }
}

fn ref_rope(x : FixedArray[Float], c : FixedArray[Float], s : FixedArray[Float],
            y : FixedArray[Float], np : Int) -> Unit {
  for p in 0..<np {
    let a = x[2 * p]
    let b = x[2 * p + 1]
    y[2 * p] = a * c[p] - b * s[p]
    y[2 * p + 1] = b * c[p] + a * s[p]
  }
}

fn ref_softmax(x : FixedArray[Float], y : FixedArray[Float], n : Int) -> Unit {
  let mut mx : Float = x[0]
  for i in 1..<n { if x[i] > mx { mx = x[i] } }
  let mut den : Float = 0.0
  for i in 0..<n { den = den + @math.expf(x[i] - mx) }
  for i in 0..<n { y[i] = @math.expf(x[i] - mx) / den }
}

fn ref_silu(x : FixedArray[Float], y : FixedArray[Float], n : Int) -> Unit {
  for i in 0..<n { y[i] = x[i] / (1.0 + @math.expf(-x[i])) }
}

fn ref_forward(inp : BlockInputs, dim : Int, ffn : Int, seq : Int, eps : Float,
               n_heads : Int, n_kv_heads : Int, head_dim : Int,
               trace : Array[Stage]) -> FixedArray[Float] {
  let q_dim = inp.q_dim
  let kv_dim = n_kv_heads * head_dim
  let group = n_heads / n_kv_heads
  let anorm = zeros(dim)
  ref_rmsnorm(inp.h0, inp.w_norm1, anorm, dim, eps)
  stamp(trace, "attn_norm", anorm)

  let q = zeros(q_dim); ref_gemv(inp.wq, anorm, q, q_dim, dim)
  let k = zeros(kv_dim); ref_gemv(inp.wk, anorm, k, kv_dim, dim)
  let v = zeros(kv_dim); ref_gemv(inp.wv, anorm, v, kv_dim, dim)
  stamp(trace, "q", q)
  stamp(trace, "k", k)
  stamp(trace, "v", v)

  // per-head QK-norm then RoPE
  let qr = zeros(q_dim)
  for h in 0..<n_heads {
    let qh = slice_vec(q, h * head_dim, head_dim)
    let qhn = zeros(head_dim)
    for i in 0..<head_dim { qhn[i] = qh[i] * inp.q_norm[i] }
    let rh = zeros(head_dim)
    ref_rope(qhn, inp.cos, inp.sin, rh, head_dim / 2)
    scatter_vec(qr, h * head_dim, rh)
  }
  let kr = zeros(kv_dim)
  for kh in 0..<n_kv_heads {
    let kseg = slice_vec(k, kh * head_dim, head_dim)
    let ksn = zeros(head_dim)
    for i in 0..<head_dim { ksn[i] = kseg[i] * inp.k_norm[i] }
    let rh = zeros(head_dim)
    ref_rope(ksn, inp.cos, inp.sin, rh, head_dim / 2)
    scatter_vec(kr, kh * head_dim, rh)
  }
  stamp(trace, "q_rope", qr)
  stamp(trace, "k_rope", kr)

  // per-head GQA attention
  let inv : Float = 1.0 / @math.powf(Float::from_int(head_dim), 0.5)
  let probs_all = zeros(n_heads * seq)
  let attn = zeros(q_dim)
  for h in 0..<n_heads {
    let kh = h / group
    let qh = slice_vec(qr, h * head_dim, head_dim)
    let kcache = slice_vec(inp.kc, kh * seq * head_dim, seq * head_dim)
    let scores = zeros(seq); ref_gemv(kcache, qh, scores, seq, head_dim)
    let scaled = zeros(seq); for s in 0..<seq { scaled[s] = scores[s] * inv }
    let probs = zeros(seq); ref_softmax(scaled, probs, seq)
    scatter_vec(probs_all, h * seq, probs)
    let vcache = slice_vec(inp.vct, kh * head_dim * seq, head_dim * seq)
    let ah = zeros(head_dim); ref_gemv(vcache, probs, ah, head_dim, seq)
    scatter_vec(attn, h * head_dim, ah)
  }
  stamp(trace, "attn_probs", probs_all)
  let proj = zeros(dim); ref_gemv(inp.wo, attn, proj, dim, q_dim)
  stamp(trace, "attn_proj", proj)
  let h1 = zeros(dim); for i in 0..<dim { h1[i] = inp.h0[i] + proj[i] }
  stamp(trace, "h1_residual", h1)

  let mnorm = zeros(dim); ref_rmsnorm(h1, inp.w_norm2, mnorm, dim, eps)
  let gate = zeros(ffn); ref_gemv(inp.wg, mnorm, gate, ffn, dim)
  let up = zeros(ffn); ref_gemv(inp.wu, mnorm, up, ffn, dim)
  let ga = zeros(ffn); ref_silu(gate, ga, ffn)
  let gu = zeros(ffn); for i in 0..<ffn { gu[i] = ga[i] * up[i] }
  let ffnout = zeros(dim); ref_gemv(inp.wd, gu, ffnout, dim, ffn)
  let out = zeros(dim); for i in 0..<dim { out[i] = h1[i] + ffnout[i] }
  stamp(trace, "out", out)
  out
}

// ---------------------------------------------------------------------------
// Deterministic input synthesis
// ---------------------------------------------------------------------------

fn gen_mat(rows : Int, cols : Int, salt : Int) -> FixedArray[Float] {
  let a = zeros(rows * cols)
  for r in 0..<rows {
    for c in 0..<cols {
      let idx = (r * 31 + c * 17 + salt * 13) % 97
      a[r * cols + c] = Float::from_int(idx - 48) / 48.0
    }
  }
  a
}

///| Copy a contiguous slice out of a flat array.
fn slice_vec(src : FixedArray[Float], off : Int, len : Int) -> FixedArray[Float] {
  let r = zeros(len)
  for i in 0..<len { r[i] = src[off + i] }
  r
}

///| Copy a slice into a destination at a given offset.
fn scatter_vec(dst : FixedArray[Float], off : Int, src : FixedArray[Float]) -> Unit {
  for i in 0..<src.length() { dst[off + i] = src[i] }
}

///| GQA-aware input synthesis. Layouts:
///|   wq [q_dim,dim], q_dim = n_heads*head_dim; wk/wv [kv_dim,dim]
///|   kc  [n_kv_heads, seq, head_dim]  (each KV head a contiguous [seq,hd] matrix)
///|   vct [n_kv_heads, head_dim, seq]  (each KV head a contiguous [hd,seq] matrix, transposed)
///|   cos/sin [head_dim/2], shared across heads (standard RoPE)
fn gen_inputs(dim : Int, ffn : Int, seq : Int, h0 : FixedArray[Float],
              n_heads : Int, n_kv_heads : Int, head_dim : Int) -> BlockInputs {
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv_heads * head_dim
  let hlen = head_dim / 2
  let wo = zeros(dim * q_dim)
  for i in 0..<dim { wo[i * q_dim + i] = 1.0 }
  let qn = zeros(head_dim)
  let kn = zeros(head_dim)
  for i in 0..<head_dim { qn[i] = 1.0; kn[i] = 1.0 }
  let cos = zeros(hlen)
  let sin = zeros(hlen)
  for p in 0..<hlen {
    let ang = Float::from_int(p) * 0.02
    cos[p] = @math.cosf(ang)
    sin[p] = @math.sinf(ang)
  }
  // K cache: n_kv_heads matrices of [seq, head_dim]
  let kc = zeros(n_kv_heads * seq * head_dim)
  for kh in 0..<n_kv_heads {
    let m = gen_mat(seq, head_dim, 10 + kh)
    scatter_vec(kc, kh * seq * head_dim, m)
  }
  // V cache transposed: n_kv_heads matrices of [head_dim, seq]
  let vct = zeros(n_kv_heads * head_dim * seq)
  for kh in 0..<n_kv_heads {
    let vc = gen_mat(seq, head_dim, 20 + kh)
    let vt = zeros(head_dim * seq)
    for s in 0..<seq {
      for d in 0..<head_dim { vt[d * seq + s] = vc[s * head_dim + d] }
    }
    scatter_vec(vct, kh * head_dim * seq, vt)
  }
  {
    h0: h0,
    w_norm1: gen_mat(1, dim, 1),
    w_norm2: gen_mat(1, dim, 2),
    wq: gen_mat(q_dim, dim, 3),
    wk: gen_mat(kv_dim, dim, 4),
    wv: gen_mat(kv_dim, dim, 5),
    wo: wo,
    wg: gen_mat(ffn, dim, 7),
    wu: gen_mat(ffn, dim, 8),
    wd: gen_mat(dim, ffn, 9),
    q_norm: qn,
    k_norm: kn,
    kc: kc,
    vct: vct,
    cos: cos,
    sin: sin,
    q_dim: q_dim,
  }
}

fn bverify(name : String, got : FixedArray[Float], want : FixedArray[Float],
           n : Int, tol : Float) -> Bool {
  let mut ok = true
  let mut maxdiff : Float = 0.0
  for i in 0..<n {
    let d : Float = (got[i] - want[i]).abs()
    if d > maxdiff { maxdiff = d }
    if d > tol * (1.0 + want[i].abs()) { ok = false }
  }
  println("  \{name}: \{if ok { "PASS" } else { "FAIL" }} maxdiff=\{maxdiff}")
  ok
}

// ---- real GGUF snapshot → engine tensor mapping ---------------------------

fn need_tensor(snap : WeightSnapshot, name : String) -> FixedArray[Float] {
  match find_tensor(snap, name) {
    Some(v) => v
    None => {
      println("WEIGHTS: missing \{name}")
      zeros(1)
    }
  }
}

fn rope_tables(head_dim : Int) -> (FixedArray[Float], FixedArray[Float]) {
  let hlen = head_dim / 2
  let cos = zeros(hlen)
  let sin = zeros(hlen)
  for p in 0..<hlen {
    let ang = Float::from_int(p) * 0.02
    cos[p] = @math.cosf(ang)
    sin[p] = @math.sinf(ang)
  }
  (cos, sin)
}

fn real_k_cache(n_kv_heads : Int, seq : Int, head_dim : Int) -> FixedArray[Float] {
  let kc = zeros(n_kv_heads * seq * head_dim)
  for kh in 0..<n_kv_heads {
    scatter_vec(kc, kh * seq * head_dim, gen_mat(seq, head_dim, 10 + kh))
  }
  kc
}

fn real_v_cache(n_kv_heads : Int, seq : Int, head_dim : Int) -> FixedArray[Float] {
  let vct = zeros(n_kv_heads * head_dim * seq)
  for kh in 0..<n_kv_heads {
    let vc = gen_mat(seq, head_dim, 20 + kh)
    let vt = zeros(head_dim * seq)
    for s in 0..<seq {
      for d in 0..<head_dim { vt[d * seq + s] = vc[s * head_dim + d] }
    }
    scatter_vec(vct, kh * head_dim * seq, vt)
  }
  vct
}

///| GGUF stores 2D tensors as [in, out] with `in` fastest-varying. The engine
///| GEMV matrix is [out, in] row-major, which has the identical flat layout;
///| taking the first out_count*in_dim values is therefore the correct slice.
fn real_inputs(snap : WeightSnapshot, cfg : ModelConfig,
               h0 : FixedArray[Float], seq : Int) -> BlockInputs {
  let q_dim = cfg.n_heads * cfg.head_dim
  let kv_dim = cfg.n_kv_heads * cfg.head_dim
  let p = "blk.3."
  let wq = slice_vec(need_tensor(snap, "\{p}attn_q.weight"), 0, q_dim * cfg.dim)
  let wk = slice_vec(need_tensor(snap, "\{p}attn_k.weight"), 0, kv_dim * cfg.dim)
  let wv = slice_vec(need_tensor(snap, "\{p}attn_v.weight"), 0, kv_dim * cfg.dim)
  let wo = slice_vec(need_tensor(snap, "\{p}attn_output.weight"), 0, cfg.dim * q_dim)
  let wg = slice_vec(need_tensor(snap, "\{p}ffn_gate.weight"), 0, cfg.ffn * cfg.dim)
  let wu = slice_vec(need_tensor(snap, "\{p}ffn_up.weight"), 0, cfg.ffn * cfg.dim)
  let wd = slice_vec(need_tensor(snap, "\{p}ffn_down.weight"), 0, cfg.dim * cfg.ffn)
  let qn = slice_vec(need_tensor(snap, "\{p}attn_q_norm.weight"), 0, cfg.head_dim)
  let kn = slice_vec(need_tensor(snap, "\{p}attn_k_norm.weight"), 0, cfg.head_dim)
  let (cos, sin) = rope_tables(cfg.head_dim)
  {
    h0: h0,
    w_norm1: need_tensor(snap, "\{p}attn_norm.weight"),
    w_norm2: need_tensor(snap, "\{p}post_attention_norm.weight"),
    wq: wq,
    wk: wk,
    wv: wv,
    wo: wo,
    wg: wg,
    wu: wu,
    wd: wd,
    q_norm: qn,
    k_norm: kn,
    kc: real_k_cache(cfg.n_kv_heads, seq, cfg.head_dim),
    vct: real_v_cache(cfg.n_kv_heads, seq, cfg.head_dim),
    cos: cos,
    sin: sin,
    q_dim: q_dim,
  }
}

fn real_embedding(snap : WeightSnapshot, tok : Int, dim : Int) -> FixedArray[Float]? {
  match find_dims(snap, "token_embd.weight") {
    Some(d) => {
      if d.length() != 2 { return None }
      let vocab = d[1]
      if tok < 0 || tok >= vocab { return None }
      match find_tensor(snap, "token_embd.weight") {
        Some(table) => Some(slice_vec(table, tok * dim, dim))
        None => None
      }
    }
    None => None
  }
}

///| Tied output head: output_norm -> dot(hidden, token_embd[:, token]).
fn real_lm_head(snap : WeightSnapshot, hidden : FixedArray[Float],
                vocab : Int) -> FixedArray[Float]? {
  match find_dims(snap, "token_embd.weight") {
    Some(d) => {
      if d.length() != 2 { return None }
      let dim = d[0]
      let avail = d[1]
      if hidden.length() != dim { return None }
      match find_tensor(snap, "token_embd.weight") {
        Some(table) => {
          let normed = zeros(dim)
          ref_rmsnorm(hidden, need_tensor(snap, "output_norm.weight"),
                      normed, dim, snap.eps)
          let out = zeros(vocab)
          let n = if vocab < avail { vocab } else { avail }
          for v in 0..<n {
            let mut acc : Float = 0.0
            for i in 0..<dim { acc = acc + normed[i] * table[v * dim + i] }
            out[v] = acc
          }
          Some(out)
        }
        None => None
      }
    }
    None => None
  }
}

fn argmax_local(v : FixedArray[Float]) -> Int {
  let mut best = 0
  let mut bv = v[0]
  for i in 1..<v.length() {
    if v[i] > bv { bv = v[i]; best = i }
  }
  best
}

///| One decode step: turn a hidden input into the next hidden state using the
///| active backend. With MOONKUDA_WEIGHTS set and a matching snapshot, weights
///| come from the real GGUF layer; otherwise the deterministic stand-in is used.
pub fn hidden_step(e : Engine, cfg : ModelConfig,
                   h0 : FixedArray[Float]) -> FixedArray[Float] {
  let snap = active_snapshot()
  match snap {
    Some(s) => {
      if s.model_key == cfg.key {
        let inp = real_inputs(s, cfg, h0, 4)
        let trace : Array[Stage] = []
        return engine_forward(e, inp, cfg.dim, cfg.ffn, 4, cfg.eps,
                              cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, trace)
      }
    }
    None => ()
  }
  let dim = cfg.dim
  let ffn = cfg.ffn
  let seq = 4
  let inp = gen_inputs(dim, ffn, seq, h0,
                       cfg.n_heads, cfg.n_kv_heads, cfg.head_dim)
  let trace : Array[Stage] = []
  engine_forward(e, inp, dim, ffn, seq, cfg.eps,
                 cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, trace)
}

fn synth_embed(tok : Int, dim : Int) -> FixedArray[Float] {
  let r = zeros(dim)
  for i in 0..<dim {
    let ang = Float::from_int(tok + 1) * Float::from_int(i + 1) * 0.01
    r[i] = @math.sinf(ang)
  }
  r
}

///| Token embedding: real GGUF table when a snapshot is active, synth otherwise.
pub fn embed_token(tok : Int, dim : Int) -> FixedArray[Float] {
  match active_snapshot() {
    Some(s) => {
      match real_embedding(s, tok, dim) {
        Some(v) => v
        None => synth_embed(tok, dim)
      }
    }
    None => synth_embed(tok, dim)
  }
}

fn synth_lm_head(hidden : FixedArray[Float], vocab : Int) -> FixedArray[Float] {
  let logits = zeros(vocab)
  for v in 0..<vocab {
    let mut acc : Float = 0.0
    for i in 0..<hidden.length() {
      if i > 32 { break }
      acc = acc + hidden[i] * @math.cosf(Float::from_int(v + 1) * Float::from_int(i + 1) * 0.03)
    }
    logits[v] = acc
  }
  logits
}

///| LM head: real tied output projection when a snapshot is active.
pub fn lm_head(hidden : FixedArray[Float], vocab : Int) -> FixedArray[Float] {
  match active_snapshot() {
    Some(s) => {
      match real_lm_head(s, hidden, vocab) {
        Some(v) => v
        None => synth_lm_head(hidden, vocab)
      }
    }
    None => synth_lm_head(hidden, vocab)
  }
}

///| Entry point: run the decoder block forward on the active backend and
///| compare every captured stage against the independent reference.
///| Model dimensions come from a GGUF-derived config (MOONKUDA_MODEL), so the
///| same engine code is driven by the real architecture of local models.
pub fn run_block() -> Bool {
  println("=== MoonKUDA decoder block forward (engine core) ===")
  let key = match @env.get_env_var("MOONKUDA_MODEL") {
    Some(v) => v
    None => "qwen08b"
  }
  let cfg = select(key)
  let dim = cfg.dim
  let ffn = cfg.ffn
  let seq = 4
  let eps = cfg.eps

  println("model=\{cfg.label} key=\{cfg.key} arch=\{cfg.arch}")
  println("config: dim=\{dim} ffn=\{ffn} heads=\{cfg.n_heads}/\{cfg.n_kv_heads} head_dim=\{cfg.head_dim} layers=\{cfg.layers} full_attn=\{cfg.full_attn} eps=\{eps}")
  println("source=\{cfg.path}")

  let h0 = zeros(dim)
  for i in 0..<dim { h0[i] = @math.sinf(Float::from_int(i) * 0.1) }
  let inp = gen_inputs(dim, ffn, seq, h0, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim)

  let ref_trace : Array[Stage] = []
  let ref_out = ref_forward(inp, dim, ffn, seq, eps, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, ref_trace)

  let e = engine_init()
  let eng_trace : Array[Stage] = []
  let eng_out = engine_forward(e, inp, dim, ffn, seq, eps, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, eng_trace)

  println("stages=\{eng_trace.length()} backend_sim=\{using_sim()}")
  let mut all_ok = true
  for i in 0..<ref_trace.length() {
    let name = ref_trace[i].name
    if !bverify(name, eng_trace[i].data, ref_trace[i].data,
                ref_trace[i].data.length(), 0.01) { all_ok = false }
  }
  if !bverify("final_hidden", eng_out, ref_out, dim, 0.01) { all_ok = false }
  println("BLOCK OVERALL: \{if all_ok { "PASS" } else { "FAIL" }}")
  all_ok
}

///| Real-weight harness: load the MKW1 snapshot named by MOONKUDA_WEIGHTS and
///| run the exact same engine forward with tensors from that file. Without the
///| env var this is an explicit SKIP, not a silent synthetic substitution.
pub fn run_real_weights(cfg : ModelConfig) -> Bool {
  println("=== MoonKUDA real GGUF weights forward ===")
  let snap = active_snapshot()
  match snap {
    None => {
      println("REAL WEIGHTS: SKIP (MOONKUDA_WEIGHTS unset)")
      true
    }
    Some(s) => {
      if s.model_key != cfg.key {
        println("REAL WEIGHTS: FAIL model mismatch snapshot=\{s.model_key} config=\{cfg.key}")
        return false
      }
      println("REAL WEIGHTS: model=\{s.model_key} tensors=\{s.tensors.length()} backend_sim=\{using_sim()}")
      println("REAL WEIGHTS: q_gate_half=loaded-unused qk_norm=applied attn_proj=applied")
      let h0 = match real_embedding(s, 1, cfg.dim) {
        Some(v) => v
        None => synth_embed(1, cfg.dim)
      }
      let inp = real_inputs(s, cfg, h0, 4)
      let ref_trace : Array[Stage] = []
      let ref_out = ref_forward(inp, cfg.dim, cfg.ffn, 4, cfg.eps,
                                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, ref_trace)
      let e = engine_init()
      let eng_trace : Array[Stage] = []
      let eng_out = engine_forward(e, inp, cfg.dim, cfg.ffn, 4, cfg.eps,
                                   cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, eng_trace)
      let mut all_ok = eng_trace.length() == ref_trace.length()
      for i in 0..<ref_trace.length() {
        if i >= eng_trace.length() { all_ok = false } else {
          if !bverify("real \{ref_trace[i].name}", eng_trace[i].data,
                      ref_trace[i].data, ref_trace[i].data.length(), 0.02) {
            all_ok = false
          }
        }
      }
      if !bverify("real final_hidden", eng_out, ref_out, cfg.dim, 0.02) { all_ok = false }
      println("REAL WEIGHTS BLOCK OVERALL: \{if all_ok { "PASS" } else { "FAIL" }}")

      let lref = lm_head(ref_out, 16)
      let leng = lm_head(eng_out, 16)
      let aref = argmax_local(lref)
      let aeng = argmax_local(leng)
      let det = aref == aeng
      println("REAL LM HEAD: ref_token=\{aref} eng_token=\{aeng} deterministic=\{if det { "PASS" } else { "FAIL" }}")
      all_ok && det
    }
  }
}
