///| MoonKUDA end-to-end harness: launch real PTX kernels (or sim twins) for
///| the operator catalog and verify results elementwise against MoonBit sim.
///| All policy/management lives in MoonBit (api.mbt); C stub is atomic only.

fn check(label : String, rc : Int) -> Unit {
  println("\{label}: rc=\{rc}")
}

///| Compare host result against reference with abs+rel tolerance.
fn verify(label : String, got : FixedArray[Float], want : FixedArray[Float],
          n : Int, tol : Float) -> Bool {
  let mut ok = true
  let mut maxdiff : Float = 0.0
  for i in 0..<n {
    let d : Float = (got[i] - want[i]).abs()
    if d > maxdiff { maxdiff = d }
    if d > tol * (1.0 + want[i].abs()) { ok = false }
  }
  println("\{label}: \{if ok { "PASS" } else { "FAIL" }} maxdiff=\{maxdiff}")
  ok
}

fn grid(n : Int) -> UInt {
  ((n + 255) / 256).to_uint()
}

fn cfg_grid(gx : UInt, params : FixedArray[UInt64]) -> LaunchCfg {
  { gx, gy: 1U, gz: 1U, bx: 256U, by: 1U, bz: 1U, smem: 0U, params }
}

///| In sim mode no device copy happens, so mirror the sim result into the
///| host output buffer that the GPU path would have filled.
fn mirror(dst : FixedArray[Float], src : FixedArray[Float], n : Int) -> Unit {
  for i in 0..<n { dst[i] = src[i] }
}

///| vec_add smoke (original demo, kept as ABI regression).
fn run_vec_add(n : Int) -> Bool {
  let label = "vec_add"
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(VecAdd), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(VecAdd), func_id))

  let a_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let b_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let c_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let bytes = (n * 4).to_int64()
  check("\{label} alloc a", ku_mem_alloc(bytes, a_id))
  check("\{label} alloc b", ku_mem_alloc(bytes, b_id))
  check("\{label} alloc c", ku_mem_alloc(bytes, c_id))

  let ha : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hb : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hc : FixedArray[Float] = FixedArray::make(n, 0.0)
  let want : FixedArray[Float] = FixedArray::make(n, 0.0)
  for i in 0..<n {
    ha[i] = Float::from_int(i)
    hb[i] = Float::from_int(i * 2)
  }
  check("\{label} h2d a", ku_memcpy_h2d(a_id[0], ha, bytes))
  check("\{label} h2d b", ku_memcpy_h2d(b_id[0], hb, bytes))
  sim_run(VecAdd, ha, hb, hc, want, n, 1.0)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hc, want, n)
  } else {
    let params = pack_params([
      ku_handle(a_id[0]), ku_handle(b_id[0]), ku_handle(c_id[0]), n.to_uint64(),
    ])
    check("\{label} launch", ku_launch(func_id[0], cfg_grid(grid(n), params)))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h c", ku_memcpy_d2h(hc, c_id[0], bytes))
  }
  let ok = verify(label, hc, want, n, 0.00001)

  check("\{label} free a", ku_mem_free(a_id[0]))
  check("\{label} free b", ku_mem_free(b_id[0]))
  check("\{label} free c", ku_mem_free(c_id[0]))
  ok
}

///| Generic unary kernel (silu / gelu): y = f(x).
fn run_unary(label : String, kind : KernelKind, n : Int, tol : Float) -> Bool {
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(kind), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(kind), func_id))

  let x_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let y_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let bytes = (n * 4).to_int64()
  check("\{label} alloc x", ku_mem_alloc(bytes, x_id))
  check("\{label} alloc y", ku_mem_alloc(bytes, y_id))

  let hx : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hy : FixedArray[Float] = FixedArray::make(n, 0.0)
  let want : FixedArray[Float] = FixedArray::make(n, 0.0)
  for i in 0..<n {
    hx[i] = Float::from_int(i - n / 2) / 128.0
  }
  check("\{label} h2d x", ku_memcpy_h2d(x_id[0], hx, bytes))
  sim_run(kind, hx, hx, hy, want, n, 1.0)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hy, want, n)
  } else {
    let params = pack_params([ku_handle(x_id[0]), ku_handle(y_id[0]), n.to_uint64()])
    check("\{label} launch", ku_launch(func_id[0], cfg_grid(grid(n), params)))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h y", ku_memcpy_d2h(hy, y_id[0], bytes))
  }
  let ok = verify(label, hy, want, n, tol)

  check("\{label} free x", ku_mem_free(x_id[0]))
  check("\{label} free y", ku_mem_free(y_id[0]))
  ok
}

///| rope: 3 inputs (x, cos, sin), pairs = n/2.
fn run_rope(np : Int, tol : Float) -> Bool {
  let label = "rope"
  let n = np * 2
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(Rope), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(Rope), func_id))

  let x_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let cos_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let sin_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let y_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let xb = (n * 4).to_int64()
  let cb = (np * 4).to_int64()
  check("\{label} alloc x", ku_mem_alloc(xb, x_id))
  check("\{label} alloc cos", ku_mem_alloc(cb, cos_id))
  check("\{label} alloc sin", ku_mem_alloc(cb, sin_id))
  check("\{label} alloc y", ku_mem_alloc(xb, y_id))

  let hx : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hcos : FixedArray[Float] = FixedArray::make(np, 0.0)
  let hsin : FixedArray[Float] = FixedArray::make(np, 0.0)
  let hy : FixedArray[Float] = FixedArray::make(n, 0.0)
  let want : FixedArray[Float] = FixedArray::make(n, 0.0)
  for k in 0..<np {
    let ang = Float::from_int(k) * 0.01
    hx[2 * k] = @math.cosf(ang)
    hx[2 * k + 1] = @math.sinf(ang)
    hcos[k] = @math.cosf(ang)
    hsin[k] = @math.sinf(ang)
  }
  check("\{label} h2d x", ku_memcpy_h2d(x_id[0], hx, xb))
  check("\{label} h2d cos", ku_memcpy_h2d(cos_id[0], hcos, cb))
  check("\{label} h2d sin", ku_memcpy_h2d(sin_id[0], hsin, cb))
  sim_run(Rope, hx, hcos, hsin, want, np, 1.0)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hy, want, n)
  } else {
    let params = pack_params([
      ku_handle(x_id[0]), ku_handle(cos_id[0]), ku_handle(sin_id[0]),
      ku_handle(y_id[0]), np.to_uint64(),
    ])
    check("\{label} launch", ku_launch(func_id[0], cfg_grid(grid(np), params)))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h y", ku_memcpy_d2h(hy, y_id[0], xb))
  }
  let ok = verify(label, hy, want, n, tol)

  check("\{label} free x", ku_mem_free(x_id[0]))
  check("\{label} free cos", ku_mem_free(cos_id[0]))
  check("\{label} free sin", ku_mem_free(sin_id[0]))
  check("\{label} free y", ku_mem_free(y_id[0]))
  ok
}

///| rmsnorm: 2 inputs (x, w), 1 warp per row, eps packed as f32 bits.
fn run_rmsnorm(n : Int, tol : Float) -> Bool {
  let label = "rmsnorm"
  let eps : Float = 0.00001
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(Rmsnorm), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(Rmsnorm), func_id))

  let x_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let w_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let y_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let bytes = (n * 4).to_int64()
  check("\{label} alloc x", ku_mem_alloc(bytes, x_id))
  check("\{label} alloc w", ku_mem_alloc(bytes, w_id))
  check("\{label} alloc y", ku_mem_alloc(bytes, y_id))

  let hx : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hw : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hy : FixedArray[Float] = FixedArray::make(n, 0.0)
  let want : FixedArray[Float] = FixedArray::make(n, 0.0)
  for i in 0..<n {
    hx[i] = Float::from_int(i % 13 - 6) / 6.0
    hw[i] = 1.0 + Float::from_int(i % 5) / 10.0
  }
  check("\{label} h2d x", ku_memcpy_h2d(x_id[0], hx, bytes))
  check("\{label} h2d w", ku_memcpy_h2d(w_id[0], hw, bytes))
  sim_run(Rmsnorm, hx, hw, hx, want, n, eps)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hy, want, n)
  } else {
    let eps_bits = eps.reinterpret_as_uint().to_uint64()
    let params = pack_params([
      ku_handle(x_id[0]), ku_handle(w_id[0]), ku_handle(y_id[0]),
      n.to_uint64(), eps_bits,
    ])
    let cfg : LaunchCfg = {
      gx: 1U, gy: 1U, gz: 1U, bx: 32U, by: 1U, bz: 1U, smem: 0U, params,
    }
    check("\{label} launch", ku_launch(func_id[0], cfg))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h y", ku_memcpy_d2h(hy, y_id[0], bytes))
  }
  let ok = verify(label, hy, want, n, tol)

  check("\{label} free x", ku_mem_free(x_id[0]))
  check("\{label} free w", ku_mem_free(w_id[0]))
  check("\{label} free y", ku_mem_free(y_id[0]))
  ok
}

///| softmax: 1 input, 1 warp per row, stable max-subtraction.
fn run_softmax(n : Int, tol : Float) -> Bool {
  let label = "softmax"
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(Softmax), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(Softmax), func_id))

  let x_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let y_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let bytes = (n * 4).to_int64()
  check("\{label} alloc x", ku_mem_alloc(bytes, x_id))
  check("\{label} alloc y", ku_mem_alloc(bytes, y_id))

  let hx : FixedArray[Float] = FixedArray::make(n, 0.0)
  let hy : FixedArray[Float] = FixedArray::make(n, 0.0)
  let want : FixedArray[Float] = FixedArray::make(n, 0.0)
  for i in 0..<n {
    hx[i] = Float::from_int(i % 17 - 8) / 8.0
  }
  check("\{label} h2d x", ku_memcpy_h2d(x_id[0], hx, bytes))
  sim_run(Softmax, hx, hx, hx, want, n, 1.0)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hy, want, n)
  } else {
    let params = pack_params([ku_handle(x_id[0]), ku_handle(y_id[0]), n.to_uint64()])
    let cfg : LaunchCfg = {
      gx: 1U, gy: 1U, gz: 1U, bx: 32U, by: 1U, bz: 1U, smem: 0U, params,
    }
    check("\{label} launch", ku_launch(func_id[0], cfg))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h y", ku_memcpy_d2h(hy, y_id[0], bytes))
  }
  let ok = verify(label, hy, want, n, tol)

  check("\{label} free x", ku_mem_free(x_id[0]))
  check("\{label} free y", ku_mem_free(y_id[0]))
  ok
}

///| gemv: A is MxK row-major, x is K, y is M. One warp per row.
fn run_gemv(m : Int, k : Int, tol : Float) -> Bool {
  let label = "gemv"
  let mod_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} load_ptx", ku_module_load_ptx(ptx_for(Gemv), mod_id))
  let func_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  check("\{label} get_function", ku_module_get_function(mod_id[0], name_for(Gemv), func_id))

  let a_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let x_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let y_id : FixedArray[UInt64] = FixedArray::make(1, 0UL)
  let abytes = (m * k * 4).to_int64()
  let xbytes = (k * 4).to_int64()
  let ybytes = (m * 4).to_int64()
  check("\{label} alloc A", ku_mem_alloc(abytes, a_id))
  check("\{label} alloc x", ku_mem_alloc(xbytes, x_id))
  check("\{label} alloc y", ku_mem_alloc(ybytes, y_id))

  let hA : FixedArray[Float] = FixedArray::make(m * k, 0.0)
  let hx : FixedArray[Float] = FixedArray::make(k, 0.0)
  let hy : FixedArray[Float] = FixedArray::make(m, 0.0)
  let want : FixedArray[Float] = FixedArray::make(m, 0.0)
  for r in 0..<m {
    for c in 0..<k {
      hA[r * k + c] = Float::from_int((r * 7 + c * 3) % 11 - 5) / 8.0
    }
  }
  for c in 0..<k {
    hx[c] = Float::from_int(c % 5 - 2) / 4.0
  }
  check("\{label} h2d A", ku_memcpy_h2d(a_id[0], hA, abytes))
  check("\{label} h2d x", ku_memcpy_h2d(x_id[0], hx, xbytes))
  sim_gemv(hA, hx, want, m, k)

  if using_sim() {
    println("\{label}: CPU sim twin")
    mirror(hy, want, m)
  } else {
    let params = pack_params([
      ku_handle(a_id[0]), ku_handle(x_id[0]), ku_handle(y_id[0]), k.to_uint64(),
    ])
    let cfg : LaunchCfg = {
      gx: m.to_uint(), gy: 1U, gz: 1U, bx: 32U, by: 1U, bz: 1U, smem: 0U, params,
    }
    check("\{label} launch", ku_launch(func_id[0], cfg))
    check("\{label} sync", ku_ctx_sync())
    check("\{label} d2h y", ku_memcpy_d2h(hy, y_id[0], ybytes))
  }
  let ok = verify(label, hy, want, m, tol)

  check("\{label} free A", ku_mem_free(a_id[0]))
  check("\{label} free x", ku_mem_free(x_id[0]))
  check("\{label} free y", ku_mem_free(y_id[0]))
  ok
}

fn main {
  println("=== MoonKUDA LLM operator e2e (MoonBit-managed) ===")
  let rc0 = ku_init()
  check("ku_init", rc0)
  println("backend_sim=\{using_sim()}")
  check("ku_ctx_create", ku_ctx_create())

  let n = 1024
  let mut all_ok = true
  if !run_vec_add(n) { all_ok = false }
  if !run_unary("silu", Silu, n, 0.005) { all_ok = false }
  if !run_rope(n / 2, 0.00001) { all_ok = false }
  if !run_unary("gelu", Gelu, n, 0.005) { all_ok = false }
  if !run_rmsnorm(n, 0.005) { all_ok = false }
  if !run_softmax(n, 0.005) { all_ok = false }
  if !run_gemv(8, n, 0.005) { all_ok = false }

  println("OVERALL: \{if all_ok { "PASS" } else { "FAIL" }}")

  // engine core: compose the catalog into a real decoder block forward
  if !run_block() { all_ok = false }

  // real GGUF snapshot path (SKIP when MOONKUDA_WEIGHTS is unset)
  let cfg_block = select(match @env.get_env_var("MOONKUDA_MODEL") {
    Some(v) => v
    None => "qwen08b"
  })
  if !run_real_weights(cfg_block) { all_ok = false }

  // engine loop: closed autoregressive generation (scheduler->forward->sample->writeback)
  let cfg = select(match @env.get_env_var("MOONKUDA_MODEL") { Some(v) => v; None => "qwen08b" })
  if !run_generate(cfg, "generate") { all_ok = false }

  // continuous batching: multiple requests share one engine loop
  if !run_generate_batch(cfg, "batch") { all_ok = false }

  check("ku_ctx_destroy", ku_ctx_destroy())
}
