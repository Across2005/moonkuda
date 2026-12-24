///| MoonKUDA end-to-end harness: launch real PTX kernels (or sim twins) for
///| the operator catalog and verify results elementwise against MoonBit sim.
///| All policy/management lives in MoonBit (api.mbt); C stub is atomic only.

fn parse_int_arg(s : String) -> Int {
  let mut v = 0
  let mut neg = false
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if i == 0 && c == 45 {
      neg = true
    } else if c >= 48 && c <= 57 {
      v = v * 10 + (c - 48)
    }
  }
  if neg { -v } else { v }
}

///| Parse a non-negative decimal float argument such as p_min ("0.6").
fn parse_float_arg(s : String) -> Float {
  let mut whole : Float = 0.0
  let mut frac : Float = 0.0
  let mut div : Float = 1.0
  let mut dot = false
  for i in 0..<s.length() {
    let c = s[i].to_int()
    if c >= 48 && c <= 57 {
      let d : Float = Float::from_int(c - 48)
      if dot {
        div = div * 10.0
        frac = frac + d / div
      } else {
        whole = whole * 10.0 + d
      }
    } else if c == 46 {
      dot = true
    }
  }
  whole + frac
}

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
  ((n + 255) / 256).reinterpret_as_uint()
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
      gx: m.reinterpret_as_uint(), gy: 1U, gz: 1U, bx: 32U, by: 1U, bz: 1U, smem: 0U, params,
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

fn run_engine_harness() -> Unit {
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

///| CLI dispatcher: `discover` builds the local model catalog; `serve` starts
///| the loopback HTTP endpoint; no subcommand runs the engine harness.
fn main {
  let args = @env.args()
  let cmd = if args.length() > 1 { args[1] } else { "" }
  if cmd == "hyv3" {
    let a = if args.length() > 2 { args[2] } else { "" }
    let ok = run_hyv3_harness(a)
    println("HYV3: \{if ok { "PASS" } else { "FAIL" }}")
    return
  }
  if cmd == "hyfull" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if gidx.length() == 0 {
      println("HYFULL: usage: moonkuda hyfull <model.gidx> [token_id]")
    } else {
      ignore(run_hyv3_full_forward(gidx, tok))
    }
    return
  }
  if cmd == "layerdump" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if gidx.length() == 0 {
      println("LAYERDUMP: usage: moonkuda layerdump <model.gidx> [token_id]")
    } else {
      ignore(run_hyv3_layerdump(gidx, tok))
    }
    return
  }
  if cmd == "q4full" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if gidx.length() == 0 {
      println("Q4FULL: usage: moonkuda q4full <model.gidx> [token_id]")
    } else {
      ignore(run_q4_full_forward(gidx, tok))
    }
    return
  }
  if cmd == "nbfull" {
    let snap_path = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    let steps = if args.length() > 4 { parse_int_arg(args[4]) } else { 2 }
    if snap_path.length() == 0 {
      println("NBFULL: usage: moonkuda nbfull <snapshot.bin> [token_id] [steps]")
    } else {
      let prompt : Array[Int] = [tok]
      ignore(run_nanbeige_forward(snap_path, prompt, steps))
    }
    return
  }
  if cmd == "nbgpu" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    let steps = if args.length() > 4 { parse_int_arg(args[4]) } else { 2 }
    let resident = if args.length() > 5 { parse_int_arg(args[5]) } else { -1 }
    if gidx.length() == 0 {
      println("NBGPU: usage: moonkuda nbgpu <model.gidx> [token_id] [steps] [resident_layers]")
    } else {
      ignore(run_nanbeige_gpu(gidx, tok, steps, resident))
    }
    return
  }
  if cmd == "m5full" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if gidx.length() == 0 {
      println("M5FULL: usage: moonkuda m5full <model.gidx> [token_id]")
    } else {
      ignore(run_minicpm5_full_forward(gidx, tok))
    }
    return
  }
  if cmd == "m5gen" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    let steps = if args.length() > 4 { parse_int_arg(args[4]) } else { 2 }
    if gidx.length() == 0 {
      println("M5GEN: usage: moonkuda m5gen <model.gidx> [token_id] [steps]")
    } else {
      let t0 = @ffi.moonku_time_ms()
      let out = minicpm5_generate(gidx, [tok], steps)
      let t1 = @ffi.moonku_time_ms()
      println("M5GEN TOKENS: \{@debug.to_string(out)}")
      println("M5GEN TIMING: total_ms=\{t1 - t0} steps=\{out.length()}")
    }
    return
  }
  if cmd == "m5prompt" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let ids = if args.length() > 3 { m5_parse_ids(args[3]) } else { [] }
    let steps = if args.length() > 4 { parse_int_arg(args[4]) } else { 4 }
    if gidx.length() == 0 || ids.length() == 0 {
      println("M5PROMPT: usage: moonkuda m5prompt <model.gidx> <id1,id2,...> [steps]")
    } else {
      let t0 = @ffi.moonku_time_ms()
      let out = minicpm5_generate(gidx, ids, steps)
      let t1 = @ffi.moonku_time_ms()
      println("M5PROMPT TOKENS: \{@debug.to_string(out)}")
      println("M5PROMPT TIMING: total_ms=\{t1 - t0} steps=\{out.length()}")
    }
    return
  }
  if cmd == "m5gpu" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let ids = if args.length() > 3 { m5_parse_ids(args[3]) } else { [] }
    let maxnew = if args.length() > 4 { parse_int_arg(args[4]) } else { 4 }
    if gidx.length() == 0 || ids.length() == 0 {
      println("M5GPU: usage: moonkuda m5gpu <target.gidx> <id1,id2,...> [max_new_tokens]")
    } else {
      ignore(run_minicpm5_gpu(gidx, ids, maxnew))
    }
    return
  }
  if cmd == "g4gpu" || cmd == "gemma4gpu" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let ids = if args.length() > 3 { m5_parse_ids(args[3]) } else { [] }
    let maxnew = if args.length() > 4 { parse_int_arg(args[4]) } else { 4 }
    if gidx.length() == 0 || ids.length() == 0 {
      println("G4GPU: usage: moonkuda g4gpu <target.gidx> <id1,id2,...> [max_new_tokens]")
    } else {
      ignore(run_gemma4_gpu(gidx, ids, maxnew))
    }
    return
  }
  if cmd == "muse" || cmd == "musegpu" {
    let path = if args.length() > 2 { args[2] } else { "" }
    let ids = if args.length() > 3 { m5_parse_ids(args[3]) } else { [] }
    let maxnew = if args.length() > 4 { parse_int_arg(args[4]) } else { 4 }
    let resident = if args.length() > 5 { parse_int_arg(args[5]) } else { -1 }
    if path.length() == 0 || ids.length() == 0 {
      println("MUSE: usage: moonkuda muse <model.gguf> <id1,id2,...> [max_new_tokens] [resident_layers]")
    } else {
      ignore(run_muse_gpu(path, ids, maxnew, resident))
    }
    return
  }
  if cmd == "m5dspark" {
    let tg = if args.length() > 2 { args[2] } else { "" }
    let dg = if args.length() > 3 { args[3] } else { "" }
    let ids = if args.length() > 4 { m5_parse_ids(args[4]) } else { [] }
    let maxnew = if args.length() > 5 { parse_int_arg(args[5]) } else { 4 }
    let pmin = if args.length() > 6 { parse_float_arg(args[6]) } else { 0.0 }
    if tg.length() == 0 || dg.length() == 0 || ids.length() == 0 {
      println("M5DSPARK: usage: moonkuda m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min]")
    } else {
      ignore(run_minicpm5_dspark(tg, dg, ids, maxnew, pmin))
    }
    return
  }
  if cmd == "m5dsparkgpu" {
    let tg = if args.length() > 2 { args[2] } else { "" }
    let dg = if args.length() > 3 { args[3] } else { "" }
    let ids = if args.length() > 4 { m5_parse_ids(args[4]) } else { [] }
    let maxnew = if args.length() > 5 { parse_int_arg(args[5]) } else { 8 }
    let pmin = if args.length() > 6 { parse_float_arg(args[6]) } else { 0.7 }
    let use_batch = if args.length() > 7 { parse_int_arg(args[7]) != 0 } else { true }
    if tg.length() == 0 || dg.length() == 0 || ids.length() == 0 {
      println("M5DSPARKGPU: usage: moonkuda m5dsparkgpu <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens=8] [p_min=0.7] [batch=1]")
    } else {
      ignore(run_minicpm5_dspark_gpu_mode(tg, dg, ids, maxnew, pmin, use_batch))
    }
    return
  }
  if cmd == "specdump" {
    let path = if args.length() > 2 { args[2] } else { "" }
    if path.length() == 0 {
      println("SPECDUMP: usage: moonkuda specdump <snapshot.bin|model.gidx> [--json]")
    } else {
      let json_mode = args.length() > 3 && args[3] == "--json"
      ignore(run_spec_dump(path, json_mode))
    }
    return
  }
  if cmd == "specwrite" {
    let path = if args.length() > 2 { args[2] } else { "" }
    let out = if args.length() > 3 { args[3] } else { "" }
    if path.length() == 0 {
      println("SPECWRITE: usage: moonkuda specwrite <snapshot.bin|model.gidx> [out.spec.json]")
    } else {
      ignore(run_spec_write(path, out))
    }
    return
  }
  if cmd == "runmodel" {
    let path = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    let steps = if args.length() > 4 { parse_int_arg(args[4]) } else { 2 }
    if path.length() == 0 {
      println("RUNMODEL: usage: moonkuda runmodel <snapshot.bin> [token_id] [steps]")
    } else {
      ignore(run_unified_forward(path, tok, steps))
    }
    return
  }
  if cmd == "runnercheck" {
    let path = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if path.length() == 0 {
      println("RUNNERCHECK: usage: moonkuda runnercheck <snapshot.bin> [token_id]")
    } else {
      ignore(run_runner_check(path, tok))
    }
    return
  }
  if cmd == "ginfo" {
    let a = if args.length() > 2 { args[2] } else { "" }
    let ok = inspect_gidx(a)
    println("GINFO: \{if ok { "PASS" } else { "FAIL" }}")
    return
  }
  if cmd == "selfcheck" {
    let a = if args.length() > 2 { args[2] } else { "" }
    if a.length() == 0 {
      println("SELFCHECK: usage: moonkuda selfcheck <model.gidx>")
    } else {
      let ok = run_selfcheck(a)
      println("SELFCHECK: \{if ok { "PASS" } else { "FAIL" }}")
    }
    return
  }
  if cmd == "dvec" {
    let a = if args.length() > 2 { args[2] } else { "" }
    let b = if args.length() > 3 { args[3] } else { "" }
    let c = if args.length() > 4 { args[4] } else { "" }
    let d = if args.length() > 5 { args[5] } else { "" }
    let ok = check_dequant_vectors(a, b, c, d)
    println("DVEC: \{if ok { "PASS" } else { "FAIL" }}")
    return
  }
  if cmd == "gfull" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let tok = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
    if gidx.length() == 0 {
      println("GFULL: usage: moonkuda gfull <model.gidx> [token_id]")
    } else {
      ignore(run_gguf_full_forward(gidx, tok))
    }
  } else if cmd == "gcheck" {
    let gidx = if args.length() > 2 { args[2] } else { "" }
    let ref_path = if args.length() > 3 { args[3] } else { "" }
    if gidx.length() == 0 || ref_path.length() == 0 {
      println("GCHECK: usage: moonkuda gcheck <model.gidx> <ref-layer0.bin>")
    } else {
      ignore(check_gguf_direct(gidx, ref_path))
    }
  } else if cmd == "moe" {
    let snap_path = if args.length() > 2 { args[2] } else { "" }
    if snap_path.length() == 0 {
      println("MOE: usage: moonkuda moe <moe-snapshot.bin> [layer_limit]")
    } else {
      let limit = if args.length() > 3 { parse_int_arg(args[3]) } else { 1 }
      ignore(run_moe_forward(snap_path, limit))
    }
  } else if cmd == "full" {
    let snap_path = if args.length() > 2 { args[2] } else { "" }
    if snap_path.length() == 0 {
      println("FULL: usage: moonkuda full <snapshot.bin> [text] [tokenizer.mkt1]")
    } else if args.length() == 3 && nanbeige_snapshot_supported(snap_path) {
      let prompt : Array[Int] = [1, 2, 3]
      ignore(run_nanbeige_forward(snap_path, prompt, 2))
    } else if args.length() > 3 && nanbeige_snapshot_supported(snap_path) {
      let text = args[3]
      let tk_path = if args.length() > 4 { args[4] } else {
        "E:/model/_snapshots/.moonkuda/qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf.mkt1"
      }
      ignore(run_nanbeige_text(snap_path, tk_path, text))
    } else if args.length() > 3 {
      let text = args[3]
      let tk_path = if args.length() > 4 { args[4] } else {
        "E:/model/_snapshots/.moonkuda/qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf.mkt1"
      }
      ignore(run_full_text(snap_path, tk_path, text))
    } else {
      ignore(run_full_forward(snap_path))
    }
  } else if cmd == "serve" {
    let mut port = 8642
    let mut host = "0.0.0.0"
    let mut catalog_path = "E:/model/_snapshots/catalog.json"
    let mut idle_unload = 300
    let mut idle_exit = 0
    let mut gidx_dir = "E:/A3.8/release/moonkuda/docs/evidence/moonkuda/weights"
    let mut wb_cache = ""
    let mut scan_depth = 6
    let mut scan_timeout = 120000
    let mut i = 2
    while i < args.length() {
      if args[i] == "--port" && i + 1 < args.length() {
        port = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--host" && i + 1 < args.length() {
        host = args[i + 1]
        i = i + 2
      } else if args[i] == "--catalog" && i + 1 < args.length() {
        catalog_path = args[i + 1]
        i = i + 2
      } else if args[i] == "--idle-unload" && i + 1 < args.length() {
        idle_unload = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--idle-exit" && i + 1 < args.length() {
        idle_exit = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--model" && i + 1 < args.length() {
        println("SERVE: --model ignored in lazy-load mode; harness selects via request.model")
        i = i + 2
      } else if args[i] == "--gidx-dir" && i + 1 < args.length() {
        gidx_dir = args[i + 1]
        i = i + 2
      } else if args[i] == "--workbench-cache" && i + 1 < args.length() {
        wb_cache = args[i + 1]
        i = i + 2
      } else if args[i] == "--scan-depth" && i + 1 < args.length() {
        scan_depth = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--scan-timeout" && i + 1 < args.length() {
        scan_timeout = parse_int_arg(args[i + 1])
        i = i + 2
      } else {
        i = i + 1
      }
    }
    check("ku_init", ku_init())
    check("ku_ctx_create", ku_ctx_create())
    let models = load_catalog(catalog_path)
    let cache_path = if wb_cache.length() > 0 { wb_cache } else { join_path(dir_of(catalog_path), "workbench-index.json") }
    let wb = wb_config(cache_path, scan_depth, scan_timeout, models, gidx_dir)
    println("SERVE: catalog=\{catalog_path} models=\{models.length()} preload=off gidx_dir=\{gidx_dir} wb_cache=\{cache_path} preps=\{wb.preps.length()}")
    ignore(serve(port, host, models, idle_unload, idle_exit, wb))
  } else if cmd == "discover" {
    let roots : Array[String] = []
    let mut gidx_dir = "E:/A3.8/release/moonkuda/docs/evidence/moonkuda/weights"
    let mut out_path = ""
    let mut i = 2
    while i < args.length() {
      if args[i] == "--root" && i + 1 < args.length() {
        roots.push(args[i + 1])
        i = i + 2
      } else if args[i] == "--roots" && i + 1 < args.length() {
        for seg in split_semis(args[i + 1]) { roots.push(seg) }
        i = i + 2
      } else if args[i] == "--gidx-dir" && i + 1 < args.length() {
        gidx_dir = args[i + 1]
        i = i + 2
      } else if args[i] == "--out" && i + 1 < args.length() {
        out_path = args[i + 1]
        i = i + 2
      } else {
        i = i + 1
      }
    }
    if roots.length() == 0 { roots.push("E:/model/_snapshots") }
    let snap_root = join_path(roots[0], ".moonkuda")
    let models : Array[ModelEntry] = []
    for root in roots {
      let files : Array[String] = []
      scan_root(root, 4, files)
      println("DIAG: root=\{root} files=\{files.length()}")
      for f in files {
        match inspect_model(f, snap_root) {
          Some(e) => {
            models.push(e)
            let moe = if e.is_moe { " moe=\{e.expert_count}/\{e.expert_used} ffn_exp=\{e.ffn_exp}" } else { "" }
            println("DISCOVER: \{e.key} arch=\{e.arch} quant=\{e.quant} dim=\{e.dim} ffn=\{e.ffn} heads=\{e.n_heads}/\{e.n_kv_heads} hd=\{e.head_dim} layers=\{e.layers} full_attn=\{e.full_attn} tok=\{e.tok_count} merges=\{e.merge_count} eos=\{e.eos} snap=\{if e.snapshot_ready { "ready" } else { "missing" }}\{moe}")
          }
          None => println("DISCOVER: skipped \{f}")
        }
      }
    }
    let with_gidx = apply_gidx(models, gidx_dir)
    let json = catalog_json(roots, with_gidx)
    let jb = FixedArray::make(json.length() + 1, b'\x00')
    for i in 0..<json.length() { jb[i] = (json[i].to_uint() & 0xFF).to_byte() }
    let catalog_path = if out_path.length() > 0 { out_path } else { join_path(roots[0], "catalog.json") }
    let rc = @ffi.moonku_write_file(cat_path_bytes(catalog_path), catalog_path.length(), jb, json.length())
    println("CATALOG: models=\{models.length()} bytes=\{json.length()} write_rc=\{rc} path=\{catalog_path}")
  } else if cmd == "bench" {
    let mut snap = ""
    let mut bench_tokens = 16
    let mut bench_rounds = 1
    let mut i = 2
    while i < args.length() {
      if args[i] == "--tokens" && i + 1 < args.length() {
        bench_tokens = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--rounds" && i + 1 < args.length() {
        bench_rounds = parse_int_arg(args[i + 1])
        i = i + 2
      } else if snap.length() == 0 {
        snap = args[i]
        i = i + 1
      } else {
        i = i + 1
      }
    }
    if snap.length() == 0 {
      println("BENCH: usage: moonkuda bench <snapshot.bin|gidx> [--tokens N] [--rounds R]")
    } else {
      let prompt : Array[Int] = [1, 2, 3]
      for r in 0..<bench_rounds {
        println("BENCH: round=\{r} " + full_bench(snap, prompt, bench_tokens))
      }
    }
  } else if cmd == "wbscan" {
    let mut roots : Array[String] = []
    let mut depth = 6
    let mut timeout_ms = 120000
    let mut cache = "E:/model/_snapshots/workbench-index.json"
    let mut i = 2
    while i < args.length() {
      if args[i] == "--roots" && i + 1 < args.length() {
        for seg in split_semis(args[i + 1]) { roots.push(seg) }
        i = i + 2
      } else if args[i] == "--depth" && i + 1 < args.length() {
        depth = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--timeout" && i + 1 < args.length() {
        timeout_ms = parse_int_arg(args[i + 1])
        i = i + 2
      } else if args[i] == "--cache" && i + 1 < args.length() {
        cache = args[i + 1]
        i = i + 2
      } else {
        i = i + 1
      }
    }
    if roots.length() == 0 { roots = wb_drives() }
    let wb = wb_config(cache, depth, timeout_ms, [], "")
    ignore(wb_start_scan(wb, roots, depth, timeout_ms))
    while true {
      wb_scan_step(wb.scans, 200)
      if wb.scans[0].status != "running" { break }
    }
    let groups = wb_groups(wb.scans)
    ignore(wb_cache_write(cache, groups))
    println("WBSCAN: status=\{wb.scans[0].status} dirs=\{wb.scans[0].dirs} files=\{wb.scans[0].files} models=\{groups.length()} cache=\{cache}")
    println(wb_groups_json(groups, []))
  } else {
    run_engine_harness()
  }
}

///| Split a semicolon-separated list into its parts.
fn split_semis(v : String) -> Array[String] {
  let out : Array[String] = []
  let mut cur = ""
  for i in 0..<v.length() {
    let c = v[i].to_int()
    if c == 59 {
      if cur.length() > 0 { out.push(cur) }
      cur = ""
    } else {
      cur = cur + (c).unsafe_to_char().to_string()
    }
  }
  if cur.length() > 0 { out.push(cur) }
  out
}

///| Directory part of a path, without the trailing separator.
fn dir_of(path : String) -> String {
  let mut last = -1
  for i in 0..<path.length() {
    let c = path[i].to_int()
    if c == 47 || c == 92 { last = i }
  }
  if last <= 0 { return "." }
  let mut out = ""
  for i in 0..<last { out = out + (path[i].to_int()).unsafe_to_char().to_string() }
  out
}
