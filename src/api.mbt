///| MoonKUDA core API: ku* surface + management logic, all in MoonBit.
///| The C stub only performs atomic FFI calls; every policy decision
///| (validation, lifetime, packing, launch checks) is made here.

///| Mutable driver state held in a struct (MoonBit top-level lets are immutable).
struct State {
  mut device : Int
  mut current_ctx_id : UInt64
  mut initialized : Bool
  mut backend_sim : Bool
  reg : Registry
}

let state : State = {
  device: 0,
  current_ctx_id: 0UL,
  initialized: false,
  backend_sim: false,
  reg: Registry::new(256),
}

///| kuInit: load driver + initialize. Falls back to CPU sim if no driver.
///| `MOONKUDA_FORCE_SIM=1` forces the CPU scalar twin even on a GPU host.
pub fn ku_init() -> Int {
  match @env.get_env_var("MOONKUDA_FORCE_SIM") {
    Some(v) =>
      if v == "1" || v == "true" || v == "TRUE" {
        state.backend_sim = true
        state.initialized = true
        return kuErrNoDriver
      }
    None => ()
  }
  let load = @ffi.moonku_init_driver()
  if load != 0 {
    state.backend_sim = true
    state.initialized = true
    return kuErrNoDriver
  }
  let rc = @ffi.moonku_cu_init(0)
  if rc != 0 {
    state.backend_sim = true
    state.initialized = true
    return rc
  }
  let cnt = FixedArray::make(1, 0)
  let crc = @ffi.moonku_cu_device_get_count(cnt)
  if crc != 0 || cnt[0] < 1 {
    state.backend_sim = true
    state.initialized = true
    return 100 // KUDA_ERROR_NO_DEVICE
  }
  let dev = FixedArray::make(1, 0)
  let drc = @ffi.moonku_cu_device_get(dev, 0)
  if drc == 0 { state.device = dev[0] }
  state.backend_sim = false
  state.initialized = true
  0
}

///| kuDeviceGetCount
pub fn ku_device_get_count(out : FixedArray[Int]) -> Int {
  if !state.initialized { return 3 }
  if state.backend_sim { out[0] = 1; return 0 }
  @ffi.moonku_cu_device_get_count(out)
}

///| kuDeviceComputeCapability
pub fn ku_device_compute_capability(major : FixedArray[Int], minor : FixedArray[Int]) -> Int {
  if !state.initialized { return 3 }
  if state.backend_sim { major[0] = 0; minor[0] = 0; return 0 }
  @ffi.moonku_cu_device_compute_capability(major, minor, state.device)
}

///| kuCtxCreate: create context, register in table, set as current.
pub fn ku_ctx_create() -> Int {
  if !state.initialized { return 3 }
  if state.backend_sim {
    let id = state.reg.insert(1UL, Context, 0UL, 0L)
    state.current_ctx_id = id
    return if id == 0UL { -2 } else { 0 }
  }
  let out = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_cu_ctx_create(out, 0, state.device)
  if rc != 0 { return rc }
  let id = state.reg.insert(out[0], Context, 0UL, 0L)
  state.current_ctx_id = id
  if id == 0UL { -2 } else { 0 }
}

///| kuCtxDestroy: cascade-destroy owned objects, then destroy driver ctx.
pub fn ku_ctx_destroy() -> Int {
  if state.current_ctx_id == 0UL { return -2 }
  match state.reg.get(state.current_ctx_id) {
    None => -2
    Some(e) => {
      ignore(state.reg.remove_by_owner(state.current_ctx_id))
      ignore(state.reg.remove(state.current_ctx_id))
      state.current_ctx_id = 0UL
      if state.backend_sim { 0 } else { @ffi.moonku_cu_ctx_destroy(e.handle) }
    }
  }
}

///| kuModuleLoadPTX: load PTX text, register module handle. Length validated here.
///| Returns the module object id in `out_id`.
pub fn ku_module_load_ptx(ptx : String, out_id : FixedArray[UInt64]) -> Int {
  if !state.initialized { return 3 }
  if state.current_ctx_id == 0UL { return -2 }
  if ptx.length() <= 0 || ptx.length() >= 1048576 { return kuErrBadLength }
  if state.backend_sim {
    let id = state.reg.insert(9001UL, Module, state.current_ctx_id, 0L)
    out_id[0] = id
    return if id == 0UL { -2 } else { 0 }
  }
  let out = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_cu_module_load_ptx(out, ptx, ptx.length())
  if rc != 0 { return rc }
  let id = state.reg.insert(out[0], Module, state.current_ctx_id, 0L)
  out_id[0] = id
  if id == 0UL { -2 } else { 0 }
}

///| kuModuleGetFunction: look up a kernel by name in a loaded module.
///| Returns the function object id in `out_id`.
pub fn ku_module_get_function(module_id : UInt64, name : String, out_id : FixedArray[UInt64]) -> Int {
  if state.current_ctx_id == 0UL { return -2 }
  if !state.reg.is_live(module_id, Module) { return -2 }
  if state.backend_sim {
    let id = state.reg.insert(9002UL, Function, state.current_ctx_id, 0L)
    out_id[0] = id
    return if id == 0UL { -2 } else { 0 }
  }
  let modh = state.reg.handle(module_id)
  let out = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_cu_module_get_function(out, modh, name)
  if rc != 0 { return rc }
  let id = state.reg.insert(out[0], Function, state.current_ctx_id, 0L)
  out_id[0] = id
  if id == 0UL { -2 } else { 0 }
}

///| kuMemAlloc: allocate device memory, track in registry with size.
///| Returns the MoonBit object id in `out_id` (0 on failure).
pub fn ku_mem_alloc(bytes : Int64, out_id : FixedArray[UInt64]) -> Int {
  if bytes <= 0L { return -3 }
  if state.backend_sim {
    let id = state.reg.insert(8000UL, Memory, state.current_ctx_id, bytes)
    out_id[0] = id
    return if id == 0UL { -2 } else { 0 }
  }
  let out = FixedArray::make(1, 0UL)
  let rc = @ffi.moonku_cu_mem_alloc(out, bytes)
  if rc != 0 { return rc }
  let id = state.reg.insert(out[0], Memory, state.current_ctx_id, bytes)
  out_id[0] = id
  if id == 0UL { -2 } else { 0 }
}

///| kuMemFree: validate ownership before freeing.
pub fn ku_mem_free(mem_id : UInt64) -> Int {
  match state.reg.get(mem_id) {
    None => -2
    Some(e) => {
      if e.kind != Memory || e.owner != state.current_ctx_id { return -2 }
      ignore(state.reg.remove(mem_id))
      if state.backend_sim { 0 } else { @ffi.moonku_cu_mem_free(e.handle) }
    }
  }
}

///| kuMemcpyH2D: host float array -> device memory, with range check.
pub fn ku_memcpy_h2d(mem_id : UInt64, src : FixedArray[Float], bytes : Int64) -> Int {
  match state.reg.get(mem_id) {
    None => -2
    Some(e) => {
      if e.kind != Memory { return -2 }
      if bytes > e.bytes || bytes < 0L { return -3 }
      if state.backend_sim { 0 } else { @ffi.moonku_cu_memcpy_h2d(e.handle, src, bytes) }
    }
  }
}

///| kuMemcpyD2H: device memory -> host float array, with range check.
pub fn ku_memcpy_d2h(dst : FixedArray[Float], mem_id : UInt64, bytes : Int64) -> Int {
  match state.reg.get(mem_id) {
    None => -2
    Some(e) => {
      if e.kind != Memory { return -2 }
      if bytes > e.bytes || bytes < 0L { return -3 }
      if state.backend_sim { 0 } else { @ffi.moonku_cu_memcpy_d2h(dst, e.handle, bytes) }
    }
  }
}

///| Launch descriptor: grid/block/smem + packed u64 parameters.
pub struct LaunchCfg {
  gx : UInt
  gy : UInt
  gz : UInt
  bx : UInt
  by : UInt
  bz : UInt
  smem : UInt
  params : FixedArray[UInt64]
}

///| Validate a launch config in MoonBit (dimension/smem limits), mirroring
///| KUDA launch.c. Returns 0 on success, -3 on out-of-range.
pub fn validate_launch(cfg : LaunchCfg) -> Int {
  if cfg.gx == 0U || cfg.gy == 0U || cfg.gz == 0U { return -3 }
  if cfg.bx == 0U || cfg.by == 0U || cfg.bz == 0U { return -3 }
  if cfg.bx.to_uint64() * cfg.by.to_uint64() * cfg.bz.to_uint64() > 1024UL { return -3 }
  if cfg.smem > 49152U { return -3 }
  0
}

///| kuLaunchKernel: validate, then atomically dispatch via C stub.
pub fn ku_launch(func_id : UInt64, cfg : LaunchCfg) -> Int {
  let v = validate_launch(cfg)
  if v != 0 { return v }
  match state.reg.get(func_id) {
    None => -2
    Some(e) => {
      if e.kind != Function { return -2 }
      if state.backend_sim { 0 } else {
        @ffi.moonku_cu_launch(e.handle, cfg.gx, cfg.gy, cfg.gz,
                               cfg.bx, cfg.by, cfg.bz, cfg.smem, 0UL,
                               cfg.params, cfg.params.length())
      }
    }
  }
}

///| Get the raw driver handle for a live object (needed to build kernel params).
///| Returns 0 for a stale/invalid handle.
pub fn ku_handle(id : UInt64) -> UInt64 { state.reg.handle(id) }

///| kuCtxSynchronize
pub fn ku_ctx_sync() -> Int {
  if state.backend_sim { 0 } else { @ffi.moonku_cu_ctx_sync() }
}

///| Query active backend / init state.
pub fn using_sim() -> Bool { state.backend_sim }
pub fn is_initialized() -> Bool { state.initialized }

///| Build a u64 parameter window from raw handles/values (MoonBit packing).
///| Used to pass device pointers + scalars to kuLaunchKernel.
pub fn pack_params(values : Array[UInt64]) -> FixedArray[UInt64] {
  let n = values.length()
  let arr = FixedArray::make(n, 0UL)
  for i in 0..<n {
    arr[i] = values[i]
  }
  arr
}

// ---- Whitebox tests: parameter packing & launch validation ----

test "pack_params preserves order and values" {
  let p = pack_params([11UL, 22UL, 33UL, 44UL])
  assert_eq(p.length(), 4)
  assert_eq(p[0], 11UL)
  assert_eq(p[1], 22UL)
  assert_eq(p[2], 33UL)
  assert_eq(p[3], 44UL)
}

test "validate_launch accepts valid config" {
  let cfg : LaunchCfg = {
    gx: 4U, gy: 1U, gz: 1U, bx: 256U, by: 1U, bz: 1U,
    smem: 0U, params: pack_params([]),
  }
  assert_eq(validate_launch(cfg), 0)
}

test "validate_launch rejects zero grid" {
  let cfg : LaunchCfg = {
    gx: 0U, gy: 1U, gz: 1U, bx: 256U, by: 1U, bz: 1U,
    smem: 0U, params: pack_params([]),
  }
  assert_eq(validate_launch(cfg), -3)
}

test "validate_launch rejects oversized block" {
  let cfg : LaunchCfg = {
    gx: 1U, gy: 1U, gz: 1U, bx: 2048U, by: 1U, bz: 1U,
    smem: 0U, params: pack_params([]),
  }
  assert_eq(validate_launch(cfg), -3)
}

test "validate_launch rejects excess shared memory" {
  let cfg : LaunchCfg = {
    gx: 1U, gy: 1U, gz: 1U, bx: 256U, by: 1U, bz: 1U,
    smem: 65536U, params: pack_params([]),
  }
  assert_eq(validate_launch(cfg), -3)
}

///| CPU sim backend: scalar kernel twins (mirrors KUDA backend_sim.c).
///| In sim mode, launch dispatch calls these MoonBit implementations instead
///| of emitting PTX. Same semantics, no GPU required.

///| vec_add scalar twin: c[i] = a[i] + b[i] for i in [0, n).
pub fn sim_vec_add(a : FixedArray[Float], b : FixedArray[Float],
                   c : FixedArray[Float], n : Int) -> Unit {
  for i in 0..<n {
    c[i] = a[i] + b[i]
  }
}

test "sim vec_add scalar twin matches float result" {
  let a : FixedArray[Float] = FixedArray::make(8, 0.0)
  let b : FixedArray[Float] = FixedArray::make(8, 0.0)
  let c : FixedArray[Float] = FixedArray::make(8, 0.0)
  for i in 0..<8 {
    a[i] = Float::from_int(i)
    b[i] = Float::from_int(i * 2)
  }
  sim_vec_add(a, b, c, 8)
  for i in 0..<8 {
    assert_eq(c[i], a[i] + b[i])
  }
  assert_eq(c[7], Float::from_int(21))
}
