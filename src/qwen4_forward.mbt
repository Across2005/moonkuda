///| L37: qwen4exp (Qwen4-35B-A3B) host FP32 forward baseline.
const Q4_INDEXER_TOP_K : Int = 2048
///|
///| Reads quantized weights directly from GGUF (shard1 via GIDX, shard2 PLE
///| table via row slices); no FP32 tensor materialization. Covers trunk layers
///| 0..39 (blk.40 nextn MTP is excluded), HC wide residual, layer-1 PLE,
///| 30 SSM layers, 10 full-attention QSA layers (dense path while all pools fit
///| the top-k budget, k-pool indexer selection beyond it), softmax top-8 +
///| shared MoE, final output_hc mixer and output.weight head.

struct Q4PleTable {
  path : String
  data_off : Int64
  gg_type : Int
  row_elems : Int
}

pub struct Q4Forward {
  snap : LazySnapshot
  ple : Q4PleTable?
  trunk_layers : Int
  attn_layers : Array[Bool]
  kpool : Int
  indexer_dim : Int
  batch : Bool
  aux : Bool
  policy : ExecPolicy
  mut gpu : Q4Gpu?
}

pub struct Q4State {
  k_cache : Array[Array[Float]]
  v_cache : Array[Array[Float]]
  ssm : Array[SsmState?]
  delta_dev : Array[UInt64]
  delta_gpu : Bool
  mut ple_hist : Array[Float]
  prev_tokens : Array[Int]
  idx_k : Array[Array[Float]]
  idx_pool : Array[Array[Float]]
  mut pos : Int
  ctx_cap : Int
}

pub struct Q4Result {
  top : Array[Int]
  hidden_rms : Float
  layer_rms : Array[Float]
  finite : Bool
  prof_embed : Int64
  prof_ple : Int64
  prof_hc : Int64
  prof_attn : Int64
  prof_ssm : Int64
  prof_moe : Int64
  prof_lm : Int64
}

// ---- GPU F32 GEMV context (L37 P1) ----

struct Q4Slice {
  key : String
  off : Int64
  len : Int
  t_off : Int64
  gg_type : Int
  in_dim : Int
  rows_total : Int
  row_start : Int
  row_count : Int
}

struct Q4Pref {
  r : @engine.SliceReader
  sched : Array[Q4Slice]
  slots : Map[String, Int]
  n_slots : Int
  mut next : Int
}

struct Q4Gpu {
  stream : UInt64
  gemv : @engine.KernelHandle
  gemv_q4k : @engine.KernelHandle
  gemv_q8_0 : @engine.KernelHandle
  gemv_q5k : @engine.KernelHandle
  gemv_iq1s : @engine.KernelHandle
  gemv_iq2xxs : @engine.KernelHandle
  gemv_iq2xs : @engine.KernelHandle
  gemv_iq1m : @engine.KernelHandle
  gemv_bf16 : @engine.KernelHandle
  delta_k : @engine.KernelHandle?
  hc_mix_k : @engine.KernelHandle?
  ssm_conv_k : @engine.KernelHandle?
  ssm_gnorm_k : @engine.KernelHandle?
  a_dev : UInt64
  x_dev : UInt64
  y_dev : UInt64
  stage : UInt64
  y_stage : UInt64
  tab_dev : UInt64
  max_elems : Int
  max_x : Int
  max_y : Int
  mut t_dequant : Int64
  mut t_copy : Int64
  mut t_launch : Int64
  mut t_read : Int64
  mut t_sync : Int64
  mut calls : Int
  mut syncs : Int
  mut bytes : Int64
  mut t_unpack : Int64
  mut t_fused : Int64
  mut t_raw : Int64
  mut fused_calls : Int
  mut pref : Q4Pref?
  mut pref_hits : Int
  mut pref_misses : Int
  mut epref : Q4Pref?
  mut exp_hits : Int
  mut exp_misses : Int
  mut t_wait : Int64
  mut t0_dev : UInt64
  mut t0_bytes : Int64
  mut t0_ready : Bool
  mut t0_map : Map[String, UInt64]
  mut t0_hits : Int
}

fn q4_gpu_init(policy : ExecPolicy) -> Q4Gpu? {
  match @engine.transport_init() {
    Err(_) => return None
    Ok(_) => ()
  }
  let max_elems = 26214400
  let max_x = 8192
  let max_y = 12288
  let out = FixedArray::make(1, 0UL)
  if @engine.dev_alloc((max_elems * 4).to_int64(), out) != 0 { return None }
  let a_dev = out[0]
  if @engine.dev_alloc((max_x * 4).to_int64(), out) != 0 {
    ignore(@engine.dev_free(a_dev))
    return None
  }
  let x_dev = out[0]
  if @engine.dev_alloc((max_y * 4).to_int64(), out) != 0 {
    ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
    return None
  }
  let y_dev = out[0]
  let ph = match @engine.pinned_alloc((max_elems * 4).to_int64(), 0U,
                                      FixedArray::make(1, 0UL)) {
    Ok(p) => p
    Err(_) => {
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let yph = match @engine.pinned_alloc((max_y * 4).to_int64(), 0U,
                                       FixedArray::make(1, 0UL)) {
    Ok(p) => p
    Err(_) => {
      ignore(@engine.pinned_release(ph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let st_out = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st_out) {
    Ok(s) => s
    Err(_) => {
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv = match @engine.load_kernel(@engine.PTX_GEMV_F32, "gemv_f32") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_q4k = match @engine.load_kernel(@engine.PTX_GEMV_Q4K, "gemv_q4k") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_q8_0 = match @engine.load_kernel(@engine.PTX_GEMV_Q8_0, "gemv_q8_0") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_q5k = match @engine.load_kernel(@engine.PTX_GEMV_Q5K, "gemv_q5k") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_iq1s = match @engine.load_kernel(@engine.PTX_GEMV_IQ1S, "gemv_iq1s") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_iq2xxs = match @engine.load_kernel(@engine.PTX_GEMV_IQ2XXS, "gemv_iq2xxs") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_iq2xs = match @engine.load_kernel(@engine.PTX_GEMV_IQ2XS, "gemv_iq2xs") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_iq1m = match @engine.load_kernel(@engine.PTX_GEMV_IQ1M, "gemv_iq1m") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  let gemv_bf16 = match @engine.load_kernel(@engine.PTX_GEMV_BF16, "gemv_bf16") {
    Ok(k) => k
    Err(_) => {
      ignore(@engine.stream_destroy(stream))
      ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
      ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
      ignore(@engine.dev_free(y_dev))
      return None
    }
  }
  if @engine.dev_alloc(32768L, out) != 0 {
    ignore(@engine.stream_destroy(stream))
    ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
    ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
    ignore(@engine.dev_free(y_dev))
    return None
  }
  let tab_dev = out[0]
  if @ffi.moonku_iq_tables_fill(ph) != 0 || @engine.pinned_h2d_async(
      ph, tab_dev, @ffi.moonku_iq_tables_bytes().to_int64(), stream) != 0 ||
      @engine.stream_sync(stream) != 0 {
    ignore(@engine.stream_destroy(stream))
    ignore(@engine.pinned_release(ph)); ignore(@engine.pinned_release(yph))
    ignore(@engine.dev_free(a_dev)); ignore(@engine.dev_free(x_dev))
    ignore(@engine.dev_free(y_dev)); ignore(@engine.dev_free(tab_dev))
    return None
  }
  let delta_k = if policy.delta_gpu {
    match @engine.load_kernel(@engine.PTX_Q4_DELTA_STEP, "q4_delta_step") {
      Ok(k) => Some(k)
      Err(_) => None
    }
  } else {
    None
  }
  let hc_mix_k = match @engine.load_kernel(@engine.PTX_Q4_HC_MIX, "q4_hc_mix") {
    Ok(k) => Some(k)
    Err(_) => None
  }
  let ssm_conv_k = match @engine.load_kernel(@engine.PTX_Q4_SSM_CONV, "q4_ssm_conv") {
    Ok(k) => Some(k)
    Err(_) => None
  }
  let ssm_gnorm_k = match @engine.load_kernel(@engine.PTX_Q4_SSM_GNORM, "q4_ssm_gnorm") {
    Ok(k) => Some(k)
    Err(_) => None
  }
  Some({ stream, gemv, gemv_q4k, gemv_q8_0, gemv_q5k, gemv_iq1s,
         gemv_iq2xxs, gemv_iq2xs, gemv_iq1m, gemv_bf16, delta_k,
         hc_mix_k, ssm_conv_k, ssm_gnorm_k,
         a_dev, x_dev, y_dev,
         stage: ph, y_stage: yph, tab_dev,
         max_elems, max_x, max_y,
         t_dequant: 0L, t_copy: 0L, t_launch: 0L, t_read: 0L, t_sync: 0L,
         t_unpack: 0L, t_fused: 0L, t_raw: 0L,
         calls: 0, syncs: 0, fused_calls: 0, bytes: 0L,
         pref: None, pref_hits: 0, pref_misses: 0,
         epref: None, exp_hits: 0, exp_misses: 0, t_wait: 0L,
         t0_dev: 0UL, t0_bytes: 0L, t0_ready: false, t0_map: Map([]),
         t0_hits: 0 })
}

fn q4_gpu_free(g : Q4Gpu) -> Unit {
  match g.pref {
    Some(p) => @engine.slice_reader_close(p.r)
    None => ()
  }
  match g.epref {
    Some(p) => @engine.slice_reader_close(p.r)
    None => ()
  }
  if g.t0_dev != 0UL { ignore(@engine.dev_free(g.t0_dev)) }
  ignore(@engine.stream_destroy(g.stream))
  ignore(@engine.pinned_release(g.stage))
  ignore(@engine.pinned_release(g.y_stage))
  ignore(@engine.dev_free(g.a_dev))
  ignore(@engine.dev_free(g.x_dev))
  ignore(@engine.dev_free(g.y_dev))
  ignore(@engine.dev_free(g.tab_dev))
}

pub fn q4_forward_free(f : Q4Forward) -> Unit {
  match f.gpu {
    Some(g) => q4_gpu_free(g)
    None => ()
  }
  f.gpu = None
}

// ---- L39 T1/T2: async slice prefetch for token-independent qwen4 weights ----

fn q4_slice_key(t : LazyTensor, row_start : Int, row_count : Int) -> String {
  "\{t.data_off}:\{row_start}:\{row_count}"
}

fn q4_fused_type(gg_type : Int) -> Bool {
  gg_type == 12 || gg_type == 8 || gg_type == 13 ||
  gg_type == 16 || gg_type == 17 || gg_type == 19 || gg_type == 29 ||
  gg_type == 30
}

fn q4_pref_add(arr : Array[Q4Slice], snap : LazySnapshot, name : String,
               row_start : Int, row_count : Int) -> Unit {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return
  }
  if t.dims.length() < 2 || !q4_fused_type(t.gg_type) { return }
  let in_dim = t.dims[0]
  let rows_total = t.dims[1]
  if row_start < 0 || row_count <= 0 || row_start + row_count > rows_total {
    return
  }
  let rb = match q4_row_bytes(t.gg_type, in_dim) {
    Some(v) => v
    None => return
  }
  let len64 = rb * row_count.to_int64()
  if len64 <= 0L || len64 > 1073741824L { return }
  let off = t.data_off + rb * row_start.to_int64()
  arr.push({ key: q4_slice_key(t, row_start, row_count), off, len: len64.to_int(),
             t_off: t.data_off, gg_type: t.gg_type, in_dim, rows_total,
             row_start, row_count })
}

fn q4_t0_add_f32(arr : Array[Q4Slice], snap : LazySnapshot, name : String,
                 row_start : Int, row_count : Int) -> Unit {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return
  }
  if t.dims.length() < 2 || t.gg_type != 0 { return }
  let in_dim = t.dims[0]
  let rows_total = t.dims[1]
  if row_start < 0 || row_count <= 0 || row_start + row_count > rows_total {
    return
  }
  let len64 = in_dim.to_int64() * 4L * row_count.to_int64()
  if len64 <= 0L || len64 > 1073741824L { return }
  let off = t.data_off + in_dim.to_int64() * 4L * row_start.to_int64()
  arr.push({ key: q4_slice_key(t, row_start, row_count), off, len: len64.to_int(),
             t_off: t.data_off, gg_type: 0, in_dim, rows_total, row_start,
             row_count })
}

fn q4_pref_schedule(snap : LazySnapshot, trunk : Int, attn_layers : Array[Bool],
                    max_y : Int, max_elems : Int) -> Array[Q4Slice] {
  let out : Array[Q4Slice] = []
  let dim = snap.dim
  let hc = snap.hc_count
  let lr = snap.hc_low_rank
  let hc_dim = hc * dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let qdim = nh * hd
  let kvdim = nkv * hd
  let conv_dim = 2 * snap.ssm_group * snap.ssm_state +
                 snap.ssm_dt_rank * snap.ssm_state
  let inner = snap.ssm_inner
  let hv = snap.ssm_dt_rank
  let fe = snap.ffn_exp
  for il in 0..<trunk {
    let pre = "blk." + il.to_string() + "."
    q4_pref_add(out, snap, pre + "hc_attn_down_inject.weight", 0, lr + hc)
    q4_pref_add(out, snap, pre + "hc_attn_up.weight", 0, hc_dim)
    if attn_layers[il] {
      q4_pref_add(out, snap, pre + "attn_q.weight", 0, 2 * qdim)
      q4_pref_add(out, snap, pre + "attn_k.weight", 0, kvdim)
      q4_pref_add(out, snap, pre + "attn_v.weight", 0, kvdim)
      q4_pref_add(out, snap, pre + "attn_output.weight", 0, dim)
    } else {
      q4_pref_add(out, snap, pre + "attn_qkv_gate.weight", 0, conv_dim + inner)
      q4_pref_add(out, snap, pre + "ssm_beta_alpha.weight", 0, 2 * hv)
      q4_pref_add(out, snap, pre + "ssm_out.weight", 0, dim)
    }
    q4_pref_add(out, snap, pre + "hc_ffn_down_inject.weight", 0, lr + hc)
    q4_pref_add(out, snap, pre + "hc_ffn_up.weight", 0, hc_dim)
    q4_pref_add(out, snap, pre + "ffn_gate_shexp.weight", 0, fe)
    q4_pref_add(out, snap, pre + "ffn_up_shexp.weight", 0, fe)
    q4_pref_add(out, snap, pre + "ffn_down_shexp.weight", 0, dim)
  }
  q4_pref_add(out, snap, "output_hc_down.weight", 0, lr)
  q4_pref_add(out, snap, "output_hc_up.weight", 0, hc_dim)
  let vocab = snap.vocab
  let chunk_e = max_elems / dim
  let chunk = if max_y < chunk_e { max_y } else { chunk_e }
  if chunk > 0 {
    let mut start = 0
    while start < vocab {
      let cnt = if vocab - start < chunk { vocab - start } else { chunk }
      q4_pref_add(out, snap, "output.weight", start, cnt)
      start = start + cnt
    }
  }
  out
}

fn q4_pref_pump(g : Q4Gpu) -> Unit {
  match g.pref {
    Some(p) => {
      while p.next < p.sched.length() && p.slots.length() < p.n_slots {
        let s = p.sched[p.next]
        if p.slots.get(s.key) is Some(_) {
          p.next = p.next + 1
        } else {
          match @engine.slice_reader_post(p.r, s.off, s.len) {
            Some(slot) => {
              p.slots.set(s.key, slot)
              p.next = p.next + 1
            }
            None => break
          }
        }
      }
    }
    None => ()
  }
}

fn q4_pref_take(g : Q4Gpu, key : String) -> Int? {
  match g.pref {
    Some(p) =>
      match p.slots.get(key) {
        Some(slot) => {
          let tw = @ffi.moonku_time_us()
          let st = @engine.slice_reader_wait(p.r, slot, 5000)
          g.t_wait += @ffi.moonku_time_us() - tw
          p.slots.remove(key)
          if st == 2 {
            g.pref_hits += 1
            return Some(slot)
          } else {
            ignore(@engine.slice_reader_done(p.r, slot))
            g.pref_misses += 1
            return None
          }
        }
        None => {
          g.pref_misses += 1
          return None
        }
      }
    None => None
  }
}

fn q4_pref_release(g : Q4Gpu, slot : Int) -> Unit {
  match g.pref {
    Some(p) => ignore(@engine.slice_reader_done(p.r, slot))
    None => ()
  }
  q4_pref_pump(g)
}

fn q4_pref_attach(g : Q4Gpu, snap : LazySnapshot, trunk : Int,
                  attn_layers : Array[Bool]) -> Unit {
  let sched = q4_pref_schedule(snap, trunk, attn_layers, g.max_y, g.max_elems)
  if sched.length() == 0 { return }
  let mut max_len = 0
  for s in sched {
    if s.len > max_len { max_len = s.len }
  }
  if max_len <= 0 { return }
  let n_slots = 6
  match @engine.slice_reader_open(snap.path, n_slots, max_len, n_slots) {
    Ok(rd) => {
      let slots : Map[String, Int] = Map([])
      g.pref = Some({ r: rd, sched, slots, n_slots, next: 0 })
      q4_pref_pump(g)
    }
    Err(_) => ()
  }
}

fn q4_expert_key(t : LazyTensor, expert : Int) -> String {
  "\{t.data_off}:\{expert}"
}

fn q4_epref_attach(g : Q4Gpu, snap : LazySnapshot) -> Unit {
  let mut max_len = 0
  for t in snap.tensors {
    if t.dims.length() >= 3 && q4_fused_type(t.gg_type) {
      let rb = match q4_row_bytes(t.gg_type, t.dims[0]) {
        Some(v) => v
        None => continue
      }
      let len64 = rb * t.dims[1].to_int64()
      if len64 > 0L && len64 < 1073741824L {
        let l = len64.to_int()
        if l > max_len { max_len = l }
      }
    }
  }
  if max_len <= 0 { return }
  let n_slots = 32
  match @engine.slice_reader_open(snap.path, n_slots, max_len, 6) {
    Ok(rd) => {
      let slots : Map[String, Int] = Map([])
      g.epref = Some({ r: rd, sched: [], slots, n_slots, next: 0 })
    }
    Err(_) => ()
  }
}

fn q4_epref_post(g : Q4Gpu, snap : LazySnapshot, pre : String,
                 experts : Array[Int]) -> Unit {
  match g.epref {
    Some(p) => {
      let names = [pre + "ffn_gate_exps.weight", pre + "ffn_up_exps.weight",
                   pre + "ffn_down_exps.weight"]
      for e in experts {
        for name in names {
          let t = match lazy_tensor_meta(snap, name) {
            Some(t) => t
            None => continue
          }
          if t.dims.length() < 3 || !q4_fused_type(t.gg_type) { continue }
          let rb = match q4_row_bytes(t.gg_type, t.dims[0]) {
            Some(v) => v
            None => continue
          }
          let ne1 = t.dims[1]
          let len64 = rb * ne1.to_int64()
          if len64 <= 0L || len64 > 1073741824L { continue }
          let off = t.data_off + rb * ne1.to_int64() * e.to_int64()
          match @engine.slice_reader_post(p.r, off, len64.to_int()) {
            Some(slot) => p.slots.set(q4_expert_key(t, e), slot)
            None => ()
          }
        }
      }
    }
    None => ()
  }
}

fn q4_epref_take(g : Q4Gpu, key : String) -> Int? {
  match g.epref {
    Some(p) =>
      match p.slots.get(key) {
        Some(slot) => {
          let tw = @ffi.moonku_time_us()
          let st = @engine.slice_reader_wait(p.r, slot, 5000)
          g.t_wait += @ffi.moonku_time_us() - tw
          p.slots.remove(key)
          if st == 2 {
            g.exp_hits += 1
            return Some(slot)
          } else {
            ignore(@engine.slice_reader_done(p.r, slot))
            g.exp_misses += 1
            return None
          }
        }
        None => {
          g.exp_misses += 1
          return None
        }
      }
    None => None
  }
}

fn q4_epref_release(g : Q4Gpu, slot : Int) -> Unit {
  match g.epref {
    Some(p) => ignore(@engine.slice_reader_done(p.r, slot))
    None => ()
  }
}

fn q4_select_fused_kernel(g : Q4Gpu, gg_type : Int) -> @engine.KernelHandle? {
  if gg_type == 12 {
    Some(g.gemv_q4k)
  } else if gg_type == 8 {
    Some(g.gemv_q8_0)
  } else if gg_type == 13 {
    Some(g.gemv_q5k)
  } else if gg_type == 19 {
    Some(g.gemv_iq1s)
  } else if gg_type == 16 {
    Some(g.gemv_iq2xxs)
  } else if gg_type == 17 {
    Some(g.gemv_iq2xs)
  } else if gg_type == 29 {
    Some(g.gemv_iq1m)
  } else if gg_type == 30 {
    Some(g.gemv_bf16)
  } else {
    None
  }
}

///| L40 P1: launch one fused dequant+GEMV kernel directly from raw device
///| pointers into an explicit device x/y slot.
fn q4_launch_fused_raw(g : Q4Gpu, kh : @engine.KernelHandle, gg_type : Int,
                       a_ptr : UInt64, x_ptr : UInt64, y_ptr : UInt64,
                       m : Int, k : Int) -> Bool {
  let tab = gg_type == 16 || gg_type == 17 || gg_type == 19 || gg_type == 29
  let params = if tab {
    let p = FixedArray::make(5, 0UL)
    p[0] = a_ptr
    p[1] = x_ptr
    p[2] = y_ptr
    p[3] = k.to_uint64()
    p[4] = g.tab_dev
    p
  } else {
    let p = FixedArray::make(4, 0UL)
    p[0] = a_ptr
    p[1] = x_ptr
    p[2] = y_ptr
    p[3] = k.to_uint64()
    p
  }
  match @engine.launch(kh, params, m.reinterpret_as_uint(), 32U, g.stream) {
    Err(_) => false
    Ok(_) => true
  }
}

fn q4_gpu_fused_run(g : Q4Gpu, kh : @engine.KernelHandle, gg_type : Int,
                    x : Array[Float], m : Int, k : Int, raw_bytes : Int64,
                    raw_ptr : UInt64, t_start : Int64) -> Array[Float]? {
  let t1 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  if @engine.h2d_async(g.x_dev, xf, (k * 4).to_int64(), g.stream) != 0 {
    return None
  }
  if @engine.pinned_h2d_async(raw_ptr, g.a_dev, raw_bytes, g.stream) != 0 {
    return None
  }
  let t2 = @ffi.moonku_time_us()
  if !q4_launch_fused_raw(g, kh, gg_type, g.a_dev, g.x_dev, g.y_dev, m, k) {
    return None
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (m * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t4 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { return None }
  g.syncs += 1
  let t5 = @ffi.moonku_time_us()
  let yf = FixedArray::make(m, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, yf, m) != 0 { return None }
  let out = q4_to_arr(yf)
  let t6 = @ffi.moonku_time_us()
  g.t_copy += t2 - t1
  g.t_launch += t3 - t2
  g.t_read += t4 - t3
  g.t_sync += t5 - t4
  g.t_unpack += t6 - t5
  g.t_fused += t6 - t_start
  g.fused_calls += 1
  g.calls += 1
  g.bytes += (m * k * 4).to_int64()
  Some(out)
}

fn q4_pref_peek(g : Q4Gpu, key : String) -> Bool {
  match g.pref {
    Some(p) => p.slots.get(key) is Some(_)
    None => false
  }
}

fn q4_epref_peek(g : Q4Gpu, key : String) -> Bool {
  match g.epref {
    Some(p) => p.slots.get(key) is Some(_)
    None => false
  }
}

///| L40 P1: two 2-D row-slice GEMVs sharing one x vector (e.g. shared-expert
///| gate/up). Uses prefetched raw slots; returns None without consuming them
///| if either slice is not ready or geometry is unsupported.
fn q4_gpu_pair_rows(g : Q4Gpu, snap : LazySnapshot, name_a : String,
                    name_b : String, x : Array[Float])
                    -> (Array[Float], Array[Float])? {
  let ta = match lazy_tensor_meta(snap, name_a) {
    Some(t) => t
    None => return None
  }
  let tb = match lazy_tensor_meta(snap, name_b) {
    Some(t) => t
    None => return None
  }
  if ta.dims.length() < 2 || tb.dims.length() < 2 { return None }
  let in_dim = ta.dims[0]
  let m = ta.dims[1]
  if tb.dims[0] != in_dim || tb.dims[1] != m || x.length() != in_dim ||
     m <= 0 || in_dim > g.max_x || 2 * m > g.max_y {
    return None
  }
  let ka = match q4_select_fused_kernel(g, ta.gg_type) {
    Some(k) => k
    None => return None
  }
  let kb = match q4_select_fused_kernel(g, tb.gg_type) {
    Some(k) => k
    None => return None
  }
  let rba = match q4_row_bytes(ta.gg_type, in_dim) {
    Some(v) => v
    None => return None
  }
  let rbb = match q4_row_bytes(tb.gg_type, in_dim) {
    Some(v) => v
    None => return None
  }
  let rawa = rba * m.to_int64()
  let rawb = rbb * m.to_int64()
  let off_b = ((rawa + 255L) / 256L) * 256L
  if rawa <= 0L || rawb <= 0L ||
     off_b + rawb > (g.max_elems * 4).to_int64() {
    return None
  }
  let keya = q4_slice_key(ta, 0, m)
  let keyb = q4_slice_key(tb, 0, m)
  if g.t0_ready {
    match g.t0_map.get(keya) {
      Some(pa) =>
        match g.t0_map.get(keyb) {
          Some(pb) => {
            let t0 = @ffi.moonku_time_us()
            let xf = q4_to_fa(x)
            if @engine.h2d_async(g.x_dev, xf, (in_dim * 4).to_int64(), g.stream) != 0 {
              return None
            }
            let t1 = @ffi.moonku_time_us()
            let yb = g.y_dev + (m * 4).to_uint64()
            let ok = q4_launch_fused_raw(g, ka, ta.gg_type, pa, g.x_dev,
                                         g.y_dev, m, in_dim) &&
                     q4_launch_fused_raw(g, kb, tb.gg_type, pb, g.x_dev, yb,
                                         m, in_dim)
            let t2 = @ffi.moonku_time_us()
            if !ok {
              ignore(@engine.stream_sync(g.stream))
              return None
            }
            if @engine.pinned_d2h_async(g.y_stage, g.y_dev,
                                        (2 * m * 4).to_int64(), g.stream) != 0 {
              return None
            }
            let t3 = @ffi.moonku_time_us()
            if @engine.stream_sync(g.stream) != 0 { return None }
            g.syncs += 1
            let t4 = @ffi.moonku_time_us()
            let of = FixedArray::make(2 * m, (0.0 : Float))
            if @engine.pinned_read_f32(g.y_stage, of, 2 * m) != 0 { return None }
            let oa = Array::make(m, (0.0 : Float))
            let ob = Array::make(m, (0.0 : Float))
            for i in 0..<m {
              oa[i] = of[i]
              ob[i] = of[m + i]
            }
            let t5 = @ffi.moonku_time_us()
            g.t_copy += t1 - t0
            g.t_launch += t2 - t1
            g.t_read += t3 - t2
            g.t_sync += t4 - t3
            g.t_unpack += t5 - t4
            g.t_fused += t5 - t0
            g.fused_calls += 2
            g.calls += 2
            g.bytes += (2 * m * in_dim * 4).to_int64()
            g.t0_hits += 2
            return Some((oa, ob))
          }
          None => ()
        }
      None => ()
    }
  }
  if !q4_pref_peek(g, keya) || !q4_pref_peek(g, keyb) { return None }
  let sa = match q4_pref_take(g, keya) {
    Some(s) => s
    None => return None
  }
  let sb = match q4_pref_take(g, keyb) {
    Some(s) => s
    None => {
      q4_pref_release(g, sa)
      return None
    }
  }
  let p = match g.pref {
    Some(p) => p
    None => {
      q4_pref_release(g, sa)
      q4_pref_release(g, sb)
      return None
    }
  }
  let ptra = @engine.slice_reader_ptr(p.r, sa)
  let ptrb = @engine.slice_reader_ptr(p.r, sb)
  let t0 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  let mut ok = true
  if @engine.h2d_async(g.x_dev, xf, (in_dim * 4).to_int64(), g.stream) != 0 ||
     @engine.pinned_h2d_async(ptra, g.a_dev, rawa, g.stream) != 0 ||
     @engine.pinned_h2d_async(ptrb, g.a_dev + off_b.reinterpret_as_uint64(), rawb, g.stream) != 0 {
    ok = false
  }
  let t1 = @ffi.moonku_time_us()
  if ok {
    let yb = g.y_dev + (m * 4).to_uint64()
    if !q4_launch_fused_raw(g, ka, ta.gg_type, g.a_dev, g.x_dev, g.y_dev, m, in_dim) ||
       !q4_launch_fused_raw(g, kb, tb.gg_type, g.a_dev + off_b.reinterpret_as_uint64(),
                            g.x_dev, yb, m, in_dim) {
      ok = false
    }
  }
  let t2 = @ffi.moonku_time_us()
  if ok {
    if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (2 * m * 4).to_int64(), g.stream) != 0 {
      ok = false
    }
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { ok = false }
  g.syncs += 1
  let t4 = @ffi.moonku_time_us()
  q4_pref_release(g, sa)
  q4_pref_release(g, sb)
  if !ok { return None }
  let of = FixedArray::make(2 * m, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, of, 2 * m) != 0 { return None }
  let oa = Array::make(m, (0.0 : Float))
  let ob = Array::make(m, (0.0 : Float))
  for i in 0..<m {
    oa[i] = of[i]
    ob[i] = of[m + i]
  }
  let t5 = @ffi.moonku_time_us()
  g.t_copy += t1 - t0
  g.t_launch += t2 - t1
  g.t_read += t3 - t2
  g.t_sync += t4 - t3
  g.t_unpack += t5 - t4
  g.t_fused += t5 - t0
  g.fused_calls += 2
  g.calls += 2
  g.bytes += (2 * m * in_dim * 4).to_int64()
  Some((oa, ob))
}

///| L40 P1: run all routed experts with batched gate/up and grouped down
///| launches on one stream sync each. Returns the weighted sum, or None to
///| fall back to the per-expert path.
fn q4_moe_experts_batch(g : Q4Gpu, snap : LazySnapshot, pre : String,
                        x : Array[Float], experts : Array[Int],
                        weights : Array[Float], dim : Int, fe : Int)
                        -> Array[Float]? {
  let n = experts.length()
  if n <= 0 || weights.length() != n || x.length() != dim { return None }
  let tg = match lazy_tensor_meta(snap, pre + "ffn_gate_exps.weight") {
    Some(t) => t
    None => return None
  }
  let tu = match lazy_tensor_meta(snap, pre + "ffn_up_exps.weight") {
    Some(t) => t
    None => return None
  }
  let td = match lazy_tensor_meta(snap, pre + "ffn_down_exps.weight") {
    Some(t) => t
    None => return None
  }
  if tg.dims.length() < 3 || tu.dims.length() < 3 || td.dims.length() < 3 {
    return None
  }
  if tg.dims[0] != dim || tg.dims[1] != fe || tu.dims[0] != dim ||
     tu.dims[1] != fe || td.dims[0] != fe || td.dims[1] != dim {
    return None
  }
  if dim > g.max_x || 2 * n * fe > g.max_y { return None }
  let kg = match q4_select_fused_kernel(g, tg.gg_type) {
    Some(k) => k
    None => return None
  }
  let ku = match q4_select_fused_kernel(g, tu.gg_type) {
    Some(k) => k
    None => return None
  }
  let kd = match q4_select_fused_kernel(g, td.gg_type) {
    Some(k) => k
    None => return None
  }
  let rbg = match q4_row_bytes(tg.gg_type, dim) {
    Some(v) => v
    None => return None
  }
  let rbu = match q4_row_bytes(tu.gg_type, dim) {
    Some(v) => v
    None => return None
  }
  let rbd = match q4_row_bytes(td.gg_type, fe) {
    Some(v) => v
    None => return None
  }
  let raw_g = rbg * fe.to_int64()
  let raw_u = rbu * fe.to_int64()
  let raw_d = rbd * dim.to_int64()
  if raw_g <= 0L || raw_u <= 0L || raw_d <= 0L { return None }
  let a_cap = (g.max_elems * 4).to_int64()
  let align = 256L
  let off_g = Array::make(n, 0UL)
  let off_u = Array::make(n, 0UL)
  let mut cursor = 0L
  for j in 0..<n {
    off_g[j] = cursor.reinterpret_as_uint64()
    cursor = cursor + ((raw_g + align - 1L) / align) * align
    off_u[j] = cursor.reinterpret_as_uint64()
    cursor = cursor + ((raw_u + align - 1L) / align) * align
  }
  if cursor > a_cap { return None }
  // Every gate/up slice must already be in the expert prefetch map.
  for j in 0..<n {
    if !q4_epref_peek(g, q4_expert_key(tg, experts[j])) ||
       !q4_epref_peek(g, q4_expert_key(tu, experts[j])) {
      return None
    }
  }
  let ep = match g.epref {
    Some(p) => p
    None => return None
  }
  let gu_slots : Array[Int] = []
  let mut take_ok = true
  for j in 0..<n {
    if !take_ok { break }
    match q4_epref_take(g, q4_expert_key(tg, experts[j])) {
      Some(s) => gu_slots.push(s)
      None => { take_ok = false }
    }
    if take_ok {
      match q4_epref_take(g, q4_expert_key(tu, experts[j])) {
        Some(s) => gu_slots.push(s)
        None => { take_ok = false }
      }
    }
  }
  if !take_ok || gu_slots.length() != 2 * n {
    for s in gu_slots { q4_epref_release(g, s) }
    return None
  }
  let t0 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  let mut ok = @engine.h2d_async(g.x_dev, xf, (dim * 4).to_int64(), g.stream) == 0
  if ok {
    for j in 0..<n {
      if !ok { break }
      let pg = @engine.slice_reader_ptr(ep.r, gu_slots[2 * j])
      let pu = @engine.slice_reader_ptr(ep.r, gu_slots[2 * j + 1])
      if @engine.pinned_h2d_async(pg, g.a_dev + off_g[j], raw_g, g.stream) != 0 ||
         @engine.pinned_h2d_async(pu, g.a_dev + off_u[j], raw_u, g.stream) != 0 {
        ok = false
      }
    }
  }
  let t1 = @ffi.moonku_time_us()
  if ok {
    for j in 0..<n {
      if !ok { break }
      let yg = g.y_dev + ((2 * j * fe) * 4).to_uint64()
      let yu = g.y_dev + (((2 * j + 1) * fe) * 4).to_uint64()
      if !q4_launch_fused_raw(g, kg, tg.gg_type, g.a_dev + off_g[j], g.x_dev,
                              yg, fe, dim) ||
         !q4_launch_fused_raw(g, ku, tu.gg_type, g.a_dev + off_u[j], g.x_dev,
                              yu, fe, dim) {
        ok = false
      }
    }
  }
  let t2 = @ffi.moonku_time_us()
  let gu_total = 2 * n * fe
  if ok {
    if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (gu_total * 4).to_int64(),
                                g.stream) != 0 {
      ok = false
    }
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { ok = false }
  g.syncs += 1
  let t4 = @ffi.moonku_time_us()
  for s in gu_slots { q4_epref_release(g, s) }
  if !ok { return None }
  let gu_vals = FixedArray::make(gu_total, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, gu_vals, gu_total) != 0 { return None }
  let t5 = @ffi.moonku_time_us()
  g.t_copy += t1 - t0
  g.t_launch += t2 - t1
  g.t_read += t3 - t2
  g.t_sync += t4 - t3
  g.t_unpack += t5 - t4
  g.t_fused += t5 - t0
  g.fused_calls += 2 * n
  g.calls += 2 * n
  g.bytes += (n * (2 * fe * dim) * 4).to_int64()
  let acts = Array::make(n * fe, (0.0 : Float))
  for j in 0..<n {
    let gb = (2 * j) * fe
    let ub = (2 * j + 1) * fe
    let ab = j * fe
    for i in 0..<fe {
      acts[ab + i] = hv_silu(gu_vals[gb + i]) * gu_vals[ub + i]
    }
  }
  let out_acc = Array::make(dim, (0.0 : Float))
  let max_group = g.max_y / dim
  if max_group <= 0 { return None }
  let group = if max_group > n { n } else { max_group }
  let mut start = 0
  while start < n {
    let cnt = if n - start < group { n - start } else { group }
    let d_offs = Array::make(cnt, 0UL)
    let mut dcursor = 0L
    for j in 0..<cnt {
      d_offs[j] = dcursor.reinterpret_as_uint64()
      dcursor = dcursor + ((raw_d + align - 1L) / align) * align
    }
    if dcursor > a_cap || cnt * fe > g.max_x || cnt * dim > g.max_y {
      return None
    }
    let mut present = true
    for j in 0..<cnt {
      if !q4_epref_peek(g, q4_expert_key(td, experts[start + j])) {
        present = false
        break
      }
    }
    if !present { return None }
    let d_slots : Array[Int] = []
    let mut d_ok = true
    for j in 0..<cnt {
      if !d_ok { break }
      match q4_epref_take(g, q4_expert_key(td, experts[start + j])) {
        Some(s) => d_slots.push(s)
        None => { d_ok = false }
      }
    }
    if !d_ok || d_slots.length() != cnt {
      for s in d_slots { q4_epref_release(g, s) }
      return None
    }
    let dt0 = @ffi.moonku_time_us()
    let xfa = FixedArray::make(cnt * fe, (0.0 : Float))
    for j in 0..<cnt {
      let ab = (start + j) * fe
      for i in 0..<fe { xfa[j * fe + i] = acts[ab + i] }
    }
    let mut dok = @engine.h2d_async(g.x_dev, xfa, (cnt * fe * 4).to_int64(),
                                    g.stream) == 0
    if dok {
      for j in 0..<cnt {
        if !dok { break }
        let pd = @engine.slice_reader_ptr(ep.r, d_slots[j])
        if @engine.pinned_h2d_async(pd, g.a_dev + d_offs[j], raw_d, g.stream) != 0 {
          dok = false
        }
      }
    }
    let dt1 = @ffi.moonku_time_us()
    if dok {
      for j in 0..<cnt {
        if !dok { break }
        let xp = g.x_dev + (j * fe * 4).to_uint64()
        let yp = g.y_dev + (j * dim * 4).to_uint64()
        if !q4_launch_fused_raw(g, kd, td.gg_type, g.a_dev + d_offs[j], xp,
                                yp, dim, fe) {
          dok = false
        }
      }
    }
    let dt2 = @ffi.moonku_time_us()
    if dok {
      if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (cnt * dim * 4).to_int64(),
                                  g.stream) != 0 {
        dok = false
      }
    }
    let dt3 = @ffi.moonku_time_us()
    if @engine.stream_sync(g.stream) != 0 { dok = false }
    g.syncs += 1
    let dt4 = @ffi.moonku_time_us()
    for s in d_slots { q4_epref_release(g, s) }
    if !dok { return None }
    let dv = FixedArray::make(cnt * dim, (0.0 : Float))
    if @engine.pinned_read_f32(g.y_stage, dv, cnt * dim) != 0 { return None }
    for j in 0..<cnt {
      let w = weights[start + j]
      let off = j * dim
      for i in 0..<dim { out_acc[i] = out_acc[i] + w * dv[off + i] }
    }
    let dt5 = @ffi.moonku_time_us()
    g.t_copy += dt1 - dt0
    g.t_launch += dt2 - dt1
    g.t_read += dt3 - dt2
    g.t_sync += dt4 - dt3
    g.t_unpack += dt5 - dt4
    g.t_fused += dt5 - dt0
    g.fused_calls += cnt
    g.calls += cnt
    g.bytes += (cnt * dim * fe * 4).to_int64()
    start = start + cnt
  }
  Some(out_acc)
}

fn q4_gpu_gemv_rows(g : Q4Gpu, snap : LazySnapshot, t : LazyTensor,
                    row_start : Int, row_count : Int, x : Array[Float])
                    -> Array[Float]? {
  if t.dims.length() < 2 || row_count <= 0 { return None }
  let in_dim = t.dims[0]
  let rows_total = t.dims[1]
  if x.length() != in_dim { return None }
  let total = row_count * in_dim
  if total > g.max_elems || in_dim > g.max_x || row_count > g.max_y {
    return None
  }
  // Fused quantized GEMV: upload raw compressed rows, dequant on device.
  match q4_select_fused_kernel(g, t.gg_type) {
    Some(kh) => {
      let rb = match q4_row_bytes(t.gg_type, in_dim) {
        Some(v) => v
        None => return None
      }
      let raw_bytes = rb * row_count.to_int64()
      if raw_bytes > (g.max_elems * 4).to_int64() { return None }
      let key = q4_slice_key(t, row_start, row_count)
      if g.t0_ready {
        match g.t0_map.get(key) {
          Some(dev_ptr) => {
            let t0 = @ffi.moonku_time_us()
            return q4_gpu_fused_devptr(g, kh, t.gg_type, x, row_count, in_dim,
                                       dev_ptr, t0)
          }
          None => ()
        }
      }
      match q4_pref_take(g, key) {
        Some(slot) => {
          let ptr = match g.pref {
            Some(p) => @engine.slice_reader_ptr(p.r, slot)
            None => 0UL
          }
          let t0 = @ffi.moonku_time_us()
          let res = q4_gpu_fused_run(g, kh, t.gg_type, x, row_count, in_dim,
                                     raw_bytes, ptr, t0)
          q4_pref_release(g, slot)
          return res
        }
        None => ()
      }
      let t0 = @ffi.moonku_time_us()
      let p = lw_path_bytes(snap.path)
      let rc = @ffi.moonku_gguf_raw_rows_ptr(p, snap.path.length(), t.data_off,
                                             t.gg_type, in_dim, rows_total,
                                             row_start, row_count, g.stage)
      if rc != 0 { return None }
      let t1 = @ffi.moonku_time_us()
      g.t_raw += t1 - t0
      let res = q4_gpu_fused_run(g, kh, t.gg_type, x, row_count, in_dim,
                                 raw_bytes, g.stage, t0)
      q4_pref_pump(g)
      return res
    }
    None => ()
  }
  if g.t0_ready && t.gg_type == 0 {
    let key = q4_slice_key(t, row_start, row_count)
    match g.t0_map.get(key) {
      Some(dev_ptr) => {
        let t0 = @ffi.moonku_time_us()
        return q4_gpu_fused_f32_devptr(g, x, row_count, in_dim, dev_ptr, t0)
      }
      None => ()
    }
  }
  let t0 = @ffi.moonku_time_us()
  let p = lw_path_bytes(snap.path)
  let rc = @ffi.moonku_gguf_dequant_rows_ptr(p, snap.path.length(), t.data_off,
                                             t.gg_type, in_dim, rows_total,
                                             row_start, row_count, g.stage)
  if rc != 0 { return None }
  let t1 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  if @engine.h2d_async(g.x_dev, xf, (in_dim * 4).to_int64(), g.stream) != 0 {
    return None
  }
  if @engine.pinned_h2d_async(g.stage, g.a_dev, (total * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t2 = @ffi.moonku_time_us()
  let params = FixedArray::make(4, 0UL)
  params[0] = g.a_dev
  params[1] = g.x_dev
  params[2] = g.y_dev
  params[3] = in_dim.to_uint64()
  match @engine.launch(g.gemv, params, row_count.reinterpret_as_uint(), 32U, g.stream) {
    Err(_) => return None
    Ok(_) => ()
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (row_count * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t4 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { return None }
  g.syncs += 1
  let t5 = @ffi.moonku_time_us()
  let yf = FixedArray::make(row_count, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, yf, row_count) != 0 { return None }
  let out = q4_to_arr(yf)
  let t6 = @ffi.moonku_time_us()
  g.t_dequant += t1 - t0
  g.t_copy += t2 - t1
  g.t_launch += t3 - t2
  g.t_read += t4 - t3
  g.t_sync += t5 - t4
  g.t_unpack += t6 - t5
  g.calls += 1
  g.bytes += (total * 4).to_int64()
  Some(out)
}

fn q4_gpu_gemv_expert(g : Q4Gpu, snap : LazySnapshot, t : LazyTensor,
                      expert : Int, x : Array[Float]) -> Array[Float]? {
  if t.dims.length() < 3 || expert < 0 { return None }
  let ne0 = t.dims[0]
  let ne1 = t.dims[1]
  if x.length() != ne0 { return None }
  let total = ne0 * ne1
  if total > g.max_elems || ne0 > g.max_x || ne1 > g.max_y { return None }
  match q4_select_fused_kernel(g, t.gg_type) {
    Some(kh) => {
      let rb = match q4_row_bytes(t.gg_type, ne0) {
        Some(v) => v
        None => return None
      }
      let raw_bytes = rb * ne1.to_int64()
      if raw_bytes > (g.max_elems * 4).to_int64() { return None }
      let key = q4_expert_key(t, expert)
      match q4_epref_take(g, key) {
        Some(slot) => {
          let ptr = match g.epref {
            Some(p) => @engine.slice_reader_ptr(p.r, slot)
            None => 0UL
          }
          let t0 = @ffi.moonku_time_us()
          let res = q4_gpu_fused_run(g, kh, t.gg_type, x, ne1, ne0, raw_bytes,
                                     ptr, t0)
          q4_epref_release(g, slot)
          return res
        }
        None => ()
      }
      let t0 = @ffi.moonku_time_us()
      let p = lw_path_bytes(snap.path)
      let rc = @ffi.moonku_gguf_raw_expert_ptr(p, snap.path.length(), t.data_off,
                                               t.gg_type, ne0, ne1, expert, g.stage)
      if rc != 0 { return None }
      let t1 = @ffi.moonku_time_us()
      g.t_raw += t1 - t0
      return q4_gpu_fused_run(g, kh, t.gg_type, x, ne1, ne0, raw_bytes,
                              g.stage, t0)
    }
    None => ()
  }
  let t0 = @ffi.moonku_time_us()
  let p = lw_path_bytes(snap.path)
  let rc = @ffi.moonku_gguf_dequant_expert_ptr(p, snap.path.length(), t.data_off,
                                               t.gg_type, ne0, ne1, expert, g.stage)
  if rc != 0 { return None }
  let t1 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  if @engine.h2d_async(g.x_dev, xf, (ne0 * 4).to_int64(), g.stream) != 0 {
    return None
  }
  if @engine.pinned_h2d_async(g.stage, g.a_dev, (total * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t2 = @ffi.moonku_time_us()
  let params = FixedArray::make(4, 0UL)
  params[0] = g.a_dev
  params[1] = g.x_dev
  params[2] = g.y_dev
  params[3] = ne0.to_uint64()
  match @engine.launch(g.gemv, params, ne1.reinterpret_as_uint(), 32U, g.stream) {
    Err(_) => return None
    Ok(_) => ()
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (ne1 * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t4 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { return None }
  g.syncs += 1
  let t5 = @ffi.moonku_time_us()
  let yf = FixedArray::make(ne1, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, yf, ne1) != 0 { return None }
  let out = q4_to_arr(yf)
  let t6 = @ffi.moonku_time_us()
  g.t_dequant += t1 - t0
  g.t_copy += t2 - t1
  g.t_launch += t3 - t2
  g.t_read += t4 - t3
  g.t_sync += t5 - t4
  g.t_unpack += t6 - t5
  g.calls += 1
  g.bytes += (total * 4).to_int64()
  Some(out)
}

// ---- basic helpers ----

fn q4_to_fa(a : Array[Float]) -> FixedArray[Float] {
  let fa = FixedArray::make(a.length(), (0.0 : Float))
  for i in 0..<a.length() { fa[i] = a[i] }
  fa
}

fn q4_to_arr(f : FixedArray[Float]) -> Array[Float] {
  let a = Array::make(f.length(), (0.0 : Float))
  for i in 0..<f.length() { a[i] = f[i] }
  a
}

fn q4_rms(v : Array[Float]) -> Float {
  let mut ss : Float = 0.0
  for x in v { ss = ss + x * x }
  if v.length() == 0 { 0.0 } else { @math.powf(ss / Float::from_int(v.length()), (0.5 : Float)) }
}

fn q4_all_finite(v : Array[Float]) -> Bool {
  for x in v {
    if !x.is_finite() { return false }
  }
  true
}

fn q4_softmax(logits : Array[Float]) -> Array[Float] {
  let n = logits.length()
  let out = Array::make(n, (0.0 : Float))
  if n == 0 { return out }
  let mut mx = logits[0]
  for i in 1..<n { if logits[i] > mx { mx = logits[i] } }
  let mut sum : Float = 0.0
  for i in 0..<n {
    let e = @math.expf(logits[i] - mx)
    out[i] = e
    sum = sum + e
  }
  if sum <= (0.0 : Float) { return out }
  for i in 0..<n { out[i] = out[i] / sum }
  out
}

fn q4_grouped_norm_fa(x : Array[Float], w : FixedArray[Float],
                      hc : Int, dim : Int, eps : Float) -> Array[Float]? {
  let hc_dim = hc * dim
  if x.length() != hc_dim || w.length() != hc_dim { return None }
  let out = Array::make(hc_dim, (0.0 : Float))
  for c in 0..<hc {
    let base = c * dim
    let mut ss : Float = 0.0
    for d in 0..<dim { let v = x[base + d]; ss = ss + v * v }
    let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(dim) + eps, (0.5 : Float))
    for d in 0..<dim { out[base + d] = x[base + d] * inv * w[base + d] }
  }
  Some(out)
}

fn q4_vec_rmsnorm(x : Array[Float], w : FixedArray[Float], eps : Float) -> Array[Float]? {
  let n = x.length()
  if w.length() != n { return None }
  let out = Array::make(n, (0.0 : Float))
  let mut ss : Float = 0.0
  for v in x { ss = ss + v * v }
  let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(n) + eps, (0.5 : Float))
  for i in 0..<n { out[i] = x[i] * inv * w[i] }
  Some(out)
}

///| Row byte count for a GGUF tensor row of `row_elems` elements.
fn q4_row_bytes(gg_type : Int, row_elems : Int) -> Int64? {
  let (be, bs) : (Int, Int) = match gg_type {
    0 => (1, 4)
    1 => (1, 2)
    2 => (32, 18)
    8 => (32, 34)
    12 => (256, 144)
    13 => (256, 176)
    14 => (256, 210)
    16 => (256, 66)
    17 => (256, 74)
    19 => (256, 50)
    20 => (32, 18)
    29 => (256, 56)
    30 => (1, 2)
    _ => (0, 0)
  }
  if be <= 0 || row_elems <= 0 || row_elems % be != 0 { return None }
  Some((row_elems / be).to_int64() * bs.to_int64())
}

fn q4_dequant_row(path : String, data_off : Int64, gg_type : Int,
                  row_elems : Int, row_idx : Int) -> Array[Float]? {
  if row_idx < 0 { return None }
  let rb = match q4_row_bytes(gg_type, row_elems) {
    Some(x) => x
    None => return None
  }
  let buf = FixedArray::make(row_elems, (0.0 : Float))
  let p = lw_path_bytes(path)
  let off = data_off + row_idx.to_int64() * rb
  let got = @ffi.moonku_gguf_dequant(p, path.length(), off, gg_type, buf, row_elems)
  if got != row_elems { return None }
  Some(q4_to_arr(buf))
}

///| GGUF 2D row-range GEMV: GPU F32 GEMV when a device context exists and
///| the slice fits its buffers, otherwise host C (no-driver fallback).
fn q4_gemv(g : Q4Gpu?, snap : LazySnapshot, name : String, row_start : Int,
           row_count : Int, x : Array[Float]) -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return None
  }
  if t.dims.length() < 2 { return None }
  let in_dim = t.dims[0]
  let rows_total = t.dims[1]
  if x.length() != in_dim || row_count <= 0 { return None }
  match g {
    Some(gv) =>
      if row_count * in_dim <= gv.max_elems && in_dim <= gv.max_x &&
         row_count <= gv.max_y {
        return q4_gpu_gemv_rows(gv, snap, t, row_start, row_count, x)
      }
    None => ()
  }
  let xf = q4_to_fa(x)
  let yf = FixedArray::make(row_count, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_gemv_rows(p, snap.path.length(), t.data_off,
                                       t.gg_type, in_dim, rows_total,
                                       row_start, row_count, xf, yf)
  if got != row_count { return None }
  Some(q4_to_arr(yf))
}

///| GGUF 3D expert-slice GEMV: GPU path when available, else host C.
fn q4_gemv_expert(g : Q4Gpu?, snap : LazySnapshot, name : String, expert : Int,
                  x : Array[Float]) -> Array[Float]? {
  let t = match lazy_tensor_meta(snap, name) {
    Some(t) => t
    None => return None
  }
  if t.dims.length() < 3 { return None }
  let ne0 = t.dims[0]
  let ne1 = t.dims[1]
  if x.length() != ne0 { return None }
  match g {
    Some(gv) =>
      if ne0 * ne1 <= gv.max_elems && ne0 <= gv.max_x && ne1 <= gv.max_y {
        return q4_gpu_gemv_expert(gv, snap, t, expert, x)
      }
    None => ()
  }
  let xf = q4_to_fa(x)
  let yf = FixedArray::make(ne1, (0.0 : Float))
  let p = lw_path_bytes(snap.path)
  let got = @ffi.moonku_gguf_gemv_expert(p, snap.path.length(), t.data_off,
                                         t.gg_type, ne0, ne1, expert, xf, yf)
  if got != ne1 { return None }
  Some(q4_to_arr(yf))
}

// ---- PLE shard2 table ----

fn q4_ple_table_for(snap : LazySnapshot) -> Q4PleTable? {
  let marker = "-00001-of-00002.gguf"
  let parts = snap.path.split(marker).collect()
  if parts.length() != 2 { return None }
  let ple_path = parts[0].to_owned() + "-00002-of-00002.gguf"
  let pb = lw_path_bytes(ple_path)
  let fsz = @ffi.moonku_file_size(pb, ple_path.length())
  if fsz <= 0L { return None }
  let cap = if fsz < 67108864L { fsz.to_int() } else { 67108864 }
  let meta = match @engine.read_gguf_meta(ple_path, cap) {
    Some(m) => m
    None => return None
  }
  let t = match @engine.gguf_tensor(meta, "per_layer_token_embd.weight") {
    Some(t) => t
    None => return None
  }
  let dims = @engine.tensor_dims(t)
  if dims.length() < 2 || dims[0] != snap.ple_dim { return None }
  let off = @engine.tensor_file_offset(meta, t)
  Some({
    path: ple_path,
    data_off: off,
    gg_type: @engine.tensor_ggml_type(t),
    row_elems: dims[0],
  })
}

// ---- config / state ----

pub fn q4_forward_build_with_policy(gidx_path : String, ctx_cap : Int,
                                    policy : ExecPolicy)
                                    -> Result[Q4Forward, String] {
  if ctx_cap < 1 { return Err("Q4: ctx_cap must be >= 1") }
  let snap = match load_gguf_direct(gidx_path) {
    Some(s) => s
    None => return Err("Q4: cannot load GIDX: " + gidx_path)
  }
  if snap.arch != "qwen4exp" {
    return Err("Q4: unsupported arch=" + snap.arch)
  }
  // Trunk layers: exclude a trailing MTP/nextn block (blk.40 nextn.*).
  let mut trunk = snap.layers
  let last_pre = "blk." + (snap.layers - 1).to_string() + "."
  if lazy_tensor_meta(snap, last_pre + "nextn.eh_proj.weight") is Some(_) {
    trunk = snap.layers - 1
  }
  let mut seen_hc = 0
  for i in 0..<trunk {
    let pre = "blk." + i.to_string() + "."
    if lazy_tensor_meta(snap, pre + "hc_attn_norm.weight") is Some(_) {
      seen_hc = seen_hc + 1
    }
  }
  if trunk <= 0 || seen_hc != trunk {
    return Err("Q4: no contiguous hc_attn_norm trunk layers found")
  }
  let attn_layers : Array[Bool] = []
  for i in 0..<trunk {
    let pre = "blk." + i.to_string() + "."
    let has_attn = lazy_tensor_meta(snap, pre + "attn_q.weight") is Some(_)
    let has_rec = lazy_tensor_meta(snap, pre + "attn_qkv_gate.weight") is Some(_)
    if has_attn == has_rec {
      return Err("Q4: ambiguous layer kind at layer " + i.to_string())
    }
    attn_layers.push(has_attn)
  }
  let mut indexer_dim = 0
  for i in 0..<trunk {
    if attn_layers[i] && indexer_dim == 0 {
      let pre = "blk." + i.to_string() + "."
      match lazy_tensor_meta(snap, pre + "indexer.k_norm.weight") {
        Some(t) =>
          if t.dims.length() > 0 { indexer_dim = t.dims[0] }
        None => ()
      }
    }
  }
  let ple = if snap.ple_layer >= 0 {
    match q4_ple_table_for(snap) {
      Some(t) => Some(t)
      None => return Err("Q4: PLE shard2 table unavailable (need -00002-of-00002.gguf)")
    }
  } else {
    None
  }
  // GPU context and Tier0/prefetch attachment are lazy (on first state/token)
  // so config/router tests and metadata-only callers do not allocate ~1.5 GB
  // of device memory.
  Ok({
    snap,
    ple,
    trunk_layers: trunk,
    attn_layers,
    kpool: 4,
    indexer_dim,
    batch: policy.batch,
    aux: policy.aux,
    policy,
    gpu: None,
  })
}

pub fn q4_forward_build(gidx_path : String, ctx_cap : Int)
                        -> Result[Q4Forward, String] {
  q4_forward_build_with_policy(gidx_path, ctx_cap, exec_policy_from_env())
}

fn q4_forward_ensure_gpu(f : Q4Forward) -> Unit {
  if f.gpu is Some(_) { return }
  let gpu = q4_gpu_init(f.policy)
  let pref_on = f.policy.prefetch
  let tier0_on = f.policy.tier0
  if pref_on || tier0_on {
    match gpu {
      Some(g) => {
        let mut t0_ok = false
        if tier0_on {
          q4_tier0_attach(g, f.snap, f.trunk_layers, f.attn_layers)
          t0_ok = g.t0_ready
        }
        if pref_on {
          if !t0_ok {
            q4_pref_attach(g, f.snap, f.trunk_layers, f.attn_layers)
          }
          q4_epref_attach(g, f.snap)
        }
      }
      None => ()
    }
  }
  f.gpu = gpu
}

pub fn q4_state_new(f : Q4Forward, ctx_cap : Int) -> Q4State {
  q4_forward_ensure_gpu(f)
  let snap = f.snap
  let dim = snap.dim
  let hd = snap.head_dim
  let nkv = snap.n_kv
  let sdim = snap.ssm_state
  let hv = snap.ssm_dt_rank
  let hk = snap.ssm_group
  let k_cache : Array[Array[Float]] = []
  let v_cache : Array[Array[Float]] = []
  let ssm : Array[SsmState?] = []
  let delta_dev : Array[UInt64] = []
  let idx_k : Array[Array[Float]] = []
  let idx_pool : Array[Array[Float]] = []
  let max_pools = ctx_cap / f.kpool + 2
  // L39 T4: device-resident delta state when the GPU delta kernel is loaded
  // and the geometry matches its transposed [head][i][j] layout.
  let delta_gpu_geom = if !f.policy.delta_gpu {
    false
  } else {
    match f.gpu {
      Some(g) =>
        g.delta_k is Some(_) &&
        sdim > 0 && sdim <= 1024 &&
        hv > 0 && snap.ssm_inner % hv == 0 &&
        snap.ssm_inner / hv == sdim &&
        2 * hk * sdim + snap.ssm_inner <= g.max_x &&
        256 + snap.ssm_inner <= g.max_y &&
        2 * hv + 1 <= 256
      None => false
    }
  }
  let mut delta_gpu = delta_gpu_geom
  let delta_bytes = (hv * sdim * sdim * 4).to_int64()
  let conv_dim = 2 * snap.ssm_group * snap.ssm_state + snap.ssm_dt_rank * snap.ssm_state
  for i in 0..<f.trunk_layers {
    if f.attn_layers[i] {
      k_cache.push(Array::make(ctx_cap * nkv * hd, (0.0 : Float)))
      v_cache.push(Array::make(ctx_cap * nkv * hd, (0.0 : Float)))
      if f.indexer_dim > 0 {
        idx_k.push(Array::make(ctx_cap * f.indexer_dim, (0.0 : Float)))
        idx_pool.push(Array::make(max_pools * f.indexer_dim, (0.0 : Float)))
      } else {
        idx_k.push([])
        idx_pool.push([])
      }
      ssm.push(None)
      delta_dev.push(0UL)
    } else {
      k_cache.push([])
      v_cache.push([])
      idx_k.push([])
      idx_pool.push([])
      ssm.push(Some(SsmState::new(i, conv_dim, snap.ssm_conv, snap.ssm_dt_rank, snap.ssm_state)))
      let mut dev = 0UL
      if delta_gpu {
        let out = FixedArray::make(1, 0UL)
        if @engine.dev_alloc(delta_bytes, out) != 0 {
          delta_gpu = false
        } else if @ffi.moonku_cu_memset(out[0], 0L, (0 : Byte), delta_bytes) != 0 {
          ignore(@engine.dev_free(out[0]))
          delta_gpu = false
        } else {
          dev = out[0]
        }
      }
      delta_dev.push(dev)
    }
  }
  if !delta_gpu {
    for i in 0..<delta_dev.length() {
      if delta_dev[i] != 0UL {
        ignore(@engine.dev_free(delta_dev[i]))
        delta_dev[i] = 0UL
      }
    }
  }
  let ple_hist = if snap.ple_layer >= 0 {
    let hist = (snap.ple_conv_kernel - 1) * snap.ple_ngram
    Array::make(hist * snap.hc_count * dim, (0.0 : Float))
  } else {
    []
  }
  let n_prev = if snap.ple_layer >= 0 && snap.ple_ngram > 1 { snap.ple_ngram - 1 } else { 0 }
  let prev = Array::make(n_prev, -1)
  { k_cache, v_cache, ssm, delta_dev, delta_gpu, ple_hist, prev_tokens: prev,
    idx_k, idx_pool, pos: 0, ctx_cap }
}

///| Release the device-resident delta states owned by `st` (idempotent).
pub fn q4_state_free(st : Q4State) -> Unit {
  for i in 0..<st.delta_dev.length() {
    if st.delta_dev[i] != 0UL {
      ignore(@engine.dev_free(st.delta_dev[i]))
      st.delta_dev[i] = 0UL
    }
  }
}

// ---- HC mix/combine ----

fn q4_hc_mix_layer(f : Q4Forward, stem : String, res_hc : Array[Float])
                   -> (Array[Float], Array[Float])? {
  let snap = f.snap
  let hc = snap.hc_count
  let dim = snap.dim
  let lr = snap.hc_low_rank
  let hc_dim = hc * dim
  let norm_w = match lazy_tensor(snap, stem + "_norm.weight") {
    Some(w) => w
    None => return None
  }
  let xn = match q4_grouped_norm_fa(res_hc, norm_w, hc, dim, snap.eps) {
    Some(v) => v
    None => return None
  }
  // L40 P1: one GEMV computes both the low-rank down rows and the tail
  // inject rows (rows 0..lr and lr..lr+hc of down_inject).
  let down_all = match q4_gemv(f.gpu, snap, stem + "_down_inject.weight", 0,
                               lr + hc, xn) {
    Some(v) => v
    None => return None
  }
  if down_all.length() < lr + hc { return None }
  let inv_hc = Float::from_int(1) / Float::from_int(hc)
  let lo = Array::make(lr, (0.0 : Float))
  for i in 0..<lr { lo[i] = hv_silu(down_all[i] * inv_hc) }
  let gate = match q4_gemv(f.gpu, snap, stem + "_up.weight", 0, hc_dim, lo) {
    Some(v) => v
    None => return None
  }
  let mixed = Array::make(dim, (0.0 : Float))
  let mut mix_done = false
  if f.aux {
    match f.gpu {
      Some(g) => {
        mix_done = q4_hc_mix_gpu(g, xn, gate, mixed, dim, hc, inv_hc)
      }
      None => ()
    }
  }
  if !mix_done {
    for c in 0..<hc {
      let base = c * dim
      for d in 0..<dim {
        mixed[d] = mixed[d] + xn[base + d] * sigmoid(gate[base + d]) * inv_hc
      }
    }
  }
  // Inject rows are the tail low_rank..low_rank+hc of down_all.
  let inject = Array::make(hc, (0.0 : Float))
  for i in 0..<hc { inject[i] = down_all[lr + i] }
  Some((mixed, inject))
}

fn q4_hc_final(f : Q4Forward, res_hc : Array[Float]) -> Array[Float]? {
  let snap = f.snap
  let hc = snap.hc_count
  let dim = snap.dim
  let lr = snap.hc_low_rank
  let hc_dim = hc * dim
  let norm_w = match lazy_tensor(snap, "output_hc_norm.weight") {
    Some(w) => w
    None => return None
  }
  let xn = match q4_grouped_norm_fa(res_hc, norm_w, hc, dim, snap.eps) {
    Some(v) => v
    None => return None
  }
  let down = match q4_gemv(f.gpu, snap, "output_hc_down.weight", 0, lr, xn) {
    Some(v) => v
    None => return None
  }
  let inv_hc = Float::from_int(1) / Float::from_int(hc)
  let lo = Array::make(lr, (0.0 : Float))
  for i in 0..<lr { lo[i] = hv_silu(down[i] * inv_hc) }
  let gate = match q4_gemv(f.gpu, snap, "output_hc_up.weight", 0, hc_dim, lo) {
    Some(v) => v
    None => return None
  }
  let mixed = Array::make(dim, (0.0 : Float))
  for c in 0..<hc {
    let base = c * dim
    for d in 0..<dim {
      mixed[d] = mixed[d] + xn[base + d] * sigmoid(gate[base + d]) * inv_hc
    }
  }
  Some(mixed)
}

// ---- PLE ----

fn q4_ple_apply(f : Q4Forward, st : Q4State, tok : Int,
                res_hc : Array[Float]) -> Array[Float]? {
  let snap = f.snap
  let table = match f.ple {
    Some(t) => t
    None => return None
  }
  let rows = match q4_ple_rows(tok, st.prev_tokens, snap.ple_eos, snap.ple_ngram,
                               snap.ple_heads_per_ngram, snap.ple_offsets,
                               snap.ple_vocab, snap.ple_mult) {
    Some(r) => r
    None => return None
  }
  let emb : Array[Float] = []
  for h in 0..<rows.length() {
    let row = match q4_dequant_row(table.path, table.data_off, table.gg_type,
                                   table.row_elems, rows[h]) {
      Some(r) => r
      None => return None
    }
    for v in row { emb.push(v) }
  }
  let pre = "blk." + snap.ple_layer.to_string() + "."
  let norm_key = match lazy_tensor(snap, pre + "ple_norm_key.weight") {
    Some(w) => q4_to_arr(w)
    None => return None
  }
  let norm_query = match lazy_tensor(snap, pre + "ple_norm_query.weight") {
    Some(w) => q4_to_arr(w)
    None => return None
  }
  let norm_conv = match lazy_tensor(snap, pre + "ple_norm_conv.weight") {
    Some(w) => q4_to_arr(w)
    None => return None
  }
  let conv_w = match lazy_tensor(snap, pre + "ple_conv1d.weight") {
    Some(w) => q4_to_arr(w)
    None => return None
  }
  // qwen4 PLE key/value are BF16 matrices; use the fused BF16 GEMV on device
  // instead of materializing both F32 weights and running a 21M-MAC host loop.
  let mut kv : (Array[Float], Array[Float])? = None
  match f.gpu {
    Some(_) => {
      let key_opt = q4_gemv(f.gpu, snap, pre + "ple_key.weight", 0,
                            snap.hc_count * snap.dim, emb)
      match key_opt {
        Some(key) => match q4_gemv(f.gpu, snap, pre + "ple_value.weight", 0,
                                   snap.dim, emb) {
          Some(value) => kv = Some((key, value))
          None => ()
        }
        None => ()
      }
    }
    None => ()
  }
  let res = match kv {
    Some((key, value)) =>
      q4_ple_step_kv(key, value, res_hc, norm_key, norm_query, norm_conv,
                     conv_w, st.ple_hist, snap.hc_count, snap.dim, snap.eps,
                     snap.ple_conv_kernel, snap.ple_ngram)
    None => {
      let key_w = match lazy_tensor(snap, pre + "ple_key.weight") {
        Some(w) => q4_to_arr(w)
        None => return None
      }
      let value_w = match lazy_tensor(snap, pre + "ple_value.weight") {
        Some(w) => q4_to_arr(w)
        None => return None
      }
      q4_ple_step_core(emb, res_hc, key_w, value_w, norm_key, norm_query,
                       norm_conv, conv_w, st.ple_hist, snap.hc_count,
                       snap.dim, snap.eps, snap.ple_conv_kernel,
                       snap.ple_ngram)
    }
  }
  match res {
    Some((out, ns)) => {
      st.ple_hist = ns
      Some(out)
    }
    None => None
  }
}

// ---- SSM (qwen4 variant: sigmoid output gate, no internal residual/FFN) ----

///| qwen4 delta step: fuse decay into the k-dot pass and delta-update into the
///| q-readout pass. Same FP operation order as DeltaState::step (bit-identical),
///| but two passes over the 128x128 state instead of four and no temp arrays.
fn q4_delta_step(state : DeltaState, h : Int, kh : Int, q : Array[Float],
                 k : Array[Float], v : Array[Float], beta : Float, gate : Float,
                 scale : Float, out : Array[Float]) -> Unit {
  let s = state.state_dim
  let head_v = v.length() / state.heads
  let data = state.data
  let base = h * s * s
  let kb = kh * s
  let vb = h * head_v
  let ob = h * head_v
  let decay = @math.expf(gate)
  for j in 0..<s {
    let row = base + j * s
    let mut sk : Float = 0.0
    for i in 0..<s {
      let a = data[row + i] * decay
      data[row + i] = a
      sk = sk + a * k[kb + i]
    }
    let dj = (v[vb + j] - sk) * beta
    let mut acc : Float = 0.0
    for i in 0..<s {
      let up = data[row + i] + k[kb + i] * dj
      data[row + i] = up
      acc = acc + up * q[kb + i]
    }
    out[ob + j] = acc * scale
  }
}

///| L39 T4: run the delta step on device. q/k/v/bg are staged into the shared
///| x_dev/y_dev scratch (all prior GPU calls are stream-synchronized), the
///| device state stays resident between tokens, and only `out` returns to host.
fn q4_delta_step_gpu(g : Q4Gpu, dev_state : UInt64, q : Array[Float],
                     k : Array[Float], v : Array[Float], bg : Array[Float],
                     out : Array[Float], heads : Int, hk : Int, s : Int) -> Bool {
  let kh = match g.delta_k {
    Some(h) => h
    None => return false
  }
  if dev_state == 0UL || heads <= 0 || s <= 0 || s > 1024 || hk <= 0 {
    return false
  }
  let qk_len = hk * s
  let v_len = heads * s
  let out_off = 256
  if q.length() != qk_len || k.length() != qk_len || v.length() != v_len {
    return false
  }
  if out.length() < v_len || bg.length() == 0 || bg.length() > out_off {
    return false
  }
  if qk_len + qk_len + v_len > g.max_x || out_off + v_len > g.max_y {
    return false
  }
  let qf = q4_to_fa(q)
  let kf = q4_to_fa(k)
  let vf = q4_to_fa(v)
  let bgf = q4_to_fa(bg)
  if @engine.h2d_async(g.x_dev, qf, (qk_len * 4).to_int64(), g.stream) != 0 {
    return false
  }
  let k_dst = g.x_dev + (qk_len * 4).to_uint64()
  if @engine.h2d_async(k_dst, kf, (qk_len * 4).to_int64(), g.stream) != 0 {
    return false
  }
  let v_dst = g.x_dev + ((qk_len + qk_len) * 4).to_uint64()
  if @engine.h2d_async(v_dst, vf, (v_len * 4).to_int64(), g.stream) != 0 {
    return false
  }
  if @engine.h2d_async(g.y_dev, bgf, (bg.length() * 4).to_int64(), g.stream) != 0 {
    return false
  }
  let out_dst = g.y_dev + (out_off * 4).to_uint64()
  let params = FixedArray::make(8, 0UL)
  params[0] = dev_state
  params[1] = g.x_dev
  params[2] = k_dst
  params[3] = v_dst
  params[4] = g.y_dev
  params[5] = out_dst
  params[6] = s.to_uint64()
  params[7] = hk.to_uint64()
  match @engine.launch(kh, params, heads.reinterpret_as_uint(),
                       s.reinterpret_as_uint(), g.stream) {
    Err(_) => return false
    Ok(_) => ()
  }
  if @engine.pinned_d2h_async(g.y_stage, out_dst, (v_len * 4).to_int64(),
                              g.stream) != 0 {
    return false
  }
  if @engine.stream_sync(g.stream) != 0 { return false }
  g.syncs += 1
  let of = FixedArray::make(v_len, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, of, v_len) != 0 { return false }
  for i in 0..<v_len { out[i] = of[i] }
  true
}

fn q4_ssm_step(f : Q4Forward, st : Q4State, layer : Int,
               x : Array[Float]) -> Array[Float]? {
  let snap = f.snap
  let dim = snap.dim
  let ss_dim = snap.ssm_state
  let hk = snap.ssm_group
  let hv = snap.ssm_dt_rank
  let inner = snap.ssm_inner
  let conv_dim = 2 * hk * ss_dim + hv * ss_dim
  let pre = "blk." + layer.to_string() + "."

  let qkvz = match q4_gemv(f.gpu, snap, pre + "attn_qkv_gate.weight", 0,
                           conv_dim + inner, x) {
    Some(v) => v
    None => return None
  }
  let qkv = Array::make(conv_dim, (0.0 : Float))
  let z = Array::make(inner, (0.0 : Float))
  for i in 0..<conv_dim { qkv[i] = qkvz[i] }
  for i in 0..<inner { z[i] = qkvz[conv_dim + i] }

  let state = match st.ssm[layer] {
    Some(s) => s
    None => return None
  }
  let kernel = state.conv.kernel
  state.conv.write(qkv)
  let conv_w = match lazy_tensor(snap, pre + "ssm_conv1d.weight") {
    Some(w) => w
    None => return None
  }
  let conv_out = Array::make(conv_dim, (0.0 : Float))
  let mut conv_done = false
  if f.aux {
    match f.gpu {
      Some(g) => {
        conv_done = q4_ssm_conv_gpu(g, state.conv.data, conv_w, conv_out,
                                    conv_dim, kernel, state.conv.pos)
      }
      None => ()
    }
  }
  if !conv_done {
    for c in 0..<conv_dim {
      let mut acc : Float = 0.0
      for t in 0..<kernel {
        acc = acc + state.conv.tap(t, c) * conv_w[t + c * kernel]
      }
      conv_out[c] = acc
    }
  }
  state.conv.advance()
  if !conv_done {
    for c in 0..<conv_dim { conv_out[c] = conv_out[c] * sigmoid(conv_out[c]) }
  }

  let head_v = inner / hv
  let q = Array::make(hk * ss_dim, (0.0 : Float))
  let k = Array::make(hk * ss_dim, (0.0 : Float))
  let v = Array::make(hv * head_v, (0.0 : Float))
  for h in 0..<hk {
    for d in 0..<ss_dim {
      q[h * ss_dim + d] = conv_out[h * ss_dim + d]
      k[h * ss_dim + d] = conv_out[hk * ss_dim + h * ss_dim + d]
    }
  }
  for h in 0..<hv {
    for d in 0..<head_v {
      v[h * head_v + d] = conv_out[2 * hk * ss_dim + h * head_v + d]
    }
  }
  for h in 0..<hk {
    let seg_q = Array::make(ss_dim, (0.0 : Float))
    let seg_k = Array::make(ss_dim, (0.0 : Float))
    for d in 0..<ss_dim {
      seg_q[d] = q[h * ss_dim + d]
      seg_k[d] = k[h * ss_dim + d]
    }
    let nq = Array::make(ss_dim, (0.0 : Float))
    let nk = Array::make(ss_dim, (0.0 : Float))
    l2norm(seg_q, nq, snap.eps)
    l2norm(seg_k, nk, snap.eps)
    for d in 0..<ss_dim {
      q[h * ss_dim + d] = nq[d]
      k[h * ss_dim + d] = nk[d]
    }
  }

  let ba = match q4_gemv(f.gpu, snap, pre + "ssm_beta_alpha.weight", 0, 2 * hv, x) {
    Some(w) => w
    None => return None
  }
  let beta_vec = Array::make(hv, (0.0 : Float))
  let alpha_vec = Array::make(hv, (0.0 : Float))
  for i in 0..<hv {
    beta_vec[i] = ba[i]
    alpha_vec[i] = ba[hv + i]
  }
  let dt = match lazy_tensor(snap, pre + "ssm_dt.bias") {
    Some(w) => w
    None => return None
  }
  let a_log = match lazy_tensor(snap, pre + "ssm_a") {
    Some(w) => w
    None => return None
  }
  let gate = Array::make(hv, (0.0 : Float))
  let beta = Array::make(hv, (0.0 : Float))
  for h in 0..<hv {
    beta[h] = sigmoid(beta_vec[h])
    gate[h] = softplus(alpha_vec[h] + dt[h]) * a_log[h]
  }
  let scale = Float::from_int(1) / @math.powf(Float::from_int(ss_dim), (0.5 : Float))
  let out = Array::make(inner, (0.0 : Float))
  if st.delta_gpu {
    let g = match f.gpu {
      Some(g) => g
      None => return None
    }
    let dev = if layer < st.delta_dev.length() { st.delta_dev[layer] } else { 0UL }
    let bg = Array::make(2 * hv + 1, (0.0 : Float))
    for h in 0..<hv {
      bg[h] = beta[h]
      bg[hv + h] = @math.expf(gate[h])
    }
    bg[2 * hv] = scale
    if !q4_delta_step_gpu(g, dev, q, k, v, bg, out, hv, hk, ss_dim) {
      return None
    }
  } else {
    for h in 0..<hv {
      q4_delta_step(state.delta, h, h % hk, q, k, v, beta[h], gate[h], scale, out)
    }
  }

  let norm_w = match lazy_tensor(snap, pre + "ssm_norm.weight") {
    Some(w) => w
    None => return None
  }
  let gated = Array::make(inner, (0.0 : Float))
  let mut gnorm_done = false
  if f.aux {
    match f.gpu {
      Some(g) => {
        gnorm_done = q4_ssm_gnorm_gpu(g, out, z, norm_w, gated, hv, head_v,
                                      snap.eps)
      }
      None => ()
    }
  }
  if !gnorm_done {
    for h in 0..<hv {
      let mut ss : Float = 0.0
      for d in 0..<head_v { ss = ss + out[h * head_v + d] * out[h * head_v + d] }
      let inv = Float::from_int(1) / @math.powf(ss / Float::from_int(head_v) + snap.eps, (0.5 : Float))
      for d in 0..<head_v {
        let zv = z[h * head_v + d]
        // qwen4exp difference vs qwen35 GDN: sigmoid output gate, not silu.
        gated[h * head_v + d] = out[h * head_v + d] * inv * norm_w[d] * sigmoid(zv)
      }
    }
  }
  q4_gemv(f.gpu, snap, pre + "ssm_out.weight", 0, dim, gated)
}

// ---- full attention (QSA k-pool indexer + top-k selection) ----

fn q4_rope_heads(v : Array[Float], n_heads : Int, head_dim : Int, pos : Int,
                 sections : Array[Int], freq_base : Float) -> Unit {
  for h in 0..<n_heads {
    let seg = Array::make(head_dim, (0.0 : Float))
    for d in 0..<head_dim { seg[d] = v[h * head_dim + d] }
    rope_sectioned_apply(seg, [pos, pos, pos, 0], sections, freq_base)
    for d in 0..<head_dim { v[h * head_dim + d] = seg[d] }
  }
}

///| QSA k-pool indexer: cache the raw indexer key for `pos` and refresh the
///| pooled key of a completed kpool block (mean -> RMSNorm -> sectioned RoPE
///| at the block's first member position).
fn q4_indexer_cache_step(f : Q4Forward, st : Q4State, layer : Int, pre : String,
                         x : Array[Float], pos : Int) -> Bool {
  if f.indexer_dim <= 0 { return true }
  let snap = f.snap
  let idx_dim = f.indexer_dim
  let raw = match q4_gemv(f.gpu, snap, pre + "indexer.k_proj.weight", 0, idx_dim, x) {
    Some(v) => v
    None => return false
  }
  let ik = st.idx_k[layer]
  if ik.length() < (pos + 1) * idx_dim { return false }
  for d in 0..<idx_dim { ik[pos * idx_dim + d] = raw[d] }
  let kpool = f.kpool
  if kpool <= 1 { return true }
  if (pos + 1) % kpool == 0 {
    let pool_idx = pos / kpool
    let ip = st.idx_pool[layer]
    if (pool_idx + 1) * idx_dim > ip.length() { return false }
    let mean = Array::make(idx_dim, (0.0 : Float))
    let base = (pos + 1 - kpool) * idx_dim
    for k in 0..<kpool {
      for d in 0..<idx_dim {
        mean[d] = mean[d] + ik[base + k * idx_dim + d]
      }
    }
    let inv = Float::from_int(1) / Float::from_int(kpool)
    for d in 0..<idx_dim { mean[d] = mean[d] * inv }
    let knw = match lazy_tensor(snap, pre + "indexer.k_norm.weight") {
      Some(w) => w
      None => return false
    }
    let pooled = match q4_vec_rmsnorm(mean, knw, snap.eps) {
      Some(v) => v
      None => return false
    }
    let first_pos = pool_idx * kpool
    rope_sectioned_apply(pooled, [first_pos, first_pos, first_pos, 0],
                         snap.rope_sections, snap.rope_freq_base)
    for d in 0..<idx_dim {
      ip[pool_idx * idx_dim + d] = pooled[d]
    }
  }
  true
}

///| QSA pool selection for long contexts: score each completed kpool block
///| with the lightning-indexer head sum and keep the top indexer_top_k cells
///| plus the incomplete tail cells.
fn q4_qsa_select_positions(f : Q4Forward, st : Q4State, layer : Int,
                           pre : String, x : Array[Float], pos : Int)
                           -> Array[Int]? {
  let snap = f.snap
  let idx_dim = f.indexer_dim
  let idx_h = snap.indexer_heads
  if idx_dim <= 0 || idx_h <= 0 { return None }
  let qflat = match q4_gemv(f.gpu, snap, pre + "indexer.q_proj.weight", 0,
                            idx_h * idx_dim, x) {
    Some(v) => v
    None => return None
  }
  let qnw = match lazy_tensor(snap, pre + "indexer.q_norm.weight") {
    Some(w) => w
    None => return None
  }
  let q_idx = Array::make(idx_h * idx_dim, (0.0 : Float))
  for h in 0..<idx_h {
    let seg = Array::make(idx_dim, (0.0 : Float))
    for d in 0..<idx_dim { seg[d] = qflat[h * idx_dim + d] }
    let normed = match q4_vec_rmsnorm(seg, qnw, snap.eps) {
      Some(v) => v
      None => return None
    }
    rope_sectioned_apply(normed, [pos, pos, pos, 0],
                         snap.rope_sections, snap.rope_freq_base)
    for d in 0..<idx_dim { q_idx[h * idx_dim + d] = normed[d] }
  }
  let n_pool = (pos + 1) / f.kpool
  if n_pool <= 0 { return None }
  let ip = st.idx_pool[layer]
  if n_pool * idx_dim > ip.length() { return None }
  let inv_sqrt = Float::from_int(1) /
    @math.powf(Float::from_int(idx_dim), (0.5 : Float))
  let scores = Array::make(n_pool, (0.0 : Float))
  for p in 0..<n_pool {
    let base = p * idx_dim
    let mut total : Float = 0.0
    for h in 0..<idx_h {
      let mut dot : Float = 0.0
      for d in 0..<idx_dim {
        dot = dot + q_idx[h * idx_dim + d] * ip[base + d]
      }
      if dot > (0.0 : Float) { total = total + dot }
    }
    scores[p] = total * inv_sqrt
  }
  let order = Array::make(n_pool, 0)
  for i in 0..<n_pool { order[i] = i }
  order.sort_by((a, b) => {
    let sa = scores[a]
    let sb = scores[b]
    if sa > sb { -1 } else if sa < sb { 1 }
    else if a < b { -1 } else if a > b { 1 } else { 0 }
  })
  let top_cap = Q4_INDEXER_TOP_K / f.kpool
  let top_pools = if n_pool < top_cap { n_pool } else { top_cap }
  let positions : Array[Int] = []
  for j in 0..<top_pools {
    let pi = order[j]
    for k in 0..<f.kpool { positions.push(pi * f.kpool + k) }
  }
  let n_tail = (pos + 1) % f.kpool
  for k in 0..<n_tail { positions.push(pos - n_tail + 1 + k) }
  Some(positions)
}

fn q4_attn_apply(q : Array[Float], gate : Array[Float], kc : Array[Float],
                 vc : Array[Float], positions : Array[Int],
                 hd : Int, nh : Int, nkv : Int, kvdim : Int) -> Array[Float] {
  let qdim = nh * hd
  let scale = Float::from_int(1) / @math.powf(Float::from_int(hd), (0.5 : Float))
  let attn = Array::make(qdim, (0.0 : Float))
  let heads_per_kv = nh / nkv
  for h in 0..<nh {
    let kh = h / heads_per_kv
    let scores = Array::make(positions.length(), (0.0 : Float))
    for idx in 0..<positions.length() {
      let t = positions[idx]
      let mut acc : Float = 0.0
      for d in 0..<hd {
        acc = acc + q[h * hd + d] * kc[t * kvdim + kh * hd + d]
      }
      scores[idx] = acc * scale
    }
    let probs = q4_softmax(scores)
    for d in 0..<hd {
      let mut acc : Float = 0.0
      for idx in 0..<positions.length() {
        acc = acc + probs[idx] * vc[positions[idx] * kvdim + kh * hd + d]
      }
      attn[h * hd + d] = acc * sigmoid(gate[h * hd + d])
    }
  }
  attn
}

fn q4_attention_step(f : Q4Forward, st : Q4State, layer : Int,
                     x : Array[Float]) -> Array[Float]? {
  let snap = f.snap
  let dim = snap.dim
  let hd = snap.head_dim
  let nh = snap.n_heads
  let nkv = snap.n_kv
  let pre = "blk." + layer.to_string() + "."
  let qdim = nh * hd
  let kvdim = nkv * hd
  let pos = st.pos
  if pos >= st.ctx_cap { return None }
  let qfull = match q4_gemv(f.gpu, snap, pre + "attn_q.weight", 0, 2 * qdim, x) {
    Some(v) => v
    None => return None
  }
  let k = match q4_gemv(f.gpu, snap, pre + "attn_k.weight", 0, kvdim, x) {
    Some(v) => v
    None => return None
  }
  let v = match q4_gemv(f.gpu, snap, pre + "attn_v.weight", 0, kvdim, x) {
    Some(v) => v
    None => return None
  }
  let q = Array::make(qdim, (0.0 : Float))
  let gate = Array::make(qdim, (0.0 : Float))
  for h in 0..<nh {
    for d in 0..<hd {
      q[h * hd + d] = qfull[h * 2 * hd + d]
      gate[h * hd + d] = qfull[h * 2 * hd + hd + d]
    }
  }
  let qnw = match lazy_tensor(snap, pre + "attn_q_norm.weight") {
    Some(w) => w
    None => return None
  }
  let knw = match lazy_tensor(snap, pre + "attn_k_norm.weight") {
    Some(w) => w
    None => return None
  }
  for h in 0..<nh {
    let seg = Array::make(hd, (0.0 : Float))
    for d in 0..<hd { seg[d] = q[h * hd + d] }
    let ns = match q4_vec_rmsnorm(seg, qnw, snap.eps) { Some(v) => v; None => return None }
    for d in 0..<hd { q[h * hd + d] = ns[d] }
  }
  for h in 0..<nkv {
    let seg = Array::make(hd, (0.0 : Float))
    for d in 0..<hd { seg[d] = k[h * hd + d] }
    let ns = match q4_vec_rmsnorm(seg, knw, snap.eps) { Some(v) => v; None => return None }
    for d in 0..<hd { k[h * hd + d] = ns[d] }
  }
  q4_rope_heads(q, nh, hd, pos, snap.rope_sections, snap.rope_freq_base)
  q4_rope_heads(k, nkv, hd, pos, snap.rope_sections, snap.rope_freq_base)

  let kc = st.k_cache[layer]
  let vc = st.v_cache[layer]
  for h in 0..<nkv {
    for d in 0..<hd {
      kc[pos * kvdim + h * hd + d] = k[h * hd + d]
      vc[pos * kvdim + h * hd + d] = v[h * hd + d]
    }
  }
  let has_idx = f.indexer_dim > 0 &&
    lazy_tensor_meta(snap, pre + "indexer.k_proj.weight") is Some(_) &&
    lazy_tensor_meta(snap, pre + "indexer.q_proj.weight") is Some(_)
  if has_idx {
    if !q4_indexer_cache_step(f, st, layer, pre, x, pos) { return None }
  }
  let positions : Array[Int] = if has_idx &&
    (pos + 1) / f.kpool > Q4_INDEXER_TOP_K / f.kpool {
    match q4_qsa_select_positions(f, st, layer, pre, x, pos) {
      Some(v) => v
      None => return None
    }
  } else {
    let dense = Array::make(pos + 1, 0)
    for i in 0..<(pos + 1) { dense[i] = i }
    dense
  }
  let attn = q4_attn_apply(q, gate, kc, vc, positions, hd, nh, nkv, kvdim)
  q4_gemv(f.gpu, snap, pre + "attn_output.weight", 0, dim, attn)
}

// ---- MoE routing / FFN ----

fn q4_route_impl(g : Q4Gpu?, snap : LazySnapshot, layer : Int, x : Array[Float])
                 -> (Array[Int], Array[Float])? {
  let pre = "blk." + layer.to_string() + "."
  let logits = match q4_gemv(g, snap, pre + "ffn_gate_inp.weight", 0,
                             snap.expert_count, x) {
    Some(v) => v
    None => return None
  }
  let probs = q4_softmax(logits)
  let k = snap.expert_used
  if k <= 0 || k > snap.expert_count { return None }
  let experts = hv_topk(probs, k)
  let mut sum : Float = 0.0
  for e in experts { sum = sum + probs[e] }
  // fork build_moe_ffn passes norm_w=true; clamp matches ggml softmax norm.
  let floor = (0.00006103515625 : Float)
  if sum < floor { sum = floor }
  let scale = if snap.moe_ext.length() >= 4 {
    Float::reinterpret_from_uint(snap.moe_ext[3].reinterpret_as_uint())
  } else {
    Float::from_int(1)
  }
  let weights = Array::make(k, (0.0 : Float))
  for j in 0..<k {
    weights[j] = probs[experts[j]] / sum * scale
  }
  Some((experts, weights))
}

pub fn q4_route_layer(snap : LazySnapshot, layer : Int, x : Array[Float])
                      -> (Array[Int], Array[Float])? {
  q4_route_impl(None, snap, layer, x)
}

fn q4_moe_experts_seq(f : Q4Forward, snap : LazySnapshot, pre : String,
                      x : Array[Float], experts : Array[Int],
                      weights : Array[Float], dim : Int, fe : Int)
                      -> Array[Float]? {
  let acc = Array::make(dim, (0.0 : Float))
  for j in 0..<experts.length() {
    let e = experts[j]
    let gate = match q4_gemv_expert(f.gpu, snap, pre + "ffn_gate_exps.weight", e, x) {
      Some(v) => v
      None => return None
    }
    let up = match q4_gemv_expert(f.gpu, snap, pre + "ffn_up_exps.weight", e, x) {
      Some(v) => v
      None => return None
    }
    let act = Array::make(fe, (0.0 : Float))
    for i in 0..<fe { act[i] = hv_silu(gate[i]) * up[i] }
    let down = match q4_gemv_expert(f.gpu, snap, pre + "ffn_down_exps.weight", e, act) {
      Some(v) => v
      None => return None
    }
    let w = weights[j]
    for i in 0..<dim { acc[i] = acc[i] + w * down[i] }
  }
  Some(acc)
}

fn q4_moe_ffn(f : Q4Forward, layer : Int, x : Array[Float])
              -> Array[Float]? {
  let snap = f.snap
  let dim = snap.dim
  let fe = snap.ffn_exp
  let pre = "blk." + layer.to_string() + "."
  let (experts, weights) = match q4_route_impl(f.gpu, snap, layer, x) {
    Some(r) => r
    None => return None
  }
  match f.gpu {
    Some(g) => q4_epref_post(g, snap, pre, experts)
    None => ()
  }
  let mut acc_opt : Array[Float]? = None
  if f.batch {
    match f.gpu {
      Some(g) => {
        acc_opt = q4_moe_experts_batch(g, snap, pre, x, experts, weights, dim, fe)
      }
      None => ()
    }
  }
  let acc = match acc_opt {
    Some(a) => a
    None =>
      match q4_moe_experts_seq(f, snap, pre, x, experts, weights, dim, fe) {
        Some(a) => a
        None => return None
      }
  }
  // shared expert + sigmoided 1-D gate
  let mut shared_kv : (Array[Float], Array[Float])? = None
  if f.batch {
    match f.gpu {
      Some(g) => {
        shared_kv = q4_gpu_pair_rows(g, snap, pre + "ffn_gate_shexp.weight",
                                     pre + "ffn_up_shexp.weight", x)
      }
      None => ()
    }
  }
  let (sg, su) = match shared_kv {
    Some(p) => p
    None => {
      let sg = match q4_gemv(f.gpu, snap, pre + "ffn_gate_shexp.weight", 0, fe, x) {
        Some(v) => v
        None => return None
      }
      let su = match q4_gemv(f.gpu, snap, pre + "ffn_up_shexp.weight", 0, fe, x) {
        Some(v) => v
        None => return None
      }
      (sg, su)
    }
  }
  let sact = Array::make(fe, (0.0 : Float))
  for i in 0..<fe { sact[i] = hv_silu(sg[i]) * su[i] }
  let sdown = match q4_gemv(f.gpu, snap, pre + "ffn_down_shexp.weight", 0, dim, sact) {
    Some(v) => v
    None => return None
  }
  let gate_vec = match lazy_tensor(snap, pre + "ffn_gate_inp_shexp.weight") {
    Some(w) => w
    None => return None
  }
  let mut gdot : Float = 0.0
  for i in 0..<dim { gdot = gdot + x[i] * gate_vec[i] }
  let sw = sigmoid(gdot)
  for i in 0..<dim { acc[i] = acc[i] + sw * sdown[i] }
  Some(acc)
}

// ---- output head ----

fn q4_lm_head(f : Q4Forward, hidden : Array[Float], top_n : Int)
              -> (Array[Int], Bool)? {
  let snap = f.snap
  let t = match lazy_tensor_meta(snap, "output.weight") {
    Some(t) => t
    None => return None
  }
  let dim = snap.dim
  let vocab = snap.vocab
  let n = if top_n < 10 { 10 } else { top_n }
  let best_ids = Array::make(n, 0)
  let best_vals = Array::make(n, (-1000000000.0 : Float))
  let mut finite = true
  let push_val = fn(v : Int, val : Float) {
    if !val.is_finite() { finite = false }
    if val > best_vals[0] {
      best_vals[0] = val
      best_ids[0] = v
      let mut k = 0
      while k < n - 1 && best_vals[k] > best_vals[k + 1] {
        let tv = best_vals[k]; best_vals[k] = best_vals[k + 1]; best_vals[k + 1] = tv
        let ti = best_ids[k]; best_ids[k] = best_ids[k + 1]; best_ids[k + 1] = ti
        k = k + 1
      }
    }
  }
  match f.gpu {
    Some(gv) => {
      let row_cap_y = gv.max_y
      let row_cap_e = gv.max_elems / dim
      let chunk = if row_cap_y < row_cap_e { row_cap_y } else { row_cap_e }
      if chunk <= 0 { return None }
      let mut start = 0
      while start < vocab {
        let cnt = if vocab - start < chunk { vocab - start } else { chunk }
        let vals = match q4_gpu_gemv_rows(gv, snap, t, start, cnt, hidden) {
          Some(v) => v
          None => return None
        }
        for i in 0..<cnt { push_val(start + i, vals[i]) }
        start = start + cnt
      }
    }
    None => {
      let hbuf = q4_to_fa(hidden)
      let p = lw_path_bytes(snap.path)
      let half = vocab / 2
      let bufA = FixedArray::make(half, (0.0 : Float))
      let gotA = @ffi.moonku_gguf_lm_head(p, snap.path.length(), t.data_off,
                                          t.gg_type, vocab, hbuf, dim, 0, half, bufA)
      if gotA != half { return None }
      let rest = vocab - half
      let bufB = FixedArray::make(rest, (0.0 : Float))
      let gotB = @ffi.moonku_gguf_lm_head(p, snap.path.length(), t.data_off,
                                          t.gg_type, vocab, hbuf, dim, half, vocab, bufB)
      if gotB != rest { return None }
      for v in 0..<vocab {
        let val = if v < half { bufA[v] } else { bufB[v - half] }
        push_val(v, val)
      }
    }
  }
  let out : Array[Int] = []
  for i in 0..<n { out.push(best_ids[n - 1 - i]) }
  Some((out, finite))
}

// ---- one token step ----

pub fn q4_forward_token(f : Q4Forward, st : Q4State, tok : Int)
                        -> Result[Q4Result, String] {
  q4_forward_ensure_gpu(f)
  let snap = f.snap
  let dim = snap.dim
  let hc = snap.hc_count
  if st.pos >= st.ctx_cap { return Err("Q4: context cap exceeded") }
  if tok < 0 || tok >= snap.vocab { return Err("Q4: token out of range") }
  let te = match lazy_tensor_meta(snap, "token_embd.weight") {
    Some(t) => t
    None => return Err("Q4: token_embd missing")
  }
  let t_embed0 = @ffi.moonku_time_us()
  let e0 = match q4_dequant_row(snap.path, te.data_off, te.gg_type, dim, tok) {
    Some(v) => v
    None => return Err("Q4: embedding row dequant failed")
  }
  let mut res_hc = Array::make(hc * dim, (0.0 : Float))
  for c in 0..<hc {
    for d in 0..<dim { res_hc[c * dim + d] = e0[d] }
  }
  let prof_embed = @ffi.moonku_time_us() - t_embed0
  let mut prof_ple : Int64 = 0L
  let mut prof_hc : Int64 = 0L
  let mut prof_attn : Int64 = 0L
  let mut prof_ssm : Int64 = 0L
  let mut prof_moe : Int64 = 0L
  let mut prof_lm : Int64 = 0L
  let layer_rms : Array[Float] = []
  let mut finite = q4_all_finite(res_hc)
  for il in 0..<f.trunk_layers {
    if snap.ple_layer == il {
      let tt = @ffi.moonku_time_us()
      res_hc = match q4_ple_apply(f, st, tok, res_hc) {
        Some(v) => v
        None => return Err("Q4: PLE step failed at layer " + il.to_string())
      }
      prof_ple += @ffi.moonku_time_us() - tt
    }
    let tc0 = @ffi.moonku_time_us()
    let (mixed, inj_attn) = match q4_hc_mix_layer(f, "blk." + il.to_string() + ".hc_attn", res_hc) {
      Some(v) => v
      None => return Err("Q4: HC attn mix failed at layer " + il.to_string())
    }
    prof_hc += @ffi.moonku_time_us() - tc0
    let tb0 = @ffi.moonku_time_us()
    let block_out = if f.attn_layers[il] {
      match q4_attention_step(f, st, il, mixed) {
        Some(v) => v
        None => return Err("Q4: attention failed at layer " + il.to_string())
      }
    } else {
      match q4_ssm_step(f, st, il, mixed) {
        Some(v) => v
        None => return Err("Q4: SSM failed at layer " + il.to_string())
      }
    }
    let tb1 = @ffi.moonku_time_us()
    if f.attn_layers[il] { prof_attn += tb1 - tb0 } else { prof_ssm += tb1 - tb0 }
    let tc1 = @ffi.moonku_time_us()
    res_hc = match q4_hc_combine_core(res_hc, block_out, inj_attn, hc, dim) {
      Some(v) => v
      None => return Err("Q4: HC attn combine failed at layer " + il.to_string())
    }
    prof_hc += @ffi.moonku_time_us() - tc1
    let tc2 = @ffi.moonku_time_us()
    let (mixed2, inj_ffn) = match q4_hc_mix_layer(f, "blk." + il.to_string() + ".hc_ffn", res_hc) {
      Some(v) => v
      None => return Err("Q4: HC ffn mix failed at layer " + il.to_string())
    }
    prof_hc += @ffi.moonku_time_us() - tc2
    let tm0 = @ffi.moonku_time_us()
    let ffn_out = match q4_moe_ffn(f, il, mixed2) {
      Some(v) => v
      None => return Err("Q4: MoE failed at layer " + il.to_string())
    }
    prof_moe += @ffi.moonku_time_us() - tm0
    let tc3 = @ffi.moonku_time_us()
    res_hc = match q4_hc_combine_core(res_hc, ffn_out, inj_ffn, hc, dim) {
      Some(v) => v
      None => return Err("Q4: HC ffn combine failed at layer " + il.to_string())
    }
    prof_hc += @ffi.moonku_time_us() - tc3
    if !q4_all_finite(res_hc) { finite = false }
    layer_rms.push(q4_rms(res_hc))
  }
  // advance PLE token history after using it for this token
  let np = st.prev_tokens.length()
  if np > 0 {
    for i in 0..<(np - 1) { st.prev_tokens[i] = st.prev_tokens[i + 1] }
    st.prev_tokens[np - 1] = tok
  }
  st.pos = st.pos + 1
  let tc4 = @ffi.moonku_time_us()
  let compact = match q4_hc_final(f, res_hc) {
    Some(v) => v
    None => return Err("Q4: final HC mixer failed")
  }
  prof_hc += @ffi.moonku_time_us() - tc4
  if !q4_all_finite(compact) { finite = false }
  let hidden_rms = q4_rms(compact)
  let tl0 = @ffi.moonku_time_us()
  let (top, logits_ok) = match q4_lm_head(f, compact, 10) {
    Some(r) => r
    None => return Err("Q4: LM head failed")
  }
  prof_lm += @ffi.moonku_time_us() - tl0
  if !logits_ok { finite = false }
  Ok({ top, hidden_rms, layer_rms, finite,
       prof_embed, prof_ple, prof_hc, prof_attn, prof_ssm, prof_moe, prof_lm })
}

///| CLI harness: one real token through the 40-layer trunk.
pub fn run_q4_full_forward(gidx_path : String, tok : Int) -> Bool {
  println("=== MoonKUDA qwen4 full forward (FP32, 40 trunk layers) ===")
  let f = match q4_forward_build(gidx_path, 8) {
    Ok(f) => f
    Err(e) => {
      println("Q4 FULL: FAIL " + e)
      return false
    }
  }
  q4_forward_ensure_gpu(f)
  println("MODEL: arch=\{f.snap.arch} trunk=\{f.trunk_layers} dim=\{f.snap.dim} " +
          "experts=\{f.snap.expert_count}/\{f.snap.expert_used} vocab=\{f.snap.vocab} " +
          "ple=\{f.snap.ple_layer} kpool=\{f.kpool} gpu=\{f.gpu is Some(_)}")
  if !exec_plan_print_for_snapshot(f.snap, f.policy) {
    println("Q4 FULL: FAIL (exec plan)")
    q4_forward_free(f)
    return false
  }
  let st = q4_state_new(f, 8)
  let t0 = @ffi.moonku_time_ms()
  let res = match q4_forward_token(f, st, tok) {
    Ok(r) => r
    Err(e) => {
      println("Q4 FULL: FAIL " + e)
      q4_state_free(st)
      q4_forward_free(f)
      return false
    }
  }
  let t1 = @ffi.moonku_time_ms()
  match f.gpu {
    Some(g) => {
      println("Q4 PROFILE: calls=\{g.calls} fused=\{g.fused_calls} syncs=\{g.syncs} bytes=\{g.bytes} " +
              "ms_fused=\{(g.t_fused / 1000L).to_string()} " +
              "ms_raw=\{(g.t_raw / 1000L).to_string()} " +
              "ms_dequant=\{(g.t_dequant / 1000L).to_string()} " +
              "ms_copy=\{(g.t_copy / 1000L).to_string()} " +
              "ms_launch=\{(g.t_launch / 1000L).to_string()} " +
              "ms_read=\{(g.t_read / 1000L).to_string()} " +
              "ms_sync=\{(g.t_sync / 1000L).to_string()} " +
              "ms_unpack=\{(g.t_unpack / 1000L).to_string()} " +
              "tier0_mb=\{(g.t0_bytes / 1048576L).to_string()} t0_hits=\{g.t0_hits} " +
              "pref_hits=\{g.pref_hits} pref_misses=\{g.pref_misses} " +
              "exp_hits=\{g.exp_hits} exp_misses=\{g.exp_misses} " +
              "ms_wait=\{(g.t_wait / 1000L).to_string()}")
    }
    None => ()
  }
  println("Q4 PHASES: embed=\{(res.prof_embed / 1000L).to_string()} " +
          "ple=\{(res.prof_ple / 1000L).to_string()} " +
          "hc=\{(res.prof_hc / 1000L).to_string()} " +
          "attn=\{(res.prof_attn / 1000L).to_string()} " +
          "ssm=\{(res.prof_ssm / 1000L).to_string()} " +
          "moe=\{(res.prof_moe / 1000L).to_string()} " +
          "lm=\{(res.prof_lm / 1000L).to_string()}")
  let mut lr = "Q4 LAYER-RMS:"
  for i in 0..<res.layer_rms.length() {
    if i % 4 == 0 || i == res.layer_rms.length() - 1 {
      lr = lr + " l" + i.to_string() + "=" + res.layer_rms[i].to_string()
    }
  }
  println(lr)
  println("Q4 HIDDEN: finite=\{res.finite} rms=\{res.hidden_rms} " +
          "top10=\{@debug.to_string(res.top)}")
  let ok = res.finite && res.top.length() >= 10 &&
           res.hidden_rms > (0.0 : Float) && res.hidden_rms < (10000.0 : Float)
  q4_state_free(st)
  q4_forward_free(f)
  println("Q4 FULL: \{if ok { "PASS" } else { "FAIL" }} ms=\{(t1 - t0).to_string()}")
  ok
}
///| L40 P2: promote token-independent raw slices (all fused 2-D rows used by
///| the trunk plus PLE key/value) into one contiguous device buffer (Tier0).
///| Falls back silently (map stays empty) if allocation or any read fails.
fn q4_tier0_attach(g : Q4Gpu, snap : LazySnapshot, trunk : Int,
                   attn_layers : Array[Bool]) -> Unit {
  let sched = q4_pref_schedule(snap, trunk, attn_layers, g.max_y, g.max_elems)
  let dim = snap.dim
  if snap.ple_layer >= 0 {
    let ple_pre = "blk." + snap.ple_layer.to_string() + "."
    q4_pref_add(sched, snap, ple_pre + "ple_key.weight", 0,
                snap.hc_count * dim)
    q4_pref_add(sched, snap, ple_pre + "ple_value.weight", 0, dim)
  }
  // F32 router weights are token-independent too: keep them on device and
  // feed PTX_GEMV_F32 directly (router is type 0, not a fused ggml type).
  for il in 0..<trunk {
    let pre = "blk." + il.to_string() + "."
    q4_t0_add_f32(sched, snap, pre + "ffn_gate_inp.weight", 0,
                  snap.expert_count)
  }
  if sched.length() == 0 { return }
  let align = 256L
  let mut total = 0L
  for s in sched {
    let l = s.len.to_int64()
    if l <= 0L { return }
    total = total + ((l + align - 1L) / align) * align
  }
  if total <= 0L { return }
  let out = FixedArray::make(1, 0UL)
  if @engine.dev_alloc(total, out) != 0 { return }
  let base = out[0]
  let p = lw_path_bytes(snap.path)
  let stage_cap = (g.max_elems * 4).to_int64()
  let map : Map[String, UInt64] = Map([])
  let mut cursor = 0L
  let mut ok = true
  for s in sched {
    if !ok { break }
    let l = s.len.to_int64()
    if l > stage_cap {
      ok = false
    } else if @ffi.moonku_gguf_raw_rows_ptr(p, snap.path.length(), s.t_off,
                                             s.gg_type, s.in_dim, s.rows_total,
                                             s.row_start, s.row_count,
                                             g.stage) != 0 {
      ok = false
    } else {
      let dst = base + cursor.reinterpret_as_uint64()
      if @engine.pinned_h2d_async(g.stage, dst, l, g.stream) != 0 ||
         @engine.stream_sync(g.stream) != 0 {
        ok = false
      } else {
        map.set(s.key, dst)
        cursor = cursor + ((l + align - 1L) / align) * align
      }
    }
  }
  if !ok {
    ignore(@engine.dev_free(base))
    return
  }
  g.t0_dev = base
  g.t0_bytes = total
  g.t0_map = map
  g.t0_ready = true
}

///| L40 P2: fused GEMV straight from a device-resident raw weight pointer
///| (Tier0): only x is uploaded and the output returns to host.
fn q4_gpu_fused_devptr(g : Q4Gpu, kh : @engine.KernelHandle, gg_type : Int,
                       x : Array[Float], m : Int, k : Int, raw_ptr : UInt64,
                       t_start : Int64) -> Array[Float]? {
  let t1 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  if @engine.h2d_async(g.x_dev, xf, (k * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t2 = @ffi.moonku_time_us()
  if !q4_launch_fused_raw(g, kh, gg_type, raw_ptr, g.x_dev, g.y_dev, m, k) {
    return None
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (m * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t4 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { return None }
  g.syncs += 1
  let t5 = @ffi.moonku_time_us()
  let yf = FixedArray::make(m, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, yf, m) != 0 { return None }
  let out = q4_to_arr(yf)
  let t6 = @ffi.moonku_time_us()
  g.t_copy += t2 - t1
  g.t_launch += t3 - t2
  g.t_read += t4 - t3
  g.t_sync += t5 - t4
  g.t_unpack += t6 - t5
  g.t_fused += t6 - t_start
  g.fused_calls += 1
  g.calls += 1
  g.bytes += (m * k * 4).to_int64()
  g.t0_hits += 1
  Some(out)
}
///| L40 P2b: F32 router GEMV straight from a device-resident Tier0 raw
///| weight pointer using PTX_GEMV_F32 (no per-token dequant/H2D of router).
fn q4_gpu_fused_f32_devptr(g : Q4Gpu, x : Array[Float], m : Int, k : Int,
                           a_ptr : UInt64, t_start : Int64) -> Array[Float]? {
  let t1 = @ffi.moonku_time_us()
  let xf = q4_to_fa(x)
  if @engine.h2d_async(g.x_dev, xf, (k * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t2 = @ffi.moonku_time_us()
  let params = FixedArray::make(4, 0UL)
  params[0] = a_ptr
  params[1] = g.x_dev
  params[2] = g.y_dev
  params[3] = k.to_uint64()
  match @engine.launch(g.gemv, params, m.reinterpret_as_uint(), 32U, g.stream) {
    Err(_) => return None
    Ok(_) => ()
  }
  let t3 = @ffi.moonku_time_us()
  if @engine.pinned_d2h_async(g.y_stage, g.y_dev, (m * 4).to_int64(), g.stream) != 0 {
    return None
  }
  let t4 = @ffi.moonku_time_us()
  if @engine.stream_sync(g.stream) != 0 { return None }
  g.syncs += 1
  let t5 = @ffi.moonku_time_us()
  let yf = FixedArray::make(m, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, yf, m) != 0 { return None }
  let out = q4_to_arr(yf)
  let t6 = @ffi.moonku_time_us()
  g.t_copy += t2 - t1
  g.t_launch += t3 - t2
  g.t_read += t4 - t3
  g.t_sync += t5 - t4
  g.t_unpack += t6 - t5
  g.t_fused += t6 - t_start
  g.calls += 1
  g.bytes += (m * k * 4).to_int64()
  g.t0_hits += 1
  Some(out)
}
fn q4_f32_param(v : Float) -> UInt64 {
  v.reinterpret_as_uint().to_uint64()
}

///| L40 P3: HC mix on device (one thread per output dim over hc channels).
fn q4_hc_mix_gpu(g : Q4Gpu, xn : Array[Float], gate : Array[Float],
                 out : Array[Float], dim : Int, hc : Int,
                 inv_hc : Float) -> Bool {
  let kh = match g.hc_mix_k {
    Some(k) => k
    None => return false
  }
  let hc_dim = hc * dim
  if hc_dim <= 0 || dim <= 0 || xn.length() < hc_dim || gate.length() < hc_dim ||
     out.length() < dim {
    return false
  }
  if hc_dim > g.max_x || hc_dim + dim > g.max_y { return false }
  let xf = q4_to_fa(xn)
  let gf = q4_to_fa(gate)
  if @engine.h2d_async(g.x_dev, xf, (hc_dim * 4).to_int64(), g.stream) != 0 {
    return false
  }
  if @engine.h2d_async(g.y_dev, gf, (hc_dim * 4).to_int64(), g.stream) != 0 {
    return false
  }
  let out_dev = g.y_dev + (hc_dim * 4).to_uint64()
  let params = FixedArray::make(6, 0UL)
  params[0] = g.x_dev
  params[1] = g.y_dev
  params[2] = out_dev
  params[3] = dim.to_uint64()
  params[4] = hc.to_uint64()
  params[5] = q4_f32_param(inv_hc)
  let grid = ((dim + 255) / 256).reinterpret_as_uint()
  match @engine.launch(kh, params, grid, 256U, g.stream) {
    Err(_) => return false
    Ok(_) => ()
  }
  if @engine.pinned_d2h_async(g.y_stage, out_dev, (dim * 4).to_int64(), g.stream) != 0 {
    return false
  }
  if @engine.stream_sync(g.stream) != 0 { return false }
  g.syncs += 1
  let of = FixedArray::make(dim, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, of, dim) != 0 { return false }
  for i in 0..<dim { out[i] = of[i] }
  true
}

///| L40 P3: SSM conv1d + SiLU on device (ring + conv weights staged in a_dev).
fn q4_ssm_conv_gpu(g : Q4Gpu, ring : Array[Float], conv_w : FixedArray[Float],
                   out : Array[Float], conv_dim : Int, kernel : Int,
                   pos : Int) -> Bool {
  let kh = match g.ssm_conv_k {
    Some(k) => k
    None => return false
  }
  if conv_dim <= 0 || kernel <= 0 || conv_dim > g.max_y { return false }
  let ring_len = conv_dim * kernel
  if ring.length() < ring_len || conv_w.length() < ring_len ||
     out.length() < conv_dim {
    return false
  }
  let ring_bytes = (ring_len * 4).to_int64()
  let out_off = ring_bytes * 2L
  let total = out_off + (conv_dim * 4).to_int64()
  if total > (g.max_elems * 4).to_int64() { return false }
  let rf = q4_to_fa(ring)
  let w_dev = g.a_dev + ring_bytes.reinterpret_as_uint64()
  let out_dev = g.a_dev + out_off.reinterpret_as_uint64()
  if @engine.h2d_async(g.a_dev, rf, ring_bytes, g.stream) != 0 { return false }
  if @engine.h2d_async(w_dev, conv_w, ring_bytes, g.stream) != 0 { return false }
  let params = FixedArray::make(6, 0UL)
  params[0] = g.a_dev
  params[1] = w_dev
  params[2] = out_dev
  params[3] = conv_dim.to_uint64()
  params[4] = kernel.to_uint64()
  params[5] = pos.to_uint64()
  let grid = ((conv_dim + 255) / 256).reinterpret_as_uint()
  match @engine.launch(kh, params, grid, 256U, g.stream) {
    Err(_) => return false
    Ok(_) => ()
  }
  if @engine.pinned_d2h_async(g.y_stage, out_dev, (conv_dim * 4).to_int64(), g.stream) != 0 {
    return false
  }
  if @engine.stream_sync(g.stream) != 0 { return false }
  g.syncs += 1
  let of = FixedArray::make(conv_dim, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, of, conv_dim) != 0 { return false }
  for i in 0..<conv_dim { out[i] = of[i] }
  true
}

///| L40 P3: SSM gated norm on device (one thread per head, sequential over seg).
fn q4_ssm_gnorm_gpu(g : Q4Gpu, out_in : Array[Float], z : Array[Float],
                    norm_w : FixedArray[Float], out_y : Array[Float],
                    heads : Int, seg : Int, eps : Float) -> Bool {
  let kh = match g.ssm_gnorm_k {
    Some(k) => k
    None => return false
  }
  let inner = heads * seg
  if heads <= 0 || seg <= 0 || inner <= 0 || inner > g.max_y ||
     out_in.length() < inner || z.length() < inner || norm_w.length() < seg ||
     out_y.length() < inner {
    return false
  }
  let align = 256L
  let a_bytes = (inner * 4).to_int64()
  let w_bytes = (seg * 4).to_int64()
  let a_stride = ((a_bytes + align - 1L) / align) * align
  let w_stride = ((w_bytes + align - 1L) / align) * align
  let z_off = a_stride
  let w_off = z_off + a_stride
  let y_off = w_off + w_stride
  let total = y_off + a_stride
  if total > (g.max_elems * 4).to_int64() { return false }
  let of_in = q4_to_fa(out_in)
  let zf = q4_to_fa(z)
  if @engine.h2d_async(g.a_dev, of_in, a_bytes, g.stream) != 0 { return false }
  if @engine.h2d_async(g.a_dev + z_off.reinterpret_as_uint64(), zf, a_bytes, g.stream) != 0 {
    return false
  }
  if @engine.h2d_async(g.a_dev + w_off.reinterpret_as_uint64(), norm_w, w_bytes, g.stream) != 0 {
    return false
  }
  let y_dev = g.a_dev + y_off.reinterpret_as_uint64()
  let params = FixedArray::make(7, 0UL)
  params[0] = g.a_dev
  params[1] = g.a_dev + z_off.reinterpret_as_uint64()
  params[2] = g.a_dev + w_off.reinterpret_as_uint64()
  params[3] = y_dev
  params[4] = seg.to_uint64()
  params[5] = heads.to_uint64()
  params[6] = q4_f32_param(eps)
  match @engine.launch(kh, params, heads.reinterpret_as_uint(), 1U, g.stream) {
    Err(_) => return false
    Ok(_) => ()
  }
  if @engine.pinned_d2h_async(g.y_stage, y_dev, a_bytes, g.stream) != 0 { return false }
  if @engine.stream_sync(g.stream) != 0 { return false }
  g.syncs += 1
  let of = FixedArray::make(inner, (0.0 : Float))
  if @engine.pinned_read_f32(g.y_stage, of, inner) != 0 { return false }
  for i in 0..<inner { out_y[i] = of[i] }
  true
}
