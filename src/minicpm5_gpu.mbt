///| MiniCPM5 GPU CLI wrappers (target forward + DSpark speculative decode).

pub fn run_minicpm5_gpu(gidx_path : String, prompt : Array[Int],
                        max_new : Int) -> Bool {
  println("=== MoonKUDA MiniCPM5 GPU target ===")
  let snap = match load_gguf_direct(gidx_path) {
    Some(s) => s
    None => { println("M5GPU: cannot load GIDX"); return false }
  }
  let kv_cap = if prompt.length() + max_new + 8 > 64 {
    prompt.length() + max_new + 8
  } else { 64 }
  let t0 = @ffi.moonku_time_ms()
  let f = match @engine.m5_target_gpu_build(snap.path, kv_cap, []) {
    Ok(x) => x
    Err(e) => {
      println("M5GPU: build failed: " + @engine.transport_error_string(e))
      return false
    }
  }
  let t1 = @ffi.moonku_time_ms()
  let res = @engine.m5_target_gpu_generate(f, prompt, max_new)
  let t2 = @ffi.moonku_time_ms()
  match res {
    Ok(toks) => {
      println("M5GPU TOKENS: \{@debug.to_string(toks)}")
      println("M5GPU TIMING: build_ms=\{t1 - t0} gen_ms=\{t2 - t1} " +
              "tokens=\{toks.length()}")
      println("M5GPU PLANE: " + @engine.m5_target_plane_stats(f))
      @engine.m5_target_free(f)
      println("M5GPU: PASS")
      true
    }
    Err(e) => {
      println("M5GPU: gen failed: " + @engine.transport_error_string(e))
      @engine.m5_target_free(f)
      false
    }
  }
}

///| CLI runner: GPU target + GPU DSpark speculative greedy decode.
pub fn run_minicpm5_dspark_gpu(target_gidx : String, draft_gidx : String,
                              prompt : Array[Int], max_new_tokens : Int,
                              p_min : Float) -> Bool {
  run_minicpm5_dspark_gpu_mode(target_gidx, draft_gidx, prompt,
                               max_new_tokens, p_min, false)
}

///| Same runner with explicit batch-verification switch.
pub fn run_minicpm5_dspark_gpu_mode(target_gidx : String, draft_gidx : String,
                                   prompt : Array[Int], max_new_tokens : Int,
                                   p_min : Float, use_batch : Bool) -> Bool {
  println("=== MoonKUDA MiniCPM5 + DSpark GPU speculative decode ===")
  let ts = match load_gguf_direct(target_gidx) {
    Some(s) => s
    None => {
      println("M5DSPARKGPU: cannot load target GIDX")
      return false
    }
  }
  let ds = match load_gguf_direct(draft_gidx) {
    Some(s) => s
    None => {
      println("M5DSPARKGPU: cannot load draft GIDX")
      return false
    }
  }
  let need = prompt.length() + max_new_tokens + 64
  let kv_cap = if need > 128 { need } else { 128 }
  let t0 = @ffi.moonku_time_ms()
  let f = match @engine.m5_dspark_gpu_build(ts.path, ds.path, kv_cap) {
    Ok(x) => x
    Err(e) => {
      println("M5DSPARKGPU: build failed: " +
              @engine.transport_error_string(e))
      return false
    }
  }
  let t1 = @ffi.moonku_time_ms()
  let gf = FixedArray::make(1, 0UL)
  let gt = FixedArray::make(1, 0UL)
  let fr_build = if @engine.mem_get_info(gf, gt) == 0 {
    "free=\{gf[0].reinterpret_as_int64() / 1048576L}MiB total=\{gt[0].reinterpret_as_int64() / 1048576L}MiB"
  } else { "unavailable" }
  let res = if use_batch {
    @engine.m5_dspark_gpu_generate_batch(f, prompt, max_new_tokens, p_min)
  } else {
    @engine.m5_dspark_gpu_generate(f, prompt, max_new_tokens, p_min)
  }
  let t2 = @ffi.moonku_time_ms()
  match res {
    Ok(r) => {
      for line in r.log { println(line) }
      println("M5DSPARKGPU TOKENS: \{@debug.to_string(r.tokens)}")
      println(
        "M5DSPARKGPU STATS: proposals=\{r.proposals} accepted_draft=\{r.accepted_draft}" +
        " target_forwards=\{r.target_forwards} build_ms=\{t1 - t0}" +
        " gen_ms=\{t2 - t1}",
      )
      println("M5DSPARKGPU VRAM: after_build free=\{fr_build}")
      println("M5DSPARKGPU PLANE: " + @engine.m5_dspark_gpu_plane_stats(f))
      @engine.m5_dspark_gpu_free(f)
      println("M5DSPARKGPU: PASS")
      true
    }
    Err(e) => {
      println("M5DSPARKGPU: gen failed: " +
              @engine.transport_error_string(e))
      @engine.m5_dspark_gpu_free(f)
      false
    }
  }
}
