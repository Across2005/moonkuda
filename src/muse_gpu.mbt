///| Muse Glimmer 1.5 GPU CLI wrapper (dense 52-layer, layer streaming).

pub fn run_muse_gpu(path : String, prompt : Array[Int], max_new : Int,
                    resident_override : Int) -> Bool {
  println("=== MoonKUDA Muse Glimmer GPU target ===")
  if path.length() == 0 {
    println("MUSE: empty GGUF path")
    return false
  }
  if prompt.length() == 0 {
    println("MUSE: empty prompt")
    return false
  }
  if max_new <= 0 {
    println("MUSE: max_new_tokens must be > 0")
    return false
  }
  let need = prompt.length() + max_new + 8
  let seq_cap = match @env.get_env_var("MUSE_KV_CAP") {
    Some(v) => parse_int_arg(v)
    None => if need > 64 { need } else { 64 }
  }
  let resident = if resident_override >= 0 {
    resident_override
  } else {
    match @env.get_env_var("MUSE_RESIDENT") {
      Some(v) => parse_int_arg(v)
      None => -1
    }
  }
  let t0 = @ffi.moonku_time_ms()
  let f = match @engine.muse_dev_build(path, seq_cap, resident) {
    Ok(x) => x
    Err(e) => {
      println("MUSE: build failed: " + @engine.transport_error_string(e))
      return false
    }
  }
  let t1 = @ffi.moonku_time_ms()
  println("MUSE INFO: " + @engine.muse_dev_info(f))
  let batch = match @env.get_env_var("MUSE_BATCH") {
    Some(v) => v != "0"
    None => true
  }
  let res = @engine.muse_dev_generate_ex(f, prompt, max_new, batch)
  let t2 = @ffi.moonku_time_ms()
  match res {
    Ok(toks) => {
      println("MUSE TOKENS: \{@debug.to_string(toks)}")
      println("MUSE TIMING: build_ms=\{t1 - t0} gen_ms=\{t2 - t1} " +
              "tokens=\{toks.length()}")
      println("MUSE STATS: " + @engine.muse_dev_info(f))
      @engine.muse_dev_free(f)
      println("MUSE: PASS")
      true
    }
    Err(e) => {
      println("MUSE: gen failed: " + @engine.transport_error_string(e))
      @engine.muse_dev_free(f)
      false
    }
  }
}
