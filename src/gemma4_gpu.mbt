///| Gemma4 GPU CLI wrapper (Tier0 resident + WeightPlane expert streaming).

pub fn run_gemma4_gpu(gidx_path : String, prompt : Array[Int],
                      max_new : Int) -> Bool {
  println("=== MoonKUDA Gemma4 GPU target ===")
  let gguf_path = match load_gguf_direct(gidx_path) {
    Some(s) => s.path
    None => {
      if gidx_path.has_suffix(".gguf") {
        gidx_path
      } else {
        println("G4GPU: cannot load GIDX (pass a .gidx or .gguf path)")
        return false
      }
    }
  }
  if gguf_path.length() == 0 {
    println("G4GPU: empty GGUF path")
    return false
  }
  let need = prompt.length() + max_new + 8
  let kv_cap = match @env.get_env_var("G4_KV_CAP") {
    Some(v) => parse_int_arg(v)
    None => if need > 64 { need } else { 64 }
  }
  let t0 = @ffi.moonku_time_ms()
  let f = match @engine.g4_target_gpu_build(gguf_path, kv_cap) {
    Ok(x) => x
    Err(e) => {
      println("G4GPU: build failed: " + @engine.transport_error_string(e))
      return false
    }
  }
  let t1 = @ffi.moonku_time_ms()
  println("G4GPU MODEL: " + @engine.g4_target_variant(f))
  let res = @engine.g4_target_gpu_generate(f, prompt, max_new)
  let t2 = @ffi.moonku_time_ms()
  match res {
    Ok(toks) => {
      println("G4GPU TOKENS: \{@debug.to_string(toks)}")
      println("G4GPU TIMING: build_ms=\{t1 - t0} gen_ms=\{t2 - t1} " +
              "tokens=\{toks.length()}")
      println("G4GPU PLANE: " + @engine.g4_target_plane_stats(f))
      println("G4GPU KV: " + @engine.g4_target_kv_stats(f))
      @engine.g4_target_free(f)
      println("G4GPU: PASS")
      true
    }
    Err(e) => {
      println("G4GPU: gen failed: " + @engine.transport_error_string(e))
      @engine.g4_target_free(f)
      false
    }
  }
}
