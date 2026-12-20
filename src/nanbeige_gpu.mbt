///| L44: Nanbeige device forward integration (Q8_0 GIDX + looped schedule).
///| The engine package owns the GPU pipeline; this file maps a ModelSpec to
///| the kernel geometry and exposes a greedy generation entry and CLI test.

pub fn nb_gpu_generate(path : String, prompt : Array[Int], max_new : Int,
                       resident_override : Int) -> Result[Array[Int], String] {
  guard weight_store_new(path) is Some(store) else {
    return Err("cannot open " + path)
  }
  let snap = store.snapshot()
  if !snap.is_direct {
    return Err("nbgpu requires a GIDX direct index (Q8_0 GGUF)")
  }
  let spec = match build_model_spec(snap) {
    Ok(s) => s
    Err(_) => return Err("spec build failed for " + path)
  }
  let loops = match spec.schedule {
    @engine.ScheduleSpec::Looped(l) => l.loops
    _ => return Err("nbgpu requires a looped dense schedule")
  }
  match spec.ffn {
    @engine.FfnSpec::Dense(_) => ()
    _ => return Err("nbgpu requires dense FFN")
  }
  match spec.state.kind {
    @engine.StateKind::KvOnly => ()
    _ => return Err("nbgpu requires kv_only state")
  }
  match spec.attention.kind {
    @engine.AttentionKind::Gqa => ()
    _ => return Err("nbgpu requires GQA attention")
  }
  match spec.residual {
    @engine.ResidualSpec::Standard => ()
    _ => return Err("nbgpu requires standard residual")
  }
  if spec.embedding.tied_lm_head {
    return Err("nbgpu requires an untied lm_head tensor")
  }
  let need = prompt.length() + max_new + 2
  let seq_cap = if need < 8 { 8 } else { need }
  let dev = match @engine.nb_dev_build(
    snap.path, spec.common.dim, spec.common.ffn, spec.attention.head_dim,
    spec.attention.n_heads, spec.attention.n_kv, spec.common.layers, loops,
    spec.common.vocab, spec.common.eps, spec.attention.rope.theta, seq_cap,
    resident_override
  ) {
    Ok(d) => d
    Err(e) => return Err(@engine.transport_error_string(e))
  }
  let res = match @engine.nb_dev_generate(dev, prompt, max_new) {
    Ok(toks) => Ok(toks)
    Err(e) => Err(@engine.transport_error_string(e))
  }
  println("NBGPU INFO: " + @engine.nb_dev_info(dev))
  @engine.nb_dev_free(dev)
  res
}

pub fn run_nanbeige_gpu(gidx_path : String, tok : Int, steps : Int,
                        resident_override : Int) -> Bool {
  println("=== MoonKUDA Nanbeige GPU looped forward (Q8_0 GIDX) ===")
  match nb_gpu_generate(gidx_path, [tok], steps, resident_override) {
    Ok(toks) => {
      println("NBGPU: tokens=" + @debug.to_string(toks))
      true
    }
    Err(e) => {
      println("NBGPU: FAIL " + e)
      false
    }
  }
}

test "L44 nanbeige GPU Q8_0: all-resident and forced NVMe prefetch match anchor" {
  let path = "tests/fixtures/nanbeige_tiny_q8_0.gidx"
  match @engine.transport_init() {
    Err(e) => {
      println("L44 NBGPU SKIP: " + @engine.transport_error_string(e))
      return
    }
    Ok(_) => ()
  }
  for resident in [-1, 1] {
    let res = nb_gpu_generate(path, [1], 2, resident)
    match res {
      Ok(toks) => {
        println("L44 NBGPU resident=" + resident.to_string() +
                " tokens=" + @debug.to_string(toks))
        assert_eq(toks, [17, 31])
      }
      Err(e) => {
        println("L44 NBGPU resident=" + resident.to_string() + " ERR: " + e)
        assert_eq("generate", "failed")
      }
    }
  }
}
