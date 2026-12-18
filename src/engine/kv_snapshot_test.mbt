///| L30 snapshot tests: S1 generic protocol on synthetic device segments;
///| S2 qwen35 0.8B full-state snapshot + resume equivalence.

fn l30_pattern(len : Int, seed : Int) -> FixedArray[Byte] {
  let out = FixedArray::make(len, (0 : Byte))
  for i in 0..<len {
    out[i] = ((i * 37 + seed * 19 + 5) % 251).to_byte()
  }
  out
}

fn l30_diff(a : FixedArray[Byte], b : FixedArray[Byte]) -> Int {
  if a.length() != b.length() { return a.length() + b.length() + 1 }
  let mut d = 0
  for i in 0..<a.length() {
    if a[i] != b[i] { d = d + 1 }
  }
  d
}

test "L30 S1: generic snapshot header, fingerprint reject, restore and delete" {
  match @engine.transport_init() {
    Err(e) => {
      println("L30 S1 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let path = "_l30_snap_s1.bin"
  let st = FixedArray::make(1, 0UL)
  let stream = match @engine.stream_create(st) {
    Ok(s) => s
    Err(_) => { assert_eq(true, true); return }
  }
  // Three segments: full page, non-page-multiple (100 B), two pages.
  let sizes : Array[Int64] = [4096L, 100L, 8192L]
  let names : Array[String] = ["s.alpha", "s.beta", "s.gamma"]
  let src : Array[UInt64] = []
  let pats : Array[FixedArray[Byte]] = []
  let dst : Array[UInt64] = []
  for i in 0..<3 {
    let out = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes[i], out) != 0 {
      println("L30 S1 FAIL: alloc src")
      assert_eq("alloc", "failed")
      return
    }
    src.push(out[0])
    let p = l30_pattern(sizes[i].to_int(), 10 + i)
    pats.push(p)
    if @engine.dev_write_bytes(out[0], p, sizes[i]) != 0 {
      println("L30 S1 FAIL: write src")
      assert_eq("write src", "failed")
      return
    }
    let out2 = FixedArray::make(1, 0UL)
    if @engine.dev_alloc(sizes[i], out2) != 0 {
      println("L30 S1 FAIL: alloc dst")
      assert_eq("alloc dst", "failed")
      return
    }
    dst.push(out2[0])
    // poison destination so a rejected restore cannot masquerade as success
    let poison = l30_pattern(sizes[i].to_int(), 200 + i)
    ignore(@engine.dev_write_bytes(out2[0], poison, sizes[i]))
  }
  let segs : Array[@engine.StateSegment] = []
  for i in 0..<3 {
    segs.push(@engine.state_segment_new(names[i], src[i], sizes[i]))
  }
  let fp = @engine.snapshot_fingerprint("unit-model", "synthetic", 1024, 8, 2)
  let ring : Array[Int] = [0, 1, 2, 3]
  match @engine.snapshot_save(path, fp, 7, ring, segs, true) {
    Ok(_) => ()
    Err(e) => { println("L30 S1 save: " + @engine.storage_error_string(e)); assert_eq("save", "failed"); return }
  }
  match @engine.snapshot_header(path) {
    Err(e) => { println("L30 S1 header: " + @engine.storage_error_string(e)); assert_eq("header", "failed"); return }
    Ok(h) => {
      assert_eq(h.fingerprint, fp)
      assert_eq(h.pos, 7)
      assert_eq(h.segment_count, 3)
      assert_eq(h.ring_pos.length(), 4)
      assert_eq(h.ring_pos[3], 3)
      assert_eq(h.names[0], "s.alpha")
      assert_eq(h.names[1], "s.beta")
      assert_eq(h.names[2], "s.gamma")
      assert_eq(h.sizes[0], 4096L)
      assert_eq(h.sizes[1], 100L)
      assert_eq(h.sizes[2], 8192L)
      assert_eq(h.table_blocks, 1)
      assert_eq(h.data_start, 2L)
      assert_eq(h.payload_blocks, 4L)
    }
  }
  let dst_segs : Array[@engine.StateSegment] = []
  for i in 0..<3 {
    dst_segs.push(@engine.state_segment_new(names[i], dst[i], sizes[i]))
  }
  let op = FixedArray::make(1, 0)
  let oring = Array::make(4, 0)
  // wrong fingerprint: rejected before writing any device byte
  let bad = @engine.snapshot_restore(path, fp ^ 12345L, dst_segs, op, oring, stream)
  assert_eq(bad is Err(_), true)
  assert_eq(op[0], 0)
  let check = FixedArray::make(4096, (0 : Byte))
  let got0 = FixedArray::make(4096, (0 : Byte))
  ignore(@engine.dev_read_bytes(dst[0], got0, 4096L))
  for i in 0..<4096 { check[i] = l30_pattern(4096, 200)[i] }
  assert_eq(l30_diff(got0, check), 0)
  // correct fingerprint restores all three segments byte-exactly
  match @engine.snapshot_restore(path, fp, dst_segs, op, oring, stream) {
    Ok(_) => ()
    Err(e) => { println("L30 S1 restore: " + @engine.storage_error_string(e)); assert_eq("restore", "failed"); return }
  }
  assert_eq(op[0], 7)
  assert_eq(oring[0], 0)
  assert_eq(oring[3], 3)
  for i in 0..<3 {
    let got = FixedArray::make(sizes[i].to_int(), (0 : Byte))
    ignore(@engine.dev_read_bytes(dst[i], got, sizes[i]))
    assert_eq(l30_diff(got, pats[i]), 0)
  }
  match @engine.snapshot_delete(path) {
    Ok(_) => ()
    Err(e) => { println("L30 S1 delete: " + @engine.storage_error_string(e)); assert_eq("delete", "failed") }
  }
  // existing-only open must not create an empty file after delete
  assert_eq(@engine.snapshot_header(path) is Err(_), true)
  for p in src { ignore(@engine.dev_free(p)) }
  for p in dst { ignore(@engine.dev_free(p)) }
  ignore(@engine.stream_destroy(stream))
}

test "L30 S2: qwen35 0.8B snapshot restore resumes greedy generation bit-exactly" {
  if !@engine.qwen08b_gguf_present() {
    println("L30 S2 SKIP: qwen08b gguf absent")
    assert_eq(true, true)
    return
  }
  match @engine.transport_init() {
    Err(e) => {
      println("L30 S2 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let dim = 1024
  let ffn = 3584
  let n_heads = 8
  let n_kv = 2
  let head_dim = 256
  let q_dim = n_heads * head_dim
  let kv_dim = n_kv * head_dim
  let conv_dim = 6144
  let inner = 2048
  let ss = 128
  let vocab = 248320
  let eps : Float = 0.000001
  let seq_cap = 8
  let path = "_l30_qwen_snap.bin"
  let m = match @engine.read_gguf_meta(@engine.QWEN08B_GGUF, @engine.GGUF_HEAD_BYTES) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let a = match @engine.arch_from_gguf(m) { Some(x) => x; None => { assert_eq("ok", "arch"); return } }
  let kn = match @engine.load_gen_kernels() {
    Ok(x) => x; Err(e) => { println("L30 S2 load: " + @engine.transport_error_string(e)); assert_eq("ok", "load"); return }
  }
  let names = @engine.resident_tensor_names(m, a)
  let mut largest = 0
  for nm in names {
    match @engine.gguf_tensor(m, nm) {
      Some(t) => { let b = @engine.tensor_bytes(t); if b > largest { largest = b } }
      None => ()
    }
  }
  let res = match @engine.upload_all(m, names, largest + 1024) {
    Ok(x) => x
    Err(e) => { println("L30 S2 upload: " + @engine.transport_error_string(e)); assert_eq("ok", "upload"); return }
  }
  let states = match @engine.alloc_device_states(a, seq_cap) {
    Ok(x) => x; Err(e) => { println("L30 S2 states: " + @engine.transport_error_string(e)); assert_eq("ok", "states"); return }
  }
  @engine.gen_state_zero(states)
  let lw : Array[@engine.LayerWeightsDev] = []
  for i in 0..<@engine.arch_layer_count(a) {
    match @engine.layer_weights_build(res, a, i) {
      Some(w) => lw.push(w)
      None => { println("L30 S2 FAIL: layer weights " + i.to_string()); assert_eq("ok", "layer weights"); return }
    }
  }
  let sc = match @engine.gen_scratch_alloc(lw.length(), dim, q_dim, kv_dim, conv_dim,
                                           inner, 16, 16, ss, seq_cap, n_heads,
                                           vocab, seq_cap) {
    Ok(x) => x; Err(e) => { println("L30 S2 scratch: " + @engine.transport_error_string(e)); assert_eq("ok", "scratch"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  match @engine.upload_rope_tables(sc.layer.attn, 10000000.0, 32, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope tables"); return }
  }
  let lmw = match @engine.lmhead_from_resident(res) {
    Some(x) => x; None => { println("L30 S2 FAIL: lmhead"); assert_eq("ok", "lmhead"); return }
  }
  // prefill [1,2,3] manually; ring_pos/pos track the session control state
  let prompt : Array[Int] = [1, 2, 3]
  for i in 0..<3 {
    match @engine.embed_dev(kn.layer, lmw.token_embd, sc.layer.embed_out, prompt[i], dim) {
      Ok(_) => ()
      Err(_) => { println("L30 S2 FAIL: embed prompt"); assert_eq("ok", "embed"); return }
    }
    match @engine.layer_exec_dev(kn.layer, lw, states, sc.layer, sc.layer.embed_out,
                                 sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                                 head_dim, eps, stream) {
      Ok(_) => ()
      Err(_) => { println("L30 S2 FAIL: prefill layer"); assert_eq("ok", "prefill"); return }
    }
    @engine.gen_advance_pos(sc)
  }
  assert_eq(sc.pos, 3)
  let segs = @engine.device_state_segments(states, sc.layer.ffn.out, dim)
  assert_eq(segs.length(), 43)
  let fp = @engine.snapshot_fingerprint(@engine.QWEN08B_GGUF, "qwen35",
                                        @engine.kv_stride(a), seq_cap,
                                        @engine.arch_layer_count(a))
  let t0 = @ffi.moonku_time_ms()
  match @engine.snapshot_save(path, fp, sc.pos, sc.ring_pos, segs, true) {
    Ok(_) => ()
    Err(e) => { println("L30 S2 save: " + @engine.storage_error_string(e)); assert_eq("ok", "save"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  let hdr = match @engine.snapshot_header(path) {
    Ok(h) => h
    Err(e) => { println("L30 S2 header: " + @engine.storage_error_string(e)); assert_eq("ok", "header"); return }
  }
  assert_eq(hdr.pos, 3)
  assert_eq(hdr.segment_count, 43)
  assert_eq(hdr.names[0], "kv.3")
  assert_eq(hdr.names[42], "hidden")
  let snap_bytes = (hdr.data_start + hdr.payload_blocks) * 4096L
  // original session continues: greedy next 2 tokens, host anchor [15,1]
  let orig : Array[Int] = []
  for step in 0..<2 {
    let tok = match @engine.lmhead_argmax_dev(kn.lmhead, lmw, sc.lmhead,
                                              sc.layer.ffn.out, dim, vocab,
                                              eps, stream) {
      Ok(t) => t
      Err(_) => { println("L30 S2 FAIL: lmhead orig"); assert_eq("ok", "lmhead"); return }
    }
    orig.push(tok)
    if step == 0 {
      match @engine.embed_dev(kn.layer, lmw.token_embd, sc.layer.embed_out, tok, dim) {
        Ok(_) => ()
        Err(_) => { assert_eq("ok", "embed orig"); return }
      }
      match @engine.layer_exec_dev(kn.layer, lw, states, sc.layer, sc.layer.embed_out,
                                   sc.pos, sc.ring_pos, dim, ffn, n_heads, n_kv,
                                   head_dim, eps, stream) {
        Ok(_) => ()
        Err(_) => { assert_eq("ok", "decode orig"); return }
      }
      @engine.gen_advance_pos(sc)
    }
  }
  assert_eq(orig.length(), 2)
  assert_eq(orig[0], 15)
  assert_eq(orig[1], 1)

  // fresh session: new DeviceStates + GenScratch, zeroed, rope tables, restore
  let states2 = match @engine.alloc_device_states(a, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "states2"); return }
  }
  @engine.gen_state_zero(states2)
  let sc2 = match @engine.gen_scratch_alloc(lw.length(), dim, q_dim, kv_dim, conv_dim,
                                            inner, 16, 16, ss, seq_cap, n_heads,
                                            vocab, seq_cap) {
    Ok(x) => x; Err(_) => { assert_eq("ok", "scratch2"); return }
  }
  match @engine.upload_rope_tables(sc2.layer.attn, 10000000.0, 32, stream) {
    Ok(_) => ()
    Err(_) => { assert_eq("ok", "rope2"); return }
  }
  let segs2 = @engine.device_state_segments(states2, sc2.layer.ffn.out, dim)
  let out_pos = FixedArray::make(1, 0)
  let ring2 = Array::make(sc2.ring_pos.length(), 0)
  // wrong fingerprint is rejected before any restore write
  let bad = @engine.snapshot_restore(path, fp ^ 7L, segs2, out_pos, ring2, stream)
  assert_eq(bad is Err(_), true)
  assert_eq(out_pos[0], 0)
  let t2 = @ffi.moonku_time_ms()
  match @engine.snapshot_restore(path, fp, segs2, out_pos, ring2, stream) {
    Ok(_) => ()
    Err(e) => { println("L30 S2 restore: " + @engine.storage_error_string(e)); assert_eq("ok", "restore"); return }
  }
  let t3 = @ffi.moonku_time_ms()
  assert_eq(out_pos[0], 3)
  @engine.gen_set_pos(sc2, out_pos[0])
  @engine.gen_set_ring_pos(sc2, ring2)
  // restored session continues with the same greedy steps
  let got : Array[Int] = []
  for step in 0..<2 {
    let tok = match @engine.lmhead_argmax_dev(kn.lmhead, lmw, sc2.lmhead,
                                              sc2.layer.ffn.out, dim, vocab,
                                              eps, stream) {
      Ok(t) => t
      Err(_) => { println("L30 S2 FAIL: lmhead restored"); assert_eq("ok", "lmhead"); return }
    }
    got.push(tok)
    if step == 0 {
      match @engine.embed_dev(kn.layer, lmw.token_embd, sc2.layer.embed_out, tok, dim) {
        Ok(_) => ()
        Err(_) => { assert_eq("ok", "embed got"); return }
      }
      match @engine.layer_exec_dev(kn.layer, lw, states2, sc2.layer, sc2.layer.embed_out,
                                   sc2.pos, sc2.ring_pos, dim, ffn, n_heads, n_kv,
                                   head_dim, eps, stream) {
        Ok(_) => ()
        Err(_) => { assert_eq("ok", "decode got"); return }
      }
      @engine.gen_advance_pos(sc2)
    }
  }
  println("L30 S2: orig=" + orig[0].to_string() + "," + orig[1].to_string() +
          " restored=" + got[0].to_string() + "," + got[1].to_string() +
          " segments=" + hdr.segment_count.to_string() +
          " snap_bytes=" + snap_bytes.to_string() +
          " save_ms=" + (t1 - t0).to_string() +
          " restore_ms=" + (t3 - t2).to_string())
  assert_eq(got[0], orig[0])
  assert_eq(got[1], orig[1])
  @engine.gen_scratch_free(sc)
  @engine.gen_scratch_free(sc2)
  @engine.free_device_states(states)
  @engine.free_device_states(states2)
  @engine.free_resident(res)
  ignore(@engine.stream_destroy(stream))
  match @engine.snapshot_delete(path) {
    Ok(_) => ()
    Err(e) => { println("L30 S2 delete: " + @engine.storage_error_string(e)); assert_eq("ok", "delete") }
  }
}

test "L31 H3: hy_v3 snapshot restore resumes greedy sampling bit-exactly" {
  if !hy_gguf_present() {
    println("L31 H3 SKIP: hy-mt3 gguf absent")
    assert_eq(true, true)
    return
  }
  match @engine.transport_init() {
    Err(e) => {
      println("L31 H3 SKIP: no GPU driver: " + @engine.transport_error_string(e))
      assert_eq(true, true)
      return
    }
    Ok(_) => ()
  }
  let path = HY_MT3_GGUF
  let m = match @engine.read_gguf_meta(path, 64 * 1024 * 1024) {
    Some(x) => x; None => { assert_eq("ok", "gguf"); return }
  }
  let st = FixedArray::make(1, 0UL)
  guard @engine.stream_create(st) is Ok(stream) else { assert_eq("ok", "stream"); return }
  let kv_cap = 8
  let fp = @engine.snapshot_fingerprint(path, "hy_v3", 4 * 128, kv_cap, 48)
  let snap_path = "_l31_hy_snap.bin"
  // original hy context: prefill prompt [9419, 2000] at pos 0,1
  let f = match @engine.hy_forward_build(m, path, 48, kv_cap, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("L31 H3 build1: " + @engine.transport_error_string(e)); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "build1"); return }
  }
  match @engine.hy_forward_step_dev(f, 9419, 0, stream) {
    Ok(_) => ()
    Err(_) => { @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "prefill0"); return }
  }
  match @engine.hy_forward_step_dev(f, 2000, 1, stream) {
    Ok(_) => ()
    Err(_) => { @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "prefill1"); return }
  }
  let segs = @engine.hy_state_segments_current(f)
  assert_eq(segs.length(), 97)
  let t0 = @ffi.moonku_time_ms()
  match @engine.snapshot_save(snap_path, fp, 2, [], segs, true) {
    Ok(_) => ()
    Err(e) => { println("L31 H3 save: " + @engine.storage_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "save"); return }
  }
  let t1 = @ffi.moonku_time_ms()
  let hdr = match @engine.snapshot_header(snap_path) {
    Ok(h) => h
    Err(e) => { println("L31 H3 header: " + @engine.storage_error_string(e)); @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "header"); return }
  }
  assert_eq(hdr.pos, 2)
  assert_eq(hdr.segment_count, 97)
  assert_eq(hdr.names[0], "kvk.0")
  assert_eq(hdr.names[1], "kvv.0")
  assert_eq(hdr.names[96], "hidden")
  assert_eq(hdr.sizes[0], 16384L)
  assert_eq(hdr.sizes[96], 8192L)
  let snap_bytes = (hdr.data_start + hdr.payload_blocks) * 4096L
  // original session continues: sample token 0, feed at pos 2, sample token 1
  let orig0 = match @engine.hy_sample_dev(f, stream) {
    Ok(x) => x
    Err(_) => { @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "sample0"); return }
  }
  match @engine.hy_forward_step_dev(f, orig0, 2, stream) {
    Ok(_) => ()
    Err(_) => { @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "step2"); return }
  }
  let orig1 = match @engine.hy_sample_dev(f, stream) {
    Ok(x) => x
    Err(_) => { @engine.hy_forward_free(f); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "sample1"); return }
  }
  println("L31 H3 orig: tokens=" + orig0.to_string() + "," + orig1.to_string())
  assert_eq(orig0, 120029)
  assert_eq(orig1, 120030)
  @engine.hy_forward_free(f)
  // fresh context (not concurrent with the old one: 8 GB card)
  let f2 = match @engine.hy_forward_build(m, path, 48, kv_cap, 512 * 1024 * 1024, stream) {
    Ok(x) => x
    Err(e) => { println("L31 H3 build2: " + @engine.transport_error_string(e)); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "build2"); return }
  }
  let segs2 = @engine.hy_state_segments_current(f2)
  let out_pos = FixedArray::make(1, 0)
  let out_ring : Array[Int] = []
  let bad = @engine.snapshot_restore(snap_path, fp ^ 9L, segs2, out_pos, out_ring, stream)
  assert_eq(bad is Err(_), true)
  assert_eq(out_pos[0], 0)
  let hz = @engine.hy_read_hidden(f2, stream)
  assert_eq(hz[0], 0.0)
  let t2 = @ffi.moonku_time_ms()
  match @engine.snapshot_restore(snap_path, fp, segs2, out_pos, out_ring, stream) {
    Ok(_) => ()
    Err(e) => { println("L31 H3 restore: " + @engine.storage_error_string(e)); @engine.hy_forward_free(f2); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "restore"); return }
  }
  let t3 = @ffi.moonku_time_ms()
  assert_eq(out_pos[0], 2)
  let got0 = match @engine.hy_sample_dev(f2, stream) {
    Ok(x) => x
    Err(_) => { @engine.hy_forward_free(f2); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "sample0b"); return }
  }
  match @engine.hy_forward_step_dev(f2, got0, out_pos[0], stream) {
    Ok(_) => ()
    Err(_) => { @engine.hy_forward_free(f2); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "step2b"); return }
  }
  let got1 = match @engine.hy_sample_dev(f2, stream) {
    Ok(x) => x
    Err(_) => { @engine.hy_forward_free(f2); ignore(@engine.stream_destroy(stream)); assert_eq("ok", "sample1b"); return }
  }
  println("L31 H3: orig=" + orig0.to_string() + "," + orig1.to_string() +
          " restored=" + got0.to_string() + "," + got1.to_string() +
          " segments=" + hdr.segment_count.to_string() +
          " snap_bytes=" + snap_bytes.to_string() +
          " save_ms=" + (t1 - t0).to_string() +
          " restore_ms=" + (t3 - t2).to_string())
  assert_eq(got0, orig0)
  assert_eq(got1, orig1)
  @engine.hy_forward_free(f2)
  ignore(@engine.stream_destroy(stream))
  match @engine.snapshot_delete(snap_path) {
    Ok(_) => ()
    Err(e) => { println("L31 H3 delete: " + @engine.storage_error_string(e)); assert_eq("ok", "delete") }
  }
}
