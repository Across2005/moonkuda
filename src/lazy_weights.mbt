///| Lazy MKW1 v2 snapshot loader: reads a small .idx sidecar and fetches
///| tensor f32 payloads on demand with 64-bit file offsets. Avoids loading
///| multi-GB snapshots into memory (MoonBit native Int is 32-bit).

pub struct LazyTensor {
  name : String
  dims : Array[Int]
  data_off : Int64
  n_elems : Int
  gg_type : Int  // GGUF tensor type; 0 for MKW1 snapshots (already f32)
}

pub struct LazySnapshot {
  path : String
  source_path : String
  model_key : String
  dim : Int
  ffn : Int
  head_dim : Int
  n_heads : Int
  n_kv : Int
  eps : Float
  layers : Int
  ssm_state : Int
  ssm_group : Int
  ssm_dt_rank : Int
  ssm_inner : Int
  ssm_conv : Int
  expert_count : Int
  expert_used : Int
  ffn_exp : Int
  is_moe : Bool
  version : Int
  tensors : Array[LazyTensor]
  is_direct : Bool  // true = read+dequant directly from GGUF, false = MKW1 f32 snapshot
  vocab : Int       // token_embd vocab size (0 for snapshots)
  arch : String     // GGUF architecture name ("" for old snapshots)
  moe_ext : Array[Int]  // [ffn_shexp, weights_norm, gating, scale_bits] (v2 GIDX)
  // v3 GIDX extras (zero/empty for v1/v2 files and MKW1 snapshots)
  rope_sections : Array[Int]  // sectioned RoPE widths, e.g. [11,11,10,0] (qwen4exp)
  rope_dim_count : Int        // rotary dims covered by rope_sections*2
  rope_freq_base : Float      // RoPE theta base from GGUF metadata
  indexer_heads : Int         // attention.indexer.head_count (0 = no indexer)
  ple_dim : Int               // per-layer input embedding width (0 = no PLE)
  ple_vocab : Array[Int]      // ple.head_vocab_sizes per head
  ffn_arr : Array[Int]        // per-layer expert ffn; empty = scalar ffn_exp
  // P2-04a: hyper connection + PLE n-gram block (v3 tail; zero defaults elsewhere)
  hc_count : Int              // hyper_connection.count (0 = no wide residual)
  hc_low_rank : Int           // hyper_connection.low_rank (mixer intermediate)
  ple_ngram : Int             // ple.ngram_size
  ple_heads_per_ngram : Int   // ple.heads_per_ngram
  ple_conv_kernel : Int       // ple.conv_kernel
  ple_layer : Int             // PLE layer index (-1 = none)
  ple_eos : Int               // ple.eos_token_id (n-gram window reset)
  ple_image : Int             // ple.image_token_id (embd-batch stand-in)
  ple_offsets : Array[Int]    // ple.head_offsets per head
  ple_mult : Array[Int64]     // ple.layer_multipliers (u64 hash multipliers)
}

fn lw_path_bytes(path : String) -> FixedArray[Byte] {
  let b = FixedArray::make(path.length() + 1, b'\x00')
  for i in 0..<path.length() { b[i] = (path[i].to_uint() & 0xFF).to_byte() }
  b
}

fn lw_rd_u32(b : FixedArray[Byte], p : Int) -> Int {
  b[p].to_int() | (b[p + 1].to_int() << 8) |
  (b[p + 2].to_int() << 16) | (b[p + 3].to_int() << 24)
}

fn lw_rd_u64(b : FixedArray[Byte], p : Int) -> Int64 {
  let mut v : Int64 = 0L
  for i in 0..<8 {
    v = v | (b[p + i].to_int().to_int64() << (i * 8))
  }
  v
}

fn lw_ascii(b : FixedArray[Byte], p : Int, n : Int) -> String {
  let mut s = ""
  for i in 0..<n { s = s + (b[p + i].to_int()).unsafe_to_char().to_string() }
  s
}

///| Read an entire small file into memory.
fn lw_read_all(path : String, cap : Int) -> (FixedArray[Byte], Int)? {
  let p = lw_path_bytes(path)
  let sz = @ffi.moonku_file_size(p, path.length())
  if sz <= 0 || sz > cap.to_int64() { return None }
  let buf = FixedArray::make(sz.to_int(), b'\x00')
  if @ffi.moonku_read_file(p, path.length(), buf, sz.to_int()) != sz.to_int() { return None }
  Some((buf, sz.to_int()))
}

///| Load lazy snapshot: parse main header + .idx sidecar (small), no payload.
pub fn load_lazy(snap_path : String) -> LazySnapshot? {
  let main_opt = lw_read_all_header(snap_path)
  guard main_opt is Some((mb, mlen)) else { return None }
  let idx_path = snap_path + ".idx"
  let idx_opt = lw_read_all(idx_path, 8 * 1024 * 1024)
  guard idx_opt is Some((ib, ilen)) else { return None }

  // main header: magic(4) ver(4) klen(4) key dims(20) eps(4) ssm(24)
  //   v3 adds moe(16), then nt(4)
  if mlen < 12 { return None }
  let version = lw_rd_u32(mb, 4)
  let klen = lw_rd_u32(mb, 8)
  let hdr_need = 12 + klen + 48 + (if version >= 3 { 16 } else { 0 })
  if klen <= 0 || klen > 1024 || hdr_need > mlen { return None }
  let key = lw_ascii(mb, 12, klen)
  let hp = 12 + klen
  let dim = lw_rd_u32(mb, hp)
  let ffn = lw_rd_u32(mb, hp + 4)
  let head_dim = lw_rd_u32(mb, hp + 8)
  let n_heads = lw_rd_u32(mb, hp + 12)
  let n_kv = lw_rd_u32(mb, hp + 16)
  let eps = Float::reinterpret_from_uint(lw_rd_u32(mb, hp + 20).reinterpret_as_uint())
  let sp = hp + 24
  let layers = lw_rd_u32(mb, sp)
  let ssm_state = lw_rd_u32(mb, sp + 4)
  let ssm_group = lw_rd_u32(mb, sp + 8)
  let ssm_dt_rank = lw_rd_u32(mb, sp + 12)
  let ssm_inner = lw_rd_u32(mb, sp + 16)
  let ssm_conv = lw_rd_u32(mb, sp + 20)
  let mp = sp + 24
  let mut expert_count = 0
  let mut expert_used = 0
  let mut ffn_exp = 0
  let mut is_moe = false
  if version >= 3 {
    expert_count = lw_rd_u32(mb, mp)
    expert_used = lw_rd_u32(mb, mp + 4)
    ffn_exp = lw_rd_u32(mb, mp + 8)
    is_moe = lw_rd_u32(mb, mp + 12) != 0
  }

  // idx: per tensor name, dims, data_off(u64), n(u64)
  let mut pos = 0
  let tensors : Array[LazyTensor] = []
  while pos < ilen {
    if pos + 4 > ilen { return None }
    let nl = lw_rd_u32(ib, pos)
    pos = pos + 4
    if nl <= 0 || nl > 1024 || pos + nl > ilen { return None }
    let name = lw_ascii(ib, pos, nl)
    pos = pos + nl
    if pos + 4 > ilen { return None }
    let nd = lw_rd_u32(ib, pos)
    pos = pos + 4
    if nd < 0 || nd > 4 || pos + nd * 8 + 16 > ilen { return None }
    let dims : Array[Int] = []
    for _ in 0..<nd {
      dims.push(lw_rd_u64(ib, pos).to_int())
      pos = pos + 8
    }
    let off = lw_rd_u64(ib, pos)
    pos = pos + 8
    let n = lw_rd_u64(ib, pos).to_int()
    pos = pos + 8
    if off < 0L || n < 0 || n > 1073741824 { return None }
    tensors.push({ name, dims, data_off: off, n_elems: n, gg_type: 0 })
  }
  Some({
    path: snap_path, source_path: snap_path,
    model_key: key, dim, ffn, head_dim, n_heads, n_kv, eps,
    layers, ssm_state, ssm_group, ssm_dt_rank, ssm_inner, ssm_conv,
    expert_count, expert_used, ffn_exp, is_moe, version,
    tensors, is_direct: false, vocab: 0, arch: "", moe_ext: [],
    rope_sections: [], rope_dim_count: 0, rope_freq_base: 0.0,
    indexer_heads: 0, ple_dim: 0, ple_vocab: [], ffn_arr: [],
    hc_count: 0, hc_low_rank: 0, ple_ngram: 0, ple_heads_per_ngram: 0,
    ple_conv_kernel: 0, ple_layer: -1, ple_eos: 0, ple_image: 0,
    ple_offsets: [], ple_mult: [],
  })
}

///| Read just the main header prefix (first 4KB) of a v2 snapshot.
fn lw_read_all_header(path : String) -> (FixedArray[Byte], Int)? {
  let p = lw_path_bytes(path)
  let buf = FixedArray::make(4096, b'\x00')
  let got = @ffi.moonku_read_file(p, path.length(), buf, 4096)
  if got < 64 { return None }
  Some((buf, got))
}

///| Fetch one tensor's f32 payload on demand.
pub fn lazy_tensor(snap : LazySnapshot, name : String) -> FixedArray[Float]? {
  for t in snap.tensors {
    if t.name == name {
      if t.n_elems < 0 || t.n_elems > 1073741824 ||
        (t.n_elems > 0 && t.data_off < 0L) {
        return None
      }
      let buf = FixedArray::make(t.n_elems, (0.0 : Float))
      let p = lw_path_bytes(snap.path)
      let got = if snap.is_direct {
        @ffi.moonku_gguf_dequant(p, snap.path.length(), t.data_off, t.gg_type, buf, t.n_elems)
      } else {
        @ffi.moonku_read_f32_at(p, snap.path.length(), t.data_off, buf, t.n_elems)
      }
      if got != t.n_elems { return None }
      return Some(buf)
    }
  }
  None
}

///| Dequantize one expert slice of a 3D GGUF tensor [ne0, ne1, E] on demand.
///| Only ne0*ne1 floats are materialized instead of the whole E-slice tensor.
pub fn lazy_expert_slice(snap : LazySnapshot, name : String, expert : Int) -> FixedArray[Float]? {
  for t in snap.tensors {
    if t.name == name && t.dims.length() >= 3 {
      let ne0 = t.dims[0]
      let ne1 = t.dims[1]
      let n = ne0 * ne1
      let buf = FixedArray::make(n, (0.0 : Float))
      let p = lw_path_bytes(snap.path)
      let got = @ffi.moonku_gguf_dequant_expert(p, snap.path.length(), t.data_off,
                                                t.gg_type, ne0, ne1, expert, buf, n)
      if got != n { return None }
      return Some(buf)
    }
  }
  None
}

///| Get dimensions of a tensor by name (metadata only, no payload read).
pub fn lazy_dims(snap : LazySnapshot, name : String) -> Array[Int]? {
  for t in snap.tensors {
    if t.name == name { return Some(t.dims) }
  }
  None
}

///| Get the file data offset of a tensor by name.
pub fn lazy_data_off(snap : LazySnapshot, name : String) -> Int64? {
  for t in snap.tensors {
    if t.name == name { return Some(t.data_off) }
  }
  None
}

///| Load a GIDX direct index: points at a GGUF file and dequantizes tensors on
///| demand. Format mirrors MKW1 v3 header but stores absolute GGUF byte
///| offsets and ggml tensor types instead of f32 payloads.
pub fn load_gguf_direct(gidx_path : String) -> LazySnapshot? {
  let pp = lw_path_bytes(gidx_path)
  let hdr = FixedArray::make(64, b'\x00')
  let hn = @ffi.moonku_read_file(pp, gidx_path.length(), hdr, 64)
  if hn < 64 { return None }
  // magic GIDX at 0, version at 4, path_len at 8
  if hdr[0] != b'G' || hdr[1] != b'I' || hdr[2] != b'D' || hdr[3] != b'X' { return None }
  let version = lw_rd_u32(hdr, 4)
  if version < 1 || version > 3 { return None }
  let plen = lw_rd_u32(hdr, 8)
  if plen <= 0 || plen > 4096 { return None }
  let pb = FixedArray::make(plen + 512, b'\x00')
  if @ffi.moonku_read_file(pp, gidx_path.length(), pb, plen + 512) < plen + 512 { return None }
  // GGUF path starts at offset 12
  let mut gguf = ""
  for i in 0..<plen {
    let b = pb[12 + i].to_int()
    if b == 0 { continue }
    gguf = gguf + (b).unsafe_to_char().to_string()
  }
  let hp = 12 + plen
  let dim = lw_rd_u32(pb, hp)
  let ffn = lw_rd_u32(pb, hp + 4)
  let head_dim = lw_rd_u32(pb, hp + 8)
  let n_heads = lw_rd_u32(pb, hp + 12)
  let n_kv = lw_rd_u32(pb, hp + 16)
  let eps = Float::reinterpret_from_uint(lw_rd_u32(pb, hp + 20).reinterpret_as_uint())
  let layers = lw_rd_u32(pb, hp + 24)
  let expert_count = lw_rd_u32(pb, hp + 28)
  let expert_used = lw_rd_u32(pb, hp + 32)
  let ffn_exp = lw_rd_u32(pb, hp + 36)
  let vocab = lw_rd_u32(pb, hp + 40)
  let is_moe = lw_rd_u32(pb, hp + 44) != 0
  let mut arch = ""
  let moe_ext : Array[Int] = []
  let mut nt = 0
  let mut body_off = 0
  let mut v_ssm_conv = 0
  let mut v_ssm_state = 0
  let mut v_ssm_group = 0
  let mut v_ssm_dt_rank = 0
  let mut v_ssm_inner = 0
  let rope_sections : Array[Int] = []
  let mut rope_dim_count = 0
  let mut rope_freq_base : Float = 0.0
  let mut indexer_heads = 0
  let mut ple_dim = 0
  let ple_vocab : Array[Int] = []
  let ffn_arr : Array[Int] = []
  let mut hc_count = 0
  let mut hc_low_rank = 0
  let mut ple_ngram = 0
  let mut ple_heads_per_ngram = 0
  let mut ple_conv_kernel = 0
  let mut ple_layer = -1
  let mut ple_eos = 0
  let mut ple_image = 0
  let ple_offsets : Array[Int] = []
  let ple_mult : Array[Int64] = []
  if version >= 2 {
    // v2 extension: arch_len(u32)@hp+48, arch bytes@hp+52,
    // then 4 u32 (shexp/norm/gating/scale_bits) + nt(u32)
    let alen = lw_rd_u32(pb, hp + 48)
    if alen < 0 || alen > 64 { return None }
    if alen > 0 {
      let mut a = ""
      for i in 0..<alen { a = a + (pb[hp + 52 + i].to_int()).unsafe_to_char().to_string() }
      arch = a
    }
    let ep = hp + 52 + alen
    moe_ext.push(lw_rd_u32(pb, ep))
    moe_ext.push(lw_rd_u32(pb, ep + 4))
    moe_ext.push(lw_rd_u32(pb, ep + 8))
    moe_ext.push(lw_rd_u32(pb, ep + 12))
    nt = lw_rd_u32(pb, ep + 16)
    body_off = ep + 20
  } else {
    nt = lw_rd_u32(pb, hp + 48)
    body_off = hp + 52
  }
  if version >= 3 {
    // v3 extension sits between nt and the tensor records; size includes itself.
    let v3 = body_off
    if v3 + 8 > plen + 512 { return None }
    let v3sz = lw_rd_u32(pb, v3)
    if v3sz < 60 || v3sz > 4096 || v3 + v3sz > plen + 512 { return None }
    v_ssm_conv = lw_rd_u32(pb, v3 + 4)
    v_ssm_state = lw_rd_u32(pb, v3 + 8)
    v_ssm_group = lw_rd_u32(pb, v3 + 12)
    v_ssm_dt_rank = lw_rd_u32(pb, v3 + 16)
    v_ssm_inner = lw_rd_u32(pb, v3 + 20)
    for i in 0..<4 { rope_sections.push(lw_rd_u32(pb, v3 + 24 + i * 4)) }
    rope_dim_count = lw_rd_u32(pb, v3 + 40)
    rope_freq_base = Float::reinterpret_from_uint(lw_rd_u32(pb, v3 + 44).reinterpret_as_uint())
    indexer_heads = lw_rd_u32(pb, v3 + 48)
    ple_dim = lw_rd_u32(pb, v3 + 52)
    let np = lw_rd_u32(pb, v3 + 56)
    if np < 0 || np > 256 || 60 + np * 4 + 4 > v3sz { return None }
    for i in 0..<np { ple_vocab.push(lw_rd_u32(pb, v3 + 60 + i * 4)) }
    let off_f = v3 + 60 + np * 4
    let nf = lw_rd_u32(pb, off_f)
    if nf < 0 || nf > 1024 || off_f + 4 + nf * 4 > v3 + v3sz { return None }
    for i in 0..<nf { ffn_arr.push(lw_rd_u32(pb, off_f + 4 + i * 4)) }
    // P2-04a tail: hc + PLE n-gram block; only present when v3sz covers it
    let off_h = off_f + 4 + nf * 4
    if off_h + 36 <= v3 + v3sz {
      hc_count = lw_rd_u32(pb, off_h)
      hc_low_rank = lw_rd_u32(pb, off_h + 4)
      ple_ngram = lw_rd_u32(pb, off_h + 8)
      ple_heads_per_ngram = lw_rd_u32(pb, off_h + 12)
      ple_conv_kernel = lw_rd_u32(pb, off_h + 16)
      ple_layer = lw_rd_u32(pb, off_h + 20)
      ple_eos = lw_rd_u32(pb, off_h + 24)
      ple_image = lw_rd_u32(pb, off_h + 28)
      let no = lw_rd_u32(pb, off_h + 32)
      if no > 0 && no <= 64 && off_h + 36 + no * 4 <= v3 + v3sz {
        for i in 0..<no { ple_offsets.push(lw_rd_u32(pb, off_h + 36 + i * 4)) }
        let om = off_h + 36 + no * 4
        let nm = lw_rd_u32(pb, om)
        if nm > 0 && nm <= 16 && om + 4 + nm * 8 <= v3 + v3sz {
          for i in 0..<nm { ple_mult.push(lw_rd_u64(pb, om + 4 + i * 8)) }
        }
      }
    }
    body_off = body_off + v3sz
  }

  // Read the entire index body onward (bounded: ~4MB).
  let ilen = 4 * 1024 * 1024
  let ib = FixedArray::make(ilen, b'\x00')
  let got = @ffi.moonku_read_file(pp, gidx_path.length(), ib, ilen)
  if got < 64 { return None }
  // skip first body_off bytes already covered by pb? Re-read from body_off via
  // a second buffer read at offset is not exposed; instead index into pb+ib:
  // we re-read the whole file into ib and parse from body_off.
  if @ffi.moonku_read_file(pp, gidx_path.length(), ib, ilen) < body_off { return None }
  // ib[body_off..] holds tensor records
  let tensors : Array[LazyTensor] = []
  let mut pos = body_off
  if nt < 0 || nt > 65536 || body_off < 0 || body_off > ilen { return None }
  for _ in 0..<nt {
    if pos + 4 > ilen { return None }
    let nl = lw_rd_u32(ib, pos)
    pos = pos + 4
    if nl <= 0 || nl > 1024 || pos + nl > ilen { return None }
    let name = lw_ascii(ib, pos, nl)
    pos = pos + nl
    if pos + 4 > ilen { return None }
    let nd = lw_rd_u32(ib, pos)
    pos = pos + 4
    if nd < 0 || nd > 8 { return None }
    let dims : Array[Int] = []
    for _ in 0..<nd {
      if pos + 8 > ilen { return None }
      dims.push(lw_rd_u64(ib, pos).to_int())
      pos = pos + 8
    }
    if pos + 20 > ilen { return None }
    let off = lw_rd_u64(ib, pos)
    pos = pos + 8
    let n = lw_rd_u64(ib, pos).to_int()
    pos = pos + 8
    let gt = lw_rd_u32(ib, pos)
    pos = pos + 4
    if off < 0L || n < 0 || n > 1073741824 { return None }
    tensors.push({ name, dims, data_off: off, n_elems: n, gg_type: gt })
  }
  Some({
    path: gguf, source_path: gidx_path,
    model_key: if arch == "" { "gemma4moe-direct" } else { arch }, dim, ffn, head_dim, n_heads, n_kv, eps,
    layers, ssm_state: v_ssm_state, ssm_group: v_ssm_group, ssm_dt_rank: v_ssm_dt_rank,
    ssm_inner: v_ssm_inner, ssm_conv: v_ssm_conv,
    expert_count, expert_used, ffn_exp, is_moe, version,
    tensors, is_direct: true, vocab, arch, moe_ext,
    rope_sections, rope_dim_count, rope_freq_base, indexer_heads, ple_dim, ple_vocab, ffn_arr,
    hc_count, hc_low_rank, ple_ngram, ple_heads_per_ngram,
    ple_conv_kernel, ple_layer, ple_eos, ple_image, ple_offsets, ple_mult,
  })
}

///| Get tensor metadata (including ggml type + absolute offset) without payload.
pub fn lazy_tensor_meta(snap : LazySnapshot, name : String) -> LazyTensor? {
  for t in snap.tensors {
    if t.name == name { return Some(t) }
  }
  None
}
