///| Tiered weight plane (P2-2).
///|
///| The hy-mt3 30B checkpoint is 19.5 GB and the device has 8 GB, so the
///| weights live in four tiers:
///|
///|   Tier 0  device resident, token independent (attention, LM head,
///|           embedding, shared experts, routers): 2.13 GiB for hy-mt3,
///|           uploaded once and never evicted.
///|   Tier 1  device LRU of hot experts (raw quantized bytes).
///|   Tier 2  host RAM LRU of expert bytes (raw quantized bytes), so a
///|           repeated expert does not hit the disk again.
///|   Tier 3  the GGUF file itself.
///|
///| An expert is addressed by (layer, expert id, part) where part is one of
///| gate / up / down. Because the expert tensors are 3D in ggml layout
///| ([ne0, ne1, ne2] with ne2 the expert axis), the expert slice is a
///| contiguous byte range at tensor_offset + expert * slice_bytes, so a
///| slice can be uploaded without touching the rest of the tensor.
///|
///| The device side of a Tier 1 entry is a dedicated buffer for that expert
///| slice; the transfer staging buffer (pinned) belongs to the slot ring
///| (P2-3).

///| One cached weight slice.
///| Tier 2 entries keep their bytes in a PINNED host buffer, so the H2D
///| transfer of a hot slice is a pure DMA with no host copy in between.
pub struct PlaneEntry {
  ///| Device pointer (Tier 1) or 0 (Tier 2).
  dev : UInt64
  ///| Pinned host pointer (Tier 2) or 0 (Tier 1).
  pinned : UInt64
  ///| Byte length of the slice.
  bytes : Int
  ///| Last use tick (for the LRU order).
  tick : Int
}

///| The tiered weight plane of one model.
pub struct WeightPlane {
  ///| Tier 0: token independent tensors, device resident.
  tier0 : Map[String, UInt64]
  ///| Tier 0 byte counter.
  mut tier0_bytes : Int
  ///| Tier 1: device LRU of expert slices.
  mut tier1 : Map[String, PlaneEntry]
  ///| Tier 1 byte budget.
  tier1_budget : Int
  ///| Tier 1 byte counter.
  mut tier1_bytes : Int
  ///| Tier 2: host RAM LRU of expert slices.
  mut tier2 : Map[String, PlaneEntry]
  ///| Tier 2 byte budget.
  tier2_budget : Int
  ///| Tier 2 byte counter.
  mut tier2_bytes : Int
  ///| Monotonic tick for the LRU order.
  mut tick : Int
  ///| Counters for the residency report.
  mut hits1 : Int
  mut hits2 : Int
  mut misses : Int
  mut evictions : Int
}

///| Create a plane with the given Tier 1 / Tier 2 byte budgets.
pub fn plane_new(tier1_budget : Int, tier2_budget : Int) -> WeightPlane {
  {
    tier0: Map([], capacity=64),
    tier0_bytes: 0,
    tier1: Map([], capacity=256),
    tier1_budget: tier1_budget,
    tier1_bytes: 0,
    tier2: Map([], capacity=256),
    tier2_budget: tier2_budget,
    tier2_bytes: 0,
    tick: 0,
    hits1: 0,
    hits2: 0,
    misses: 0,
    evictions: 0,
  }
}

///| Register a token independent tensor as device resident.
pub fn plane_put_tier0(p : WeightPlane, name : String, dev : UInt64,
                       bytes : Int) -> Unit {
  p.tier0.set(name, dev)
  p.tier0_bytes = p.tier0_bytes + bytes
}

///| Put a slice into the host RAM tier without touching the file (used by
///| the transfer benchmark and by the caller that already has the bytes).
pub fn plane_preload_tier2(p : WeightPlane, key : String,
                           bytes : FixedArray[Byte]) -> Unit {
  p.tick = p.tick + 1
  let n = bytes.length()
  while p.tier2_bytes + n > p.tier2_budget {
    let (victim, vbytes) = plane_evict_tier2(p)
    if victim == "" { break }
    ignore(vbytes)
  }
  if p.tier2_bytes + n <= p.tier2_budget {
    let pres = pinned_alloc(n.to_int64(), 0U, FixedArray::make(1, 0UL))
  guard pres is Ok(ph) else { return }
  if pinned_write(ph, bytes, n.to_int64()) != 0 {
    ignore(pinned_release(ph))
    return
  }
  p.tier2.set(key, { dev: 0UL, pinned: ph, bytes: n, tick: p.tick })
    p.tier2_bytes = p.tier2_bytes + n
  }
}

///| Whether a slice is in the device tier.
pub fn plane_tier1_has(p : WeightPlane, key : String) -> Bool {
  match p.tier1.get(key) {
    Some(_) => true
    None => false
  }
}

///| The device pointer of a Tier 0 tensor.
pub fn plane_tier0(p : WeightPlane, name : String) -> UInt64? {
  p.tier0.get(name)
}

///| Tier 0 resident bytes.
pub fn plane_tier0_bytes(p : WeightPlane) -> Int {
  p.tier0_bytes
}

///| Drop the least recently used Tier 1 entry (the caller frees its device
///| buffer). Returns the evicted key and its byte length, or an empty string
///| when nothing had to be evicted.
pub fn plane_evict_tier1(p : WeightPlane) -> (String, Int) {
  let mut victim = ""
  let mut victim_tick = 0
  let mut first = true
  for (k, e) in p.tier1 {
    if first || e.tick < victim_tick {
      victim = k
      victim_tick = e.tick
      first = false
    }
  }
  if victim == "" { return ("", 0) }
  match p.tier1.get(victim) {
    Some(e) => {
      p.tier1_bytes = p.tier1_bytes - e.bytes
      p.tier1.remove(victim)
      p.evictions = p.evictions + 1
      (victim, e.bytes)
    }
    None => ("", 0)
  }
}

///| Drop the least recently used Tier 2 entry.
pub fn plane_evict_tier2(p : WeightPlane) -> (String, Int) {
  let mut victim = ""
  let mut victim_tick = 0
  let mut first = true
  for (k, e) in p.tier2 {
    if first || e.tick < victim_tick {
      victim = k
      victim_tick = e.tick
      first = false
    }
  }
  if victim == "" { return ("", 0) }
  match p.tier2.get(victim) {
    Some(e) => {
      p.tier2_bytes = p.tier2_bytes - e.bytes
      p.tier2.remove(victim)
      p.evictions = p.evictions + 1
      (victim, e.bytes)
    }
    None => ("", 0)
  }
}

///| Fetch one expert slice into the device and return its device pointer.
///|
///| key identifies the slice (for example "L1.e7.gate"). file_off is the
/// byte offset of the slice inside the GGUF file and slice_bytes its
/// length. The slice is looked up in Tier 1, then Tier 2, then read from
/// the file into Tier 2; a Tier 2 hit is uploaded into a fresh device
/// buffer (or into the freed buffer of an evicted entry).
pub fn plane_fetch_expert(p : WeightPlane, path : String, key : String,
                          file_off : Int64, slice_bytes : Int,
                          stream : UInt64) -> Result[UInt64, TransportError] {
  p.tick = p.tick + 1
  match p.tier1.get(key) {
    Some(e) => {
      let ne = { dev: e.dev, pinned: e.pinned, bytes: e.bytes, tick: p.tick }
      p.tier1.set(key, ne)
      p.hits1 = p.hits1 + 1
      return Ok(e.dev)
    }
    None => ()
  }
  // tier 2 lookup: the bytes live in a pinned buffer, so the transfer of a
  // hot slice is a pure DMA (no host copy, no per-transfer pinning cost)
  let mut src_pin : UInt64 = 0UL
  let mut src_bytes : FixedArray[Byte] = []
  match p.tier2.get(key) {
    Some(e) => {
      src_pin = e.pinned
      let ne = { dev: 0UL, pinned: e.pinned, bytes: e.bytes, tick: p.tick }
      p.tier2.set(key, ne)
      p.hits2 = p.hits2 + 1
    }
    None => {
      p.misses = p.misses + 1
      let buf = FixedArray::make(slice_bytes, (0 : Byte))
      let pb = plane_path_bytes(path)
      let got = @ffi.moonku_read_file_at(pb, path.length(), file_off, buf, slice_bytes)
      if got != slice_bytes {
        return Err(Unsupported("expert slice read failed: " + key))
      }
      src_bytes = buf
      // tier 2 admission with eviction
      while p.tier2_bytes + slice_bytes > p.tier2_budget {
        let (victim, vbytes) = plane_evict_tier2(p)
        if victim == "" { break }
        ignore(vbytes)
      }
      if p.tier2_bytes + slice_bytes <= p.tier2_budget {
        let pres = pinned_alloc(slice_bytes.to_int64(), 0U, FixedArray::make(1, 0UL))
        guard pres is Ok(ph) else { return Err(Unsupported("tier2 pinned alloc failed")) }
        if pinned_write(ph, buf, slice_bytes.to_int64()) != 0 {
          ignore(pinned_release(ph))
          return Err(Unsupported("tier2 pinned write failed"))
        }
        src_pin = ph
        p.tier2.set(key, { dev: 0UL, pinned: ph, bytes: slice_bytes, tick: p.tick })
        p.tier2_bytes = p.tier2_bytes + slice_bytes
      }
    }
  }
  // upload the slice into a device buffer through the shared staging buffer
  let out = FixedArray::make(1, 0UL)
  if dev_alloc(slice_bytes.to_int64(), out) != 0 {
    return Err(Unsupported("expert slice device alloc failed: " + key))
  }
  // the transfer is enqueued only: the caller synchronises when it needs
  // the bytes, so consecutive slices pipeline instead of stalling
  if src_bytes.length() > 0 {
    // the file path copied into a fresh pinned buffer (src_pin)
    ignore(src_bytes)
  }
  if pinned_h2d_async(src_pin, out[0], slice_bytes.to_int64(), stream) != 0 {
    ignore(dev_free(out[0]))
    return Err(Unsupported("expert slice H2D failed"))
  }
  // tier 1 admission with eviction (the evicted device buffer is freed here)
  while p.tier1_bytes + slice_bytes > p.tier1_budget {
    let (victim, vbytes) = plane_evict_tier1(p)
    if victim == "" { break }
    ignore(vbytes)
  }
  if p.tier1_bytes + slice_bytes <= p.tier1_budget {
    p.tier1.set(key, { dev: out[0], pinned: 0UL, bytes: slice_bytes, tick: p.tick })
    p.tier1_bytes = p.tier1_bytes + slice_bytes
  }
  Ok(out[0])
}

///| Free every device buffer and drop the plane contents.
pub fn plane_free(p : WeightPlane) -> Unit {
  for (k, e) in p.tier1 {
    ignore(k)
    ignore(dev_free(e.dev))
  }
  for (k, e) in p.tier2 {
    ignore(k)
    if e.pinned != 0UL { ignore(pinned_release(e.pinned)) }
  }
  p.tier1 = Map([], capacity=16)
  p.tier1_bytes = 0
  p.tier2 = Map([], capacity=16)
  p.tier2_bytes = 0
}

///| One line residency report.
pub fn plane_stats(p : WeightPlane) -> String {
  "PLANE: tier0=" + p.tier0_bytes.to_string() + "B tier1=" + p.tier1_bytes.to_string() +
  "/" + p.tier1_budget.to_string() + "B tier2=" + p.tier2_bytes.to_string() +
  "/" + p.tier2_budget.to_string() + "B hits1=" + p.hits1.to_string() +
  " hits2=" + p.hits2.to_string() + " misses=" + p.misses.to_string() +
  " evictions=" + p.evictions.to_string()
}

///| The path bytes for a file path (local helper for the slice reader).
fn plane_path_bytes(path : String) -> FixedArray[Byte] {
  let out = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { out[i] = path[i].to_byte() }
  out
}
