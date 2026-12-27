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
  ///| Cache group (paired slices such as L0.e7.gu / L0.e7.down).
  group : String
  ///| Number of times this slice was reused while resident.
  uses : Int
}

///| The tiered weight plane of one model.
pub struct WeightPlane {
  ///| Tier 0: token independent tensors, device resident.
  mut tier0 : Map[String, UInt64]
  ///| Tier 0 byte counter (Int64: residency exceeds 2 GiB).
  mut tier0_bytes : Int64
  ///| Tier 1: device LRU of expert slices.
  mut tier1 : Map[String, PlaneEntry]
  ///| Tier 1 byte budget (mutable: re-sized after Tier 0 residency,
  ///| L27-S0(c) dynamic pool budget).
  mut tier1_budget : Int64
  ///| Tier 1 byte counter.
  mut tier1_bytes : Int64
  ///| Tier 2: host RAM LRU of expert slices.
  mut tier2 : Map[String, PlaneEntry]
  ///| Tier 2 byte budget.
  tier2_budget : Int64
  ///| Tier 2 byte counter.
  mut tier2_bytes : Int64
  ///| Optional slot ring backing Tier 1 (P2-3b): when attached, the device
  ///| side of every Tier 1 entry is a preallocated slot, so the transfer
  ///| window contains no device allocation at all.
  mut ring : SlotRing?
  ///| Monotonic tick for the LRU order.
  mut tick : Int
  ///| Counters for the residency report.
  mut hits1 : Int
  mut hits2 : Int
  mut misses : Int
  mut evictions : Int
  ///| L25-Z: keep-warm protection flag (forward contexts opt in).
  mut warm : Bool
  ///| Group-aware LRU eviction (paired expert slices stay together).
  mut pair_aware : Bool
  ///| Frequency-aware eviction (LFU with LRU tie-break; optional policy).
  mut lfu : Bool
  ///| Lifetime lookup frequency per slice key (diagnostics / LFU policy).
  freq : Map[String, Int]
  ///| Profile counters: bytes requested on Tier1 misses and bytes evicted.
  mut miss_bytes : Int64
  mut evict_bytes : Int64
  ///| L25-Y background reader handle (0 = not attached) and slot records.
  mut reader : Int64
  mut r_slot_off : Array[Int64]
  mut r_slot_len : Array[Int]
  ///| Predicted next-layer slices to preserve across the per-layer reader
  ///| reclaim (matched by (file_off, len) for reader slots in state 2).
  mut keep_off : Array[Int64]
  mut keep_len : Array[Int]
  ///| Hub cargo counter: expert bytes staged through the managed heap.
  mut hub_bytes : Int64
  ///| Replay probes for the Z-6 keep-warm decision.
  hist : Map[String, Bool]
  mut first_miss : Int
  mut replay_miss : Int
}

///| Create a plane with the given Tier 1 / Tier 2 byte budgets.
pub fn plane_new(tier1_budget : Int, tier2_budget : Int) -> WeightPlane {
  plane_new64(tier1_budget.to_int64(), tier2_budget.to_int64())
}

///| Resize the Tier 1 byte budget after construction (L27-S0(c): the
///| forward build measures real free VRAM once Tier 0 is resident, then
///| hands the pool its final size). Admission only grows lazily, so a
///| smaller budget never invalidates already-resident slices.
pub fn plane_set_tier1_budget(p : WeightPlane, bytes : Int64) -> Unit {
  p.tier1_budget = if bytes > 0L { bytes } else { 0L }
}

///| Int64-budget variant (L25-P6): pools above 2 GiB need it.
pub fn plane_new64(tier1_budget : Int64, tier2_budget : Int64) -> WeightPlane {
  {
    tier0: Map([], capacity=64),
    tier0_bytes: 0L,
    tier1: Map([], capacity=256),
    tier1_budget: tier1_budget,
    tier1_bytes: 0L,
    tier2: Map([], capacity=256),
    tier2_budget: tier2_budget,
    tier2_bytes: 0L,
    ring: None,
    tick: 0,
    hits1: 0,
    hits2: 0,
    misses: 0,
    evictions: 0,
    warm: false,
    pair_aware: false,
    lfu: false,
    freq: Map([], capacity=512),
    miss_bytes: 0L,
    evict_bytes: 0L,
    reader: 0L,
    r_slot_off: [],
    r_slot_len: [],
    keep_off: [],
    keep_len: [],
    hub_bytes: 0L,
    hist: Map([], capacity=512),
    first_miss: 0,
    replay_miss: 0,
  }
}

///| Group name of a slice key: strip the final `.part` component when
///| present so paired slices (gate_up + down) share a group.
fn plane_group_of_key(key : String) -> String {
  let mut last = -1
  for i in 0..<key.length() {
    if key[i] == '.' { last = i }
  }
  if last <= 0 { key } else { key[:last].to_owned() }
}

///| Register a token independent tensor as device resident.
pub fn plane_put_tier0(p : WeightPlane, name : String, dev : UInt64,
                       bytes : Int) -> Unit {
  p.tier0.set(name, dev)
  p.tier0_bytes = p.tier0_bytes + bytes.to_int64()
}

///| Put a slice into the host RAM tier without touching the file (used by
///| the transfer benchmark and by the caller that already has the bytes).
pub fn plane_preload_tier2(p : WeightPlane, key : String,
                           bytes : FixedArray[Byte]) -> Unit {
  p.tick = p.tick + 1
  let n = bytes.length()
  while p.tier2_bytes + n.to_int64() > p.tier2_budget {
    let (victim, vbytes) = plane_evict_tier2(p)
    if victim == "" { break }
    ignore(vbytes)
  }
  if p.tier2_bytes + n.to_int64() <= p.tier2_budget {
    let pres = pinned_alloc(n.to_int64(), 0U, FixedArray::make(1, 0UL))
  guard pres is Ok(ph) else { return }
  if pinned_write(ph, bytes, n.to_int64()) != 0 {
    ignore(pinned_release(ph))
    return
  }
  p.tier2.set(key, { dev: 0UL, pinned: ph, bytes: n, tick: p.tick,
                     group: plane_group_of_key(key), uses: 0 })
    p.tier2_bytes = p.tier2_bytes + n.to_int64()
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
pub fn plane_tier0_bytes(p : WeightPlane) -> Int64 {
  p.tier0_bytes
}

///| Find and remove the least recently used entry of a tier map (single
///| LRU scan shared by both eviction paths and the slot-ring reclaim).
fn plane_lru_take(m : Map[String, PlaneEntry]) -> (String, PlaneEntry?) {
  let mut victim = ""
  let mut victim_tick = 0
  let mut first = true
  for (k, e) in m {
    if first || e.tick < victim_tick {
      victim = k
      victim_tick = e.tick
      first = false
    }
  }
  if victim == "" { return ("", None) }
  let ent = match m.get(victim) { Some(x) => x; None => return ("", None) }
  m.remove(victim)
  (victim, Some(ent))
}

///| Group-aware LRU victim selection: evict from the coldest group (the
///| group whose most-recent member has the smallest tick), then the oldest
///| member of that group. Single-member groups (keys without a dot) behave
///| exactly like plain LRU.
fn plane_lru_take_pair(m : Map[String, PlaneEntry]) -> (String, PlaneEntry?) {
  let gmax : Map[String, Int] = Map([])
  for (k, e) in m {
    ignore(k)
    match gmax.get(e.group) {
      Some(t) => if e.tick > t { gmax.set(e.group, e.tick) }
      None => gmax.set(e.group, e.tick)
    }
  }
  let mut victim = ""
  let mut victim_tick = 0
  let mut victim_gmax = 0
  let mut first = true
  for (k, e) in m {
    let gm = match gmax.get(e.group) { Some(x) => x; None => e.tick }
    if first || gm < victim_gmax ||
       (gm == victim_gmax && e.tick < victim_tick) {
      victim = k
      victim_tick = e.tick
      victim_gmax = gm
      first = false
    }
  }
  if victim == "" { return ("", None) }
  let ent = match m.get(victim) { Some(x) => x; None => return ("", None) }
  m.remove(victim)
  (victim, Some(ent))
}

///| Frequency-aware victim: lowest lifetime lookup count, then oldest tick.
fn plane_lru_take_lfu(p : WeightPlane, m : Map[String, PlaneEntry])
  -> (String, PlaneEntry?) {
  let mut victim = ""
  let mut victim_freq = 0
  let mut victim_tick = 0
  let mut first = true
  for (k, e) in m {
    let f = match p.freq.get(k) { Some(x) => x; None => 0 }
    if first || f < victim_freq ||
       (f == victim_freq && e.tick < victim_tick) {
      victim = k
      victim_freq = f
      victim_tick = e.tick
      first = false
    }
  }
  if victim == "" { return ("", None) }
  let ent = match m.get(victim) { Some(x) => x; None => return ("", None) }
  m.remove(victim)
  (victim, Some(ent))
}

///| L25-Z keep-warm victim choice: within the protected byte allowance,
///| skip Tier 1 entries whose key was activated in a previous step (hist)
///| - replay misses measured 6153/10947 on hy-mt3 (56%), all of them
///| previously-activated keys the LRU had thrown away. When the allowance
///| is exhausted (or nothing unprotected remains) eviction proceeds
///| normally, so new experts can never starve.
fn plane_lru_take_warm(p : WeightPlane, m : Map[String, PlaneEntry],
                        prot_cap : Int64) -> (String, PlaneEntry?) {
  let mut kept : Int64 = 0L
  let mut victim = ""
  let mut victim_tick = 0
  let mut first = true
  for (k, e) in m {
    let hot = p.hist.contains(k) && kept + e.bytes.to_int64() <= prot_cap
    if hot {
      kept = kept + e.bytes.to_int64()
      continue
    }
    if first || e.tick < victim_tick {
      victim = k
      victim_tick = e.tick
      first = false
    }
  }
  if victim == "" {
    // everything fits in the allowance: fall back to plain/pair-aware LRU
    // so the pool can still rotate under a fully-hot working set
    return if p.pair_aware { plane_lru_take_pair(m) } else { plane_lru_take(m) }
  }
  let ent = match m.get(victim) { Some(x) => x; None => return ("", None) }
  m.remove(victim)
  (victim, Some(ent))
}

///| Drop the least recently used Tier 1 entry (the caller frees its device
///| buffer). Returns the evicted key and its byte length, or an empty string
///| when nothing had to be evicted.
pub fn plane_evict_tier1(p : WeightPlane) -> (String, Int) {
  // Keep the historical public name but always release the device buffer;
  // the old variant leaked VRAM whenever called.
  plane_evict_tier1_free(p)
}

///| Pick a Tier1 victim honouring warm protection and group-aware LRU.
fn plane_take_tier1_victim(p : WeightPlane) -> (String, PlaneEntry?) {
  if p.warm {
    plane_lru_take_warm(p, p.tier1, p.tier1_budget * 75L / 100L)
  } else if p.lfu {
    plane_lru_take_lfu(p, p.tier1)
  } else if p.pair_aware {
    plane_lru_take_pair(p.tier1)
  } else {
    plane_lru_take(p.tier1)
  }
}

///| Device buffers held by legacy (non-ring) tier1 entries must also be
///| released at eviction, not only at plane_free, or long runs grow VRAM
///| monotonically until an allocation fails mid-generation.
fn plane_evict_tier1_free(p : WeightPlane) -> (String, Int) {
  let (victim, eo) = plane_take_tier1_victim(p)
  match eo {
    Some(e) => {
      if e.dev != 0UL { ignore(dev_free(e.dev)) }
      p.tier1_bytes = p.tier1_bytes - e.bytes.to_int64()
      p.evictions = p.evictions + 1
      p.evict_bytes = p.evict_bytes + e.bytes.to_int64()
      (victim, e.bytes)
    }
    None => ("", 0)
  }
}

///| Drop the least recently used Tier 2 entry and RELEASE its pinned
///| buffer. Without the release every Tier 2 admission that later gets
///| evicted leaked one pinned allocation (cuMemFreeHost also blocks until
///| preceding device work finishes, so a DMA can never read freed memory).
///| The long decode runs (P2-8) exhaust the OS pinned budget without it.
pub fn plane_evict_tier2(p : WeightPlane) -> (String, Int) {
  let (victim, eo) =
    if p.pair_aware { plane_lru_take_pair(p.tier2) } else { plane_lru_take(p.tier2) }
  match eo {
    Some(e) => {
      if e.pinned != 0UL { ignore(pinned_release(e.pinned)) }
      p.tier2_bytes = p.tier2_bytes - e.bytes.to_int64()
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
  // L22 guard: a slice larger than the device cache budget could not be
  // tracked after admission (returned untracked, never evicted/freed — an
  // orphaned device buffer). Reject early instead.
  if slice_bytes <= 0 || file_off < 0L {
    return Err(Unsupported("invalid expert slice geometry: " + key))
  }
  if slice_bytes.to_int64() > p.tier1_budget {
    return Err(Unsupported("expert slice exceeds tier1 budget: " + key))
  }
  if p.reader == 0L && slice_bytes.to_int64() > p.tier2_budget {
    return Err(Unsupported("expert slice exceeds tier2 budget: " + key))
  }
  p.tick = p.tick + 1
  if p.lfu {
    let f = match p.freq.get(key) { Some(x) => x + 1; None => 1 }
    p.freq.set(key, f)
  }
  match p.tier1.get(key) {
    Some(e) => {
      let ne = { dev: e.dev, pinned: e.pinned, bytes: e.bytes, tick: p.tick,
                 group: e.group, uses: e.uses + 1 }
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
  let mut src_slot = -1
  match p.tier2.get(key) {
    Some(e) => {
      src_pin = e.pinned
      let ne = { dev: 0UL, pinned: e.pinned, bytes: e.bytes, tick: p.tick,
                 group: e.group, uses: e.uses }
      p.tier2.set(key, ne)
      p.hits2 = p.hits2 + 1
    }
    None => {
      p.misses = p.misses + 1
      p.miss_bytes = p.miss_bytes + slice_bytes.to_int64()
      if p.hist.contains(key) { p.replay_miss = p.replay_miss + 1 }
      else { p.first_miss = p.first_miss + 1; p.hist.set(key, true) }
      if p.reader != 0L {
        // L25-Y: background reader path. Bytes go disk -> pinned slot ->
        // device; the MoonBit managed heap never holds an expert slice
        // (hub cargo counter stays 0). Tier 2 caching is skipped here on
        // purpose: keep-warm is handled by the Z protection set instead.
        let mut si = plane_reader_match(p, file_off, slice_bytes)
        if si < 0 {
          let s = @ffi.moonku_reader_post(p.reader, file_off, slice_bytes)
          if s > 0 {
            p.r_slot_off[s - 1] = file_off
            p.r_slot_len[s - 1] = slice_bytes
            si = s - 1
          } else {
            // exhausted: all queued H2Ds finished at the caller's last sync;
            // force one now, reclaim sent slots, and retry a single time
            if stream_sync(stream) != 0 {
              return Err(Unsupported("reader pressure sync failed"))
            }
            ignore(@ffi.moonku_reader_reclaim(p.reader))
            let s2 = @ffi.moonku_reader_post(p.reader, file_off, slice_bytes)
            if s2 <= 0 { return Err(Unsupported("reader slots exhausted")) }
            p.r_slot_off[s2 - 1] = file_off
            p.r_slot_len[s2 - 1] = slice_bytes
            si = s2 - 1
          }
        }
        let mut st = @ffi.moonku_reader_state(p.reader, si)
        let mut spins = 0
        while st == 1 || st == 0 {
          spins = spins + 1
          if spins > 50000000 {
            return Err(Unsupported("reader wait timeout: " + key))
          }
          st = @ffi.moonku_reader_state(p.reader, si)
        }
        // state 3 = sent earlier this session but never reclaimed yet: the
        // slot still holds these exact bytes, reuse directly (re-sent marks
        // are a no-op in C for non-filled slots)
        if st != 2 && st != 3 { return Err(Unsupported("reader fill failed: " + key)) }
        src_pin = @ffi.moonku_reader_ptr(p.reader, si)
        src_slot = si
      } else {
      let buf = FixedArray::make(slice_bytes, (0 : Byte))
      p.hub_bytes = p.hub_bytes + slice_bytes.to_int64()
      let pb = plane_path_bytes(path)
      let got = @ffi.moonku_read_file_at(pb, path.length(), file_off, buf, slice_bytes)
      if got != slice_bytes {
        return Err(Unsupported("expert slice read failed: " + key))
      }
      src_bytes = buf
      // tier 2 admission with eviction
      while p.tier2_bytes + slice_bytes.to_int64() > p.tier2_budget {
        let (victim, vbytes) = plane_evict_tier2(p)
        if victim == "" { break }
        ignore(vbytes)
      }
      if p.tier2_bytes + slice_bytes.to_int64() <= p.tier2_budget {
        let pres = pinned_alloc(slice_bytes.to_int64(), 0U, FixedArray::make(1, 0UL))
        guard pres is Ok(ph) else { return Err(Unsupported("tier2 pinned alloc failed")) }
        if pinned_write(ph, buf, slice_bytes.to_int64()) != 0 {
          ignore(pinned_release(ph))
          return Err(Unsupported("tier2 pinned write failed"))
        }
        src_pin = ph
        p.tier2.set(key, { dev: 0UL, pinned: ph, bytes: slice_bytes, tick: p.tick,
                           group: plane_group_of_key(key), uses: 0 })
        p.tier2_bytes = p.tier2_bytes + slice_bytes.to_int64()
      }
      }
    }
  }
  if src_bytes.length() > 0 {
    // the file path copied the bytes into a fresh pinned buffer (src_pin)
    ignore(src_bytes)
  }
  // device side: the slot ring (P2-3b) when attached, else the legacy
  // per-slice allocation path (P2-2 behaviour, unchanged)
  match p.ring {
    Some(ring) => {
      // acquire a slot: free stack first, else reclaim the slot of the
      // least recently used Tier 1 entry. No dev_alloc / dev_free here.
      let mut slot_idx = -1
      match ring.free.pop() {
        Some(i) => slot_idx = i
        None => {
          while slot_idx < 0 {
            let (victim, eo) = plane_take_tier1_victim(p)
            if victim == "" { break }
            match eo {
              Some(e) => {
                p.tier1_bytes = p.tier1_bytes - e.bytes.to_int64()
                p.evictions = p.evictions + 1
                p.evict_bytes = p.evict_bytes + e.bytes.to_int64()
                let mut found = -1
                for i in 0..<ring.slots.length() {
                  if ring.slots[i] == e.dev {
                    found = i
                    break
                  }
                }
                if found >= 0 {
                  slot_idx = found
                } else if e.dev != 0UL {
                  // Legacy dev_alloc entry mixed into a ring plane: free it
                  // and keep looking for a ring-backed victim instead of
                  // leaking its buffer behind an error.
                  ignore(dev_free(e.dev))
                }
              }
              None => ()
            }
          }
          if slot_idx < 0 {
            return Err(Unsupported("slot ring full with no evictable ring slot"))
          }
        }
      }
      let dst = ring.slots[slot_idx]
      // enqueue only: no sync, no alloc; the caller synchronises when it
      // needs the bytes, so consecutive slices pipeline
      if pinned_h2d_async(src_pin, dst, slice_bytes.to_int64(), stream) != 0 {
        ring.free.push(slot_idx)
        return Err(Unsupported("expert slice H2D failed"))
      }
      if src_slot >= 0 { ignore(@ffi.moonku_reader_sent(p.reader, src_slot)) }
      ring.owner.set(slot_idx, key)
      p.tier1.set(key, { dev: dst, pinned: 0UL, bytes: slice_bytes, tick: p.tick,
                         group: plane_group_of_key(key), uses: 0 })
      p.tier1_bytes = p.tier1_bytes + slice_bytes.to_int64()
      Ok(dst)
    }
    None => {
      // Reserve budget BEFORE allocating or enqueueing H2D: evicting first
      // means a failed admission never allocates an untracked device buffer
      // and never frees a buffer with an async copy still pointing at it.
      while p.tier1_bytes + slice_bytes.to_int64() > p.tier1_budget {
        let (victim, vbytes) = plane_evict_tier1_free(p)
        if victim == "" { break }
        ignore(vbytes)
      }
      if p.tier1_bytes + slice_bytes.to_int64() > p.tier1_budget {
        return Err(Unsupported("tier1 budget exhausted, no eviction room: " + key))
      }
      let out = FixedArray::make(1, 0UL)
      if dev_alloc(slice_bytes.to_int64(), out) != 0 {
        return Err(Unsupported("expert slice device alloc failed: " + key))
      }
      if pinned_h2d_async(src_pin, out[0], slice_bytes.to_int64(), stream) != 0 {
        ignore(dev_free(out[0]))
        return Err(Unsupported("expert slice H2D failed"))
      }
      if src_slot >= 0 { ignore(@ffi.moonku_reader_sent(p.reader, src_slot)) }
      p.tier1.set(key, { dev: out[0], pinned: 0UL, bytes: slice_bytes, tick: p.tick,
                         group: plane_group_of_key(key), uses: 0 })
      p.tier1_bytes = p.tier1_bytes + slice_bytes.to_int64()
      Ok(out[0])
    }
  }
}

///| Free every device buffer and drop the plane contents.
pub fn plane_free(p : WeightPlane) -> Unit {
  if p.reader != 0L { ignore(@ffi.moonku_reader_free(p.reader)); p.reader = 0L }
  match p.ring {
    Some(ring) => {
      // Tier1 entries backed by ring slots must NOT be dev_free'd here;
      // slot_ring_free releases every ring slot exactly once.  Legacy
      // (dev_alloc) entries that may coexist with a ring are freed only when
      // their pointer is not one of the ring slots.
      let ring_devs : Map[UInt64, Bool] = Map([])
      for d in ring.slots { ring_devs.set(d, true) }
      for (k, e) in p.tier1 {
        ignore(k)
        if e.dev != 0UL && !ring_devs.contains(e.dev) {
          ignore(dev_free(e.dev))
        }
      }
      slot_ring_free(ring)
    }
    None => {
      for (k, e) in p.tier1 {
        ignore(k)
        if e.dev != 0UL { ignore(dev_free(e.dev)) }
      }
    }
  }
  p.ring = None
  for (k, e) in p.tier2 {
    ignore(k)
    if e.pinned != 0UL { ignore(pinned_release(e.pinned)) }
  }
  p.tier1 = Map([], capacity=16)
  p.tier1_bytes = 0L
  p.tier2 = Map([], capacity=16)
  p.tier2_bytes = 0L
  // Tier 0 ownership stays explicit with the caller (plane_free_tier0) so a
  // shared plane used by multiple forward contexts does not have its weights
  // freed under a sibling context. plane_free_tier0 clears its map, making
  // repeated calls safe.
}

///| Free every Tier 0 device buffer (token independent weights).
pub fn plane_free_tier0(p : WeightPlane) -> Unit {
  for (k, d) in p.tier0 {
    ignore(k)
    ignore(dev_free(d))
  }
  p.tier0 = Map([], capacity=16)
  p.tier0_bytes = 0L
}

///| One line residency report.
pub fn plane_stats(p : WeightPlane) -> String {
  let total = p.hits1 + p.misses
  let pct = if total > 0 { p.hits1 * 100 / total } else { 0 }
  "PLANE: tier0=" + p.tier0_bytes.to_string() + "B tier1=" + p.tier1_bytes.to_string() +
  "/" + p.tier1_budget.to_string() + "B tier2=" + p.tier2_bytes.to_string() +
  "/" + p.tier2_budget.to_string() + "B hits1=" + p.hits1.to_string() +
  " hits2=" + p.hits2.to_string() + " misses=" + p.misses.to_string() +
  " evictions=" + p.evictions.to_string() +
  " hit1_pct=" + pct.to_string() +
  " miss_bytes=" + p.miss_bytes.to_string() +
  " evict_bytes=" + p.evict_bytes.to_string() +
  " first_miss=" + p.first_miss.to_string() +
  " replay_miss=" + p.replay_miss.to_string()
}

///| The path bytes for a file path (local helper for the slice reader).
fn plane_path_bytes(path : String) -> FixedArray[Byte] {
  let out = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { out[i] = path[i].to_byte() }
  out
}

///| Fixed slot ring (P2-3b): K preallocated device buffers of slot_bytes
///| each. Tier 1 entries live in these slots; eviction returns the slot to
///| the free stack, so the transfer window never calls dev_alloc/dev_free.
///| R3-04: K * slot_bytes <= 256 MiB and a single allocation <= 256 MiB.
pub struct SlotRing {
  ///| The K preallocated device buffers.
  mut slots : Array[UInt64]
  ///| Bytes per slot.
  slot_bytes : Int
  ///| Free slot indices (stack).
  mut free : Array[Int]
  ///| Slot index -> slice key (bookkeeping for the residency report).
  mut owner : Map[Int, String]
}

///| Allocate the ring once (initialisation time, outside the transfer
///| window). k * slot_bytes must stay within the 256 MiB cap.
pub fn slot_ring_new(k : Int, slot_bytes : Int) -> Result[SlotRing, TransportError] {
  if k <= 0 || slot_bytes <= 0 {
    return Err(Unsupported("slot ring size must be positive"))
  }
  if k.to_int64() * slot_bytes.to_int64() > 268435456L {
    return Err(Unsupported("slot ring exceeds the 256 MiB cap"))
  }
  let slots : Array[UInt64] = []
  let free : Array[Int] = []
  for i in 0..<k {
    let out = FixedArray::make(1, 0UL)
    if dev_alloc(slot_bytes.to_int64(), out) != 0 {
      for d in slots { ignore(dev_free(d)) }
      return Err(Unsupported("slot ring alloc failed"))
    }
    slots.push(out[0])
    free.push(i)
  }
  Ok({ slots: slots, slot_bytes: slot_bytes, free: free,
       owner: Map([], capacity=k) })
}

///| Free every slot of the ring. Idempotent: slots is cleared so a repeat
///| call (e.g. plane_free followed by a caller holding the ring) is a no-op.
pub fn slot_ring_free(r : SlotRing) -> Unit {
  for d in r.slots { ignore(dev_free(d)) }
  r.slots = []
  r.free = []
  r.owner = Map([], capacity=8)
}

///| Total ring bytes (K * slot_bytes).
pub fn slot_ring_bytes(r : SlotRing) -> Int {
  r.slots.length() * r.slot_bytes
}

///| Number of free slots.
pub fn slot_ring_free_count(r : SlotRing) -> Int {
  r.free.length()
}

///| Attach the background reader (L25-Y): nslots pre-pinned buffers filled
///| by two C threads. On init failure the plane keeps the old behaviour.
pub fn plane_attach_reader(p : WeightPlane, path : String, nslots : Int,
                            slot_bytes : Int) -> Bool {
  plane_attach_reader_n(p, path, nslots, slot_bytes, 2)
}

///| Reader variant with an explicit worker thread count (NVMe prefetch).
pub fn plane_attach_reader_n(p : WeightPlane, path : String, nslots : Int,
                              slot_bytes : Int, nworkers : Int) -> Bool {
  if p.reader != 0L { return true }
  let pb = FixedArray::make(path.length(), (0 : Byte))
  for i in 0..<path.length() { pb[i] = path[i].to_byte() }
  let ptrs = FixedArray::make(nslots, 0UL) // slot base addrs; live queries use moonku_reader_ptr
  let h = @ffi.moonku_reader_init_n(pb, path.length(), nslots, slot_bytes,
                                     nworkers, ptrs)
  if h <= 0L { return false }
  p.reader = h
  p.r_slot_off = Array::make(nslots, 0L)
  p.r_slot_len = Array::make(nslots, 0)
  ignore(ptrs)
  true
}

///| Queue one expert slice AFTER top-k fixed the set (the only enqueue
///| point, Z-7). No free slot: skip; the fetch will post on demand.
pub fn plane_prefetch(p : WeightPlane, file_off : Int64, len : Int) -> Unit {
  if p.reader == 0L { return }
  if plane_reader_pending(p, file_off, len) { return }
  let s = @ffi.moonku_reader_post(p.reader, file_off, len)
  if s > 0 {
    p.r_slot_off[s - 1] = file_off
    p.r_slot_len[s - 1] = len
  }
}

///| Prefetch one named expert slice, skipping slices already resident in
///| Tier 1 (the fetch will hit and never consume the reader slot) or already
///| pending in a reader slot. Without this check every decode step re-queues
///| all selected experts even when the cache already holds them.
pub fn plane_prefetch_expert(p : WeightPlane, key : String,
                             file_off : Int64, len : Int) -> Unit {
  if p.reader == 0L { return }
  if p.tier1.contains(key) { return }
  if plane_reader_pending(p, file_off, len) { return }
  let s = @ffi.moonku_reader_post(p.reader, file_off, len)
  if s > 0 {
    p.r_slot_off[s - 1] = file_off
    p.r_slot_len[s - 1] = len
  }
}

///| After a stream sync, sent slots are safe to hand back to the reader.
pub fn plane_reader_reclaim(p : WeightPlane) -> Unit {
  if p.reader == 0L { return }
  ignore(@ffi.moonku_reader_reclaim(p.reader))
  p.keep_off = []
  p.keep_len = []
}

///| Record the predicted next-layer slice list to preserve across this
///| layer's reader reclaim (state-2 filled slots matching these offsets).
pub fn plane_set_prefetch_keep(p : WeightPlane, offs : Array[Int64],
                               lens : Array[Int]) -> Unit {
  p.keep_off = offs
  p.keep_len = lens
}

///| Reclaim reader slots after the per-layer router stream sync: drop all
///| sent slots (state 3) and stale filled slots (state 2) except those in
///| the predicted keep list (fresh next-layer prefetches). Pending slots
///| (state 1) are left for their worker to finish and may be matched by
///| the next layer's fetch. Clears the keep list afterwards.
pub fn plane_reader_reclaim_keep(p : WeightPlane) -> Unit {
  if p.reader == 0L { return }
  if p.keep_off.length() == 0 {
    ignore(@ffi.moonku_reader_reclaim(p.reader))
    return
  }
  let n = p.r_slot_off.length()
  for i in 0..<n {
    let st = @ffi.moonku_reader_state(p.reader, i)
    if st == 2 || st == 3 {
      let mut keep = false
      if st == 2 {
        let off = p.r_slot_off[i]
        let len = p.r_slot_len[i]
        for j in 0..<p.keep_off.length() {
          if p.keep_off[j] == off && p.keep_len[j] == len {
            keep = true
            break
          }
        }
      }
      if !keep { ignore(@ffi.moonku_reader_done(p.reader, i)) }
    }
  }
  p.keep_off = []
  p.keep_len = []
}

///| A slot already carrying (off, len) in ANY live state (pending 1,
///| filled 2, sent 3)? Its bytes are correct or arriving; reposting the
///| same slice into a second slot doubled slot pressure and exhausted the
///| pool within one layer (Y round-1 failure). Index or -1.
fn plane_reader_match(p : WeightPlane, file_off : Int64, len : Int) -> Int {
  if p.reader == 0L { return -1 }
  let n = p.r_slot_off.length()
  for i in 0..<n {
    if p.r_slot_off[i] == file_off && p.r_slot_len[i] == len {
      let st = @ffi.moonku_reader_state(p.reader, i)
      if st == 1 || st == 2 || st == 3 { return i }
    }
  }
  -1
}

///| Dedup probe for post: a slot whose (off,len) was written under the
///| lock and is pending/filled still holds the bytes this fetch will want
///| this layer. Reusing it (instead of posting a copy) is what the constant
///| expert offsets demand: with fixed slots the same slice reappears every
///| decode step (measured: 1546 repeat posts vs 1 cold miss).
fn plane_reader_pending(p : WeightPlane, file_off : Int64, len : Int) -> Bool {
  if p.reader == 0L { return false }
  let n = p.r_slot_off.length()
  for i in 0..<n {
    if p.r_slot_off[i] == file_off && p.r_slot_len[i] == len {
      let st = @ffi.moonku_reader_state(p.reader, i)
      if st == 1 || st == 2 { return true }
    }
  }
  false
}

///| Hub cargo counter (L0-4: expected 0 with the reader active).
pub fn plane_hub_bytes(p : WeightPlane) -> Int64 {
  p.hub_bytes
}

///| Replay probes: (never-seen misses, previously-activated misses).
pub fn plane_replay_report(p : WeightPlane) -> (Int, Int) {
  (p.first_miss, p.replay_miss)
}

///| Enable Z keep-warm protection on this plane (the forward build
///| turns it on; all other planes keep plain LRU semantics).
pub fn plane_enable_warm(p : WeightPlane) -> Unit {
  p.warm = true
}

///| Toggle group-aware LRU eviction (default off; on keeps paired slices together).
pub fn plane_set_pair_aware(p : WeightPlane, on : Bool) -> Unit {
  p.pair_aware = on
}

///| Toggle frequency-aware (LFU with LRU tie-break) Tier1 eviction.
pub fn plane_set_lfu(p : WeightPlane, on : Bool) -> Unit {
  p.lfu = on
}

///| Supply counters for the Z-3 keep-warm gate: (tier1 hits, tier1 misses).
pub fn plane_hit_counters(p : WeightPlane) -> (Int, Int) {
  (p.hits1, p.misses)
}

///| Attach a slot ring as the Tier 1 backing of the plane.
pub fn plane_attach_ring(p : WeightPlane, ring : SlotRing) -> Unit {
  p.ring = Some(ring)
}
