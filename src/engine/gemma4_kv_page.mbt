///| Paged KV memory management for Gemma4/MedGemma (L45 P4).
///|
///| Each layer owns a contiguous per-layer page buffer of `capacity_pages`
///| page pairs (K plane then V plane, each [nkv][16][hd] F32) and a u64 page
///| table mapping a logical block index `b & (table_size-1)` to its page-pair
///| device pointer. Page-table sizes are powers of two so kernels index them
///| with a bit mask. Layer buffers are allocated contiguously up front for the
///| worst-case pages of this kv_cap (already deducted from the Tier1 budget
///| before build) so attention walks a flat, cache-friendly address range;
///| table entries are populated lazily as tokens arrive. SWA tables wrap at
///| `table_size >= ceil((window+chunk)/16)+1` and reuse pages after the old
///| tokens leave the sliding window, capping SWA KV independently of kv_cap.

const G4_KV_PAGE_TOKENS : Int = 16

///| Paged prefill chunk upper bound. SWA ring tables size to at least
///| window + chunk blocks so no chunk writes a wrapped page still needed by an
///| earlier token in the same batch-write-then-attention chunk.
const G4_KV_PAGED_CHUNK : Int = 512

pub struct G4KvPageLayer {
  is_swa : Bool
  plane_bytes : Int64
  pair_bytes : Int64
  table_size : Int
  capacity_pages : Int
  base_dev : UInt64
  table_host : FixedArray[UInt64]
  table_dev : UInt64
  mut allocated_blocks : Int
}

pub struct G4KvPager {
  pages : Array[G4KvPageLayer]
}

///| KV arena occupancy summary for diagnostics (paged page count/bytes).
pub fn g4_target_kv_stats(f : G4TargetDev) -> String {
  if !f.kv_paged { return "mode=flat" }
  let mut pages = 0
  let mut bytes = 0L
  let mut alloc = 0L
  for pg in f.kv_pager.pages {
    alloc += pg.pair_bytes * pg.capacity_pages.to_int64()
    for i in 0..<pg.table_size {
      if pg.table_host[i] != 0UL {
        pages += 1
        bytes += pg.plane_bytes * 2L
      }
    }
  }
  "mode=paged pages=\{pages} bytes=\{bytes} alloc=\{alloc}"
}

///| Ensure all layers have page-table entries for tokens [0, end_pos) and
///| upload changed tables on the stream. Returns Ok immediately when nothing
///| new is needed (e.g. inside an already-allocated page block).
fn g4_kv_pager_ensure(f : G4TargetDev, end_pos : Int)
  -> Result[Unit, TransportError] {
  if !f.kv_paged || end_pos <= 0 { return Ok(()) }
  let block_end = (end_pos + G4_KV_PAGE_TOKENS - 1) / G4_KV_PAGE_TOKENS
  for li in 0..<f.kv_pager.pages.length() {
    let pg = f.kv_pager.pages[li]
    if block_end <= pg.allocated_blocks { continue }
    if !pg.is_swa && block_end > pg.table_size {
      return Err(Unsupported("g4 paged KV exceeds kv_cap"))
    }
    let mut changed = false
    let mut b = pg.allocated_blocks
    while b < block_end {
      let idx = b & (pg.table_size - 1)
      if pg.table_host[idx] == 0UL {
        if idx >= pg.capacity_pages {
          return Err(Unsupported("g4 paged KV exceeds kv_cap"))
        }
        pg.table_host[idx] = pg.base_dev +
          (pg.pair_bytes * idx.to_int64()).reinterpret_as_uint64()
        changed = true
      }
      b += 1
    }
    pg.allocated_blocks = block_end
    if changed {
      let bytes = pg.table_size.to_int64() * 8L
      if h2d_async_u64(pg.table_dev, pg.table_host, bytes, f.stream) != 0 {
        return Err(Unsupported("g4 kv page table upload failed"))
      }
    }
  }
  Ok(())
}
