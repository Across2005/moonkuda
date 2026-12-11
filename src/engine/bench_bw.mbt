///| Device memory bandwidth measurement (P1-0 (1)).
///|
///| W = device-to-device copy bandwidth: the memory bus the resident-weight
///| budget is sized against. The pinned H2D rate is the PCIe link that the
///| streamed tier has to live within.
///|
///| Two measurement traps this avoids, both hit while writing it:
///|  * the host clock (GetTickCount64) has ~15.6 ms resolution, which is
///|    coarser than a fast copy window, so the timing uses CUDA events on the
///|    device timeline instead;
///|  * MoonBit's Int is 32-bit, so a byte count times an iteration count
///|    overflows and silently produces a negative bandwidth. The byte total is
///|    therefore built in Float.
///|
///| Why this exists at all: every throughput ceiling in the plan is derived
///| from a bandwidth figure, and the figure quoted in earlier documents was a
///| decimal slip. Measure, then size the residency budget against the
///| measurement.

///| Measured bandwidths.
pub struct Bandwidth {
  ///| Device-to-device copy bandwidth in GB/s (the W of the plan).
  d2d_gbps : Float
  ///| Pinned host-to-device bandwidth in GB/s (the PCIe link).
  h2d_gbps : Float
  ///| Bytes moved per copy.
  bytes : Int64
  ///| Copies timed per measurement.
  iters : Int
  ///| Measured device-side window in milliseconds.
  d2d_ms : Float
  ///| Measured device-side window in milliseconds.
  h2d_ms : Float
}

///| Largest copy size this benchmark accepts (MoonBit Int is 32-bit).
pub const BW_MAX_BYTES : Int64 = 1073741824L

///| GB/s over a device-timed window; 0 when the window did not advance.
fn gbps(bytes : Int64, iters : Int, ms : Float) -> Float {
  if ms <= (0.0 : Float) { return (0.0 : Float) }
  let total = Float::from_int(bytes.to_int()) * Float::from_int(iters)
  total / (ms / 1000.0) / (1000000000.0 : Float)
}

///| Measure device-to-device and pinned H2D bandwidth.
///| `bytes` is the size of one copy; `iters` copies are timed per direction.
pub fn measure_bandwidth(bytes : Int64, iters : Int) -> Result[Bandwidth, TransportError] {
  if bytes <= 0L || bytes > BW_MAX_BYTES {
    return Err(Unsupported("bandwidth benchmark size out of range"))
  }
  match transport_init() {
    Err(e) => Err(e)
    Ok(_) => {
      let da = FixedArray::make(1, 0UL)
      if dev_alloc(bytes, da) != 0 { return Err(Unsupported("dev_alloc failed")) }
      let db = FixedArray::make(1, 0UL)
      if dev_alloc(bytes, db) != 0 { return Err(Unsupported("dev_alloc failed")) }
      let st = FixedArray::make(1, 0UL)
      let sres = stream_create(st)
      guard sres is Ok(stream) else { return Err(Unsupported("stream_create failed")) }
      let ea = FixedArray::make(1, 0UL)
      let eb = FixedArray::make(1, 0UL)
      if event_create(ea) != 0 { return Err(Unsupported("event_create failed")) }
      if event_create(eb) != 0 { return Err(Unsupported("event_create failed")) }
      let msbuf = FixedArray::make(1, (0.0 : Float))

      // warm-up copy so the first timed copy does not pay allocation cost
      ignore(@ffi.moonku_cu_memcpy_d2d_async(da[0], db[0], bytes, stream))
      ignore(stream_sync(stream))
      ignore(event_record(ea[0], stream))
      for _ in 0..<iters {
        ignore(@ffi.moonku_cu_memcpy_d2d_async(da[0], db[0], bytes, stream))
      }
      ignore(event_record(eb[0], stream))
      ignore(stream_sync(stream))
      ignore(@ffi.moonku_cu_event_elapsed(msbuf, ea[0], eb[0]))
      let d2d_ms = msbuf[0]
      let d2d = gbps(bytes, iters, d2d_ms)

      // pinned host -> device
      let ho = FixedArray::make(1, 0UL)
      let hres = pinned_alloc(bytes, 0U, ho)
      guard hres is Ok(host) else { return Err(NoHostAlloc) }
      // the pinned buffer is `bytes` long; only the first MiB is filled (the
      // rest is uninitialised, which is fine for a bandwidth measurement), so
      // the transfer size matches the device-to-device one
      let w = if bytes > 1048576L { 1048576 } else { bytes.to_int() }
      let payload = FixedArray::make(w, (0 : Byte))
      ignore(pinned_write(host, payload, w.to_int64()))
      ignore(pinned_h2d_async(host, da[0], bytes, stream))
      ignore(stream_sync(stream))
      ignore(event_record(ea[0], stream))
      for _ in 0..<iters {
        ignore(pinned_h2d_async(host, da[0], bytes, stream))
      }
      ignore(event_record(eb[0], stream))
      ignore(stream_sync(stream))
      ignore(@ffi.moonku_cu_event_elapsed(msbuf, ea[0], eb[0]))
      let h2d_ms = msbuf[0]
      let h2d = gbps(bytes, iters, h2d_ms)

      ignore(dev_free(da[0]))
      ignore(dev_free(db[0]))
      ignore(pinned_release(host))
      ignore(event_destroy(ea[0]))
      ignore(event_destroy(eb[0]))
      ignore(stream_destroy(stream))
      Ok({
        d2d_gbps: d2d,
        h2d_gbps: h2d,
        bytes: bytes,
        iters: iters,
        d2d_ms: d2d_ms,
        h2d_ms: h2d_ms,
      })
    }
  }
}