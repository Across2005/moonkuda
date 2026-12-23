///| Engine transport layer: device memory, pinned host staging, stream-ordered
///| copies and events. This is the data plane the streaming weight face runs on.
///| L0-01: the production path never falls back to CPU — when the driver or a
///| device is missing, init fails loudly instead of silently degrading.

///| Failure reasons for transport init.
pub enum TransportError {
  NoDriver
  NoDevice
  NoContext
  NoHostAlloc
  NoStream
  ///| Operation not supported by the loaded driver (e.g. no async copy).
  Unsupported(String)
}

///| Human-readable reason, used by the engine entry point to report why the
///| pure-GPU path refused to run.
pub fn transport_error_string(e : TransportError) -> String {
  match e {
    NoDriver => "CUDA driver not available (nvcuda.dll missing or unloadable)"
    NoDevice => "no CUDA device visible"
    NoContext => "CUDA context creation failed"
    NoHostAlloc => "pinned host allocation failed"
    NoStream => "stream creation failed"
    Unsupported(msg) => "unsupported transport operation: " + msg
  }
}

///| Initialize the CUDA driver + a context on device 0.
///| Returns an error instead of degrading to CPU.
pub fn transport_init() -> Result[Unit, TransportError] {
  if g_initialized.val { return Ok(()) }
  let load = @ffi.moonku_init_driver()
  if load != 0 { return Err(NoDriver) }
  let rc = @ffi.moonku_cu_init(0)
  if rc != 0 { return Err(NoDevice) }
  let cnt = FixedArray::make(1, 0)
  let crc = @ffi.moonku_cu_device_get_count(cnt)
  if crc != 0 || cnt[0] < 1 { return Err(NoDevice) }
  let dev = FixedArray::make(1, 0)
  let drc = @ffi.moonku_cu_device_get(dev, 0)
  if drc != 0 { return Err(NoDevice) }
  let ctx = FixedArray::make(1, 0UL)
  let xrc = @ffi.moonku_cu_ctx_create(ctx, 0, dev[0])
  if xrc != 0 { return Err(NoContext) }
  g_initialized.val = true
  Ok(())
}

///| Set once by the first successful transport_init. Reusing the context is
///| what keeps loaded kernel modules and device allocations valid across
///| callers; a second context would invalidate them all (launch rc=400).
let g_initialized : Ref[Bool] = Ref(false)

///| Allocate device memory. Returns the handle in out_id.
pub fn dev_alloc(bytes : Int64, out_id : FixedArray[UInt64]) -> Int {
  @ffi.moonku_cu_mem_alloc(out_id, bytes)
}

///| Free/total device VRAM in bytes (L27-S0(c) dynamic pool budget).
pub fn mem_get_info(out_free : FixedArray[UInt64],
                      out_total : FixedArray[UInt64]) -> Int {
  @ffi.moonku_cu_mem_get_info(out_free, out_total)
}

///| Free device memory.
pub fn dev_free(id : UInt64) -> Int {
  @ffi.moonku_cu_mem_free(id)
}

///| Allocate page-locked host memory for weight staging.
///| flags: 0x01 PORTABLE, 0x02 DEVICEMAP.
///| Returns the pinned pointer in out_ptr, or NoHostAlloc on failure.
pub fn pinned_alloc(bytes : Int64, flags : UInt,
                     out_ptr : FixedArray[UInt64]) -> Result[UInt64, TransportError] {
  let rc = @ffi.moonku_cu_host_alloc(out_ptr, bytes, flags)
  if rc != 0 { return Err(NoHostAlloc) }
  Ok(out_ptr[0])
}

///| Free pinned host memory.
pub fn pinned_release(ptr : UInt64) -> Int {
  @ffi.moonku_cu_host_free(ptr)
}

///| Copy raw bytes into the pinned staging buffer.
pub fn pinned_write(ptr : UInt64, src : FixedArray[Byte], bytes : Int64) -> Int {
  @ffi.moonku_cu_host_write(ptr, src, bytes)
}

///| Enqueue an async H2D copy from the pinned staging buffer.
pub fn pinned_h2d_async(ptr : UInt64, dst : UInt64, bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_host_h2d_async(ptr, dst, bytes, stream)
}

///| Enqueue an async D2H copy into the pinned staging buffer.
pub fn pinned_d2h_async(host : UInt64, src : UInt64, bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_host_d2h_async(host, src, bytes, stream)
}

///| Copy F32 values out of a pinned host buffer into a host FixedArray.
pub fn pinned_read_f32(host : UInt64, out : FixedArray[Float], n : Int) -> Int {
  @ffi.moonku_cu_host_read_f32(host, out, n)
}

///| Enqueue an async H2D copy from a plain host array (F32 payload).
pub fn h2d_async(dst : UInt64, src : FixedArray[Float], bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_memcpy_h2d_async(dst, src, bytes, stream)
}

///| Enqueue an async H2D copy from a UInt64 table (KV page table entries).
pub fn h2d_async_u64(dst : UInt64, src : FixedArray[UInt64], bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_memcpy_h2d_async_u64(dst, src, bytes, stream)
}

///| Enqueue an async D2H copy into a host array (F32 payload).
pub fn d2h_async(dst : FixedArray[Float], src : UInt64, bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_memcpy_d2h_async(dst, src, bytes, stream)
}

///| Create a stream. Returns the handle, or NoStream on failure.
pub fn stream_create(out_id : FixedArray[UInt64]) -> Result[UInt64, TransportError] {
  let rc = @ffi.moonku_cu_stream_create(out_id, 0U)
  if rc != 0 { return Err(NoStream) }
  Ok(out_id[0])
}

///| Destroy a stream.
pub fn stream_destroy(s : UInt64) -> Int {
  @ffi.moonku_cu_stream_destroy(s)
}

///| Wait for all work on a stream to finish.
pub fn stream_sync(s : UInt64) -> Int {
  @ffi.moonku_cu_stream_sync(s)
}

///| Create an event used as a slot-ready signal.
pub fn event_create(out_id : FixedArray[UInt64]) -> Int {
  @ffi.moonku_cu_event_create(out_id, 0U)
}

///| Destroy an event.
pub fn event_destroy(e : UInt64) -> Int {
  @ffi.moonku_cu_event_destroy(e)
}

///| Record an event on a stream (marks the point a slot becomes ready).
pub fn event_record(e : UInt64, stream : UInt64) -> Int {
  @ffi.moonku_cu_event_record(e, stream)
}

///| Write raw bytes to the device (synchronous).
pub fn dev_write_bytes(dev : UInt64, src : FixedArray[Byte], bytes : Int64) -> Int {
  @ffi.moonku_cu_memcpy_h2d_bytes(dev, src, bytes)
}

///| Read raw bytes back from the device (used to verify that the bytes that
///| arrived are the bytes that were sent).
pub fn dev_read_bytes(dev : UInt64, out : FixedArray[Byte], bytes : Int64) -> Int {
  @ffi.moonku_cu_memcpy_d2h_bytes(out, dev, bytes)
}

///| Device-to-device copy on a stream (L35 snapshot hot-block restore).
pub fn d2d_async(dst : UInt64, src : UInt64, bytes : Int64, stream : UInt64) -> Int {
  @ffi.moonku_cu_memcpy_d2d_async(dst, src, bytes, stream)
}

///| Block until an event completes.
pub fn event_sync(e : UInt64) -> Int {
  @ffi.moonku_cu_event_sync(e)
}
// ---- transport tests ----

test "pinned staging + async H2D round-trips on the real device" {
  match transport_init() {
    // No driver: the transport was NOT verified.  Failing loudly keeps a
    // driver-less run from masquerading as a verified transport layer.
    Err(_) => { assert_eq("no CUDA driver: transport NOT verified", "transport verified") }
    Ok(_) => {
      let out = FixedArray::make(1, 0UL)
      let bytes = 256
      let arc = dev_alloc(bytes.to_int64(), out)
      assert_eq(arc, 0)
      let dev = out[0]
      let host_out = FixedArray::make(1, 0UL)
      let hres = pinned_alloc(bytes.to_int64(), 0U, host_out)
      assert_eq(hres is Ok(_), true)
      guard hres is Ok(host) else { return }
      let payload = FixedArray::make(256, (0 : Byte))
      for i in 0..<256 { payload[i] = (i % 251).to_byte() }
      assert_eq(pinned_write(host, payload, bytes.to_int64()), 0)
      let st_out = FixedArray::make(1, 0UL)
      let sres = stream_create(st_out)
      assert_eq(sres is Ok(_), true)
      guard sres is Ok(stream) else { return }
      assert_eq(pinned_h2d_async(host, dev, bytes.to_int64(), stream), 0)
      let ev = FixedArray::make(1, 0UL)
      assert_eq(event_create(ev), 0)
      assert_eq(event_record(ev[0], stream), 0)
      assert_eq(event_sync(ev[0]), 0)
      let back = FixedArray::make(256, (0 : Byte))
      let brc = @ffi.moonku_cu_memcpy_d2h_bytes(back, dev, bytes.to_int64())
      assert_eq(brc, 0)
      assert_eq(stream_sync(stream), 0)
      // byte-exact round-trip of the quantized-byte payload
      for i in 0..<256 { assert_eq(back[i], payload[i]) }
      assert_eq(dev_free(dev), 0)
      assert_eq(pinned_release(host), 0)
    }
  }
}
