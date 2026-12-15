///| FFI declarations to MoonKUDA C stub (nvcuda.dll atomic adapters).
///| Opaque handles are UInt64 values, never dereferenced in MoonBit.

pub extern "C" fn moonku_init_driver() -> Int = "moonku_init_driver"

pub extern "C" fn moonku_driver_available() -> Int = "moonku_driver_available"

pub extern "C" fn moonku_cu_init(flags : UInt) -> Int = "moonku_cu_init"

#borrow(out)
pub extern "C" fn moonku_cu_device_get_count(out : FixedArray[Int]) -> Int = "moonku_cu_device_get_count"

#borrow(out)
pub extern "C" fn moonku_cu_device_get(out : FixedArray[Int], ordinal : Int) -> Int = "moonku_cu_device_get"

#borrow(major, minor)
pub extern "C" fn moonku_cu_device_compute_capability(major : FixedArray[Int], minor : FixedArray[Int], dev : Int) -> Int = "moonku_cu_device_compute_capability"

#borrow(out)
pub extern "C" fn moonku_cu_ctx_create(out : FixedArray[UInt64], flags : UInt, dev : Int) -> Int = "moonku_cu_ctx_create"

pub extern "C" fn moonku_cu_ctx_destroy(ctx : UInt64) -> Int = "moonku_cu_ctx_destroy"

pub extern "C" fn moonku_cu_ctx_set_current(ctx : UInt64) -> Int = "moonku_cu_ctx_set_current"

pub extern "C" fn moonku_cu_ctx_sync() -> Int = "moonku_cu_ctx_sync"

#borrow(out, ptx)
pub extern "C" fn moonku_cu_module_load_ptx(out : FixedArray[UInt64], ptx : String, len : Int) -> Int = "moonku_cu_module_load_ptx"

pub extern "C" fn moonku_cu_module_unload(mod : UInt64) -> Int = "moonku_cu_module_unload"

#borrow(out, name)
pub extern "C" fn moonku_cu_module_get_function(out : FixedArray[UInt64], mod : UInt64, name : String) -> Int = "moonku_cu_module_get_function"

#borrow(out)
pub extern "C" fn moonku_cu_mem_alloc(out : FixedArray[UInt64], bytes : Int64) -> Int = "moonku_cu_mem_alloc"

pub extern "C" fn moonku_cu_mem_free(ptr : UInt64) -> Int = "moonku_cu_mem_free"

#borrow(src)
pub extern "C" fn moonku_cu_memcpy_h2d(dst : UInt64, src : FixedArray[Float], bytes : Int64) -> Int = "moonku_cu_memcpy_h2d"

#borrow(dst)
pub extern "C" fn moonku_cu_memcpy_d2h(dst : FixedArray[Float], src : UInt64, bytes : Int64) -> Int = "moonku_cu_memcpy_d2h"

#borrow(src)
pub extern "C" fn moonku_cu_memcpy_h2d_async(dst : UInt64, src : FixedArray[Float], bytes : Int64, stream : UInt64) -> Int = "moonku_cu_memcpy_h2d_async"

#borrow(dst)
pub extern "C" fn moonku_cu_memcpy_d2h_async(dst : FixedArray[Float], src : UInt64, bytes : Int64, stream : UInt64) -> Int = "moonku_cu_memcpy_d2h_async"

#borrow(dst)
pub extern "C" fn moonku_cu_memcpy_d2h_bytes(dst : FixedArray[Byte], src : UInt64, bytes : Int64) -> Int = "moonku_cu_memcpy_d2h_bytes"

///| Copy raw bytes to the device (synchronous). The C entry point is the same
///| one the F32 variant uses; only the host-side element type differs.
#borrow(src)
pub extern "C" fn moonku_cu_memcpy_h2d_bytes(dst : UInt64, src : FixedArray[Byte], bytes : Int64) -> Int = "moonku_cu_memcpy_h2d"

///| Device-to-device copy on a stream. Used to measure the device memory bus
///| (the W bandwidth the residency budget is sized against) and to re-lay out
///| resident weights on device without a host round-trip.
pub extern "C" fn moonku_cu_memcpy_d2d_async(dst : UInt64, src : UInt64, bytes : Int64, stream : UInt64) -> Int = "moonku_cu_memcpy_d2d_async"

#borrow(out)
pub extern "C" fn moonku_cu_host_alloc(out : FixedArray[UInt64], bytes : Int64, flags : UInt) -> Int = "moonku_cu_host_alloc"

pub extern "C" fn moonku_cu_host_free(ptr : UInt64) -> Int = "moonku_cu_host_free"

#borrow(src)
pub extern "C" fn moonku_cu_host_write(host_ptr : UInt64, src : FixedArray[Byte], bytes : Int64) -> Int = "moonku_cu_host_write"

pub extern "C" fn moonku_cu_host_h2d_async(host_ptr : UInt64, dst : UInt64, bytes : Int64, stream : UInt64) -> Int = "moonku_cu_host_h2d_async"

#borrow(path_ptr, ptrs_out)
pub extern "C" fn moonku_reader_init(path_ptr : FixedArray[Byte], path_len : Int, nslots : Int, slot_bytes : Int, ptrs_out : FixedArray[UInt64]) -> Int64 = "moonku_reader_init"
pub extern "C" fn moonku_reader_post(h : Int64, off : Int64, len : Int) -> Int = "moonku_reader_post"
pub extern "C" fn moonku_reader_state(h : Int64, slot : Int) -> Int = "moonku_reader_state"
pub extern "C" fn moonku_reader_ptr(h : Int64, slot : Int) -> UInt64 = "moonku_reader_ptr"
pub extern "C" fn moonku_reader_sent(h : Int64, slot : Int) -> Int = "moonku_reader_sent"
pub extern "C" fn moonku_reader_reclaim(h : Int64) -> Int = "moonku_reader_reclaim"
pub extern "C" fn moonku_reader_free(h : Int64) -> Int = "moonku_reader_free"

pub extern "C" fn moonku_cu_memset(ptr : UInt64, offset : Int64, value : Byte, bytes : Int64) -> Int = "moonku_cu_memset"

#borrow(params)
pub extern "C" fn moonku_cu_launch(func : UInt64, gx : UInt, gy : UInt, gz : UInt, bx : UInt, by : UInt, bz : UInt, smem : UInt, stream : UInt64, params : FixedArray[UInt64], count : Int) -> Int = "moonku_cu_launch"

#borrow(out)
pub extern "C" fn moonku_cu_stream_create(out : FixedArray[UInt64], flags : UInt) -> Int = "moonku_cu_stream_create"

pub extern "C" fn moonku_cu_stream_destroy(stream : UInt64) -> Int = "moonku_cu_stream_destroy"

pub extern "C" fn moonku_cu_stream_sync(stream : UInt64) -> Int = "moonku_cu_stream_sync"

#borrow(out)
pub extern "C" fn moonku_cu_event_create(out : FixedArray[UInt64], flags : UInt) -> Int = "moonku_cu_event_create"

pub extern "C" fn moonku_cu_event_destroy(event : UInt64) -> Int = "moonku_cu_event_destroy"

pub extern "C" fn moonku_cu_event_record(event : UInt64, stream : UInt64) -> Int = "moonku_cu_event_record"

pub extern "C" fn moonku_cu_event_sync(event : UInt64) -> Int = "moonku_cu_event_sync"

#borrow(ms)
pub extern "C" fn moonku_cu_event_elapsed(ms : FixedArray[Float], e1 : UInt64, e2 : UInt64) -> Int = "moonku_cu_event_elapsed"

#borrow(out)
pub extern "C" fn moonku_cu_error_string(rc : Int, out : FixedArray[Byte], cap : Int) -> Int = "moonku_cu_error_string"

#borrow(out)
pub extern "C" fn moonku_cu_error_name(rc : Int, out : FixedArray[Byte], cap : Int) -> Int = "moonku_cu_error_name"

///| Atomic file read: path UTF-8 bytes -> output bytes. Returns byte count.
#borrow(path, out)
pub extern "C" fn moonku_read_file(path : FixedArray[Byte], path_len : Int,
                                   out : FixedArray[Byte], cap : Int) -> Int = "moonku_read_file"

///| Atomic file-size query for exact-size snapshot allocation.
#borrow(path)
pub extern "C" fn moonku_file_size(path : FixedArray[Byte], path_len : Int) -> Int64 = "moonku_file_size"

///| Atomic file modification time (Unix epoch seconds).
#borrow(path)
pub extern "C" fn moonku_file_mtime(path : FixedArray[Byte], path_len : Int) -> Int64 = "moonku_file_mtime"

///| Atomic drive-root enumeration. Writes "C:\;D:\" into out.
#borrow(out)
pub extern "C" fn moonku_list_drives(out : FixedArray[Byte], cap : Int) -> Int = "moonku_list_drives"

///| Atomic directory enumeration. Handles are UInt64 values, no policy in C.
#borrow(out, path)
pub extern "C" fn moonku_dir_open(out : FixedArray[UInt64], path : FixedArray[Byte], path_len : Int) -> Int = "moonku_dir_open"

#borrow(name, is_dir)
pub extern "C" fn moonku_dir_next(dir : UInt64, name : FixedArray[Byte], cap : Int, is_dir : FixedArray[Int]) -> Int = "moonku_dir_next"

pub extern "C" fn moonku_dir_close(dir : UInt64) -> Int = "moonku_dir_close"

///| Atomic loopback socket ABI. Binds 127.0.0.1 only.
#borrow(out)
pub extern "C" fn moonku_sock_listen(out : FixedArray[UInt64], port : Int, backlog : Int) -> Int = "moonku_sock_listen"

///| Atomic socket ABI with a caller-supplied bind address.
///| "*" or "0.0.0.0" binds all interfaces; "127.0.0.1" is loopback-only.
#borrow(out, host)
pub extern "C" fn moonku_sock_listen_at(out : FixedArray[UInt64], host : FixedArray[Byte], host_len : Int, port : Int, backlog : Int) -> Int = "moonku_sock_listen_at"

#borrow(out)
pub extern "C" fn moonku_sock_accept(listener : UInt64, out : FixedArray[UInt64]) -> Int = "moonku_sock_accept"

///| Accept with a bounded wait; returns -3 on timeout so idle state can be checked.
#borrow(out)
pub extern "C" fn moonku_sock_accept_timeout(listener : UInt64, out : FixedArray[UInt64], timeout_ms : Int) -> Int = "moonku_sock_accept_timeout"

#borrow(buf)
pub extern "C" fn moonku_sock_recv(sock : UInt64, buf : FixedArray[Byte], cap : Int) -> Int = "moonku_sock_recv"

#borrow(buf)
pub extern "C" fn moonku_sock_send(sock : UInt64, buf : FixedArray[Byte], len : Int) -> Int = "moonku_sock_send"

pub extern "C" fn moonku_sock_close(sock : UInt64) -> Int = "moonku_sock_close"

///| Atomic file write: truncate and write all bytes. Returns byte count.
#borrow(path, data)
pub extern "C" fn moonku_write_file(path : FixedArray[Byte], path_len : Int,
                                    data : FixedArray[Byte], len : Int) -> Int = "moonku_write_file"

///| Offset file read for snapshots larger than 2GB. Avoids int cap overflow.
#borrow(path, out)
pub extern "C" fn moonku_read_file_at(path : FixedArray[Byte], path_len : Int,
                                      offset : Int64, out : FixedArray[Byte],
                                      len : Int) -> Int = "moonku_read_file_at"

///| Read n f32 values at a 64-bit offset directly into a Float buffer.
#borrow(path, out)
pub extern "C" fn moonku_read_f32_at(path : FixedArray[Byte], path_len : Int,
                                     offset : Int64, out : FixedArray[Float],
                                     n : Int) -> Int = "moonku_read_f32_at"

///| Read one token vector from a [dim, vocab] f32 embedding without loading the table.
#borrow(path, out)
pub extern "C" fn moonku_emb_token(path : FixedArray[Byte], path_len : Int,
                                   data_off : Int64, vocab : Int, token : Int,
                                   out : FixedArray[Float], dim : Int) -> Int = "moonku_emb_token"

///| Dot hidden against a range of embedding rows (LM head chunk).
#borrow(path, hidden, out)
pub extern "C" fn moonku_emb_dot(path : FixedArray[Byte], path_len : Int,
                                 data_off : Int64, vocab : Int,
                                 hidden : FixedArray[Float], dim : Int,
                                 v_start : Int, v_end : Int,
                                 out : FixedArray[Float]) -> Int = "moonku_emb_dot"

///| Direct GGUF tensor dequantization (F32=0, Q4_0=2, Q6_K=14).
#borrow(path, out)
pub extern "C" fn moonku_gguf_dequant(path : FixedArray[Byte], path_len : Int,
                                       data_off : Int64, ggml_type : Int,
                                       out : FixedArray[Float], n : Int) -> Int = "moonku_gguf_dequant"

///| Dequantize one expert slice of a 3D GGUF tensor [ne0, ne1, E].
#borrow(path, out)
pub extern "C" fn moonku_gguf_dequant_expert(path : FixedArray[Byte], path_len : Int,
                                              data_off : Int64, ggml_type : Int,
                                              ne0 : Int, ne1 : Int, expert : Int,
                                              out : FixedArray[Float], n : Int) -> Int = "moonku_gguf_dequant_expert"

///| LM head over a GGUF [dim, vocab] embedding with on-demand dequant.
#borrow(path, hidden, out)
pub extern "C" fn moonku_gguf_lm_head(path : FixedArray[Byte], path_len : Int,
                                      data_off : Int64, ggml_type : Int,
                                      vocab : Int, hidden : FixedArray[Float], dim : Int,
                                      v_start : Int, v_end : Int,
                                      out : FixedArray[Float]) -> Int = "moonku_gguf_lm_head"

///| Monotonic wall-clock in milliseconds (for harness timing).
pub extern "C" fn moonku_time_ms() -> Int64 = "moonku_time_ms"
