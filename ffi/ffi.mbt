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
