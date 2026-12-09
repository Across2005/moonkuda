///| MoonKUDA error mapping: CUresult codes -> kuResult + human strings.
///| Core logic lives here in MoonBit; the C stub only decodes driver strings.

///| Known CUDA Driver API result codes (subset relevant to M0).
let cuSuccess : Int = 0
let _cuErrorInvalidValue : Int = 1
let _cuErrorOutOfMemory : Int = 2
let _cuErrorNotInitialized : Int = 3
let _cuErrorNoDevice : Int = 100
let _cuErrorInvalidDevice : Int = 101
let _cuErrorNoBinaryForGpu : Int = 218
let _cuErrorNotSupported : Int = 801

///| MoonKUDA-side sentinel codes for failures detected before driver call.
let kuErrNoDriver : Int = -1
let _kuErrBadHandle : Int = -2
let _kuErrOutOfRange : Int = -3
let kuErrBadLength : Int = -4

///| Map a raw CUresult to a stable kuResult (0 = success, negative = local,
///| positive = passthrough CUresult). Keeping passthrough allows callers to
///| distinguish driver errors from core-layer validation errors.
pub fn normalize(rc : Int) -> Int {
  if rc == cuSuccess { 0 } else { rc }
}

///| Is this result a success?
pub fn is_ok(rc : Int) -> Bool {
  rc == 0
}

///| Human-readable name for a kuResult, resolved in MoonBit. Driver-originated
///| codes get stable labels; local codes get MoonKUDA labels.
pub fn name(rc : Int) -> String {
  match rc {
    0 => "KUDA_SUCCESS"
    -1 => "KUDA_ERROR_NO_DRIVER"
    -2 => "KUDA_ERROR_INVALID_HANDLE"
    -3 => "KUDA_ERROR_OUT_OF_RANGE"
    -4 => "KUDA_ERROR_BAD_LENGTH"
    1 => "KUDA_ERROR_INVALID_VALUE"
    2 => "KUDA_ERROR_OUT_OF_MEMORY"
    3 => "KUDA_ERROR_NOT_INITIALIZED"
    100 => "KUDA_ERROR_NO_DEVICE"
    101 => "KUDA_ERROR_INVALID_DEVICE"
    218 => "KUDA_ERROR_NO_BINARY_FOR_GPU"
    801 => "KUDA_ERROR_NOT_SUPPORTED"
    _ => "KUDA_ERROR_UNKNOWN"
  }
}

// ---- Whitebox tests: error mapping ----

test "error mapping" {
  assert_eq(is_ok(normalize(0)), true)
  assert_eq(is_ok(normalize(218)), false)
  assert_eq(name(0), "KUDA_SUCCESS")
  assert_eq(name(-2), "KUDA_ERROR_INVALID_HANDLE")
  assert_eq(name(218), "KUDA_ERROR_NO_BINARY_FOR_GPU")
}
