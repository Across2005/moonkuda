///| Unified op layer (R1-03/R1-04): one interface for every op, with the GPU
///| as the production backend and the CPU oracle as the reference twin.
///| The engine package cannot import the main package, so the PTX module load
///| and launch live here.

///| A loaded kernel handle: the module id plus the function id.
pub struct KernelHandle {
  mod_id : UInt64
  func : UInt64
}

///| Load a PTX source and resolve one entry point.
pub fn load_kernel(ptx : String, entry : String) -> Result[KernelHandle, TransportError] {
  let mod_out = FixedArray::make(1, 0UL)
  let mrc = @ffi.moonku_cu_module_load_ptx(mod_out, ptx, ptx.length())
  if mrc != 0 { return Err(Unsupported("ptx module load failed")) }
  let fn_out = FixedArray::make(1, 0UL)
  let frc = @ffi.moonku_cu_module_get_function(fn_out, mod_out[0], entry)
  if frc != 0 { return Err(Unsupported("entry point not found: " + entry)) }
  Ok({ mod_id: mod_out[0], func: fn_out[0] })
}

///| Launch a fused quantized GEMV: y[m] = sum_k dequant(A[m,k]) * x[k].
///| `a_dev` points at the quantized matrix on device (ggml [K, M] layout),
///| `x_dev` at K F32 values, `y_dev` at M F32 outputs.
///| grid.x = M (one warp per output row), blockDim = 32.
pub fn launch_fused_gemv(kh : KernelHandle, a_dev : UInt64, x_dev : UInt64,
                             y_dev : UInt64, m : Int, k : Int,
                             stream : UInt64) -> Result[Unit, TransportError] {
  let params : FixedArray[UInt64] = FixedArray::make(4, 0UL)
  params[0] = a_dev
  params[1] = x_dev
  params[2] = y_dev
  params[3] = k.to_uint64()
  let rc = @ffi.moonku_cu_launch(kh.func, m.reinterpret_as_uint(), 1U, 1U, 32U, 1U, 1U, 0U,
                                stream, params, 4)
  if rc != 0 { return Err(Unsupported("kernel launch failed rc=" + rc.to_string())) }
  Ok(())
}

///| Launch the batched BF16 GEMV: Y[n][m] = sum_k bf16(A[m][k]) * X[n][k],
///| with X token-major [n][k] and Y token-major [n][m] (n <= 8).
pub fn launch_gemv_batch(kh : KernelHandle, a_dev : UInt64,
                         x_dev : UInt64, y_dev : UInt64, m : Int,
                         k : Int, n : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  let params : FixedArray[UInt64] = FixedArray::make(6, 0UL)
  params[0] = a_dev
  params[1] = x_dev
  params[2] = y_dev
  params[3] = k.to_uint64()
  params[4] = m.to_uint64()
  params[5] = n.to_uint64()
  let rc = @ffi.moonku_cu_launch(kh.func, m.reinterpret_as_uint(), 1U, 1U,
                                 32U, 1U, 1U, 0U, stream, params, 6)
  if rc != 0 { return Err(Unsupported("batched gemv launch failed")) }
  Ok(())
}

///| Launch the batched BF16 GEMV (alias of the generic batched launcher).
pub fn launch_gemv_bf16_batch(kh : KernelHandle, a_dev : UInt64,
                              x_dev : UInt64, y_dev : UInt64, m : Int,
                              k : Int, n : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  launch_gemv_batch(kh, a_dev, x_dev, y_dev, m, k, n, stream)
}

///| Launch fused dual Q4_K GEMV: y0 = A0*x and y1 = A1*x in one launch
///| (gate + up sharing the input vector x). grid.x = M rows.
pub fn launch_fused_gemv_dual(kh : KernelHandle, a0_dev : UInt64,
                              a1_dev : UInt64, x_dev : UInt64,
                              y0_dev : UInt64, y1_dev : UInt64, m : Int,
                              k : Int, stream : UInt64)
  -> Result[Unit, TransportError] {
  let params : FixedArray[UInt64] = FixedArray::make(6, 0UL)
  params[0] = a0_dev
  params[1] = a1_dev
  params[2] = x_dev
  params[3] = y0_dev
  params[4] = y1_dev
  params[5] = k.to_uint64()
  let rc = @ffi.moonku_cu_launch(kh.func, m.reinterpret_as_uint(), 1U, 1U,
                                 32U, 1U, 1U, 0U, stream, params, 6)
  if rc != 0 { return Err(Unsupported("dual gemv launch failed")) }
  Ok(())
}

///| Launch Q6_K GEMV fused with scale + accumulate: y += w * A*x.
pub fn launch_fused_gemv_scaled_add(kh : KernelHandle, a_dev : UInt64,
                                    x_dev : UInt64, y_dev : UInt64, m : Int,
                                    k : Int, w : Float, stream : UInt64)
  -> Result[Unit, TransportError] {
  let params : FixedArray[UInt64] = FixedArray::make(5, 0UL)
  params[0] = a_dev
  params[1] = x_dev
  params[2] = y_dev
  params[3] = k.to_uint64()
  params[4] = w.reinterpret_as_uint().to_uint64()
  let rc = @ffi.moonku_cu_launch(kh.func, m.reinterpret_as_uint(), 1U, 1U,
                                 32U, 1U, 1U, 0U, stream, params, 5)
  if rc != 0 { return Err(Unsupported("scaled-add gemv launch failed")) }
  Ok(())
}

///| PTX source for the device dequantization kernel of a K-quant.
pub fn ptx_for_dequant(kind : FusedKind) -> String {
  match kind {
    Q6K => PTX_DEQUANT_Q6K
    Q4K => PTX_DEQUANT_Q4K
    Q5_0 => ""
    BF16 => ""
    Q8_0 => ""
  }
}

///| Entry-point name for the device dequantization kernel.
pub fn name_for_dequant(kind : FusedKind) -> String {
  match kind {
    Q6K => "dequant_q6k"
    Q4K => "dequant_q4k"
    Q5_0 => ""
    BF16 => ""
    Q8_0 => ""
  }
}

///| Launch a device dequantization kernel: writes the F32 values of the
///| quantized matrix at `a_dev` into the F32 buffer at `out_dev`.
///| grid.x = M rows, blockDim = 256 (one thread per element of a 256-value block).
pub fn launch_dequant(kh : KernelHandle, a_dev : UInt64, out_dev : UInt64,
                         m : Int, k : Int, stream : UInt64)
                         -> Result[Unit, TransportError] {
  let params : FixedArray[UInt64] = FixedArray::make(3, 0UL)
  params[0] = a_dev
  params[1] = out_dev
  params[2] = k.to_uint64()
  let rc = @ffi.moonku_cu_launch(kh.func, m.reinterpret_as_uint(), 1U, 1U, 256U, 1U, 1U, 0U,
                                stream, params, 3)
  if rc != 0 { return Err(Unsupported("dequant launch failed")) }
  Ok(())
}
