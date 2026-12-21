///| Fused quantized GEMV kernels (R1-02): the device reads quantized weight
///| bytes and does the dot product, so the host never materializes F32 weights.
///|
///| Launch contract (same as the existing F32 gemv in src/kernels.mbt):
///|   - one warp per output row; grid.x = M (number of output rows)
///|   - blockDim = 32 (bx = 32), gy = gz = by = bz = 1, smem = 0
///|   - lanes stride over K by 32, warp-reduce with shfl.sync.down.b32
///|   - lane 0 writes y[m]
///|   - params: p_A (device ptr to the quantized matrix), p_x, p_y, p_k (u32)
///|
///| ggml layout: matrix is [K, M] with ne0 = K fastest-varying, so output
///| row m starts at byte m * (K / 256) * block_bytes (K-quants) and at
///| byte m * K * bytes_per_value (BF16).


///| PTX source for a fused kind.
pub fn ptx_for_fused(kind : FusedKind) -> String {
  match kind {
    Q6K => PTX_GEMV_Q6K
    Q4K => PTX_GEMV_Q4K
    Q5_0 => PTX_GEMV_Q5_0
    BF16 => PTX_GEMV_BF16
    Q8_0 => PTX_GEMV_Q8_0
  }
}

///| Kernel entry-point name for a fused kind.
pub fn name_for_fused(kind : FusedKind) -> String {
  match kind {
    Q6K => "gemv_q6k"
    Q4K => "gemv_q4k"
    Q5_0 => "gemv_q5_0"
    BF16 => "gemv_bf16"
    Q8_0 => "gemv_q8_0"
  }
}

///| Enum variants are read-only values in this MoonBit version, so the fused
///| kinds are constructed through these helpers.
pub fn kind_bf16() -> FusedKind { BF16 }

pub fn kind_q8_0() -> FusedKind { Q8_0 }

pub fn kind_q6k() -> FusedKind { Q6K }

pub fn kind_q4k() -> FusedKind { Q4K }

pub fn kind_q5_0() -> FusedKind { Q5_0 }
///| Kernel kinds with a fused dequant path (R1-02).
pub enum FusedKind {
  Q6K
  Q4K
  Q5_0
  BF16
  Q8_0
}

///| Bytes per element and bytes per block for each fused kind.
///| (elements per block, bytes per block); BF16 is 1 element per block.
pub fn fused_geom(kind : FusedKind) -> (Int, Int) {
  match kind {
    Q6K => (256, 210)
    Q4K => (256, 144)
    Q5_0 => (32, 22)
    BF16 => (1, 2)
    Q8_0 => (32, 34)
  }
}
