# L38 — qwen4exp P2 剩余量化类型融合 GEMV 内核（Q5_K + IQ 系列）

> 上游：L37（qwen4exp 端到端前向 + P1/P2 首版 GPU 加速）、L11（qwen4 兼容性）、
> `docs/evidence/l37-qwen4-gpu-2026-12-17.log`（3.92 s/token 基线）。
> 方法：`moonbit-engine-dev` skill — spec → 判据先于实现 → 小步内核 + 全量对拍。

## 1. 背景与目标

L37 的 P1/P2 首版把 qwen4exp 单 token 从 **34.2 s** 降到 **3.92 s**：

```
calls=1513 fused=353
ms_fused=526 ms_dequant=1900 ms_copy=90 ms_launch=28 ms_read=13 ms_sync=637 ms_unpack=16
```

已融合类型仅 **Q4_K(12)** 与 **Q8_0(8)**。剩余 `ms_dequant≈1.9 s` 主要来自：

- **MoE expert 切片**：IQ1_S(19)、IQ2_XXS(16)、IQ2_XS(17)、IQ1_M(29) 共约 940M 元素/token；
- **全注意力 + shared expert**：Q5_K(13) 共约 400M 元素/token；
- 这些切片目前仍走「CPU 并行反量化 → F32 H2D → `gemv_f32`」；
  且 `q4_gpu_gemv_expert` 尚未接融合 kernel，所有 3D expert 切片都未融合。

本蓝图目标：

1. 为 **Q5_K** 增加融合 PTX kernel（无查表）；
2. 为 **IQ1_S / IQ2_XXS / IQ2_XS / IQ1_M** 增加融合 PTX kernel，
   把 ggml 查表数据一次性常驻设备；
3. `q4_gpu_gemv_rows` 与 `q4_gpu_gemv_expert` 都接入融合路径（expert 上传选中切片的原始字节）；
4. 保持与 host 基线 token 1/2 的逐层 RMS / 最终 RMS / top-10 完全一致，
   并把 `ms_dequant` 压到接近 0（剩余类型回退路径保留）。

## 2. 架构事实（已由 L37 探针验证）

| 类型 | ggml type | 块几何 (elem/bytes) | 说明 |
|---|---:|---|---|
| Q5_K | 13 | 256 / 176 | 注意力 q/k/v/output（10 层）、shared experts（40 层） |
| IQ2_XXS | 16 | 256 / 66 | MoE down 切片为主、部分 gate/up |
| IQ2_XS | 17 | 256 / 74 | 部分 MoE down 切片 |
| IQ1_S | 19 | 256 / 50 | MoE gate/up 切片为主 |
| IQ1_M | 29 | 256 / 56 | 部分 MoE gate/up 切片 |
| Q4_K | 12 | 256 / 144 | 已融合（含 layer 0 expert 切片待接 expert 路径） |
| Q8_0 | 8 | 32 / 34 | 已融合 |

块内公式（与 `ffi/moonkuda_stub.c::ku_dequant_*` 一致）：

- **Q5_K**：`d,dmin`(fp16@0,2) + `scales[12]`@4 + `qh[32]`@16 + `qs[128]`@48；
  元素 `i`：`t=(i&255)>>5`、`group=t>>1`、`half=t&1`、`l=i&31`；
  `sc`/`min` 用 `get_scale_min_k4(t)`；
  `q = nibble(qs[48+group*32+l], half) + 16 * bit(qh[16+l], t)`；
  `value = d*sc*q - dmin*min`。
- **IQ1_S**：`d`(fp16@0)、`qs[32]`@2、`qh[8]`(u16@34)；
  `ib=(i&255)>>5`、`l=(i&31)>>3`、`j=i&7`；
  `idx = qs[ib*4+l] | (((qh[ib]>>(3*l))&7)<<8)`；
  `dl = d*(2*((qh[ib]>>12)&7)+1)`；`delta=(qh[ib]&0x8000)?-0.125:0.125`；
  `value = dl*(iq1s_grid[idx*8+j] + delta)`。
- **IQ2_XXS**：`d`(fp16@0)、`qs[32]`@2；`aux32[1]`=qs 偏移 `4*ib32+4` 的 u32；
  `db = d*(0.5+(aux32[1]>>28))*0.25`；
  `idx=qs[4*ib32+l]`；`signs=ksigns[(aux32[1]>>(7*l))&127]`；
  `value = db*iq2xxs_grid[idx*8+j]*sign(signs,j)`。
- **IQ2_XS**：`d`(fp16@0)、`qs[16]`(u16@2)、`scales[8]`@66；
  `q=u16(qs 偏移 2+8*ib32+2*l)`；`db=(l<2? db0:db1)`；
  `value = db*iq2xs_grid[(q&511)*8+j]*sign(ksigns[q>>9],j)`。
- **IQ1_M**：`qs[32]`@0、`qh[16]`@32、`sc[4]`(u16@48)；
  `d = fp16( (sc0>>12)|((sc1>>8)&0xf0)|((sc2>>4)&0xf00)|(sc3&0xf000) )`；
  `idx = qs[ib*4+l] | ((qhbyte << (l&1?4:8)) & 0x700)`；
  `delta = (qhbyte & (l&1?0x80:0x08)) ? -0.125 : 0.125`；
  `dl = (l<2)?dl1:dl2`，`value = dl*(iq1s_grid[idx*8+j]+delta)`。

## 3. 设计决策

### 3.1 内核形态
- 所有融合 kernel 沿用既有契约：**一个 warp 负责一个输出行**，
  `grid.x = M`、`blockDim = 32`，lane 以步长 32 遍历 K，warp shfl reduce 后 lane 0 写 `y[row]`。
- Q5_K kernel 参数与 Q4_K 相同：`(p_A, p_x, p_y, p_k)`。
- IQ 系列 kernel 参数：`(p_A, p_x, p_y, p_k, p_tab)`，`p_tab` 指设备上的查表 blob 基址；
  kernel 内使用固定的查表偏移。
- 不在内核里做跨行共享内存缓存/向量化：当前目标是去掉 CPU 反量化与 F32 搬运；
  若 profile 显示 IQ kernel 自身成为新瓶颈，再作为后续优化。

### 3.2 设备端查表布局
在 `Q4Gpu` 中分配一个 32 KiB `tab_dev`，初始化时从 C 静态表拷贝并 H2D 一次：

| 偏移 | 内容 | 大小 |
|---:|---|---:|
| 0 | `ku_iq1s_grid[2048*8]` (int8) | 16384 |
| 16384 | `ku_ksigns_iq2xs[128]` (u8) | 128 |
| 16512 | `ku_iq2xxs_grid[256]` (u64，小端 8 字节网格) | 2048 |
| 18560 | `ku_iq2xs_grid[512]` (u64，小端 8 字节网格) | 4096 |

总计 22656 字节；由新增 C 入口 `moonku_iq_tables_fill(host_ptr)` 写入 pinned staging，
再 `pinned_h2d_async` 上传到 `tab_dev`。

### 3.3 原始切片上传与 dispatch
- 新增 `moonku_gguf_raw_expert_ptr`，与 `moonku_gguf_raw_rows_ptr` 对称：
  从 3D 专家张量中把选中 expert 的 `ne1` 行原始字节一次性读入 pinned staging。
- `q4_gpu_gemv_rows` / `q4_gpu_gemv_expert` 统一映射：

| ggml type | kernel handle | 参数数 |
|---:|---|---:|
| 12 Q4_K | `gemv_q4k` | 4 |
| 8 Q8_0 | `gemv_q8_0` | 4 |
| 13 Q5_K | `gemv_q5k` | 4 |
| 19 IQ1_S | `gemv_iq1s` | 5 |
| 16 IQ2_XXS | `gemv_iq2xxs` | 5 |
| 17 IQ2_XS | `gemv_iq2xs` | 5 |
| 29 IQ1_M | `gemv_iq1m` | 5 |

- 3D expert 切片上传后按 2D 行矩阵处理：`m = ne1, k = ne0`；
  `q4_gpu_gemv_expert` 共用同一套 `row_count`/`in_dim` 逻辑（仅数据来源不同）。
- 仍保留缓冲区上限与失败回退：切片超大或 kernel 加载失败时回退 CPU 并行反量化 +
  `gemv_f32`（或者 GPU 初始化失败时整体回退 host C）。

## 4. 验证判据

| 判据 | 测试/通道 | 预期 |
|---|---|---|
| T1 Q5_K kernel | 真实 attention/shared expert 切片 fused vs host 路径；q4full token1/2 | 数值一致/容差内，全前向 top10/RMS 与基线一致 |
| T2 IQ1_S kernel + 查表上传 | 真实 MoE gate/up 切片；q4full | 同上 |
| T3 IQ2_XXS / IQ2_XS | 真实 MoE gate/up/down 切片；q4full | 同上 |
| T4 IQ1_M | 真实 MoE gate/up 切片；q4full | 同上 |
| T5 全前向与回归 | `q4full` token 1/2、`selfcheck qwen4-exp.gidx`、`selfcheck hy-mt3.gidx`、`moon test --target native`、`moon check --deny-warn`、`moon build` | token 1/2 RMS/top10 与 host 基线一致；全 PASS；146/146 |
| 性能 | `q4full` profile | 总耗时相对 3.92 s 明显下降；`fused` 次数接近 1513（LM head 分块除外）；ms_dequant 大幅降低 |

## 5. Tracer Tickets

### T1: Q5_K 融合 kernel（Blocked by: None）
- [x] 新增 `PTX_GEMV_Q5K`（`src/engine/ptx_q5k.mbt`），按 Q4_K 结构 + qh bit 扩展。
- [x] `Q4Gpu` 加载 `gemv_q5k`；rows/expert 路径按 type 13 分发。
- [x] 真实切片与全前向对拍。

### T2: IQ1_S + 设备查表基础设施（Blocked by: T1）
- [x] C 新增 `moonku_iq_tables_fill` + `moonku_gguf_raw_expert_ptr` + FFI 声明。
- [x] `Q4Gpu.tab_dev` 分配/上传/释放；新增 `PTX_GEMV_IQ1S`。
- [x] `q4_gpu_gemv_rows/expert` 接 type 19。

### T3: IQ2_XXS / IQ2_XS（Blocked by: T2）
- [x] 新增 `PTX_GEMV_IQ2XXS` / `PTX_GEMV_IQ2XS`（signs + grid 查表）。
- [x] 接 type 16/17，覆盖 expert 切片。
- [x] 全前向对拍。

### T4: IQ1_M（Blocked by: T2）
- [x] 新增 `PTX_GEMV_IQ1M`（packed fp16 scale + 复用 iq1s 网格）。
- [x] 接 type 29，覆盖 expert 切片。
- [x] 全前向对拍。

### T5: 整合验收与证据（Blocked by: T1–T4）
- [x] q4full token 1/2 与 host 基线 RMS/top10 一致；profile 记录。
- [x] selfcheck qwen4 + hy-mt3、`moon test --target native`、check/build 全绿。
- [x] 写入 `docs/evidence/l38-qwen4-fused-2026-12-17.log`；更新 L37 蓝图/README。

## 6. 回滚

所有改动局限在：
- 新增 PTX 常量/文件（`src/engine/ptx_q5k.mbt`、`src/engine/ptx_iq_fused.mbt`）；
- `ffi/moonkuda_stub.c` 新增 filled tables / raw expert 函数；
- `src/qwen4_forward.mbt` 的 `Q4Gpu` 字段与融合分支；
- 文档/证据。

保留 type 回退：移除对应 dispatch 条目即可回到 CPU 并行反量化 + `gemv_f32`；
不影响既有 dense/SSM/MoE 路径与 L22–L37。

## 7. 验收结果（2026-12-17，证据 `docs/evidence/l38-qwen4-fused-2026-12-17.log`）

- 新增融合 kernel：`gemv_q5k`、`gemv_iq1s`、`gemv_iq2xxs`、`gemv_iq2xs`、`gemv_iq1m`；
  `q4_gpu_gemv_rows` / `q4_gpu_gemv_expert` 均接入，3D expert 切片通过
  `moonku_gguf_raw_expert_ptr` 上传原始字节。
- 1513 次 GPU GEMV 中 **1473 次走融合路径**，仅剩 40 次 F32 router 投影走
  CPU `gemv_f32`；`ms_dequant` 从 ≈1.9 s 降到 **≈42 ms**。
- 额外发现并修复：每切片 `fopen/fclose` 9.7 GB 分片（≈1500 次/token）带来
  ≈0.55–1.3 s 开销；C 侧增加 4 槽 open-handle 缓存（`mk_fopen_cached`）后
  `ms_raw` 从 ≈1.39 s 降到 ≈0.82–1.14 s。
- 性能（native debug，token 1/2）：**2.80–3.36 s / 3.89 s**（L37 首版
  3.92 s / 3.97 s，host 基线 34.2 s / 34.4 s）；token 1 profile：
  `fused=1473 ms_fused=1230–1444 ms_raw=815–986 ms_dequant=42–45`；正确性：
  每层 RMS / 最终 RMS / top-10 与 host 基线逐项一致。
- 后续瓶颈：现在约 2.0 s 在 GEMV 之外的 host 侧（PLE/SSM/attention 等
  MoonBit 编排），raw 读取约 0.8–1.1 s；可作为下一片 L39 优化目标。
