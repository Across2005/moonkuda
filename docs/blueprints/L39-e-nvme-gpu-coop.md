# L39 — E 盘 NVMe 与大模型推理的 GPU 协同（下一层优化蓝图）

> 日期：2026-12-17 · 基线：HEAD `2dcd2a6`（L38 已推送）
> 上游：L37/L38 qwen4exp 前向与全量融合 GEMV；L25 流枢纽 / plane_dev；
> L28/L29–L36 Windows 块层 / KV tier / 会话快照。
> 方法：`moonbit-engine-dev` skill — profile → 判据 → 垂直切片 → 逐层对拍。

## 0. 当前实测基线（L38）

qwen4exp（Qwen4-35B-A3B，两分片 9.75 + 11.52 GB）单 token：

```
MODEL: arch=qwen4exp trunk=40 dim=2048 experts=256/8 vocab=248320 ple=1 kpool=4 gpu=true
Q4 PROFILE: calls=1513 fused=1473 bytes=13150191616 ms_fused=1444 ms_raw=986
            ms_dequant=45 ms_copy=75 ms_launch=23 ms_read=11 ms_sync=346 ms_unpack=17
Q4 FULL: PASS ms=2797–3360（token 1 波动）；token 2 ≈3890 ms
```

- 权重供给：约 **2 GB/token** 原始量化字节从 E: 分片同步读取（47 个 token 无关
  张量 + 40 层 × 8 专家切片；实测约 2–2.5 GB/s 有效带宽，**没有和 GPU/主机计算重叠**）。
- GPU GEMV 内核 + 拷贝 + 等待：`ms_fused - ms_raw ≈ 0.4–0.6 s`；1513 次独立
  GEMV/stream sync。
- host 侧非 GEMV 编排（PLE/SSM delta/attention/HC/MoE 路由与激活）：约 **1.3–2.0 s**，
  是当前最大的单项。
- F: 已退出；活跃数据面只有 E:（内部 NVMe SKHynix 1TB，约 691 GB 空闲）。
  不再把任何热路径放到移动硬盘。

### 0.1 硬件事实与约束

| 资源 | 事实 | 结论 |
|---|---|---|
| RTX 5060 Laptop 8 GB | pinned H2D ≈ 23–26 GB/s；D2D ≈ 148 GB/s；空闲约 4.4–4.6 GB | GPU 计算不是瓶颈；显存适合做权重热层 |
| 主机 RAM 15.7 GB | 空闲约 4 GB | 可做 pinned ring + 中型 host cache，不能整模型常驻 |
| E: NVMe 1 TB | 内部盘，Windows NTFS；不可像 Linux MFlashKV 那样裸驱 NVMe；当前同步随机切片约 2 GB/s | 用 Win32 异步/多并发读 + 对齐大块读，做容量层 |
| qwen4exp 权重 | token 无关约 **1.7 GB** raw；每 token 活跃专家约 **0.25 GB** raw | 1.7 GB 可常驻 VRAM；专家按需流式/缓存 |
| 现有资产 | L25 C reader（2 线程/48 槽预 pin 环）、plane_dev（Tier0–3）、block_store/kv_tier | 复用接口思想，泛化到 qwen4 与 E: NVMe |

## 1. 目标与架构：E 盘、RAM、VRAM 各干什么

```
E: NVMe（容量层，不可变 GGUF 分片 + 冷 KV/快照）
  │  ① Win32 重叠 I/O / IOCP 多队列 reader（不碰 CUDA）
  │     预 pin 槽环 + 对齐大块读 + 合并连续切片 + QD≥8–16
  ▼
RAM（主机缓存层）
  │  ② pinned staging ring（DMA 直发）+ 可选专家 LRU 缓存（不 pin 的普通页）
  │  async H2D 到 copy stream，和 GPU 计算/下一批 I/O 并行
  ▼
VRAM（GPU 热层）
  │  ③ Tier0：token 无关权重常驻（约 1.7 GB raw）
  │     Tier1：活跃/高频专家 raw 切片 LRU + 激活、KV/SSM 状态
  │     Tier2：host cache（RAM）   Tier3：E: 分片
  ▼
GPU kernels
  ├── 已就绪：Q4_K/Q8_0/Q5_K/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M 融合 dequant+GEMV
  └── 下一层：把 host 侧 PLE/HC/SSM/attention/MoE 编排也下沉设备，减少 D2H/sync
```

核心原则：

1. **E: 只做容量，不做逐 GEMV 的同步热读**：一次 token 启动时把 token 无关权重
   （或按层窗口）异步预取；MoE top-8 确定后把该层 24 个专家切片一次性批量入队，
   由多个 I/O 槽并发返回；GPU 侧消费已到达的槽，不等单次 `fseek/fread`。
2. **VRAM 优先放复用最高的东西**：qwen4 的 token 无关权重约 1.7 GB raw，8 GB
   显存下完全可常驻（动态按 `mem_get_info` 预算，保留 KV/激活/scratch 余量）；
   常驻后每 token 只剩活跃专家约 0.25 GB 需要从 E: 取。
3. **RAM 只做 staging 和小 LRU**：pinned ring 给 H2D DMA；普通 host cache 缓存
   跨 token 高频专家（命中就不碰 E:）。不追求整模型（20.5 GB）进 RAM。
4. **GPU 做计算与激活驻留**：权重在 device 后 GEMV 直接读 device 指针；中间激活
   尽量留在 device，只有路由/logits 等必须的点回 host（后续可进一步减少）。
5. **模型无关抽象**：E:/RAM/VRAM 三层与 reader/plane 接口按切片描述符工作，
   qwen4、hy-mt3、qwen35 共用；不写死层数/专家数/张量名。

## 2. 优化目标（按优先级）

### P0 — 量清每一毫秒（前置）
- 在 `q4_forward_token` 增加阶段计时：PLE、HC、attention、SSM、MoE 路由/专家、
  LM head、host 激活数学、I/O 等待；把 L38 的“约 1.3–2.0 s host 侧”拆开。
- 建 E: NVMe 读取基准：单线程/多线程 × 4 KiB/256 KiB/1 MiB/16 MiB ×
  普通 ReadFile / overlapped / `FILE_FLAG_NO_BUFFERING`，记录 GB/s 与 IOPS；
  确定 reader 队列深度、块大小、对齐与线程数的最优区间。
- 判据：证据日志记录各阶段 ms 与 E: 吞吐曲线；不改数值路径。

### P1 — 异步读取 + 预取流水线（E: ↔ pinned ring ↔ GPU）
- 泛化 C reader：多工作线程 + IOCP/overlapped 读，固定 descriptor（分片路径、
  offset、len、slot），多槽并行在飞；worker 线程零 CUDA；pinned 槽可直接
  `pinned_h2d_async`。
- 大块合并：同张量连续多行/同专家 gate+up/down 若在文件相邻则合并读；避免
  1513 次独立同步小读；目标 QD≥8、平均读块 ≥0.5–1 MB。
- 层内流水：SSM/attention 的 token 无关权重按层预取（提前 1–2 层）；MoE 路由
  top-8 后一次 post 该层所有专家切片，GPU 按“专家三元组就绪”顺序计算，
  下一批 H2D 与当前 kernel 重叠。
- 判据：q4full token 1/2 的 RMS/top10 与 L38 基线逐位一致；暴露的 I/O 等待
  （profile 中 raw+sync 的重叠后串行部分）下降 ≥50%；全套测试继续绿；
  F: 不参与任何热路径。

### P2 — qwen4 权重的 VRAM 常驻层（Tier0/Tier1）
- 模型加载时按可用显存动态规划：token 无关切片（约 1.7 GB raw）一次性上传
  VRAM 常驻（类似 hy-mt3 的 Tier0）；若显存不足按层分组/降级为 Tier2。
- 每 token 只从 E:/host cache 取活跃专家切片；可选 VRAM 专家小 LRU（重复 token
  命中即 O(1)）；host RAM 做二级专家缓存（跨 token）。
- 判据：warm token 的 E: 读取量从 ≈2 GB 降到 ≈0.25 GB（或命中缓存后更低）；
  token 1（冷）与 warm token 分别记录；RMS/top10 仍与 host 基线一致；显存预算
  不越界、无泄漏（`q4_forward_free` 回归）。

### P3 — host 侧编排下沉 GPU（消除 1.3–2.0 s host 项）
优先级按 profile 排序：
1. **Attention/SSM/PLE 的 host MoonBit 循环**（q4_attention_step 的 Q/K/V 归一化、
   RoPE、score/softmax/加权；q4_ssm_step 的 conv/l2norm/delta 递推/sigmoid gate；
   q4_ple_step_core 的大矩阵/卷积）→ 设备 kernel；
2. **HC mix/combine、MoE 路由 softmax/top-8/权重归一、SwiGLU/shared gate、RMS**
   设备化；把 elementwise 融合进同一 kernel，减少中间 buffer；
3. **减少 GEMV 级 D2H/sync**：激活留在 device，同一层内可并行的 GEMV（q/k/v、
   gate/up、shared/expert）批量排到同一 stream，用 event 汇合；
4. LM head 输出只回传 top-k。

判据：host 侧非 I/O 时间从约 1.3–2.0 s 压到 <0.2 s；q4full warm token 目标
**≤0.5 s/token（≥2 tok/s）**，拉伸目标 0.25 s（4 tok/s）；每个下沉算子先用 host
oracle 对拍，selfcheck C1–C5 与 146 测试保持。

### P4 — 长上下文与服务化（随后）
- QSA `pos>=4`：indexer q/k 投影、pooled keys、top-k 池选择与 tail 拼接
  （L37 遗留 T6）；长上下文 KV 热页在 VRAM、冷页经 L28–L36 的 4 KiB 块层落 E:
  NVMe（E: 随机 IOPS 远高于 F:，才有实用价值）。
- 多 token prefill/decode、prefix/session cache 复用；服务面 `/v1/completions`
  的 qwen4 路由、model swap（E: 上多模型按需载入）；batch 调度。

## 3. 判据与预算表

| 项目 | 当前（L38） | P1 后目标 | P2 后目标 | P3 后目标 |
|---|---:|---:|---:|---:|
| E: raw 读取量/token | ≈2 GB | ≈2 GB 但隐藏等待 | ≈0.25 GB（Tier0 常驻后） | ≈0.25 GB/命中缓存更低 |
| 暴露 I/O 等待 | ≈0.8–1.1 s | ≤0.4 s | ≤0.1 s | ≤0.05 s |
| GPU GEMV + copy/sync | ≈0.4–0.6 s | 同左（重叠后略降） | 同左 | 激活驻留/批量后目标更低 |
| host 编排 | ≈1.3–2.0 s | 同左 | 同左 | <0.2 s |
| q4full token 1（冷） | 2.8–3.4 s | ≤2.2 s | ≤1.5 s | — |
| q4full warm token | 2.8–3.9 s | ≤2.2 s | ≤1.2 s | **≤0.5 s**（拉伸 0.25 s） |

硬门禁：`moon check --target native --deny-warn` exit 0、`moon build` exit 0、
`moon test --target native` 146/146、`selfcheck qwen4-exp.gidx` 与
`selfcheck hy-mt3.gidx` 全 PASS、qwen4 token 1/2 的逐层 RMS/最终 RMS/top-10
与 host 基线一致。所有新增流水在不可用/显存不足时回退现有同步路径，不破坏
qwen35/hy-mt3/L22–L38。

## 4. Tracer Tickets

### T0：阶段 profile 与 E: NVMe 基准（Blocked by: None）
- [x] `q4_forward_token` 分阶段计时（PLE/HC/attn/SSM/MoE/LM/host）；
- [x] E: 读取基准脚本/日志（线程数 × 块大小 × API × QD）；
- [x] 证据 `docs/evidence/l39-io-profile-2026-12-17.log`。

### T1：通用异步切片 reader（Blocked by: T0）
- [x] C 侧多线程/多槽 reader（IOCP 或 overlapped ReadFile）+ pinned 槽；
- [x] MoonBit descriptor API：post/wait/reclaim/ptr；线程体零 CUDA；
- [x] 单测：并发读写、槽回收、错误传播、UTF-8 路径；无残留文件。

### T2：层内批量预取与 H2D/计算重叠（Blocked by: T1）
- [x] qwen4 逐层权重预取（1–2 层 ahead）与 MoE 24 切片批量入队；
- [x] 双缓冲：读 slot N+1 与 H2D/kernel N 并行；
- [x] q4full token 1/2 对拍与 profile 证据。

### T3：qwen4 Tier0 VRAM 常驻 + 专家缓存（Blocked by: T2）
- [ ] token 无关切片驻留（动态预算/回退）；warm token 只流式取专家；
- [ ] host RAM 专家 LRU + 可选 VRAM 专家 LRU；
- [ ] 显存泄漏/回退测试，证据 `docs/evidence/l39-vram-tier-2026-12-17.log`。

### T4：host 编排 GPU 下沉（Blocked by: T3 或并行）
- [x] PLE key/value 走 fused BF16 GEMV（`gemv_bf16`），消除 host 21M-MAC；
- [x] `q4_delta_step` 四遍→两遍融合（与 DeltaState::step 位级等价）；
- [x] SSM delta 状态常驻 GPU：转置布局合并访存两遍 kernel（`PTX_Q4_DELTA_STEP`），
      每层 2 MiB 设备状态（30 层 60 MiB），`q4_state_new/free` 生命周期与
      `MOONKUDA_Q4_DELTA_GPU=0` 回退；`ssm` 1073→127–153 ms，token 1 968–1390 ms /
      token 2 985 ms；
- [ ] SSM 其余 host 段（conv1d/SiLU、q/k l2norm、gated norm）与 HC/attention/MoE
      算子继续下沉/融合；激活驻留与 GEMV 批处理；T3 Tier0 VRAM 常驻；
- [ ] 目标 warm token ≤0.5 s（当前 ≈0.97–1.39 s）；证据日志与蓝图回填。

### T5：长上下文 / 服务化（Blocked by: T4）
- [ ] QSA `pos>=4` indexer/pooled-key；E: 冷 KV 页（4 KiB 块层）；
- [ ] prefill/decode、session/prefix cache、服务面接线。

## 5. 风险与回退

- **Windows I/O 语义**：`FILE_FLAG_NO_BUFFERING` 要求 4 KiB 对齐、长度对齐；先基准
  验证，再决定是否启用；普通 buffered overlapped 读作为 fallback。
- **显存不足/其他进程占用**：Tier0 常驻前读 `mem_get_info`，按预算裁剪，失败回退
  同步流式路径；绝不静默 OOM。
- **GPU 算子下沉正确性**：每个 kernel 先有 host oracle / 最小区块对拍，再替换；
  保持 selfcheck C1–C5 与既有 146 测试全绿。
- **模型通用性**：Tier/预取接口按张量切片元数据驱动，不改 hy-mt3/qwen35 现有
  plane_dev 数值路径；新路径默认仅 qwen4 开启并逐步推广。
- **回退**：所有流水线可由环境变量/配置开关关闭，回到 L38 已验证的同步融合路径。

## 附录 A：MFlashKV 源码再核对与可借鉴点（2026-12-17）

源码：本地 `E:/A3.8/reference/MFlashKV`（HEAD `839b452`，与 GitHub `MiniMax-AI/MFlashKV`
main 一致；MIT）。重点文件：`include/mflashkv/{batch.hpp,cuda.hpp,lru/cuda.hpp}`、
`src/cuda/{batch.cuh,batch_kernels.cu,local.cuh,local_host.cc,host.cc,queue.cuh}`、
`lru/cuda/{lru.cuh,lru.cu}`、`target/{mflashkv_target.c,dma_slots.h,target_hbm.c}`。

核心事实（与 L39 的对应）：

1. **不是把 SSD 当 HBM，而是「提前知道要读哪块 + 批量异步 + 计算重叠」**：
   `IoBatch` 描述一批 4 KiB 块请求；`submit_batches` 先发第一波（每 link ≤ depth-1），
   `finish_batches` 收第一波并继续后续波；应用在 submit 与 finish 之间插入独立计算。
   → L39 P1 的 submit/finish 双阶段 queue + 层内批量入队直接采用这个节奏。
2. **请求/计数/结果放设备内存，descriptor 与 CUDA Graph 可重放**：
   `RequestView{items,count,capacity}` 中 `count` 是设备标量，`IoStatus` 64 B 对齐
   五态（Pending/Success/NvmeError/TransportError/NotCompleted）；同构图更新设备
   输入即可重放。→ L39 reader 用固定 descriptor 槽与状态数组，避免每请求重建对象。
3. **4 KiB 对齐固定页 + 预分配槽**：每块正好 4096 B，payload 地址由调用方提供、
   固定 slot 池；local 路径 GPU 直接写 NVMe SQ/门铃（`st.global.mmio` + `fence.sys`），
   16 warps 用 TMA/`cp.async` 从 staging 拷到应用地址；`ReadPolicy::{Fused,Pipelined}`
   控制 CQ 快照后合并拷贝 vs 完成即拷。→ Windows 不能做 GPU 门铃直驱，但可用
   **固定 4 KiB/切片 descriptor + overlapped/IOCP 多槽 + pinned staging** 复刻其
   批量与重叠语义（L39 T1/T2）。
4. **PureLRU 是设备端精确 LRU 元数据**：应用拥有 payload；`access_lru` 一次
   cooperative kernel 完成命中保持、miss 取最老未引用槽、按输入序更新 recency，
   返回 slots/misses/evicted_keys；`lru_view[key]` 设备端只读查询。它不做 I/O。
   → L39 T3 的专家/KV 热池可先做 host+device 一致的 key→slot LRU；若后续把调度
   也放设备，可直接借其「元数据在 GPU、填充由应用负责」的边界。
5. **模型架构协同是前提**：M4 用 MSA2 提前两层给出 KV block 选择，才能在算当前层
   时预取后两层；这是模型训练出的选择器，不是通用猜测。qwen4 的 QSA indexer
   (`indexer.head_count/top_k`) 是长上下文 KV 选块的对应物（L39 P4）；MoE top-8
   专家无法在 router 计算前预知，所以 qwen4 的等价策略是 Tier0 常驻 + 同层 24 切片批量
   + host/VRAM LRU，而非跨层专家预测。
6. **硬件边界**：上游需要 Linux `mflashkv_target.ko` 独占 NVMe 控制器（卸载 native
   nvme、无文件系统），或 Hopper+ + DOCA GPUNetIO/RoCEv2、Ascend 950 UDMA；
   Windows NTFS + RTX 5060 不能装载该内核模块，也不能无驱动地映射 NVMe doorbell。
   因此 MoonKUDA 借「思路与协议形态」，不直接移植 target/内核代码；E: 走 Win32
   文件接口的异步 reader。

## 8. 执行进展（T0–T2，2026-12-17，证据 `docs/evidence/l39-io-profile-2026-12-17.log`）

- **T0**：新增 Q4 PHASES 分阶段计时；E:\ NVMe 随机切片基准：
  1T≈0.7 GB/s，8–16T/256KiB–1MiB≈2.4–3.0 GB/s。
  瓶颈排序：SSM≈1.4–1.7 s、PLE≈0.7 s、MoE≈0.5–0.7 s、HC≈0.3 s、
  LM≈0.1–0.2 s、attention≈0.05–0.15 s；GPU 融合 GEMV 仅≈0.4–0.5 s。
- **T1**：`slice_reader`（C `moonku_reader_init_n/wait/done/copy_out` +
  UTF-8 `CreateFileW`；MoonBit `@engine.SliceReader`），单测 L39 T1 通过；
  `moon test --target native` 147/147。
- **T2**：qwen4 token-independent 行切片（513 个，6 槽 × ≈14 MiB）与
  MoE expert 批次（每层 24 切片，32 槽 × ≈0.6 MiB）预取接入
  `q4_gpu_gemv_rows/expert`，`MOONKUDA_Q4_PREFETCH=0` 可关闭。
  A/B（同会话 token 1）：3.56 s → **3.25–3.41 s**；暴露 `ms_raw` 878→**0 ms**，
  `pref_hits=513/0 misses`、`exp_hits=960/0 misses`、预取等待 `ms_wait=2 ms`；
  token 1 RMS/top10 与 host 基线一致。
- **T4 部分（2026-12-17 续）**：
  - PLE `ple_key`/`ple_value`（BF16）改走 `PTX_GEMV_BF16` 融合 GEMV，
    `ple` 阶段 692 ms → **32 ms**；不再每次 token 物化 21M F32 权重做 host matvec；
  - SSM delta 用 `q4_delta_step` 将 decay+k-dot、update+q-readout 合为两遍
    （与旧 `DeltaState::step` 位级等价），`ssm` 阶段 1369 ms → **1069 ms**；
  - 结果：token 1 **2281–2297 ms**（3150→约 2.3 s），token 2 **2828 ms**；
    token 1 top-10 逐项一致，RMS 1.803554 vs 1.8035547（相对差 3.9e-7，
    来自 BF16 GPU warp 归约顺序，容差 1e-5 内）；`pref_hits=513/2 misses`
    （PLE 两个大切片暂不进预取槽）、`exp_hits=960/0`；
  - token 2 冷专家切片下 `ms_wait=702 ms`，说明 host 变快后 I/O 重新暴露，
    下一步可扩专家预取/滑窗口或做 Tier0 常驻。
- **T4 续：SSM delta 设备常驻（同日）**：`ptx_q4_delta.mbt` 转置状态两遍 kernel、
  每层 2 MiB × 30 层设备状态、`q4_state_free` 生命周期与 `MOONKUDA_Q4_DELTA_GPU=0`
  回退开关；同会话 A/B token 1 1546→**968 ms**（ssm 751→**153 ms**），token 2 985 ms；
  top10 与 host 基线一致（RMS 相对差 ≤3e-7）；selfcheck C1–C5 PASS、147 测试通过。
  证据追加于 `docs/evidence/l39-io-profile-2026-12-17.log` §4.2。
- **下一步（待续）**：SSM 其余 host 段（conv1d/SiLU、l2norm、gated norm）与 HC/MoE/
  attention 编排继续下沉或合并 GEMV 启动减少 stream_sync（当前 1515 calls /
  ms_sync≈350 ms）；T3 Tier0 VRAM 常驻（PLE 两张大切片与热专家）；T5 QSA 长上下文 /
  服务化。
