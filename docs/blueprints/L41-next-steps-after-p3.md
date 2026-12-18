# L41 — P3 之后的下一步规划：MoE 设备流水线、I/O 抖动与长上下文（2026-12-17）

> 基线：HEAD `ccf46f9`（main 与 GitLink master 已同步，L40 P1–P3 已推送）
> 现状：qwen4exp `q4full` warm token 1 **0.30–0.47 s/token**（token 2 ≈0.47 s），
> 147/147 测试、qwen4exp/hy-mt3 selfcheck C1–C5 PASS；hy-mt3 纯 GPU decode 2.91 tok/s。
> 方法：profile → 单点判据 → 最小可回退切片 → 逐层对拍（top10/RMS/selfcheck/147 测试）。

## 0. 当前画像与下一步瓶颈排序（qwen4exp token 1，297 ms 那次）

```
Q4 PHASES: embed=0 ple=3 hc=60 attn=14 ssm=62 moe=150 lm=15   (sum≈304ms)
Q4 PROFILE: calls=1435 fused=1395 syncs=725 bytes=13234077696
            ms_fused=136 ms_raw=0 ms_dequant=0 ms_copy=25 ms_launch=11
            ms_read=4 ms_sync=76 ms_unpack=18 tier0_mb=1464 t0_hits=475
            pref_hits=0 pref_misses=0 exp_hits=960 exp_misses=0 ms_wait=1
```

- 已消除：CPU 反量化（`ms_dequant=0`）、row 预取 I/O（Tier0 1.46 GB，475 切片命中）、
  SSM delta host 递推、HC/SSM host sigmoid 大循环。
- 当前主要项：
  1. **moe≈150 ms**：仍包含 240 次左右 MoE 相关 sync（每层 router 1 + gate/up 1 + down 2 +
     shared pair 1 + shared down 1），以及 host 侧 SwiGLU（8×512）与加权累加（8×2048）；
     gate/up 结果 D2H→host 激活→H2D→down 结果 D2H→host 累加，存在多轮往返。
  2. **E: 冷专家读抖动**：warm `ms_wait≈1 ms`，但冷缓存/测试后再跑可到 `ms_wait=50–207 ms`
     （token 1 总时 484–703 ms；token 2 曾 702 ms）。Tier0 1.46 GB 顺序加载也会挤占 OS 缓存。
  3. **hc≈60 ms / ssm≈62 ms**：大头已上 GPU，剩余是每层多次小 kernel 同步（HC mix 80、
     SSM conv 30、gnorm 30）、HC grouped_norm、SSM l2norm/qkv 拆分/拷贝等 host 小循环，
     以及 down_inject/up、qkv_gate/beta_alpha/ssm_out 的逐层 GEMV sync。
  4. **lm≈15 ms**：21 个 12288-row 分块各自 D2H 后 host 插入式 top-10；可只回传 top-k。
  5. **功能边界**：qwen4exp 仅 `pos<4`；prefill 逐 token 重算；GIDX MoE 未接入 HTTP
     full-stack；hy-mt3 读链仍是 2.9 tok/s 瓶颈。

## 1. 下一阶段开发计划（按 ROI 排序）

### P0 — 固定 release 基线与细分计时（前置）

- 增加细分 profile（可用临时计数或字段）：
  - MoE：router / gate+up / SwiGLU host / down / host 累加 / epref wait；
  - HC：grouped_norm / down_inject / up / mix kernel / inject 拷贝；
  - SSM：conv / l2norm+copy / delta / gnorm / ssm_out；LM：chunk GEMV vs top-k。
- 跑一次 release 构建基线（当前日常为 debug），记录 `q4full token 1/2` 与 phase ms，
  确认哪些 host 微循环在 release 下已可忽略，避免过度优化。
- 判据：细分计时之和覆盖 297 ms 的 >90%；改动前后可逐项对比；不改变数值输出。

### P1 — MoE 全设备流水线（最大单项，目标 moe 150→<80 ms）

目标：每层 routed experts 的 gate/up → SwiGLU → down → 加权累加留在设备上，只在最后回传
`acc[dim]`；shared expert 也尽量并入同一批 stream 发射。

1. 扩大/复用设备工作区：`max_y` 从 12288 提高到 16384 浮点（y_dev/y_stage 仅增 16 KiB；
   `q4_moe_experts_batch` down 分组可从 6+2 合并为 8 一次），或新增专用 MoE 输出缓冲。
2. 新 kernel `q4_moe_swiglu`（PTX）：输入 gate/up 的 16 个 device 结果（8×512×2），
   原地写 8×512 act：`act = silu(gate) * up`；替代 host SwiGLU 与 2 次 D2H/H2D。
3. 新 kernel `q4_moe_accum`（PTX）：输入 8 个 down 结果与 8 个权重（权重随 batch 上传一个
   小 device 数组），输出 `acc[dim] = Σ_j w_j * down_j`；替代 host 加权累加与 16k 浮点 D2H。
4. 全部操作在**同一条 stream 连续发射**：x 上传一次 → 16 个 gate/up kernel →
   `q4_moe_swiglu` → 8 个 down kernel → `q4_moe_accum` → **1 次 D2H + 1 次 sync/层**
   （流顺序保证复用 y_dev 安全）；shared expert 的 gate/up/down/累加也尝试并入同一 batch。
5. 回退开关：`MOONKUDA_Q4_MOE_DEV=0` 回到现有 `q4_moe_experts_batch` + host SwiGLU/累加；
   保留 `MOONKUDA_Q4_BATCH=0` 的逐专家路径。
- 判据：每层 MoE sync 1–2 次（总 syncs 725→约 450 以下）；`moe` <80 ms；token 1 目标
  **≤220 ms**；top10 一致，RMS 相对差 ≤2e-7，147/147 与 selfcheck 全过。

### P2 — E: 专家读抖动与 Tier0 加载优化

1. **专家预取扩容**：把 `epref` reader 从 6 workers/32 槽提升到 12–16 workers/64 槽
   （pinned 约 64×0.6 MB≈38 MB 可接受），降低单层 24 切片的首包延迟；`q4_epref_post`
   可把下 1–2 层的静态切片提前？— router 依赖前一层输出，只能当前层 top-8 后立即 post。
   先测 worker 数与 `ms_wait` 曲线（E: 基准 8–16 线程≈2.4–3.0 GB/s）。
2. **Tier0 并行加载**：`q4_tier0_attach` 目前逐切片 sync 读 1.46 GB；改用 `SliceReader`
   多槽多 worker（6–8×14–34 MB）流水读 + 批量 H2D/事件 sync；或首 token 前懒加载。
   判据：q4full 进程启动到 MODEL 行时间下降；`Q4 FULL ms` 不回归。
3. **VRAM 专家小 LRU（可选）**：Tier0 1.46 GB 后仍余约 3 GB 空闲显存；用其中 ~1–1.5 GB
   做跨 token 热点专家切片缓存（LRU/clock，按 key→device ptr），未命中才走 `epref`；
   对连续 decode（同会话多 token）降低冷专家等待；单 token 进程无收益，需用多 token 会话
   或新增连续 decode 测试验证。开关 `MOONKUDA_Q4_ELRU=0` 回退。
- 判据：连续 decode 的 `ms_wait` 明显下降；冷 token 的峰值等待下降；显存不越界，
  `q4_gpu_free` 释放额外缓冲；数值不变。

### P3 — 剩余 host 小算子与 LM top-k 设备化（目标合计再省 ~25–40 ms）

1. HC `q4_grouped_norm` kernel：对 `res_hc [hc*dim]` 按 dim 分组 RMS + `norm_w`；与现有
   `q4_hc_mix` 对应，替代 host 80×8192 标量循环；注意结果要保持 `q4_gemv` 输入在 x_dev。
2. SSM 小 kernel：q/k 从 conv_out 拆分并做逐头 l2norm；可合并进 `q4_ssm_conv` 的后续
   kernel 序列，减少 host `Array` 拷贝；`ssm_out` 仍走 Tier0 gemv。
3. LM top-k/argmax device kernel：对每块 `y_dev[rows]` 做阈值/top-10 归并，只回传 10 个
   `(id,val)`（`output.weight` 21 分块）；避免 21 次全量 D2H 与 host 248k 插入排序。
   判据：`lm` 15→<8 ms；top10 精确一致；可与 P1 同步批次管线共用。
4. attention 短窗口（14 ms）已小；仅在 P4 长上下文一起改。

### P4 — T5 功能面（长上下文 / 服务化 / 并发）

1. qwen4exp QSA `pos>=4`：indexer 头计算、pooled keys、top-k 选择与稀疏 KV 读取；
   先与 host oracle 逐 token 对拍，再接 `q4full` 多 token decode。
2. E: 冷 KV 4 KiB 块层（沿用 L28–L36 block_store/kv_tier），只在稀疏选块后按块读取。
3. prefill：prompt 批量 GEMM / 增量 KV，避免逐 token 重算 O(n²)；评估 CUDA Graph
   （在 P1/P3 把 dynamic host 编排/同步压缩后再做才有意义）。
4. qwen4exp GPU full 前向接入 HTTP 服务/catalog（当前服务对 GIDX 仍走旧探针范围）；
   session/prefix cache 与自洽性契约覆盖。

### P5 — hy-mt3 读链与跨模型复用

- 把 L39 T1 多线程异步 slice reader 复用到 hy-mt3 权重 plane（当前 2.91 tok/s 受 `E:`
  1.064 GB/token 专家流量限制；本机 warm-disk 硬顶约 4.7 tok/s）；调 worker 数/1 MiB
  合并读/host cache，目标 3→4+ tok/s；不改变既有数值路径与快照契约。
- 把 Tier0/小 kernel/批处理方法抽象为 engine 侧通用接口，避免只为 qwen4exp 写死。

## 2. 性能充沛主机的适配（后续）

- 在 README 的分档预测基础上，增加按 `mem_get_info` 动态预算：显存充足时 Tier0 扩大为
  全权重常驻 + 激活驻留 + 专家常驻；否则保留当前 1.46 GB Tier0 + epref/LRU 回退。
- 先在可用的 ≥32 GB / HBM 主机（云租或本地）实测 release 单流吞吐，校准预测区间
  （qwen4exp 现实 100–500 tok/s、hy-mt3 80–400 tok/s 的区间需以实测替换推算）。
- 多流/连续批处理与 KV 内存管理进入 P4 之后再评估。

## 3. 风险与回退

- 所有新增路径：环境开关可关（`MOONKUDA_Q4_MOE_DEV=0`、`MOONKUDA_Q4_ELRU=0`、
  既有 `PREFETCH/TIER0/BATCH/DELTA_GPU/AUX=0`）；失败回退现有路径。
- 门禁：`moon check --target native --deny-warn`、`moon build --target native`、
  `moon test --target native` 147/147（注意并行测试显存，已由惰性初始化修复）、
  `selfcheck qwen4-exp.gidx` / `hy-mt3.gidx` C1–C5、`q4full token 1/2` top10 与 RMS 容差。
- 不改变既有 dense/SSM/qwen35/hy-mt3 数值路径；不把 F: 移动硬盘加入热路径。
