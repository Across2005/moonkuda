# L45 — Tier1 命中率与 prefill 优化规划（批处理 prefill / 量化 GEMM / FlashAttention / KV 分页）

> 日期：2026-12-21
> 基线：`main` / `origin` / `gitlink` 同步于 `89d14c3`；176/176 测试通过，`tools/check_l42_rules.py` PASS。
> 目标硬件：Windows / i7-14650HX / 15.7 GB RAM / RTX 5060 Laptop 8 GB / E: NVMe（与现有证据同机）。
> 现有证据：`docs/evidence/gemma4-gpu-2026-12-21.log`、`docs/evidence/medgemma-26b-gpu-2026-12-21.log`、`docs/evidence/l44-nanbeige-q8-bench-2026-12-19.log`、`docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log`。

## 0. 目标与非目标

目标（按优先级）：

1. **Tier1 命中率与流式供给**：降低大 MoE 模型 decode 的 Tier1 miss / eviction / NVMe 等待，提升 Gemma4 QAT、MedGemma 2 26B、MiniCPM5、Hy-MT3 在 8 GB VRAM 上的有效吞吐。
2. **批处理 prefill**：把 prompt 的 N 个 token 从逐 token 前向改为按层批处理，一次权重 pass 算 N token；目标本地 8 GB 机器上 64/512-token prefill 相对当前串行路径提升一个量级，同时保持与串行路径可解释的数值一致性。
3. **量化 GEMM**：先把现有融合 GEMV（m=1）扩展为批量 GEMV（grid.y=N），再演进到带 shared-memory tile 的量化 GEMM，覆盖 Gemma4/MedGemma 的 Q8_0/Q4_K/Q5_0/Q6_K/Q4_0 与现有模型类型。
4. **FlashAttention**：替换当前逐 token、全局 scores/probs 的注意力实现，支持 causal / sliding-window / GQA 的 prefill 分块在线 softmax，后续与 KV 分页统一。
5. **KV 分页**：用页表管理 KV（先设备内分页，后接现有 block_store/磁盘层），解除 flat `kv_cap` 对长上下文和分块 prefill 的硬限制。

非目标（本阶段不做）：

- 不改模型数学定义、量化格式与 prompt/chat template；
- 不在第一阶段引入 Tensor Core / WMMA（先做 F32 累加、正确性优先的 PTX）；
- 不重写全部旧路由/host 前向；先为 Gemma4/MedGemma GPU 路径落地，再把接口抽成通用层供 qwen4exp/MiniCPM5/Nanbeige 复用；
- 不在本阶段把移动盘 F: 放入 KV 热路径（沿用 L28 结论）。

## 1. 当前基线与实测事实

### 1.1 Tier1 现状

- 权重平面在 `src/engine/plane_dev.mbt`：
  - Tier0 VRAM 常驻（attention/shared/router/norm/embedding 等 token 无关张量）；
  - Tier1 VRAM 专家 LRU（可挂 `SlotRing` 预分配槽，`plane_attach_ring`）；
  - Tier2 host pinned LRU（默认 300 MB 级预算）；
  - Tier3 GGUF 文件；后台 reader 由 C 侧 `moonku_reader_*` 提供多槽/多 worker 预取；
  - `plane_lru_take_warm` 已实现 keep-warm 保护（保留 75% 预算内历史访问过的 key），但当前仍是粗粒度单 key 计数。
- Gemma4 QAT Q4_0（`36M/26B`，14.44 GB 文件）：
  - Tier0 1,577,172,088 B；实测 Tier1 4,713,349,120 B；
  - 每 token 活跃专家 30×8×(2,230,272+1,115,136) = 802,897,920 B（≈766 MiB）；
  - 4-token 输出已有基线记录，debug 约 270–310 ms/forward。
- MedGemma 2 26B-A4B Q4_K_M（16.39 GB 文件，Q8_0/Q4_K/Q5_0/F32 混合）：
  - Tier0 2,578,676,856 B；实测 Tier1 3,727,687,680 B；
  - 每 token 活跃专家 30×8×(2,230,272+1,362,944) = 862,371,840 B（≈822 MiB）；
  - 32-token 生成（6 prompt + 32 输出 = 37 forward）：7.63 s，约 206 ms/forward / 4.20 tok/s；
  - 该次 `PLANE`：hits1=14,254 / misses=3,506 / evictions=1,431，Tier1 命中率约 **80.3%**；
  - 4-token 冷启动：hits1=2,164 / misses=2,156 / evictions=81，命中率约 50%。
- 其它模型基线（用于回归对照）：
  - hy-mt3 30B：每 token 专家流量 1.064 GB，8 GB 卡约 2.91 tok/s，受 E: NVMe 读链限制；
  - qwen4exp 35B-A3B：`q4full` warm 约 0.30–0.47 s/token；
  - MiniCPM5-15B + DSpark：GPU 32-token DSpark 3.36–3.38 s vs 纯 target 4.27–4.39 s。

### 1.2 Prefill 现状

- `g4_target_gpu_generate` / `g4_target_forward`（`src/engine/gemma4_dev.mbt`）当前是**逐 token 串行**：
  - prompt 每个 token 调一次 `g4_target_forward`（30 层完整前向），输出也逐 token；
  - 注意力、QKV/O、shared FFN、router、8 个专家 gate_up/down 全部是单 token（m=1）发射；
  - 6-token prompt + 32-token 输出 = 37 forward 用 7.63 s，等价提示 **512-token prompt 串行约 105 s 量级**（外推，需在 P0 实测确认）。
- 已有可复用积木：
  - `src/engine/gemma4_ptx.mbt`：融合 Q4_0/Q5_0 GEMV、GELU·up、RoPE、KV write、单 token G4 attention（one warp per head，scores/probs 落全局）；
  - `src/engine/batch_ptx.mbt`：`PTX_GEMV_Q8_0_BATCH`（grid.x=m 输出行，grid.y=N token，权重行 L2 复用）与 `launch2`；
  - `src/engine/m5_batch_gemv_ptx.mbt` / `m5_expert_ptx.mbt`：Q4_K/Q6_K/BF16 的 batch / dual GEMV 参考实现；
  - `src/engine/attn_batch.mbt`：qwen35 的批量注意力路径（可参考多 token KV 写入与注意力流程）；
  - `src/engine/kv_tier.mbt` / `block_store.mbt` / `kv_snapshot_v2.mbt`：KV 页/块存储与快照基础（本规划要复用其页对齐、4 KiB 块与快照语义）；
  - `src/engine/lmhead_dev.mbt` / `lmhead_ptx.mbt`：LM head 分块与 argmax/top-k 设备化接口。

### 1.3 关键瓶颈判断

| 瓶颈 | 现状证据 | 主攻方向 |
|---|---|---|
| Tier1 命中率不足 | MedGemma 37 forward miss 3,506（19.7%），evictions 1,431；每个 miss 都要等待 NVMe/reader 或 H2D | 访问局部性 + 成对缓存 + 预取合并 + 批处理共享专家 |
| m=1 GEMV 占满每个 token | 每次 forward 发射大量 1×k 的 GEMV/小 kernel，GPU 利用率低 | 批量 GEMV → 量化 GEMM，prompt N token 共享权重 pass |
| 逐 token prefill O(N²) | prompt 每 token 都完整前向，KV 重复读写，Tier1 反复淘汰 | 按层 batch prefill；MoE 按 expert 聚合 token；KV 分页/增量追加 |
| 注意力全局 scores/probs | `PTX_ATTN_G4` 逐 token 写 `scores/probs`（[nh][cap]），长上下文浪费显存与带宽 | FlashAttention 分块在线 softmax + paged KV gather |
| KV flat 预分配 | Gemma4 `kvks`/`kvvs` 按 `kv_cap` 线性分配；512/长上下文会直接挤压 Tier1 预算 | 页表 KV arena，页对齐 4 KiB，按需分配/回收 |

## 2. 工作包设计

### WP1 — Tier1 命中率、预取与供给链

#### WP1.1 指标与追踪（先做，所有实验的共同尺子）

- 在 `WeightPlane` 增加轻量 profile 字段（受编译开关或常量保护，不改变默认数值路径）：
  - 按层/专家的 `hits1 / misses / evictions / replay_misses / first_misses / wait_cycles`；
  - 记录 `unique_experts_per_layer_per_step` 与 `expert_bytes_read_per_token`；
  - 在 `plane_stats` 保持现有格式不变，新增 `PLANE PROFILE:` 调试行（仅在 profile 开启时打印）。
- 为不同模型输出统一报告：
  - 命中率 = `hits1 / (hits1 + misses)`；
  - 有效流量 = `bytes_read_disk + bytes_h2d` / token；
  - 等待分解：reader 等待、H2D 等待、同步等待；
  - 采集 Gemma4 QAT / MedGemma / MiniCPM5 / Hy-MT3 至少各 32-token 基线。

#### WP1.2 专家成对缓存（pair-aware）

- 当前 `gate_up` 与 `down` 以 `L{layer}.e{e}.gu` / `.down` 两个独立 key 进入 LRU；同一次专家调用二者必然一起使用。
- 方案：
  - `PlaneEntry` 增加 `group : String`（如 `L0.e7`）与 `use_count : Int`（或 recency/frequency 混合字段）；
  - 在 `plane_fetch_expert` / `plane_prefetch` 中标记同组切片；
  - LRU 淘汰按 group 聚合权重：优先淘汰“整组最冷”的专家，而不是只淘汰某组的一半；若空间只够淘汰单个 slice，仍可退化为单 slice 淘汰但记录计数；
  - 对 Gemma4/MedGemma：一组 gu+down 大小 3.59 MB，Tier1 3.73–4.71 GB 约可容纳 1,040–1,310 组；命中率提升重点来自避免半组淘汰后重建。

#### WP1.3 频率感知与自适应缓存策略

- 保留现有 `plane_lru_take_warm` 作为基线；新增可选策略（环境开关/构造参数）：
  - **W-TinyLFU / SLRU 简化版**：Tier1 分为 probationary（新进入）与 protected（复用 ≥2 次）两段，protected 默认 75% 预算，probationary 25%；
  - **2Q / LFU with aging**：用 `use_count` + 周期性右移老化，防止早期热点永久占位；
  - **按层配额**：每层最少保留 K 个槽位（例如 8–16 个），避免深层冷门层被浅层热点完全挤出；
  - 根据模型 profile 可调参数存入 profile（默认沿用当前 warm LRU）。
- 离线/回放工具：用已有 `hist` 与 `plane_replay_report` 记录 trace，离线比较 LRU / warm / SLRU / LFU 的命中率与 miss 字节数，再选默认策略。

#### WP1.4 预取与 I/O 合并

- `plane_prefetch` 当前按 slice 逐个 post，且 `plane_reader_match` 线性扫描槽；
  - 改为按层先生成待取 key 列表，去重后**按 file_off 排序**，对相邻且间隙 ≤ 64 KiB 的切片尝试合并成一次连续读（reader 支持 range 读 + 返回子偏移；若改动大则先用同一槽多 slice 描述表，不改变 C 读线程接口）；
  - 预取队列容量按层需求动态检查，保留 64 槽/4 worker（Gemma4 当前配置）与 48 槽（部分旧路径）兼容；
  - 在 batch prefill 中，预取的是该层所有 token 的 expert **并集**，一次 post 全部 gu/down，计算按 expert 分组进行，组内连续复用同一设备指针。
- 避免当前层尚未使用的预取切片被下一层准入立刻淘汰：给 `PlaneEntry` 增加临时 `pin_until_tick`/`inflight` 标志；准入淘汰跳过 pinned 项，预算不足时先等待/告警而非静默丢正在使用的块。

#### WP1.5 Tier2 与读链调优

- 目前 reader 命中路径跳过 Tier2 缓存；可开启“reader miss 且 Tier2 有空间时写入 Tier2”策略，或仅对高频/复现专家写入 Tier2（避免污染）。
- 对 hy-mt3 / MedGemma 测 Tier2 256–512 MB 预算下的命中与延迟收益；保留关闭开关。
- 评估 worker 数（4/8/16）与 slot 数（64/96/128）曲线，约束 pinned 内存 ≤ 约 128 MB、显存槽总量 ≤ 256 MiB（沿用 SlotRing 限制）。

### WP2 — 批处理 Prefill 编排

#### WP2.1 数据布局与批次维度

- 约定 prefill 激活布局为 **token-major**：`X[n][k]`（行主序，n 为 token 数），权重仍为 ggml `[k][m]` 行主序（ne0 最快）。
- 输出 `Y[n][m]` 或 `[m][n]` 两种布局需在 GEMM/GEMV 核中明确；建议 prefill 激活统一 `[n][m]`，GEMV batch 核可支持写入 `[m][n]` 后转置或直接先选 `[n][m]` 兼容层间传递。
- 批大小 `N`：先支持 `N` 任意（1..256/512），内部按 chunk（默认 64，可配）和显存/KV 预算切分；decode 路径保持 N=1 原实现。

#### WP2.2 Gemma4/MedGemma batch prefill 流程

新增 `g4_target_gpu_prefill(f, prompt : Array[Int], start_pos : Int)`（或扩展 `g4_target_gpu_generate` 先走 batch prefill 再进入单 token decode）：

1. **Embedding**：批量把 N 个 token 的 embedding 行反量化/缩放（可复用现有 host dequant + pinned staging；P2 再上设备 dequant kernel），布局 `[N][dim]`。
2. **逐层（layer-major）**：
   - `rms_norm_batch`：对 N 行做 RMSNorm（一次 launch 处理所有行，或 grid.y=N 复用权重）；
   - Q/K/V 投影：batch GEMV/GEMM（Q/K/V 各自一次，N token 共享权重行）；
   - Q/K/V norm：对 N×heads 批量 RMS；
   - RoPE：按 token position `start_pos + t` 批量应用（向量化/多行 kernel，保留现有位置表）；
   - KV 写入：批量写入 paged/flat KV（与 WP5 统一：`kv_write_batch`，按 token 序写入对应页）；
   - Attention：先接 WP4 的 `flash_attn_prefill`（causal + window mask + GQA）；
   - Output projection + post_attention_norm + residual：batch GEMV + batch RMS/add；
   - Shared FFN：batch GEMV `ffn_gate`/`ffn_up` → batch GELU·up → batch `ffn_down` → batch `post_ffw_norm_1`；
   - Routed MoE：
     - router：batch GEMV（N 个 token 的 logits）→ 可先 host 软最大化/top-8（每层一次 D2H，N×128×4 很小，例如 N=64 时 32 KB；P2.4 再考虑设备端 top-k）；
     - 得到每个 token 的 8 个 `(expert, weight)` 后，**按 expert 聚合**：`expert -> token 列表 + weights`；
     - 统计本层 union experts；对 union 排序/去重/合并预取；
     - 依次取专家（命中 Tier1 直接算，否则读取/H2D），对每个专家的 gate_up 用 batch GEMM（N_e 个 token）→ GELU·up → down（N_e 个 token），再按 token 累加到 routed output；
     - 注意 `ffn_down_exps.scale[e]` 乘在权重上；合并 shared + routed + post_ffw_norm 后写回 `[N][dim]`；
   - 最后 token hidden 取出用于 LM head；如果只需要生成下一 token，LM head 只对最后一个 token 做（保留现有 argmax 路径）。
3. **与 decode 衔接**：prefill 结束时 `KV` 中已有 `start_pos..start_pos+N-1`，后续 decode 继续逐 token 前向，KV/位置连续；结果需与逐 token 串行路径在 top-1 上一致（见验收表）。

#### WP2.3 批处理 MoE 的专家负载与显存

- 每个 expert 的 batch 输入/输出缓冲：`X_e [N_e][dim]`、`GU [N_e][2*fe]`、`ACT [N_e][fe]`、`OUT [N_e][dim]`；按最大 `N_e` 预留或复用全局 scratch 的切片（N≤64 时 `X_e` 约 64×2816×4 = 720 KB，可控）。
- Token 聚合映射可用 host 构建索引/权重数组（N×topk 很小），P2 改为 device scatter/gather 以减少 sync。
- 若 union experts 导致单层读取量过大，使用 chunk（默认 16/32/64 可调），以 TTFT/吞吐曲线定默认值；记录每 chunk 的专家 union 大小与 Tier1 命中率。

#### WP2.4 Prefill 性能目标

- 先做基准（P0）：Gemma4/MedGemma 串行 prefill 的 64 / 512 token 时间、VRAM、Tier1 命中；
- 目标（首版 batch prefill + 量化 GEMM，8 GB 机器，debug 先看相对值，随后 release 校准）：
  - 64-token prompt：相对串行 **≥ 3× 加速**；
  - 512-token prompt：相对串行 **≥ 8× 加速**（理论收益来自权重/专家只 pass 一次而非 N 次；实际受 union 专家流式供给限制，按实测记录）；
  - prefill 后接单 token decode 的连续性由 MoonBit 引擎自身质量门禁保证（现有回归 + `selfcheck` C1–C5），不新增对拍测试。

### WP3 — 量化 GEMV / GEMM 内核

#### WP3.1 第一阶段：批量 GEMV（网格 y = token）

- 扩展现有单 token 融合 GEMV 到 `(m, n)` 二维 grid：
  - Q8_0：已有 `PTX_GEMV_Q8_0_BATCH`（`batch_ptx.mbt`，注意其注释写 Y[m][n] 而实际为 token-major 布局，P0 先核对并使用统一约定）；
  - Q4_K / Q6_K / BF16：复用/对齐 `m5_batch_gemv_ptx.mbt` 的 batch 版本；
  - **Gemma4/MedGemma 新增**：Q4_0（旧 QAT 权重）与 Q5_0（MedGemma expert down）的 batch GEMV；Q8_0 用于 attention/shared/token_embd；
  - Q4_K 用于 MedGemma expert gate_up；Q5_0 用于 MedGemma expert down；
  - 统一发射器 `launch_fused_gemv_batch(kh, a_dev, x_dev, y_dev, m, k, n, stream)`（grid.x=m, grid.y=n；block=32；小 n 时按现有 warp-per-row 实现，先保证正确）。
- 验证：不新增对外部实现的对拍测试；新内核接入 MoonBit 引擎既有测试/自检框架，由引擎自身数值约束与回归保证质量（现有 176 项全绿），并记录 n=1/2/4/8/16 的实际耗时与形状。

#### WP3.2 第二阶段：分块量化 GEMM（shared-memory tiled）

- 动机：batch GEMV 的 grid.y 让不同 token 各自 warp 读同一权重行，依赖 L2 复用；n 增大后 L2/指令开销仍高，GEMM 把权重/输入 tile 载入 shared memory，一次加载供多个 token×多个输出行复用。
- 设计：
  - 输出 tile `Bm × Bn`（例如 `Bm=32/64` 输出行，`Bn=16/32/64` token），沿 k 维按 quant block 步进；
  - 每 CTA 一个输出 tile，block 128/256 线程；权重反量化到寄存器/smem 后乘输入 tile，累加用 F32；
  - 先实现 Q8_0 + Q4_K + Q5_0（Gemma4/MedGemma 主路径），再补 Q4_0/Q6_K/BF16；Q4_0/Q5_0 的 32-value 块、Q4_K 的 256-value/144B 块在 smem 加载时按 32/64 对齐；
  - 保持 F32 累加与现有 GEMV 相同的量化解码公式（复用已通过的 `gemv_q4k/q5_0/q8_0` 语义）；
  - 形状特化优先级：`m=dim=2816, k=dim=2816`（attention）、`m=2*fe=1408, k=2816`（expert gate_up）、`m=dim=2816, k=fe=704`（expert down）、`m=ff=2112, k=2816`（shared gate/up）、`m=dim, k=ff=2112`（shared down）；
  - 小 n / 小 batch（n ≤ 4）保留现有一维 GEMV 路径，避免 GEMM 启动开销回退 decode。
- 判据：
  - 接入引擎现有测试与回归（不新增对拍测试），由 MoonBit 引擎保证质量；
  - n=16/64 的 prefill GEMV 总耗时显著低于 n×单 token GEMV（目标 ≥ 2×，记录 GFLOPS/有效带宽）；
  - decode n=1 不回归（保持旧 kernel 或开关回退）。

### WP4 — FlashAttention（prefill + decode）

- 现有 `PTX_ATTN_G4`：one warp per head，循环 position，把 scores/probs 写全局 `scores/probs` 缓冲；对长上下文和 batch prefill 不友好。
- 设计新 kernel：
  - **prefill** `PTX_ATTN_G4_FLASH`：对每个 query token block（`Bq` 例如 4/8/16/32）和 head（GQA 映射 `kh = h / group`），沿 KV 位置分块（`Bk` 例如 32/64）：
    - 加载 Q tile 到寄存器/shared；
    - 遍历 KV tile，计算 `S = Q·K^T`（F32 累加），应用 causal mask（`pos_k <= pos_q`）与 sliding window mask（`pos_k >= pos_q - window + 1`，仅 SWA 层）；
    - 在线 softmax：维护 `m_i, l_i, acc_i`，`exp2` 缩放与 rescale；
    - 累加 `O_i += P_ij · V_j`，最后 `O_i /= l_i` 写出；
    - 支持 `hd=256/512`（SWA/full 两层几何），GQA group=2/8；不使用全局 scores/probs。
  - **decode / paged**：先用现有单 token attention 保持 decode，待 WP5 后增加 paged decode 读取页表；也可让 flash kernel 支持 n_q=1。
  - 数值：F32 全部（与当前 G4 路径同精度）；softmax 使用 `ex2.approx` 与当前 G4 一致的 scale；在线 softmax 的舍入误差由 MoonBit 引擎现有回归/自检兜底（不新增对拍测试）。
- 验收：
  - 质量由 MoonBit 引擎的现有回归 + 自检保证；覆盖短序列（≤16）、长序列（含 window 边界、因果边界、GQA 不同 kv 组）、单调/NaN 检查（作为引擎内部边界用例，不新增对拍测试）；
  - prefill N=16/64 的注意力耗时与显存占用优于当前路径（无明显全局 score/prob 写入）；
  - 因果/窗口边界：position 0、window-1、window、full 层与 SWA 层分别覆盖。

### WP5 — KV 分页（paged KV arena）

- 当前 Gemma4/MedGemma：`kv_cap` 线性预分配 F32 KV（每层 `cap * n_kv * hd * 4` × K,V）；`kv_cap=64` 约 27.5 MiB；增大到 4k/32k 会挤占 Tier1 显存；prefill 批量写 KV 也无法与 flat 布局的容量管理解耦。
- 设计 `KvArena` / `KvPageTable`（放在 `src/engine/kv_tier.mbt`/新 `kv_paged.mbt`，复用现有 block_store 4 KiB 对齐页概念）：
  - **页几何**：每个 layer 的 K+V 按固定 `page_tokens`（例如 16 token；page_bytes = 16 ×（K+V）/token，SWA 约 256 KiB、full 约 128 KiB；以 4 KiB 对齐；实际大小按 per-layer `n_kv/hd` 计算并写入 profile，不写死模型常量）。
  - **页表**：每层逻辑页号 → 物理页号（设备 u32 数组）；全局 VRAM arena 按页分配（可按层池化或统一池），页表 H2D 更新只在分配新页时发生；支持按需分配、释放和滑动窗口层的环形回收。
  - **Kernel**：
    - `kv_write_paged`：输入 token 的 K/V 向量与逻辑位置，写对应物理页内偏移（可批量 N token）；
    - `flash_attn_paged`：按页表 gather KV tile（与 WP4 在线 softmax 统一），支持 SWA 只访问 `window` 范围内页；
    - decode 路径 `attn_decode_paged`（n_q=1）读页表；
  - **容量与预算**：KV arena 从显存预算中显式扣除；Tier1 预算公式更新为 `free - reserve - ternary(kv_arena)`；kv_cap 仅作为逻辑上限，不再强制线性分配；长上下文可通过分页 + 滑动窗口回收控制实际占用。
  - **兼容**：保留 flat KV 路径开关（`G4_KV_PAGED=0` 回退），`kv_snapshot_v2` 先按页表序列化/恢复，磁盘层（block_store）后续复用同一页布局；KV 数值/恢复由 MoonBit 引擎现有自检与回归保证。
  - **验收**：paged 路径在 kv_cap 64/512/4096 下通过 MoonBit 引擎现有回归与 selfcheck（不新增对拍测试）；大 kv_cap 时 VRAM 不线性爆炸；页面跨窗口边界与满页边界覆盖。

## 3. 分阶段实施计划（P0–P5）

### P0 — 基线与仪表（1–2 天，先落地，避免盲优化）

- 增加 `PLANE PROFILE`（按层/专家 hits/misses/evictions/wait、union 大小）与 prefill 计时（embed/rms/attn/FFN/MoE/attention/KV）。
- 跑 4 个模型基线（Gemma4 QAT、MedGemma、MiniCPM5、Hy-MT3）的 32-token 与 prompt 64/512 串行测试；记录 release 与 debug 差异。
- 产出 `docs/evidence/l45-p0-baseline-2026-12-21.log`。
- **P0 已完成结论（2026-12-21）**：MedGemma 32-token hits1=80.3%（14254/17760），`first_miss=3198`（唯一新切片，理论命中上限 82.0%），`replay_miss=308`（策略最多可优化 1.7 pp）；`miss_bytes=6,298,907,648`、`evict_bytes=2,571,379,712`；pair-aware 与 LFU 实验分别无变化/回退（77%、replay_miss=752），默认保留 plain LRU（开关保留）。因此 decode 命中率已接近容量上限，最大收益应转向 P2 批处理 prefill。
- 退出条件：profile 可复现；新 instrumentation 对数值/现有 176 测试无影响。

### P1 — Tier1 命中率优化（先做低风险收益）

- WP1.1 指标 + WP1.2 专家成对 + WP1.3 可切换缓存策略（先实现 SLRU/warm 参数化） + WP1.4 预取去重/排序/合并 + WP1.5 Tier2 试验。
- 目标（按 P0 上限校准）：8 GB 卡当前预算下 MedGemma 32-token hit1 ≥ 81%、replay_miss ≤ 150、miss_bytes / evict_bytes 下降；Gemma4 QAT 4/8-token 基线不回归且输出 token 不变；hy-mt3 2.91 tok/s 不回归（争取提升）。
- 验收：`moon test` 176/176；`PLANE` 对比表；数值输出与基线 token 一致；开关可回退。
- 证据：`docs/evidence/l45-p1-tier1-2026-12-21.log`。

### P2 — 批量 GEMV + 批处理 prefill（Gemma4/MedGemma 先行）

- **P2 首版已落地（2026-12-21）**：Gemma4/MedGemma layer-major batch prefill（chunk ≤512）、按 expert 聚合 token 的 union 预取、每层一次 router sync；MedGemma 8-token 输出与基线一致，64-token prompt 首版约 8.06 s（串行外推约 13.4 s），证据见 `docs/evidence/l45-p2-batch-prefill-2026-12-21.log`。
- WP3.1 补齐 Q4_0/Q5_0/Q4_K/Q6_K/Q8_0/BF16 batch GEMV；WP2 实现 Gemma4/MedGemma layer-major batch prefill（先 chunk=64，再调参）。
- 目标：prefill 64-token ≥3×、512-token ≥8× 相对串行；最后 token logits/top-1 与串行一致；显存不超预算；decode 路径不变。
- 验收：现有 176 项回归与 `selfcheck` C1–C5 保持通过（不新增对拍测试，质量由 MoonBit 引擎保证）；`g4_target_gpu_prefill` 接口文档化；记录 64/512 prompt 实测耗时与显存。
- 证据：`docs/evidence/l45-p2-batch-prefill-2026-12-21.log`。

### P3 — 量化 GEMM（tiled）+ FlashAttention

- **P3 上半已落地（2026-12-21）**：token-major batch GEMV（新 Q4_0/Q5_0/Q8_0/F32 batch 核 + 复用 Q4_K/Q6_K/BF16 batch 核，n≤8、权重一次解码供 8 token）以及批量 prefill 编排（批量 RMSNorm/RoPE/KV 写入/GELU/路由、专家分组 gather+batch+scatter 累加）；MedGemma 64-token prompt `gen_ms` 从 P2 的 8063 ms 降到 3844 ms（2.10×），输出仍为 `[7001]` 且 PLANE 计数不变；512-token prompt 16172 ms（串行外推约 105 s，约 6.5×），输出延续 `[5279]`；MedGemma 8-token、Gemma4 4-token、MedGemma 32-token 输出与既有基线逐 token 一致；176/176 测试与 L42 规则 PASS。证据：`docs/evidence/l45-p3-batch-gemv-2026-12-21.log`。
- WP3.1 的 Q4_0/Q5_0/Q8_0/F32 batch 核与批量 prefill 已完成；WP3.2 以寄存器分块 32-token batch GEMM 落地（见下），shared-memory tiled GEMM 作为后续可选优化。
- **WP3.2 宽寄存器 batch GEMM + 32 行专家 gather/scatter 已落地（2026-12-22）**：生成器统一输出 Q4_0/Q5_0/Q8_0/Q4_K/F32 的 32-token 权重复用内核（token-major，`p_n` 谓词），小组仍走 8-token 内核；专家按 expert 聚合已扩到每次 32 token（gather/scatter 用 shared 广播行索引/权重/首项标志）；同时把 prefill embedding 改为整块 host 反量化 + 一次 H2D、router logits 改为每层一次整块 D2H。MedGemma 64-token `gen_ms` 3344→3063 ms，512-token 12406→7437 ms（相对串行外推约 105 s 为 ~14×），32-token 8328→8250 ms；输出 token 与 PLANE 计数均不变。证据：`docs/evidence/l45-p3-batch32-2026-12-22.log`。
- **WP4 FlashAttention prefill 已落地（2026-12-22）**：新增 `PTX_ATTN_G4_FLASH`（在线 softmax、因果 + SWA 窗口 + GQA，grid=(n_heads, n_tok)、blockDim=head_dim、线程 d 负责输出维 d，Q/K/V/O 全部合并访问，用 64-float ping-pong shared 缓冲做跨 warp 归约，无全局 scores/probs），V 缓存布局统一为 `[kh][cap][hd]`；decode 改用等价两遍 `PTX_ATTN_G4_V`（求和顺序不变）。MedGemma 64-token `gen_ms` 3844→3344 ms，512-token 16172→12453 ms（相对串行外推约 105 s 为 ~8.5×），32-token 8921→8328 ms；输出 token 全部不变。证据：`docs/evidence/l45-p3-flash-attn-2026-12-22.log`。
- 目标：prefill 在 P2 基础上再提升 ≥1.5×；注意力显存取消耗明显下降；沿用 MoonBit 引擎现有质量门禁（回归 + selfcheck，不新增对拍测试），覆盖 SWA/full/GQA/window 边界。
- 证据：`docs/evidence/l45-p3-batch-gemv-2026-12-21.log`、`docs/evidence/l45-p3-flash-attn-2026-12-22.log`、`docs/evidence/l45-p3-batch32-2026-12-22.log`。

### P4 — KV 分页与长上下文衔接

- **设备内 paged KV 首版已落地（2026-12-24）**：
  - `src/engine/gemma4_kv_page.mbt`：16-token 页（页对 = K plane + V plane，`plane_bytes = n_kv*16*hd*4`）、每层 u64 页表（页表大小取 2 的幂：SWA `>= ceil((window+chunk)/16)+1`，window=1024/chunk=512 时为 128 项；full `>= ceil(kv_cap/16)`；内核用位掩码索引，无运行期除法）；每层预分配一段**连续**页缓冲（容量 `min(table_size, ceil(kv_cap/16))` 页），表项在 token 实际触及时才填写并仅在变更时 `h2d_async_u64` 上传；`g4_target_kv_stats` 输出 `pages/bytes`（已触碰逻辑页）与 `alloc`（容量字节）。
  - `src/engine/gemma4_kv_paged_ptx.mbt`：`kv_write_paged_g4`（按页表写 K/V）、`attn_g4_paged_flash`（在线 softmax + causal/SWA/GQA，按页循环读 K/V，页表项每页只由 thread0 读取并经 shared 广播）、`attn_g4_paged_decode`（两遍 decode，与 flat `attn_g4_v` 同求和顺序）；页内偏移与表索引均用位掩码（16 与 2^k）。
  - `src/engine/gemma4_dev.mbt` / `src/gemma4_gpu.mbt`：`G4_KV_PAGED=0` 回退 flat（默认 paged）；`G4_KV_CAP` 覆盖逻辑 cap；`G4GPU KV: mode=paged pages=N bytes=B alloc=A`；paged KV 缓冲在 `mem_get_info` 前分配，Tier1 沿用 flat 的 768 MiB 规则（kv_cap=64 时 tier1=3,727,687,680 B 与 flat 完全一致）。
  - 工程发现：先前的共享 32/33 页 chunk arena 版本输出正确但 1563-token prompt 比 flat 慢 3–3.7×（paged 85.5 s vs flat 27.9 s；临时计时显示 SWA paged attention 占 51 s），原因是同一层的页被分散到多个 2 MiB 对齐分配段（L2 组/局部性退化）；改为每层连续页缓冲 + 2 的幂位掩码后速度回到 flat 同量级（1563-token: 24.1 s vs 24.4 s；2050-token: 30.1 s vs 29.8 s）。
- 正确性边界：SWA 页表回绕周期 128 块（2048 token）> window+chunk=1536 token，同一 chunk 批量写后做 flash attention 不会覆盖仍被最早 token 引用的页；full 层按 cap 分配、表项按需；decode/prefill 均经页表读；1563-token（跨 window=1024）与 2050-token（跨块 128 回绕）prompt paged vs flat 输出一致。
- 结果：paged 与 flat 输出逐 token 一致——MedGemma 8-token `[9079,236761,106,107,818,5279,529,9405]`、32-token 基线序列、64-token `[7001]`、512-token `[5279]`、1563-token `[529,7001]`、2050-token `[7001,563]`；Gemma4 4-token `[9079,236761,107,100]`、64-token `[7001]`。PLANE 计数与 flat 逐项一致（8-token hits1=2,456/misses=2,664/evictions=589/miss_bytes=4,786,163,712/replay_miss=120；32-token hits1=12,948/misses=3,692/evictions=1,617/miss_bytes=6,633,076,736/replay_miss=494）。
- 容量：kv_cap=64 alloc=28,835,840 B（=flat；8-token 触碰 30 页/7,208,960 B，32-token 90 页/21,626,880 B）；kv_cap=521 512-token alloc=237,895,680 B、触碰 960 页/230,686,720 B（tier1 3,461,349,376 B，`gen_ms=9,266`）；kv_cap=4096 alloc=1,006,632,960 B（960 MiB：25 SWA 层 ×128 页环 800 MiB + 5 full 层 ×256 页 160 MiB），8-token 只触碰 30 页/7,208,960 B，tier1=2,737,831,936 B（flat 同 cap 1,898,971,136 B，KV 线性 1,845,493,760 B）；kv_cap=1573 1563-token alloc=713,687,040 B、触碰 2,940 页/706,478,080 B，tier1 2,995,781,632 B（flat 2,932,867,072 B）；kv_cap=2060 2050-token alloc=923,402,240 B、触碰 3,845 页/923,402,240 B。
- 验收：`moon check --target native --deny-warn`、`moon build --target native` 通过，`moon test --target native --no-parallelize` 176/176，`tools/check_l42_rules.py` PASS（115 源文件 / 39,077 行，0 违规）。
- 后续：`kv_snapshot_v2`/block_store 的 paged 序列化与冷页落盘（复用 L28/L29 纪律）作为独立阶段。
- 证据：`docs/evidence/l45-p4-paged-kv-2026-12-24.log`。

### P5 — 跨模型推广与发布基线

- **Muse-Glimmer 1.5 30B Coder393 EfficientThink 稠密文本 GPU 首版已落地（2026-12-24）**：
  - 新增 `src/engine/muse_ptx.mbt`（interleaved/NORM RoPE、KV write、attention sigmoid gate）、`src/engine/muse_dev.mbt`（52 层稠密 runner：39 SWA window=2048 + RoPE、13 full NoPE，GQA 32/2×128，centered RMSNorm pre 1e-5 / post 1e-8，SwiGLU，Q4_K/Q5_K/Q6_K/Q8_0/F32 融合 GEMV，Q6_K LM head + 三段设备 argmax）、`src/muse_gpu.mbt` 与 `src/main.mbt` 的 `muse`/`musegpu` 子命令（`moonkuda muse <gguf> <ids> [max_new] [resident_layers]`，`MUSE_KV_CAP`/`MUSE_RESIDENT` 可覆盖）。
  - 权重按层连续 span 读取（Q4_LynnStyle layer_span=329,366,528 B）；8 GB RTX 5060 Laptop 默认 16/52 层常驻 + 36 层经 SliceReader 双槽预取流式（alloc≈6.36 GB；`resident=0` 全 52 层流式同样可跑，alloc≈1.44 GB）。每 forward 流式读取约 10.9 GB，native debug 约 10 s/forward（单 token 串行 prefill/decode）。
  - 验证：`The capital of France is`（BOS+[954,7963,323,11698,373]）max_new=4 → `[13796,26,589,7963]` = ` Paris. The capital`；max_new=12 连续生成连贯（12 token `gen_ms=167,781`）；`2 + 2 =` → `[220,32,198,30,584,220]` = ` 4\n2 + `；`resident=0` 与默认驻留规划输出逐 token 一致。独立 Python GGUF 参考前向（llama.cpp fork gguf-py 反量化 + transformers MuseGlimmer 数学）首 token `ARGMAX 13796`（top-5：13796/33241/38/262/24420，raw logits 136.20/88.86/87.57/87.55/86.78；415.6 s CPU）与 GPU 输出一致。
  - 边界：未接入 mmproj 视觉塔与 DFlash-2 草稿；尚无 decode 批处理/paged KV（prompt 批处理 prefill 见下条）；>2048 token 的 SWA 窗口边界仅代码审查未实跑；`logit_scale` 与 tanh softcap 对贪心 argmax 单调故设备侧省略；尚未接入 selfcheck C1–C5。
  - 验收：`moon check --target native --deny-warn`、`moon build --target native` 通过；`moon test --target native --no-parallelize` 176/176；`tools/check_l42_rules.py` PASS（118 源文件 / 40,193 行，0 违规）。
  - 证据：`docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log`。
- **Muse-Glimmer 批处理 prompt prefill（chunk=32 + FlashAttention 复用）已落地（2026-12-24）**：
  - `src/engine/muse_dev.mbt`：`MuseKernels` 增加 `attn_flash`（既有 `PTX_ATTN_G4_FLASH`：causal/SWA/GQA 在线 softmax，grid=(nh,n_tok)、blockDim=head_dim=128）与 token-major batch GEMV 句柄（`PTX_GEMV_F32_BATCH`、`PTX_GEMV_Q8_0_BATCH_TOK`、`PTX_GEMV_Q4K_BATCH`、`PTX_GEMV_Q6K_BATCH`）；新增 `MuseBatch`（32 token 的 token-major scratch，共 4,374,528 float = 17,498,112 B；总 alloc 6,376,535,044 B；chunk=8 时为 4,374,528 B / 6,363,411,460 B）；`muse_gemv_batch`（按 ≤8 token 分组复用现有 batch GEMV；Q5_K 无 batch 核，回退既有单 token Q5_K 核逐 token 循环，未新增 PTX）；`muse_layer_batch_dev`（行式 RMSNorm、batch GEMV、逐 token SWA RoPE/KV write、`launch2` FlashAttention、逐 token 头 RMSNorm、`gate_mul`/`silu_mul`/`vec_add` 按 n_tok*width）；`muse_run_layers` 统一 single-token decode 与 batch chunk 的驻留/流式层循环和 SliceReader 预取记账；`muse_prefill_prompt` 按 32 token 分块 prefill 并在最后一块对末行做 LM head argmax；`muse_dev_generate_ex(..., batch_prefill)` 保留串行回退，`muse_dev_info`/`MUSE STATS` 增加 `prefill_chunks=`。
  - `src/muse_gpu.mbt`：新增 `MUSE_BATCH` 环境开关（默认开启；`0` 强制串行 prefill）。
  - 验证：chunk=32 下 13-token prompt max_new=1 与串行一致 `[20589]`，`gen_ms` 136,328→10,641（12.8×；chunk=8 为 20,391/6.69×），读取 468→36 reads / 142.20→10.94 GB；9-token max_new=4 `[7963,323,11698,373]`（`gen_ms` 52,547→39,469）；6-token max_new=4 输出仍为 `[13796,26,589,7963]`（1 chunk、144 reads，本机 NVMe 计时波动下 `gen_ms`=42,062）；34-token 双 chunk（32+2）max_new=2 → `[40171,26]` = ` Tokyo.`（`prefill_chunks=2`、`gen_ms=32,360`）；chunk=8 时的 9-token（8+1）、`2 + 2 =` 与串行输出一致结论保持不变。
  - 验收：`moon check --target native --deny-warn`、`moon build --target native` 通过；`moon test --target native --no-parallelize` 176/176；`tools/check_l42_rules.py` PASS（118 源文件 / 40,614 行，0 违规）。
  - 证据：`docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log`。
- 把 batch prefill/GEMM/FlashAttention/paged KV 接口抽象到 `engine` 层，接入 qwen4exp / MiniCPM5 / Nanbeige（按各自架构逐步启用，先由引擎现有回归/自检确认再默认）；
- 更新 README 性能表与 `docs/runtime-model-sizes.md`；release 构建基线；双端（origin/gitlink）同步。
- 证据：`docs/evidence/l45-p5-cross-model-2026-12-21.log`。

## 4. 统一验收与度量

### 4.1 功能/质量门禁（MoonBit 引擎自身保证，每个阶段都必须过）

> 质量策略：本规划**不新增对拍测试**；所有新路径的质量由 MoonBit 引擎自身的回归测试、`selfcheck` C1–C5 与内部数值约束/不变量保证。

1. `moon check --target native --deny-warn`、`moon build --target native`、`moon test --target native --no-parallelize` 全绿（当前 176/176）。
2. `tools/check_l42_rules.py` PASS。
3. Gemma4 QAT / MedGemma 的 `g4gpu` 及 `selfcheck` C1–C5 不回归（以引擎自检与既有基线为准）。
4. 新 kernel/路径必须可在引擎内复现、可开关回退；不新增与外部实现/串行路径的对拍测试。

### 4.2 性能与命中率指标

| 指标 | 基线（当前） | P1 目标 | P2/P3 目标 | P4 目标 |
|---|---|---|---|---|
| MedGemma 32-token Tier1 hits1 | 80.3% (14254/17760；上限 82.0%) | ≥81%，replay_miss ≤150 | ≥81%（prefill 内统计单独记录） | ≥81% |
| evictions（32-token 运行） | 1431 | 不回归（replay_miss ≤150） | 观察不回归 | 观察不回归 |
| miss_bytes / evict_bytes | 6.30 GB / 2.57 GB | 下降（replay 改善） | 无回归 | 无回归 |
| Gemma4/MedGemma decode ms/forward | 270–310 / 206 ms | 不回归（±3%） | 不回归 | 不回归 |
| 64-token prefill TTFT | 串行外推 ~13.4 s / P2 8.06 s | — | P3 实测 3.06 s（约 4.4× 串行 / 2.6× P2） | ≥5× |
| 512-token prefill TTFT | 串行外推约 105 s | — | P3 实测 7.44 s（约 14× 串行 / 2.2× P3b） | ≥12× |
| KV 显存 | 线性 `kv_cap` | 不变 | 不变 | kv_cap 4096 不线性增长 |
| 回归测试数 | 176 | 176 全绿 | 176 全绿 | 176 全绿 |

> 注：prefill 目标以 P0 实测基线校准；若专家 union 流式 I/O 成为硬顶，记录实际带宽与 union 大小，不虚报算力收益。

### 4.3 回退开关（统一风格）

- `G4_PREFILL_BATCH=0`：强制逐 token prefill（默认新路径开启前先灰）；
- `G4_BATCH_GEMV=0` / `G4_GEMM=0`：回退单 token GEMV / batch GEMV；
- `G4_FLASH_ATTN=0`：回退现有 attention；
- `G4_KV_PAGED=0`：回退 flat KV；
- `PLANE_CACHE=warm|lru|slru|lfu`：缓存策略切换；
- 所有开关默认保持当前已验证路径，直到对应阶段验收通过后切换。

## 5. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 批量 MoE 的专家并集过大，单层读取接近整模型专家（Gemma4/MedGemma 全专家 13.8 GB） | prefill 改善被 NVMe 读链限制 | 先测 union/层与 chunk 曲线；预取合并、Tier2 缓存、按专家聚合计算；目标用实测带宽校准，不承诺超过供给链上限 |
| batch GEMM 数值/布局错误 | 输出漂移或参考不一致 | 保持 F32 累加与 ggml 块解码公式；由引擎现有回归/自检与内部不变量覆盖（不新增对拍测试）；分阶段落地，保留旧 kernel |
| FlashAttention 在线 softmax 舍入误差 | token 分歧 | 先 F32；由引擎现有回归/自检保证；因果/SWA 边界作为引擎内部边界用例；必要时用两遍 softmax 或 F32 归约顺序对齐 |
| KV 分页改变 snapshot/长上下文契约 | 恢复失败/数值差异 | flat 开关回退；由引擎现有回归/自检保证；snapshot_v2 先兼容再迁移 |
| 8 GB VRAM 预算被 KV/Tier1 挤爆 | OOM/alloc 失败 | KV arena 与 Tier1 共用预算计算并打印分解；prefill chunk 自适应；超预算时优先降 chunk/Tier1 而不是失败 |
| 多模型兼容性回归 | 既有模型变慢/失败 | 先在 Gemma4/MedGemma 落地并保留开关；P5 才跨模型推广，逐模型 selfcheck/回归 |

## 6. 待确认/延伸问题

- 是否把 `q8_0` 现有 batch kernel 的 `Y[m][n]` 注释与实际 token-major `Y[n][m]` 统一（P2 开始前修正文档/接口）。
- prefill 是否支持 chunked prefill + prefix cache（与 `kv_snapshot_v2`、`kv_session` 衔接）作为 P4 之后的独立蓝图。
- FlashAttention 是否值得引入 Tensor Core（WGMMA/WMMA）作为 P5+ 的独立硬件分支；本计划先保证 F32 PTX 正确与可维护。
- 长上下文溢出到磁盘 KV 的页大小/缓存策略沿用 L28–L36 block_store 结论，不在本计划里重复设计，只保留页格式兼容接口。
