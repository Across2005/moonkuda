# 硬件上限与代码优化上限探索

目标：让 Agent 在**用户真实主机环境**下，用**实际代码结构**和**实测数据**判断一个方向是否可行、天花板在哪、还有多少可优化空间、最小下一步是什么。禁止凭感觉拒绝或停工。

---

## 0. 强制规则（Anti-Laziness / Anti-Hallucination）

1. **禁止无证据断言**：「收益不大」「已经到上限」「没有必要」「不值得做」「方向没意义」「性能已优化完」必须附带：
   - 用户主机画像（实测，不是猜测的 GPU/显存/磁盘）；
   - 实际代码路径与计数（文件/函数/每 token 字节/kernel/sync/拷贝/循环）；
   - 至少一条定量上界公式或实验输出；
   - 剩余可验证的下一步或明确阻塞物（缺驱动/权重/权限）。
2. **不得因任务大而停止**：涉及新内核/大重构时，拆分出可测 spike、单层微基准、容量/带宽账本或最小垂直切片；至少推进一个可验证步骤。若确实超出当前会话预算，报告已完成部分 + 未完成清单 + 复现命令，不得假装完成。
3. **不得把论文/比赛/已有验收当停止理由**：用户要的是工程实践、真实上限与可执行结论。
4. **估算必须标注**：无实测时写「估算」并给公式与假设来源；有实测时写命令、时间、build 类型、热态、重复次数。
5. **硬件上限 ≠ 代码上限**：硬件上界低时仍要检查实现是否还有可消除开销（同步、launch、拷贝、重复读盘、重复反量化、串行 prefill、未批量、未缓存、未预取）。两者要分开写。
6. **如实区分**：实测 / 代码路径推导 / 估算 / 未验证；不要把推导写成已测。

---

## 1. 主机环境探测（先做，后决策）

运行 `python3 scripts/host_probe.py`（JSON：`--json`）并把输出写入会话 scratch 与证据日志。最低字段：

| 项 | 为什么重要 | 获取方式 |
| --- | --- | --- |
| OS / WDDM / 驱动 | Windows WDDM 预留、PTX JIT 目标（sm_xx）、驱动限制 | `host_probe.py`；`nvidia-smi` |
| GPU 型号 / VRAM 总量 / 空闲 | 容量硬顶、Tier0/Tier1/KV/scratch 预算 | `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version` |
| CPU 核数 / 指令集 | host 编排、反量化、CPU sim 上限 | `os.cpu_count()`、平台信息 |
| RAM 总量 / 可用 | 权重缓存、pinned staging、CPU-only 路径 | `/proc/meminfo` 或 OS 查询 |
| 磁盘类型 / 顺序读 / 随机读 | 流式专家/层加载硬顶（NVMe vs HDD 可差 30×） | 测 64–512 MiB 顺序读与 4K 随机读 |
| 可用磁盘空间 | 权重、快照、临时文件 | `df`/`shutil.disk_usage` |
| MoonBit 工具链 | 构建/测试命令兼容性 | `moon version`、`moonc -v` |
| 现有服务/占用进程 | exe 占用会伪装成构建失败；VRAM 被占会扭曲预算 | `tasklist`/`ps`、`nvidia-smi` |

**带宽测量建议**（写入证据）：
- VRAM D2D：`cudaMemcpy` 设备到设备 event 计时多轮中位（MoonKUDA 实测 128 MiB 147.4 GB/s，512 MiB 137.9 GB/s；区间 145–149 GB/s）。
- pinned H2D：26.4 GB/s（PCIe Gen5 x8 理论 31.5 GB/s 口径）。
- NVMe：1 线程随机切片 ≈0.7 GB/s，8–16 线程 × 256 KiB–1 MiB ≈2.4–3.0 GB/s；warm OS cache ≈5 GB/s；外置 USB HDD 顺序 77–88 MB/s、4K ≈261 IOPS。
- 没有实测时只能用接口理论值并显式标「理论估算」；禁止把理论值当实测基线。

**分档决策示例**：

| 主机档位 | 第一优先级 | 不要先做 |
| --- | --- | --- |
| 8 GB VRAM 消费 GPU（RTX 5060 Laptop 等） | 容量账本、Tier0 常驻 + WeightPlane 专家流式、预取/缓存、减少回源字节、分页 KV | 先把所有层常驻；先做 tensor-core GEMM 融合却没解决专家流量 |
| 16–24 GB | 扩大常驻层/专家缓存/KV；batch prefill/GEMM；FlashAttention；减少 swap/回源 | 不做容量模拟就假设全模型常驻 |
| 32–48 GB+ | 减少 host 编排、launch/sync、kernel 融合、CUDA Graph、计算/带宽比（WMMA/tensor core） | 继续按 8 GB 的流式假设做低 ROI 读优化 |
| 数据中心 HBM | 高并发批处理、paged attention、TP/EP、图优化 | 只盯单条 GEMV 微调 |
| NVMe 快 / HDD 慢 | 读链深度、合并读、LRU/LFU、预取、热专家常驻 | 用 SSD 口径估计 HDD 上限 |
| 无 GPU / 驱动缺失 | CPU sim 验数值/契约；明确说明性能结论仅适用于 CPU | 承诺 GPU 性能或假装 GPU 路径已验证 |

---

## 2. 四类硬件上界（必写至少一条定量上界）

### 2.1 容量上界

```
resident_bytes(Tier0 + static + LM head + embedding)
+ KV_bytes(seq_cap) + state_bytes(SSM/delta)
+ scratch_bytes(prefill/batch) + staging_bytes + reserve_os
<= free_vram_at_build
```

- `KV_bytes = 2 * layers * n_kv * head_dim * seq_cap * bytes_per_elem`（逐模型核对实际布局）。
- 超限时：换流式（WeightPlane/Tier1）、量化 KV、paged KV、减小 batch/seq、或换主机档位预期。
- 任何新常驻权重（draft/预测器/额外层）上传后必须重算剩余预算。
- 示例：8 GB 主机 Gemma4 Tier0 1.47 GiB + KV + scratch，Tier1 预算按 `free - 768 MiB` 且 cap 5.2 GiB；hy_forward 用 `free - 512 MiB` cap 4.2 GB（改前读当前代码常量）。

### 2.2 带宽上界

```
decode_tok_s_bound = achieved_bw_bytes_per_s / bytes_per_token

bytes_per_token = 每 token 必须读/写的权重切片
                + 活跃专家字节（MoE top-k）
                + KV/状态读写增量
                + 激活/中间张量流量（若未融合）
```

- 区分：D2D/HBM、PCIe H2D、NVMe 顺序/随机、OS 缓存命中率。
- 冷热分别记录；warm cache 情况下用 5 GB/s 类口径时需说明是页面缓存，不代表流式冷读硬顶。
- 示例：hy-mt3 每 token top-8 专家 ≈1.064 GB，NVMe 2.4–3.0 GB/s → 流式上界 ≈2.3–2.8 tok/s（实测 2.91 tok/s 同量级）；若 `字节/带宽` 已接近实测，则继续改 GEMV 无意义，应改读链/批量/缓存。
- 示例：0.8B Q8 全常驻每 token ≈7.23 GB（22 层 ×2 圈 ×152 MB + LM head 542 MB），48.75 ms 对应 ≈148 GB/s，已贴近实测 D2D（145–149 GB/s）；下一步要靠量化减字节或批量 prefill，而不是继续合并 launch。

### 2.3 算力上界

```
compute_seconds = flops / achieved_flops_per_s
ridge_point = peak_flops / peak_bw
若 arithmetic_intensity = flops/bytes < ridge_point，则仍走带宽上界
```

- 没有 `ncu`/硬件计数器时，用模型规模（参数量、层数、dim、ffn、seq）估算 FLOPs，并明确标注「估算」。
- Prefill O(n²) 注意力与 batch GEMM 的算力/带宽比重不同；拿 prefill 数据去推 decode 上界是错误口径。
- 实测效率用 `actual_ms / max(memory_bound_ms, compute_bound_ms)` 表达，不要只报绝对 tok/s。

### 2.4 调度/延迟上界

```
per_token_overhead ≈ kernels_per_token * launch_us
                   + syncs_per_token * sync_us
                   + copies * copy_us
```

- qwen4exp 实测口径：约 725 次 stream sync 与 1395 次 GEMV（L40 阶段），token1 profile `ms_sync≈352 ms`、`moe≈490 ms`、`hc≈194 ms`、`lm≈77 ms`；这说明峰值带宽上界不低但主机编排/同步先卡住，优化应按 sync/kernel/拷贝计数收敛。
- 有 batch 后，把 `kernels_per_token` 摊薄（token-major batch GEMV、32-token GEMM），但注意小 group 变慢的负收益（实测 32-token 分组 vs 小分组需 A/B）。
- FlashAttention/在线 softmax 消除 O(n²) 中间矩阵物化；paged KV 减少容量与碎片；二者是 prefill/长上下文的主项，不应与 decode GEMV 混在一个对比表。

### 2.5 磁盘流式上界

```
stream_tok_s_bound = disk_bw / (expert_bytes_per_token - cached_hit_bytes)
```

- 命中率决定实际回源量：`bytes_miss = bytes_total * (1 - hit_rate)`；记录 Tier1/Tier2 hits、miss_bytes、evict_bytes、reader slots/workers。
- 硬顶（冷读）与 warm cache 重放分别写；外置 HDD 与 NVMe 不可混用同一上限。
- 读链并行度受 pinned staging、reader 槽位数、NVMe QD 约束；先测实际可达到的读带宽再推算。

---

## 3. 代码优化上限探索（必修）

### 3.1 从真实代码建立「当前路径账本」

对每个候选优化，先回答这些计数（从代码/插桩/日志读，不靠猜）：

| 维度 | 要读/数什么 | 例子 |
| --- | --- | --- |
| 权重字节 | 每 token 实际读取张量/切片、是否重复加载、是否 Tier0 常驻 | hy-mt3 Tier0 2.33 GB + top-8 专家 1.064 GB/token |
| 反量化 | 每 token 反量化次数、是否整张量/整专家、是否融合进 GEMV | GIDX 专家切片按需反量化 vs FP32 全量 |
| kernel/launch | 每 token/层 launch 数、是否逐 head/逐 token | 0.8B 融合前 ~9.2k launch → 融合后 ~840 launch |
| stream sync | 每 token/层 sync 数、host 等待点 | qwen4exp 曾 ~725 sync/token |
| 拷贝/传输 | H2D/D2H/D2D 字节与时序、是否 pinned/async | pinned H2D 26.4 GB/s；同步拷贝阻塞流水 |
| 内存分配 | 每 token/每次 build 分配/释放、scratch 是否复用 | scratch 一次分配复用 vs 每层分配 |
| 缓存/预取 | reader 槽位、预取提前量、LRU/LFU/预测器命中 | 预测 top-16 重叠 85.61%；B=8 专家并集比 0.46 |
| 循环/批次 | 串行 prompt O(n²)、batch 分组大小、并行 token 数 | Gemma4 chunk≤512；Muse chunk=32；MiniCPM5 B≤8 |
| CPU 标量热点 | host rmsnorm/softmax/route/循环、是否可设备化/向量化 | qwen4exp HC/SSM/MoE host 编排 |

### 3.2 计算两个上界并写差距

```
当前实现上界 = 硬件上界约束下，当前路径（含现有开销）可达到的理论值
优化后上界   = 消除指定 overhead（sync/launch/重复读/串行 prefill/未融合）后的理论上界
可优化空间   = 优化后上界 - 当前实测
硬件余量     = 硬件上界 - 优化后上界（来自无法消除的硬件约束）
```

只有把「硬件余量」与「可优化空间」写清楚，才能对用户说方向值不值得做。若可优化空间 > 10–20%，即使硬件带宽已近顶，仍应优先消除代码 overhead；若硬件余量已解释掉剩余差距，给出算式与实测。

### 3.3 优化阶梯（按 ROI 排查，不要漏项）

1. **消除重复与浪费**：重复加载、重复反量化、每 token 重建上下文、无谓 sync、重复分配/清零、未跳过已驻留切片（如 `plane_prefetch_expert` 跳过 Tier1）。
2. **容量与流式策略**：Tier0 常驻（attention/router/shared/LM head/embedding）、WeightPlane Tier1/Tier2、LRU/LFU/预测器预取、pinned reader 槽位与合并读、quantization（Q4_K/Q3_K/Q6_K/BF16）。
3. **融合与减少 launch**：fused GEMV（gate/up dual、down+scale+add）、RMSNorm+residual、SwiGLU/GeGLU、RoPE/attention gate、QKV 融合、减少 host 同步。
4. **批处理与 prefill**：token-major batch GEMV、32-token 寄存器 GEMM、layer-major 批量 prefill、chunk≤512、FlashAttention/online softmax、并集专家共享加载、chunk 大小与分组 A/B。
5. **KV/状态与长上下文**：paged KV（16-token 页、SWA 环形回收）、KV/session 快照复用、F16 KV 等（注意既有实现当前 F32 KV 的限制）、prefix cache。
6. **调度与图**：CUDA Graph/eager launch 合并、批处理并发、减少 CPU 提交、避免小 group 变慢的退化。
7. **硬件目标化**：换更大显存/更高带宽主机时先算 roofline，再决定 tensor-core/WMMA、并发、TP/EP；不要把 8 GB 流式实现直接搬到强卡就宣称达到 roofline。
8. **停止前最后检查**：是否还有未测的简单项（prefetch slot、跳过驻留、bitmask、量化、减少 sync）？每一个被否掉的候选都要有实测或明确推导。

### 3.4 小实验 / Spike 模板（大改造不能不做）

- 目标：验证某个上限假设的最小实验（单层微基准、合成带宽、单算子对拍、route overlap 统计、capacity 账本）。
- 输入：真实权重路径/合成张量形状、固定 build 类型、warmup 与重复次数、GPU/CPU 计时方式。
- 输出：实测 ms/GB/s、与上界比值、瓶颈归因、下一步是否值得完整实现。
- 若无法跑 GPU（缺驱动/权重），至少完成：代码路径计数 + 主机数据（从用户提供/探测）推导 + 给出可复现实验命令与预期判据。

---

## 4. 针对用户想法的标准回复（必须按此写）

```markdown
## 结论
可行 / 可行但有前提（前提是…）/ 需要某类改动（最小切口是…）/ 受硬件约束但仍有可测空间（约 X%）

## 代码依据
- 当前路径：`src/...::func` — 每 token 读取 … B、launch … 次、sync … 次、是否批量/常驻/预取
- 当前实现上界：…（公式 + 代码常量）

## 硬件依据（用户主机）
- 主机档位：GPU … VRAM … free … / NVMe … / RAM …（实测/用户提供）
- 带宽/容量/算力/磁盘上界：…（公式 + 数字；估算标注）

## 可优化空间与最小下一步
- 当前实测：…；优化后上界：…；差距来源：…
- 最小实验/切片：命令 `…`，判据：…，预期：…

## 风险与边界
- 精度/容量/兼容/回滚/未验证项
```

**禁止回答**：「方向收益不大」「已经到顶了」「暂时不做」「太复杂不划算」而不带上面的代码与硬件证据。若真的当前硬件上界受限，也需说明「在什么硬件档位/什么改动下才有收益」，并给出可验证计算。

---

## 5. 基准与测量纪律（避免假结论）

1. 固定：模型/权重路径与量化、build 类型（native debug/release）、prompt token 数、max_new、采样参数、会话窗口、GPU 空闲（nvidia-smi 记录 free/total）。
2. 每次只改一个变量；A/B 在同一会话交替跑，记录多轮中位数与波动范围；分开 build / prefill / decode。
3. 标出热态：OS 页面缓存、GPU 缓存、WeightPlane Tier1 命中率、Tier2 hits、evict bytes。
4. 输出 token 一致或数值容差内一致是硬门槛；只快不对不算优化。
5. 记录负结果：哪个方向测量后收益小/回退，保留数据与原因，供后续不再重复；负结果也要有实测。
6. 检查瓶颈归属：`ms_wait`（读盘等待）、`ms_sync`（同步）、`ms_dequant`、`ms_launch`、`ms_fused`、`ms_copy`、`prefill_chunks`、`bytes_read/token` 等计数器优先于笼统总时间。

---

## 6. MoonKUDA 复盘数据（作为上限推导的范例，不是固定承诺）

- 0.8B 设备全驻留：284 张量 800,881,920 B 回读 0 差异；融合前 113.4 ms/token（~9.2k launch），融合后 48.75 ms/token（~840 launch，~20.5 tok/s），对应 ~148 GB/s 接近实测 D2D 上限；剩余优化需减字节（Q4_K）或批量 prefill，而非继续合并 launch。
- qwen4exp：host 34 s/token → GPU 0.30–0.47 s/token（70–110×），但仍有 ~725 sync、~1395 GEMV/token 的 host 编排；说明 GPU 带宽上界远未触顶，代码路径上界受 sync/launch 限制。QSA k-pool indexer 将上下文从 `pos<4` 扩到完整长上下文（2048-cell dense 等价预算 + top-k 池选择 + tail）。
- MedGemma 2 26B-A4B（8 GB，native debug）：prefill 64-token 8.06→3.06 s，512-token 16.17→7.44 s（P0→P3c：layer-major batch prefill → token-major batch GEMV → FlashAttention → 32-token GEMM/专家 gather-scatter）；paged KV 与 flat 输出逐 token 一致，kv_cap=4096 容量 960 MiB vs 1.72 GiB flat。
- hy-mt3 30B（8 GB）：Tier0 2.33 GB，每 token top-8 专家 1.064 GB；NVMe 2.4–3.0 GB/s → 流式上界 ≈2.3–2.8 tok/s（实测 2.91 tok/s 同量级）；继续优化需读链、缓存/预取、批量，而非只看 GPU 算力。
- MiniCPM5-15B-A2.5B 8 GB：Q4_K 9.12 GB + DSpark draft 0.86 GB；顺序 speculative 验证硬顶 = 1 token/forward（early-stop 只能打平），layer-major 批量验证+专家并集共享将 32-token 从 4.27–4.39 s 降到 3.36–3.38 s（21–24% 快）；继续提升需 batched GEMV/GEMM；Q3_gud-LCO+专家预测器 32-token 2.07 s（15.5 tok/s），冷读 3.21 GB vs Q4 4.60 GB。
- Muse-Glimmer 1.5 30B 8 GB：16/52 层常驻 + 36 层流式（alloc≈6.36 GB）；chunk=32 batch prefill + `attn_g4_flash` 使 13-token `gen_ms` 136.3→10.6 s（12.8×）。
- 主机外置 USB HDD：顺序 77–88 MB/s、4K ≈261 IOPS，比内部 NVMe 慢 30–37×；不应再作为热权重/热 KV 数据面。

以上数字只对相同硬件/构建/口径成立；换主机或 release build 必须重新测量，不可直接外推。估算或跨主机外推必须标注。

---

## 7. 交付前自检（逐项打勾）

- [ ] 已运行/记录用户主机探测（OS/GPU/VRAM/RAM/磁盘/moon）。
- [ ] 写了容量、带宽、算力、调度/磁盘中至少一条定量上界公式与数字。
- [ ] 写了当前代码路径的字节/launch/sync/拷贝/缓存/批次计数及其来源（file:function 或日志）。
- [ ] 区分了硬件硬顶与代码实现上界，并给出可优化空间。
- [ ] 至少尝试/设计了一个可验证小实验；没有以「收益小/太难」跳过。
- [ ] 对用户的方案给出了 5 段式回复（结论/代码/硬件/空间与下一步/风险）。
- [ ] 所有「估算」已标注，所有「实测」有命令与数据；未跑项目标「未验证」。
- [ ] 负结果有实测数据与原因记录。
