# L14 蓝图：纯 GPU 推进路径（从 R1-02 已闭合到 R5 收口）

> 本蓝图是 **判定依据**，不是计划。每条 L1 都写得出「一条命令的输出」。
> 唯一事实源：本文件。与 `docs/blueprints/L13-engine-rewrite.md` 的关系见 §0.3。

## 0. 目标、边界与前置事实

### 0.1 目标
把 MoonKUDA 从「GPU 可用但生产路径零 GPU 执行」推进到「**生产路径算子数学 100% 在设备，权重流过式有序供给，CPU 不拖慢 GPU**」，并让申报书的性能口径与实测一致。

### 0.2 唯一事实源与冲突消解（重要）

现存两份蓝图，**口径冲突**，必须先消解，否则后续实施会漂移：

| 文件 | R3 权重面口径 | 判定 |
|---|---|---|
| `docs/blueprints/L13-engine-rewrite.md` §3.4 | 「注意力权重量化常驻显存，跨 token 零重复传输」 | **与用户拍板冲突，作废** |
| canonical `plan.md`（12/07 session）R3-01/02 | 「权重零常驻：显存常驻中不含权重张量」「有序调度：上传序 == 计算序 == 累加序，单 stream 无 atomics」 | **有效** |

用户已拍板（2026-11/12）：**权重流过式**，显存常驻不含权重；每层专家 **ID 升序去重 → 按序上传/计算/累加，单 stream、无 atomics**。

**处置（OQ-1，需用户确认）**：以 canonical `plan.md` 为准，把 L13 §3.4 改写为流过式口径并加指向本文件的指针，避免两份蓝图并存。

### 0.3 本蓝图与 canonical plan.md 的关系
本文件**不重写** canonical `plan.md` 的目标架构与硬件口径（PCIe Gen5 x8 ≈31.5 GB/s、显存 179.2 GB/s、300 GB/s 设计口径、2.49 GB/token 流量表），那些仍然有效。本文件只做两件事：

1. **把「纯 GPU」推进路径按「哪一段 CPU 还在算」切成可判定的阶段**，并给出每段的验收断言；
2. **钉住当前真实缺口**（下面 §1），防止用「已有 9 个 PTX kernel」冒充「生产路径在 GPU 上」。

## 1. 当前真实缺口（实测，非推测）

### 1.1 设备侧已具备（已验证，可直接复用）
| 能力 | 证据 |
|---|---|
| pinned host 分配 + 流序异步 H2D/D2H + event | `e75c122`；`src/engine/transport.mbt` |
| 4 个量化融合 GEMV 核（BF16/Q8_0/Q6_K/Q4_K），设备 == CPU oracle == 权威 host | `b49e56d`；`docs/evidence/r1-02-q4k-fix-2026-12-11.log` |
| 无驱动即 `Err`，不回退 CPU | `src/engine/transport.mbt:32` |

### 1.2 生产路径仍在 CPU 上算的地方（这是「纯 GPU」的真正缺口）
| 缺口 | 位置 | 证据 |
|---|---|---|
| **LM head 整个 vocab×dim 点积在 host CPU**，且每 token 从磁盘 fread + 逐块反量化 | `ffi/moonkuda_stub.c:2447` `moonku_gguf_lm_head`；`src/hy_v3.mbt:468` | 该 C 函数只做文件 IO 与标量累加，无任何 CUDA 调用 |
| 专家权重按需反量化在 host | `ffi/moonkuda_stub.c:2409` `moonku_gguf_dequant_expert`；`src/lazy_weights.mbt:205` | 同上 |
| 注意力权重逐层反量化在 host | `src/lazy_weights.mbt:184` `moonku_gguf_dequant` | 同上 |
| 六条前向全部无 GPU 调用 | `src/{full_forward,hy_v3,qwen4exp,gemma4,ssm,moe}.mbt` | `ku_launch|moonku_cu_` 在这 6 个文件中的实测命中数 **全为 0**（2026-12-11 逐文件复核） |
| KV cache 在 host | `src/hy_v3.mbt` KV 缓冲 | host 侧分配 |
| 路由 top-k 在 host，且需读回 logits | `src/hy_v3.mbt:88-98` | 计划允许（读回 128 float），但不得夹带等价标量 GEMV |

**结论**：R1 已把「设备算子」造出来，但**没有任何一条生产前向把它接上**。

**今日实测（2026-12-12 复核，qwen08b-full.bin，8 token/轮，release 构建，**同一会话内交替**跑 GPU/CPU，各 3 轮取中位数）**：

| 档位 | 3 轮实测 tok/s | 中位数 | ms/token | first_token_ids |
|---|---|---|---|---|
| GPU 可用（默认） | 0.31295 / 0.31181 / 0.31220 | **0.31220** | 3202 | [15,1,198,2,3] |
| `MOONKUDA_FORCE_SIM=1`（强制 CPU） | 0.31220 / 0.31162 / 0.31220 | **0.31220** | 3202 | [15,1,198,2,3] |

两档 token id 完全相同，**吞吐四位小数完全相同**。这是「生产路径零 GPU 执行」最干净的证据：启用 GPU 后端与强制 CPU 的吞吐一模一样，GPU 的贡献精确为零。有效带宽 0.96 GB/s，正是 host F32 访存的量级，不是任何 GPU 路径的量级。

**结论**：**GPU 对生产吞吐的贡献为零，且强制 CPU 并不慢**。

> **口径纪律（本条为 2026-12-12 复核后新增）**
> ① 该 bench 是**磁盘与页缓存敏感**的：冷缓存下 debug 档为 0.08182 tok/s，全量预热 3 GB 权重后升至 0.1450（+77%）。**任何 tok/s 数字必须连同缓存状态一起记录**，否则不可复现。
> ② 12-08 记录的 0.2046 tok/s 今天不可复现。已用 worktree A/B 排除代码因素：把 12-08 的提交 e8fb632 今天编译，bench 得 0.1444 tok/s，与 HEAD 的 0.1450 同速（差 0.4%）。**故历史数字的漂移是机器状态差异，不是代码回退**（证据：docs/evidence/perf-audit-2026-12-12.log）。
> ③ hy-mt3 同法 A/B：把**记录 46 s 的那个提交** ece6ab6 今天编译，hyfull 3 轮中位 debug 48.28 s / release 24.66 s，与 HEAD 的 48.25 s / 24.38 s 同速（HEAD 略快）。**hy-mt3 未被改慢。**
> ③ 一律用 release 构建 + 3 轮中位数 + 权重预热后测量。

### 1.2.1 权重字节实测（hy-mt3，GGUF 直读，2026-12-11）

权威来源：`models/moe/hy-mt3-30b-a3b-q4km.gguf`（19,502,694,048 字节，766 个张量，arch=hy_v3）。

| 项 | 形态 | 字节 | 每 token 流量 |
|---|---|---|---|
| `output.weight`（LM head） | [2048, 120832] BF16 | 494,927,872（472 MiB） | **472 MiB**（每 token 必算） |
| `token_embd.weight` | [2048, 120832] BF16 | 494,927,872（472 MiB） | 仅首次 embedding 用 1 次 |
| 每 MoE 层全部 128 专家（gate+up Q4_K / down Q6_K） | 3 张量 | 391,643,136（373.5 MiB） | 每专家 3,059,712 B × 8 专家 × **47 个 MoE 层** = **1,150,451,712 B（1097 MiB）** |
| 每层注意力权重（q Q6_K / k,v Q8_0 / output Q6_K） | 4 张量 | 15,990,784（15.25 MiB） | × **48 层**（含 dense 层 0，它也有注意力） = **767,557,632 B（732 MiB）** |
| 层 0 的 dense FFN（gate/up/down BF16） | 3 张量 | 84,934,656（81 MiB） | **81 MiB**（每 token 必算） |

**每 token 权重流量合计 = 1,150,451,712 + 767,557,632 + 84,934,656 + 494,927,872 = 2,497,871,872 B ≈ 2.50 GB**

> 口径提示：早前流量表写「2.49 GB/token」，**数值巧合但构成完全不同** —— 它把注意力算成 1.38 GB（实测 732 MiB）且**漏掉了 LM head 472 MiB 与 dense 层 81 MiB**。两者误差方向相反才凑到相近的总数。本表以 GGUF 直读为准。

**层数事实**：`blk.*` 索引为 0–47 共 **48 层**；层 0 为 dense（有 `ffn_gate/up/down`、无专家），层 1–47 为 MoE（16 个张量/层）。

**这组数字的含义**：按 PCIe Gen5 x8 ≈31.5 GB/s 口径，单 token 光搬权重就需 ≈79 ms；
按显存 179.2 GB/s 口径需 ≈13.9 ms（@300 GB/s 口径 ≈8.3 ms）；按 NVMe 0.81 GB/s 则需 ≈3.08 s。
**因此「纯 GPU」的收益不在算子本身，而在把这条搬运流水线做到有序、重叠、且不被 host 反量化拖慢** —— 这正是 R3 的重心。

### 1.3 口径澄清：什么算「纯 GPU」
- **算子数学 100% 在设备**：attention / FFN / 路由 logits / 采样 / 反量化全部在设备执行。
- **主机只做**：层循环驱动、路由 top-k 选择与升序去重、KV 账本、H2D/D2H 搬运、预取线程。
- **权重来源是独立供给链**：磁盘 → 主机 RAM → PCIe → VRAM。物理上必须搬运，这不是「把计算放回 CPU」。
- **主机侧不得出现与 op_layer 等价的标量实现**（L0-02）：例如不得用 host 算一次 vocab 点积再「顺便」在设备上做一遍。

## 2. 断言表

### 2.1 L0 全局硬约束（8 条，全阶段共用）

| # | 约束 | 通道 | 来源 |
|---|---|---|---|
| L0-01 | 生产路径无驱动/初始化失败时非零码退出并打印原因，禁止回退 CPU | cmd | 用户拍板 |
| L0-02 | 生产路径零 CPU 等价算子：host 不得出现与 op_layer 等价的标量实现 | read | 用户拍板 |
| L0-03 | 数值不回归：新引擎与既有实现逐 token id 相同 | cmd | 既有 hy-mt3 口径 |
| L0-04 | **分层驻留**：显存常驻含 token 无关权重（注意力+LM head+embedding）与热专家，其余权重经 RAM→PCIe 流过；峰值 ≤ 空闲 − 512 MiB | cmd | 用户 2026-12-12 拍板（分层驻留，推翻早前「零常驻」） |
| L0-05 | 每断言完成即提交；证据落 `docs/evidence/` 带日期 | read | 既有纪律 |
| L0-06 | 门禁全绿：check --deny-warn / test / build / verify_all | cmd | 既有纪律 |
| L0-07 | 旧代码先归档再下线（`docs/archive/<日期>/`），不删除 | read | AGENTS.md 硬规则 5 |
| L0-08 | 申报书性能表述与实测口径一致 | read | 既有纪律 |

### 2.2 R1-03/04：算子层接线与真实权重端到端（本轮下一步）

| # | 断言 | 通道 |
|---|---|---|
| R1-03a | op_layer 暴露统一 op 接口；每个 op 有 CPU oracle 孪生且各有单测 | cmd |
| R1-03b | 设备 GEMV 批量：M=8（MoE 路由宽度）一次 launch，结果与 CPU oracle 最大相对误差 ≤1e-5 | cmd（真实 GPU） |
| R1-03c | **真实权重端到端**：从真实 hy-mt3 GGUF（`models/moe/hy-mt3-30b-a3b-q4km.gguf`，19,502,694,048 字节）取一个专家（Q4_K/Q6_K 各一），设备融合 GEMV 结果与 `moonku_gguf_dequant` 权威 host 逐值一致（≤1e-5），非仅合成块 | cmd |
| R1-03d | 设备 GEMV 吞吐 ≥ 内存带宽口径的 50%（即单专家 2.83 MiB 权重反量化+点积的设备耗时 ≤ 理论值 2 倍） | cmd（计时埋点） |
| R1-04 | LM head 设备化前置：vocab×dim 点积可在设备执行（分块 + 设备侧融合 GEMV），host 不再逐 token 读磁盘算点积 | cmd |
| R1-05 | 既有 9 个 PTX kernel 行为不变（回归不退） | cmd |

### 2.3 R2：统一层循环与架构描述

| # | 断言 | 通道 |
|---|---|---|
| R2-01 | ArchSpec 覆盖 hy_v3 全部结构要素：48 层（dense×1 + moe×47）、dim 2048、32/4 头、hd 128、128/8 专家、rope base 11158840、NEOX 配对、sigmoid+bias 路由 | cmd（字段断言） |
| R2-02 | 层类型序列由 ArchSpec 驱动；同一份层循环代码处理 dense 与 moe 层（层循环定义点 = 1） | read |
| R2-03 | 张量名解析支持模板与别名（hc_attn_down_inject 合并列、ssm_beta/ssm_beta_alpha 变体） | cmd（单测） |
| R2-04 | 统一层循环对 hy-v3 产出与既有 `hy_v3.mbt` 相同的 token id 序列（≥6 token） | cmd |
| R2-05 | 每层 RMS 有限且有界；每层中间激活在设备上产生（host 不再持有层激活数组） | cmd |
| R2-06 | **LM head 走设备**：生产路径的 vocab 点积在设备执行，host 读回的只有 top-k logits | cmd（埋点 + read） |
| R2-07 | **路由 logits 在设备算**：gate 的 GEMV 在设备完成，host 只读回 128 个 float 做 top-k 选择 | cmd（埋点） |
| R2-08 | **注意力权重不再逐层 host 反量化**：注意力权重以量化形态流到设备，设备端融合反量化+点积 | cmd（埋点） |

### 2.4 R3：流式权重面与有序调度（本路径重心）

| # | 断言 | 通道 |
|---|---|---|
| R3-01 | **分层驻留**：Tier 0 = token 无关权重常驻显存（hy-mt3 为注意力 732 MiB + LM head 472 MiB + embedding 472 MiB = 1.64 GiB）；Tier 1 = 热专家显存 LRU；Tier 2 = 主机 RAM LRU（原始量化字节）；Tier 3 = NVMe。每 token 跨 PCIe 字节 = Tier 0/1 未命中部分。峰值 ≤ 空闲 − 512 MiB | cmd（显存映射埋点 + nvidia-smi 采样） |
| R3-02 | 有序调度：每层专家按 ID 升序去重后上传/计算/累加；上传序 == 计算序 == 累加序；单 stream 无 atomics | cmd（事件序日志断言单调） |
| R3-03 | 跨层预取：层 L 计算期间层 L+1 的权重已进入 staging（时间戳交错） | cmd |
| R3-04 | 槽位环：单次设备端权重分配 ≤ 256 MiB；K×slot ≤ 256 MiB | cmd |
| R3-05 | 传输重叠：稳态 H2D 有效带宽 ≥ 实测链路（Gen5 x8 ≈31.5 GB/s）的 70%（≥22 GB/s） | cmd（字节/耗时埋点） |
| R3-06 | 显存侧吞吐 ≥ 实测峰值 70%（≥125 GB/s；@300 口径即 ≥210 GB/s） | cmd |
| R3-07 | 稳态 TPOT ≤ 理论下界 1.5 倍（PCIe Gen5 x8 口径 ≤120 ms；显存口径 ≤21 ms） | cmd（3 轮取中位数） |
| R3-08 | 主机 RAM LRU 缓存原始量化字节：稳态每 token 磁盘读字节 ≤ 0.2 GB（当前为 2.49 GB） | cmd（磁盘读字节埋点） |
| R3-09 | 缓存容量与命中率有埋点：占用 ≤ 12 GB，注意力权重命中率 = 100%，专家命中率 ≥ 90% | cmd |

### 2.5 R4：引擎入口与服务面

| # | 断言 | 通道 |
|---|---|---|
| R4-01 | 新引擎提供统一生成入口（generate/generate_batch），服务面只此一条路径 | read |
| R4-02 | 无 GPU 时非零码退出 + 明确原因文本 | cmd |
| R4-03 | `engine_scope` 如实反映执行范围（device-stream / oracle） | cmd |
| R4-04 | CPU oracle 仅用于对拍与单测，默认不启用 | cmd |
| R4-05 | hy-mt3 服务续写可读（The capital of France is → 首 token 13847）且两次逐位一致 | cmd |
| R4-06 | **GPU 真的在生产路径上生效**：`bench`（GPU 可用）的 tok/s 显著高于 `MOONKUDA_FORCE_SIM=1`（强制 CPU）；判据取「GPU 档 ≥ CPU 档 × 2」 | cmd |

### 2.6 R5：切换与旧代码下线

| # | 断言 | 通道 |
|---|---|---|
| R5-01 | 新引擎通过全部既有门禁与 selfcheck C1–C5 | cmd |
| R5-02 | 旧前向文件归档到 `docs/archive/<日期>/`（不删除） | read |
| R5-03 | 切换后仓库内仅一条前向实现路径 | read（层循环定义点 = 1） |
| R5-04 | 申报书更新为新引擎实测数据，删除旧 host-only 口径描述 | read |
| R5-05 | 申报书的 tok/s 数字与 R3-07 实测一致（同一次测量、同一口径），无第二套数字 | read |

### 2.7 L2 人工抽查（不自动核对）
- L2-01：申报书表述是否「先说结论、无防御性措辞」。
- L2-02：ArchSpec 的抽象是否足以支撑 qwen4exp 接入（不阻塞 hy_v3，但需人工判断扩展成本）。

## 2.8 2026-12-12 拍板：三项设计决策（推翻早前口径）

| 决策 | 内容 | 对本文档的影响 |
|---|---|---|
| **分层驻留**（推翻「权重零常驻」） | token 无关权重（注意力 + LM head + embedding）常驻显存，热专家显存 LRU，其余经 RAM→PCIe 流过 | L0-04 与 R3-01 已改为分层驻留口径；hy-mt3 每 token 跨 PCIe 字节由 2.50 GB 降到 1.15 GB（专家部分） |
| **0.8B 先行** | 先打通 0.8B 全驻留纯 GPU 路径（权重 763.8 MiB 可全驻显存），再做 30B 流式供给链 | 阶段顺序由「先 R1 算子层 → R2 统一层循环 → R3 流式」改为「**P1 = 0.8B 全驻留（§3.1 P1-0..P1-9）**，P2 = hy-mt3 分层驻留」 |
| **「GPU 算完写盘」的落点** | 只用于 prefill 批量化（一次权重 pass 算 N token）与 KV cache 落盘（长上下文）；decode 路径不落盘 | 新增 P1-8（prefill 批量化）与 KV 落盘要求；§2.6 已记录「decode 每 token 落盘 logits」被否决及其理由 |

## 2.9 P1-0 实测结果（2026-12-12，三件对账全部通过）

证据：`docs/evidence/p1-0-reconcile-2026-12-12.log`。

### 2.9.1 设备带宽 W（实测，取代全部推算值）

| 传输 | 128 MiB | 512 MiB |
|---|---|---|
| 设备内 D2D 拷贝 | **147.44 GB/s** | **137.93 GB/s** |
| pinned H2D（PCIe） | **25.80 GB/s** | **26.44 GB/s** |

- **早前文档的「显存 179.2 GB/s」是十进制笔误**（512-bit×28 Gbps÷8 = 1792 GB/s 被写成 179.2），且本卡是 128-bit 而非 512-bit。
- 拷贝的总线流量是字节数的 2 倍（读+写），即 **276–295 GB/s**，与 128-bit GDDR7 理论峰值 384–448 GB/s 在 62–77% 的拷贝效率区间自洽。
- PCIe 实测（26 GB/s）比早前引用的 31.5 GB/s 低约 16%，**所有口径上界按实测重算**。

### 2.9.2 按实测重算的上界

| 口径 | 每 token 跨 PCIe/显存字节 | 上界 tok/s |
|---|---|---|
| 0.8B 全驻显存（Tier 0 命中全部，跨 PCIe = 0） | 显存读 0.801 GB ÷ 138 GB/s = 5.81 ms | **约 172**（按总线读流量 276 GB/s 计约 344） |
| hy-mt3 分层驻留 | 专家 1.150 GB ÷ 26.4 GB/s = 43.6 ms | **约 22.9** |
| hy-mt3 零常驻（对照） | 2.498 GB ÷ 26.4 GB/s = 94.7 ms | 约 10.6 |

⇒ 分层驻留把 hy-mt3 的上界从 10.6 抬到 22.9 tok/s（**约 2.2 倍**），「推翻零常驻」的决策收益成立，绝对值比早前按 31.5 GB/s 估算的低约 16%。P1-9 的验收门槛「≥ 50 tok/s」留有充分裕度，且**不因实测上界更高而放松**。

### 2.9.3 0.8B 模型事实（GGUF 直读，取代早前推导值）

- **head_dim = 256**，来源是 GGUF 自己的 `attention.key_length` / `value_length`。**早前写的「embedding_length / head_count = 128」是错的** —— 该式只对标准 MHA 成立，本架构 query 投影比 head 维宽（`attn_q` = [1024, 4096] = 16×256，而 `attn_output` = [2048, 1024] = 8×256，Qwen3-Next gated attention 结构）。MKW1 快照头的 256 才是对的。
- **层清单 = 24 个 trunk 层（blk.0–23）**，而 `block_count` 声明 25、`attention.recurrent_layers` 也有 25 个标志位。**第 25 层是 MTP（多 token 预测）层，不是缺失的层**：fork 的 `qwen35.cpp` 里 `case 24: n_embd==1024 → LLM_TYPE_0_8B`（0.8B 的 trunk 就是 24 层），`nextn_flags` 把 trunk 与 MTP 分开加载，`is_recr_impl[i] = (i < hparams.n_layer()) && ...`（只有 trunk 层参与 recurrent 判定），GGUF 的 `nextn_predict_layers = 1` 对上 24+1=25，fork 注释亦明说 MTP 层是 dense attention-only、必须标记为非 recurrent（与 `recurrent_layers[24] = false` 吻合）。**⇒ 24 个 trunk 层是完整的，循环界取张量清单实测值 = 24。**
  （早前证据文件里「文件缺第 25 层」的说法**已作废**，见 `docs/evidence/p1-0-reconcile-2026-12-12.log` 的更正段。）
- 混合结构：**24 层全部含注意力路径**，其中 **18 层额外含 SSM 路径**，**6 层（L3/7/11/15/19/23）为纯注意力层**。
- 权重总量 800,881,920 B（763.8 MiB）；每 token 权重流量 = 层 506 MiB + LM head 257.6 MiB = 763.8 MiB。
- KV cache（head_dim=256 修正后）：每注意力层每 token 2(K,V)×2 kv head×256×2 B(fp16) = 2048 B，× 6 层 = 12,288 B/token。
- GGUF 头有 **10.44 MiB**（tokenizer 词表在 metadata 里），头部读取必须按此尺寸分配；解析必须边界安全，越界返回 None 而非 panic。

### 2.9.4 qwen35 gated attention 的精确语义（P1-4 的设计输入，来自 fork）

fork `models/qwen35.cpp` 的 `build_layer_attn` 给出权威语义：

| 项 | 事实 |
|---|---|
| q 张量宽度 | `n_embd_head_k * n_head * 2` = 256×8×2 = **4096**（`attn_q` = [1024, 4096]） |
| **布局** | **按头交错**：头 h 的 q 在元素 `[h*512, h*512+256)`，其 gate 在 `[h*512+256, h*512+512)`（fork 用 `ggml_view_3d` 的 `nb1 = esize*256*2` 与 gate 视图的 `offset = esize*256` 确定） |
| 归一化 | `attn_q_norm`（RMS，head_dim=256）只作用在 **q 部分**，rope 之前；`attn_k_norm` 同理只作用在 k |
| rope | Q/K 都过 **MRoPE**，`rope.dimension_sections = [11,11,10,0]`，`rope.dimension_count = 64`，base 1e7 |
| gate | `attn_gated = attn_pregate * sigmoid(gate)`，**在输出投影 `wo` 之前**；`wo` = [2048, 1024]（8×256 → 1024） |
| recurrent 层 | `attn_qkv_gate` = [q(2048) \| k(2048) \| v(2048) \| z(2048)] = 8192；`conv_dim` = 6144，`z` = `ssm_inner` = 2048 |

**⚠️ 既有 `src/block.mbt` 对 0.8B 的注意力是错的，不可直接复用**：`real_inputs` 取 `attn_q.weight` 的**前 2048 行**并当作 8 头×256 连续排列，既没有按头拆出 gate，也没有施加 `sigmoid(gate)` 相乘。在上面的交错布局下，前 2048 行 = 头 0 的 q、头 0 的 gate、头 1 的 q……所以它的 q 也是错的。其 e2e-block 测试之所以 PASS，是因为 host 参考 `ref_forward` 用了同样的错误形状 —— **该 PASS 只证明「设备 = host 参考」，不证明「设备 = 模型」**。

⇒ P1-4 必须按上表的语义重新实现，并新增一条**对模型**（而非对 host 参考）的断言：设备注意力的 top-1 token id 必须与 llama.cpp oracle 一致。

## 3. 阶段顺序与依赖

> **权威路径以 canonical `plan.md` 为准**（P1-0..P1-9 / P2-1..P2-8 / P3-1..P3-4 的逐条 Pass 条件在那里）。本节只给阶段关系与理由。

| 阶段 | 内容 | 依赖 | 产出 |
|---|---|---|---|
| **P1** | **0.8B 全驻留纯 GPU 路径**：P1-0 三件对账（设备带宽 W / 层清单对账 / head_dim 断言）→ ArchSpec+qwen35 张量名 → GGUF Q8_0 原始字节驻留显存 → 设备端 KV+SSM 状态 → 设备端注意力 → 设备端 SSM step → 设备端 LM head → 统一层循环与生成入口 → prefill 批量化 → 端到端验收 | — | `src/engine/{gguf,arch_spec,tensor_names,weights_dev,ssm_dev,attn_dev,lmhead_dev,layer_exec,engine}.mbt` |
| **P2** | **hy-mt3 30B 分层驻留**：RAM LRU + pinned staging + slot 环 + 跨层预取 + 有序调度 + Tier 0 常驻 + 设备端 MoE 路由 + KV 落盘 | P1 | `src/engine/weights_dev.mbt` 完善 + `src/engine/moe_dev.mbt` + 埋点 |
| **P3** | 服务面切换（`engine_scope=device-resident` / `device-stream`）+ 旧前向归档下线 + 申报书更新 + 门禁收口 | P2 | `docs/archive/` + 申报书 + `src/engine/engine.mbt` 接管服务 |

**为什么 P1-0 阻塞其余全部步骤**：显存带宽 W 未实测 ⇒ 所有 tok/s 上界没有依据；层清单 `block_count=25` 与实测 24 层不一致 ⇒ 层循环界可能错（静默漏层）；head_dim 128/256 冲突 ⇒ GQA 组映射可能全错。三者都是「错了但不会报错」的错误，必须先钉死。

**为什么 0.8B 在 hy-mt3 之前**：0.8B 的 763.8 MiB 权重能全驻显存，供给链退化为零 PCIe 流量，能最快兑现「GPU 真的快」并把设备端算子（注意力/SSM/LM head/KV）一次验证干净；hy-mt3 的流式供给链可以复用这些算子，只多了权重调度层。

**为什么 P3 在 P2 之后**：服务面切换前旧路径始终可用；P2 的 TPOT 数字是 P3 的验收依据。

**并行可能性**：P1 的 `arch_spec.mbt`/`tensor_names.mbt`（纯数据定义）与 `weights_dev.mbt`（设备驻留）写入域互斥，可并行。

### 3.1 分步验收（每步一句 Pass，末步恒为 Verify）

- [ ] **步骤 P0-1**：扩展 `src/engine/op_layer.mbt` 为统一 op 接口，并为每个 op 补 CPU oracle 孪生与单测
      Pass：`moon test --target native` 全过，且 op 数量 ≥ 6（gemv / rmsnorm / rope / silu / softmax / attention 路由）
- [ ] **步骤 P0-2**：设备融合 GEMV 以 M=8（MoE 路由宽度）单次 launch 跑通
      Pass：测试内打印 `FUSEDREL kind=<K> m=8 k=2048 maxrel=0`，且 `maxrel` < 1e-5
- [ ] **步骤 P0-3**：从真实 `hy-mt3-30b-a3b-q4km.gguf` 取 Q4_K 与 Q6_K 专家各一，设备融合 GEMV 对拍权威 host
      Pass：测试输出 `REALEXPERT q4k=<rel> q6k=<rel>`，两值均 < 1e-5（**必须来自真实文件，不得用合成块**）
- [ ] **步骤 P0-4**：实现 LM head 的设备化路径（vocab 分块 + 设备融合 GEMV），host 不再逐 token 读磁盘算点积
      Pass：`Select-String -Path 'src/engine/*.mbt' -Pattern 'moonku_gguf_lm_head' | Measure-Object` 命中数 = 0（新引擎包零命中）；且新旧路径 ≥6 token 的 token id 逐位相同
      （注：旧路径 `src/hy_v3.mbt:468` 与 `src/full_forward.mbt:320` 仍会调用该 FFI，R5 归档后仓库内才要求全局零命中 —— 本步只约束 `src/engine/`）
- [ ] **步骤 P1-1**：写 `arch_spec.mbt`（hy_v3 全部结构要素数据化）与 `tensor_names.mbt`（模板+别名解析）
      Pass：ArchSpec 字段断言测试全过（48 层、dim2048、32/4 头、hd128、128/8 专家、rope 11158840、NEOX、sigmoid+bias）
- [ ] **步骤 P1-2**：写 `layer_exec.mbt` 统一层循环（dense 与 moe 同一条循环）
      Pass：`Select-String -Path 'src/engine/*.mbt' -Pattern 'fn exec_layer' | Measure-Object` 命中数 = 1（层循环定义点唯一）；且 ≥6 token 的 token id 序列与既有 `src/hy_v3.mbt` 逐位相同
- [ ] **步骤 P1-3**：路由 logits 与层激活全部留在设备（host 只读回 128 float 做 top-k）
      Pass：埋点显示 host 侧层激活数组数 = 0，路由 logits 的 GEMV 在设备执行
- [ ] **步骤 P2-1**：实现 `weights_dev.mbt` 的 RAM LRU（缓存原始量化字节）+ pinned staging + slot 环
      Pass：埋点显示稳态每 token 磁盘读 ≤ 0.2 GB（当前 2.50 GB），单次设备端分配 ≤ 256 MiB
- [ ] **步骤 P2-2**：实现跨层预取与有序调度（专家 ID 升序去重 → 按序上传/计算/累加，单 stream 无 atomics）
      Pass：事件序日志断言「上传序 == 计算序 == 累加序」且 ID 升序单调；H2D 有效带宽 ≥ 22 GB/s
- [ ] **步骤 P3-1**：写 `engine.mbt` 统一生成入口，服务面切到 `engine_scope=device-stream`
      Pass：无 GPU 时非零码退出并打印原因；`engine_scope` 字段如实为 `device-stream`
- [ ] **步骤 P3-2**：GPU 档 vs 强制 CPU 档对照（各 3 轮取中位数）
      Pass：**GPU 档中位数 ≥ 强制 CPU 档中位数 × 2**（阈值来源：**本项目自定** —— 取 2× 是要求「加速显著大于轮间噪声 ±12%」的最小裕度；当前实测为 0.94×，即 GPU 零贡献）
- [ ] **步骤 P4-1**：旧前向归档到 `docs/archive/<日期>/`（保留不删），服务只走新引擎
      Pass：`grep` 层循环定义点 = 1；归档目录含旧文件与 SHA256 清单
- [ ] **步骤 P4-2**：申报书更新为新引擎实测数据，删除旧 host-only 口径
      Pass：申报书中的 tok/s 与 R3-07 实测为同一次测量同一口径；无第二套数字
- [ ] **步骤 V（恒有）**：跑完整验证入口
      Pass：`moon check --target native --deny-warn` exit 0；`moon test --target native` 全过且测试数不回退；`moon build --target native` exit 0；`pwsh tools/verify_all.ps1` 输出 `VERIFY-ALL: PASS`；`docs/evidence/` 有本次带日期的证据日志

## 4. Open questions（不阻塞开工，交付时一并上报）

- **OQ-1（已于 2026-12-11 处置）**：两份蓝图口径冲突（L13 §3.4「注意力权重常驻显存」vs canonical plan「权重零常驻」）。**处置**：以 canonical plan 为准，L13 §3.4 的 R3-02 已标注作废并指向本文件，L13 顶部已加口径优先级指针，L13 §2 表格的注意力权重行与专家字节数已按 GGUF 实测更新。**冲突已消除，R3 断言不再有第二种口径**。
- **OQ-2**：LM head 是**每 token 都要算**的最大单点。其形态由 GGUF 实测确定：
  `output.weight` = **[2048, 120832]，ggml type 30 (BF16)，494,927,872 字节（472 MiB）**。
  它走「每次从 RAM 流到设备再算」还是「分块常驻设备」？前者符合流过式但每 token 传 472 MiB
  （PCIe Gen5 x8 ≈31.5 GB/s 口径 ≈15 ms），后者违背 L0-04（但 472 MiB 相对 6.9 GiB 空闲显存是可行的）。
  **建议**：按用户拍板的流过式走「流到设备算」，并把 LM head 的 472 MiB/token **显式计入**
  R3-07 的 TPOT 预算 —— 每 token 总流量按 §1.2.1 的实测分解为 **2,497,871,872 B ≈ 2.50 GB**
  （PCIe Gen5 x8 口径 ≈79 ms/token，其中 LM head 本身占 ≈15.7 ms）。
  （注意：`ffi/moonkuda_stub.c:2445` 注释里的「1.4GB table」是旧 Q6_K 口径，与当前
  BF16 实测 472 MiB 不符，以 GGUF 实测为准。）
- **OQ-3**：路由 top-k 在 host（读回 128 float）是 plan 允许的例外，但「读回再选」本身有同步开销（每层一次 D2H + stream sync ≈ 47 次/token）。是否允许把 top-k 也放设备（设备端 top-8）？这会改变 R2-07 的断言措辞。
- **OQ-4**：qwen4exp 的 HC/PLE 接入排在 P1 之后独立阶段，是否与 P2 并行取决于 P1 的实际抽象成本。

## 5. 验证总入口（恒有）

```bash
# 构建/测试前必须停服务（exe 被占用会伪装成构建失败）
& 'C:/Program Files/Git/bin/bash.exe' -lc 'cd /e/A3.8/release/moonkuda && ./tools/moonkuda-ctl.sh stop'

moon check --target native --deny-warn   # exit 0
moon test  --target native                # 全过，测试数不回退
moon build --target native               # exit 0
pwsh tools/verify_all.ps1                # VERIFY-ALL: PASS

# 设备融合核对拍（真实 GPU，测试内打印 FUSEDREL 实测误差）
moon test --target native 2>&1 | Select-String 'FUSEDREL|Q4KREALBLOCK|Total tests'

# 端到端：GPU 档 vs 强制 CPU 档（证明 GPU 在生产路径上真的生效）
.\_build\native\release\build\src\src.exe bench docs\evidence\moonkuda\weights\qwen08b-full.bin --tokens 8 --rounds 1
$env:MOONKUDA_FORCE_SIM='1'
.\_build\native\release\build\src\src.exe bench docs\evidence\moonkuda\weights\qwen08b-full.bin --tokens 8 --rounds 1
Remove-Item Env:MOONKUDA_FORCE_SIM
```

**门禁口径**：任何一步失败 ⇒ 停在当前阶段起点，不改后续阶段；旧路径在 P3 前始终可服务。
