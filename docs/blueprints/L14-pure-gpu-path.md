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

**今日实测（2026-12-11，qwen08b-full.bin，8 token，1 round，同一构建）**：

| 档位 | tok/s | ms/token | 有效带宽 | first_token_ids |
|---|---|---|---|---|
| GPU 可用（默认） | **0.14035** | 7125 | 0.422 GB/s | [15,1,198,2,3] |
| `MOONKUDA_FORCE_SIM=1`（强制 CPU） | **0.14152** | 7066 | 0.426 GB/s | [15,1,198,2,3] |

GPU 档比强制 CPU 档**还慢 0.8%**，token id 完全相同 —— 这是「生产路径零 GPU 执行」的决定性证据：**GPU 对生产吞吐的贡献为零，且强制 CPU 并不慢**。0.42 GB/s 的有效带宽也正是 host F32 访存的量级，不是任何 GPU 路径的量级。

> 口径更正：早前记录过的「0.294 vs 0.307 tok/s」来自更早的构建与不同权重档，已被本次同构建对照测量取代。**后续一切吞吐结论以本表为准**。

### 1.2.1 权重字节实测（hy-mt3，GGUF 直读，2026-12-11）

权威来源：`models/moe/hy-mt3-30b-a3b-q4km.gguf`（19,502,694,048 字节，766 个张量，arch=hy_v3）。

| 项 | 形态 | 字节 | 每 token 流量 |
|---|---|---|---|
| `output.weight`（LM head） | [2048, 120832] BF16 | 494,927,872（472 MiB） | **472 MiB**（每 token 必算） |
| `token_embd.weight` | [2048, 120832] BF16 | 494,927,872（472 MiB） | 首次 embedding 1 次 |
| 每 MoE 层全部 128 专家（gate+up Q4_K / down Q6_K） | 3 张量 | 391,643,136（374 MiB） | 每专家 3,059,712 B × 8 专家 × 47 层 = **1.07 GiB** |
| 每层注意力权重（q Q6_K / k,v Q8_0 / output Q6_K） | 4 张量 | 15,990,784（15.3 MiB） | × 47 层 = **717 MiB** |

**修正后的每 token 权重流量** = 专家 1.07 GiB + 注意力 717 MiB + LM head 472 MiB ≈ **2.96 GB**
（早前流量表的 2.49 GB/token **未含 LM head**，本表以 GGUF 实测为准。）

**这组数字的含义**：按 PCIe Gen5 x8 ≈31.5 GB/s 口径，单 token 光搬权重就需 ≈94 ms；
按显存 179.2 GB/s 口径需 ≈16.5 ms。**因此「纯 GPU」的收益不在算子本身，而在把这条
搬运流水线做到有序、重叠、且不被 host 反量化拖慢** —— 这正是 R3 的重心。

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
| L0-04 | 权重零常驻：显存常驻不含权重张量；峰值 ≤ 空闲 − 512 MiB | cmd | 用户拍板（流过式） |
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
| R3-01 | 权重零常驻：显存常驻不含权重张量（仅激活+KV+slot 环）；峰值 ≤ 空闲 − 512 MiB | cmd（显存映射埋点 + nvidia-smi 采样） |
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

## 3. 阶段顺序与依赖

| 阶段 | 内容 | 依赖 | 产出 |
|---|---|---|---|
| **P0**（本轮） | 消解蓝图冲突口径（OQ-1）；R1-03/04 算子层接线与真实权重端到端 | — | `src/engine/op_layer.mbt` 扩展 + `weights_dev.mbt` 雏形 |
| P1 | R2 ArchSpec + 统一层循环（hy_v3），含 LM head 与路由 logits 设备化 | P0 | `arch_spec.mbt` / `tensor_names.mbt` / `layer_exec.mbt` |
| P2 | R3 流式权重面：RAM LRU + pinned + slot 环 + 跨层预取 + 有序调度 | P1 | `weights_dev.mbt` 完善 + 埋点 |
| P3 | R4 引擎入口 + 服务面切换 | P2 | `engine.mbt` + service 改指 |
| P4 | R5 归档下线 + 申报书更新 + 门禁收口 | P3 | `docs/archive/` + 申报书 |

**为什么 P0 单独存在**：R1 已造出设备算子，但生产路径零接入。**先证明「设备算子接真实权重仍然精确」（R1-03c），再谈架构抽象**，否则 ArchSpec 会建立在一个未经真实权重验证的算子层之上。

**为什么 P1 在 P2 之前**：层循环决定「哪些张量、什么顺序」被请求，权重面才据此设计 staging 槽位与预取深度。反序会返工。

**为什么 P3 在 P2 之后**：服务面切换前旧路径始终可用；P2 的 TPOT 数字是 P3 的验收依据。

**并行可能性**：P1 的 `arch_spec.mbt`/`tensor_names.mbt`（纯数据定义）与 P0 的 `op_layer.mbt`（接口）写入域互斥，可并行。

## 4. Open questions（不阻塞开工，交付时一并上报）

- **OQ-1（已于 2026-12-11 处置）**：两份蓝图口径冲突（L13 §3.4「注意力权重常驻显存」vs canonical plan「权重零常驻」）。**处置**：以 canonical plan 为准，L13 §3.4 的 R3-02 已标注作废并指向本文件，L13 顶部已加口径优先级指针，L13 §2 表格的注意力权重行与专家字节数已按 GGUF 实测更新。**冲突已消除，R3 断言不再有第二种口径**。
- **OQ-2**：LM head 是**每 token 都要算**的最大单点。其形态由 GGUF 实测确定：
  `output.weight` = **[2048, 120832]，ggml type 30 (BF16)，494,927,872 字节（472 MiB）**。
  它走「每次从 RAM 流到设备再算」还是「分块常驻设备」？前者符合流过式但每 token 传 472 MiB
  （PCIe Gen5 x8 ≈31.5 GB/s 口径 ≈15 ms），后者违背 L0-04（但 472 MiB 相对 6.9 GiB 空闲显存是可行的）。
  **建议**：按用户拍板的流过式走「流到设备算」，并把 LM head 的 472 MiB/token **显式计入**
  R3-07 的 TPOT 预算 —— 早前流量表的 2.49 GB/token 未含此项（该表按 47 层注意力+专家计，
  未含 LM head），修正后每 token 流量 ≈ 2.49 GB + 0.47 GB ≈ **2.96 GB**。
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
