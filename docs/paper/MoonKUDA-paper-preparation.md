# MoonKUDA 论文素材：开发数据、架构建立思路、实际架构布局与实测总结

> 基线提交：`247eb4ee02e7b58a4ae17551e5a77f4304398ea3`（2026-12-22，main 已同步 GitHub / GitLink）
> 实测环境：Windows；i7-14650HX（16C/24T）；RAM 15.7 GB；NVIDIA RTX 5060 Laptop 8 GB（8,518,369,280 B，约 8,123 MiB，空闲约 4.4–4.6 GB）；数据盘为内部 NVMe `E:`；MoonBit 原生工具链，除特别标注外均为 native debug 构建。
> 用途：为 MoonKUDA 项目论文提供可直接改写为正文/表格/配图的实测数据、架构图、设计论证与经验总结。所有数字均可在仓库 `docs/evidence/`、README、蓝图或当前源码/工具统计中复核。
> 预印本（Research Square，2026-12-22）：MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU — DOI <https://doi.org/10.21203/rs.3.rs-12206897/v1>

---

## 0. 一页速览（论文摘要素材）

- **项目定位**：MoonBit 原生的本地 LLM 推理引擎核心；控制面（调度、采样、序列状态、KV 账本、权重解析、算子编排、自检）全部在 MoonBit，C 侧仅保留 `ffi/moonkuda_stub.c`（3,811 行）作为 `nvcuda.dll` / GGUF / 文件读写的原子 ABI 适配；通过 PTX JIT 直接发射设备 kernel，不依赖 CUDA Toolkit。
- **代码规模**：`src/` 共 143 个 `.mbt` 文件 / 44,909 行（非测试 113 文件 / 38,665 行；测试 30 文件 / 6,244 行）；`ffi/ffi.mbt` 320 行；即 MoonBit 代码合计 **144 文件 / 45,229 行**。C stub 3,811 行，仅占 MoonBit + C 总行数的 **7.8%**（非测试口径 8.9%）。
- **类型/接口规模**：`ffi/ffi.mbt` 暴露 **99 个 `extern "C"` 原子函数**；`src/engine` 中 **29 个 PTX 源文件、65 个 PTX 常量/生成器**（字面 68 个 `.visible .entry`，含 32-token 生成器展开约 **72 个设备 kernel 入口**）。
- **工程验证**：`moon test --target native --no-parallelize` **176/176 通过**；`moon check --target native --deny-warn` 0 error；`tools/check_l42_rules.py` 113 源文件 / 38,566 行 **0 违规**；文档含 **36 份蓝图**、**140 份证据日志（11,021 行）**、**54 份 docs Markdown（8,134 行）**、README 782 行；git 共 **141 次提交**，跨 **13 个提交日**（2026-12-06 至 2026-12-22）。
- **硬件受限下的核心结果**：在 8 GB 显存 / 15.7 GB RAM / `E:` NVMe 上跑通 9.12–21.27 GB 的多族大模型（Gemma4 QAT/MedGemma、MiniCPM5+DSpark、Hy-MT3、Qwen4exp），通过 GIDX 直连 GGUF + Tier0 常驻 + Tier1 专家 LRU + 预取 reader + 分层/流式供给实现。
- **效率数据（native debug）**：MedGemma 64-token prefill 从串行外推约 13.4 s / P2 8.06 s 优化到 **3.06 s**；512-token 从串行外推约 105 s 优化到 **7.44 s**（约 14×）；Nanbeige Q8 全常驻 **48.75 ms/token（约 20.5 tok/s）**，达到约 **148 GB/s** 有效设备带宽（实测 D2D 峰值 145–149 GB/s）；Qwen4exp 从 host 34.2 s/token 优化到 **0.30–0.47 s/token**。

---

## 1. 代码量与工程规模统计

### 1.1 源码目录统计（按当前提交实测）

统计口径：按 `\n` 切分的行数（`check_l42_rules.py` 用 `splitlines()`，同一批文件为 113 文件 / 38,566 行，差异来自末尾换行计数）。

| 部分 | 文件数 | 行数 | 说明 |
| --- | ---: | ---: | --- |
| `src/*.mbt` 非测试 | 46 | 19,660 | 主包：CLI/API、运行时、服务、权重、模型 host 前向、selfcheck、ModelSpec |
| `src/engine/*.mbt` 非测试 | 66 | 18,689 | 引擎库包：GGUF/spec、PTX 内核、WeightPlane、KV/存储、各模型 GPU runner |
| `src/console/*.mbt` | 1 | 316 | 类型化 HTML 构建器与 `/ui` 工作台页面 |
| **非测试源码合计** | **113** | **38,665** | `moon check --deny-warn` 全量检查面 |
| `src/*_test.mbt` + `src/engine/*_test.mbt` | 30 | 6,244 | 176 项测试的测试源码 |
| **`src/` 全部 `.mbt`** | **143** | **44,909** | 平均 314 行/文件 |
| `ffi/ffi.mbt` | 1 | 320 | 99 个 `extern "C"` 声明 |
| `ffi/moonkuda_stub.c` | 1 | 3,811 | 原子 C ABI / nvcuda.dll / GGUF / reader / 文件 IO |
| `tools/` | 35 | 4,557 | 22 个 Python 脚本 + ps1/sh/json 等（导出、量化、GIDX、tokenizer、文档生成） |
| `docs/blueprints/` | 36 | — | 设计与规划蓝图（L3–L45、契约、架构流程） |
| `docs/` 下 Markdown（不含 README） | 55 | 8,755 | 蓝图 + 调研 + 申报书 + 尺寸账本 + 本文档等 |
| `docs/evidence/*.log` | 140 | 11,021 | 带日期的实测证据日志 |
| `README.md` | 1 | 782 | 总览、模型表、性能与证据索引 |
| `docs/index.html` | 1 | 111,255 B | 由 README 自动生成并接入 translate.js 的文档页 |

- `src/` 磁盘占用：149 个文件（含 `moon.pkg` 等）共 **2,065,860 B（约 1.97 MiB）**；`ffi/` 185,612 B；`tools/` 294,449 B；`tests/` 127,225 B。tracked 源码与 `.git` 仅数 MiB，仓库大部分磁盘占用来自被 `.gitignore` 忽略的真实模型权重（工作区实测 105.65 GB，其中 `models/` 85.3 GiB、`docs/evidence/.../weights/` 13.05 GiB；不属于提交源码）。
- **MoonBit 与 C 的比例**：MoonBit 合计 45,229 行（src + ffi.mbt）对比 C stub 3,811 行；C 仅占 **7.8%**（非测试口径 8.9%）。平均每个 C ABI 入口约 38.5 行 C。
- **测试规模**：30 个测试文件、6,244 行，占 `src/` 总行数 13.9%；`moon test` 共 **176 项**，覆盖 PTX 算子（含 Q4_K/Q8_0/Q5_0/Q6_K/BF16/IQ 融合核、Q5_0 真实块）、qwen35 设备路径、Gemma4/MedGemma/MiniCPM5/DSpark/Nanbeige、KV snapshot/block store、ModelSpec、Host Runner、selfcheck 节点化等。

### 1.2 复杂度分布（热点文件）

| 目录 | 文件 | 行数 | 角色 |
| --- | --- | ---: | --- |
| engine | `gemma4_dev.mbt` | 2,154 | Gemma4/MedGemma GPU 目标、scratch、prefill、解码 |
| engine | `minicpm5_dev.mbt` | 1,289 | MiniCPM5 target GPU 路径与批量验证 |
| engine | `dspark_dev.mbt` | 822 | DSpark draft + 投机解码设备循环 |
| engine | `plane_dev.mbt` | 808 | WeightPlane 四级缓存 / 预取 / profile |
| engine | `kv_snapshot.mbt` | 702 | KV 快照（v1 基础） |
| engine | `gemma4_batch_ptx.mbt` | 698 | 8-token batch GEMV、RoPE/KV/GELU/gather-scatter 内核 |
| engine | `nanbeige_dev.mbt` | 695 | Nanbeige looped Q8_0 GPU 层常驻/预取 |
| engine | `kv_snapshot_v2.mbt` | 603 | 合并快照 / 缓存 v2 |
| engine | `gguf.mbt` | 453 | GGUF 头与张量索引解析 |
| root | `qwen4_forward.mbt` | 2,991 | Qwen4exp 前向（HC/PLE/SSM/QSA/MoE） |
| root | `block.mbt` / `main.mbt` / `workbench.mbt` | 873 / 868 / 865 | decoder block、CLI、工作台 |
| root | `model_spec.mbt` / `spec_json.mbt` / `host_runner.mbt` | 794 / 480 / 508 | 声明式架构树与统一 Host Runner |

### 1.3 开发节奏与证据链

- Git：**141 commits**，13 个不同提交日期，首次 2026-12-06，最新 2026-12-22；最近关键提交：
  - `87c8f82` L45 P2 layer-major batch prefill；
  - `a44c24a` L45 P0 Tier1 profile 与策略开关；
  - `1e4862b` L45 P3a token-major batch GEMV + 批量 prefill；
  - `31c7a2b` L45 P3b FlashAttention prefill + `[kh][cap][hd]` V 布局；
  - `247eb4e` L45 P3c 32-token batch GEMM + 32 行专家 gather/scatter。
- 证据链：140 份 `.log`、11,021 行，覆盖从 L3 设计、PTX JIT 探针、算子三方对拍、各模型 bring-up、内存/带宽审计、L42 重构、L43 运行时闭环到 L45 性能优化的每个阶段；每个阶段都有“实现 → 正确性 → 实测数据 → 下一步”的结构。

### 1.4 代码量结构图

```mermaid
pie showData
    title MoonBit 与 C 代码行分布（行）
    "src root .mbt (19,660)" : 19660
    "src/engine .mbt (18,689)" : 18689
    "tests .mbt (6,244)" : 6244
    "ffi/ffi.mbt (320)" : 320
    "src/console .mbt (316)" : 316
    "ffi C stub (3,811)" : 3811
```

---

## 2. 架构建立思路与实际架构布局

### 2.1 设计出发点与演进主线

MoonKUDA 的问题设定不是“在显存充足的数据中心跑一个大模型”，而是：

1. **硬件约束**：8 GB 消费级 Laptop GPU、15.7 GB RAM（可用 3–8 GB）、内部 NVMe `E:`；模型权重 9–21 GB，远超显存与内存。
2. **控制面归属**：推理引擎的核心复杂度在调度/状态/缓存/权重/验证，而不是驱动 ABI。项目把控制与策略全部放进 MoonBit，C 只做原子适配。
3. **可验证性**：每个设备 kernel 与 MoonBit 标量孪生体/ggml 权威实现对拍；每个模型有自洽性契约 C1–C5；每个优化阶段有带日期的证据日志。
4. **架构可扩展性**：模型能力必须从“按模型名打补丁”演进为“声明式特征树 + 统一执行策略”，否则每接一个模型都要复制层循环、KV 逻辑与自检分支。

演进主线（图示）：

```mermaid
timeline
    title MoonKUDA 架构与优化演进（2026-12）
    section 底层与算子
      12-06 : L3 KUDA 风格句柄/ABI 分层与 CPU sim 孪生
      12-12 : L14 纯 GPU 路径 / 设备带宽基准 / 量化融合 GEMV
      12-17 : L37-L39 Qwen4exp GPU 化 / E: NVMe 异步切片 / SSM delta 设备常驻
    section 存储与兼容
      12-18 : L42 树状兼容引擎（ModelSpec / WeightStore / ExecutionPlan）
      12-19 : L43 运行时闭环（ModelRunner / 节点化 selfcheck）
      12-21 : L44 Gemma4/MedGemma GPU / MiniCPM5+DSpark / Nanbeige Q8
    section Prefill 优化
      12-21 : L45 P0 Tier1 profile / P2 layer-major batch prefill
      12-22 : L45 P3a batch GEMV / P3b FlashAttention / P3c 32-token GEMM
```

核心设计原则（可直接写入论文 Design Goals）：

- **原则 1：控制层与策略归属 MoonBit，C 侧只做原子操作**（无模型状态、无路由/采样策略）。证据：C 3,811 行 vs MoonBit 45,229 行；99 个 extern 入口。
- **原则 2：大权重不落 FP32 中间快照**：GGUF/GIDX 直接按偏移读取原始量化字节；专家按单个专家切片上传；反量化融合在 GEMV kernel 内部。
- **原则 3：架构语义、权重存储、执行策略三者正交**：`ModelSpec` 只描述计算语义；`WeightStore`/GIDX/MKW1 只负责存取值；`ExecutionPlan` 负责 GPU/CPU、Tier0/Tier1、预取与量化 kernel 选择。
- **原则 4：契约驱动验收，不绑定外部实现的逐层数值**：自洽性契约 C1–C5（角色存在性/维度/反量化回放/路由/生成连贯性），未定义项显式 SKIPPED；llama.cpp 仅作为算子级/端到端 oracle。
- **原则 5：每个结论都有可复现实测日志**：140 份证据日志随仓库演进。

### 2.2 实际分层与目录映射

```mermaid
flowchart TB
    subgraph APP["应用 / CLI / 服务层（src/*.mbt，19,660 行）"]
        A1["main.mbt CLI: g4gpu / m5gpu / m5dsparkgpu / q4full / hyfull / nbfull / selfcheck / serve"]
        A2["service.mbt / server.mbt / workbench.mbt / discover.mbt / catalog*.mbt"]
        A3["host_runner.mbt / model_runner.mbt / exec_policy.mbt / model_spec.mbt"]
        A4["各模型 host 前向: qwen4_forward / gemma4 / hy_v3 / nanbeige / minicpm5 / dspark"]
    end

    subgraph ENG["统一 GPU 引擎库包（src/engine，66 文件 / 18,689 行）"]
        E1["架构与规划: spec.mbt / arch_spec.mbt / reconcile.mbt / role_report.mbt"]
        E2["权重与缓存: gguf.mbt / weights_dev.mbt / slice_reader.mbt / plane_dev.mbt / block_store.mbt"]
        E3["KV 与会话: kv_tier.mbt / kv_session.mbt / kv_snapshot.mbt / kv_snapshot_v2.mbt"]
        E4["设备算子: op_layer.mbt / transport.mbt / 29 个 PTX 文件（65 常量/生成器）"]
        E5["模型设备路径: gemma4_dev / minicpm5_dev / dspark_dev / nanbeige_dev / hy_forward / hy_layer / moe_dev / ssm_dev / attn_dev / attn_batch / lmhead_dev"]
        E6["向量/量化工具: dequant_gemv.mbt / tensor_names.mbt / profile.mbt / bench_bw.mbt"]
    end

    subgraph CTRL["控制面与运行时（src root）"]
        C1["api.mbt / table.mbt / error.mbt: 句柄表与生命周期"]
        C2["runtime.mbt / sequence.mbt / runner.mbt: 采样、序列状态机、连续批处理"]
        C3["weights.mbt / lazy_weights.mbt: MKW1 快照与 GIDX / GGUF 直连"]
        C4["selfcheck.mbt / selfcheck_nodes.mbt / spec_capability.mbt: C1-C5 契约"]
    end

    subgraph CON["展示与文档"]
        N1["src/console/（316 行）类型化 HTML /ui 工作台"]
        N2["docs/ 36 蓝图 + 140 证据日志 + README/docs/index.html"]
    end

    subgraph FFI["C ABI 原子层（ffi/）"]
        F1["ffi.mbt 320 行 + 99 个 extern C"]
        F2["moonkuda_stub.c 3,811 行: nvcuda.dll 动态加载 / PTX 模块加载 / 启动 / memcpy / pinned / reader / GGUF dequant"]
    end

    subgraph HW["硬件与后端"]
        H1["NVIDIA RTX 5060 Laptop 8 GB: nvcuda.dll PTX JIT（sm_90 PTX 在 sm_120 上 JIT）"]
        H2["CPU sim 孪生后端（MoonBit 标量算子）"]
        H3["E: NVMe GGUF / MKW1 文件；主机 pinned 内存；Tier2 pinned LRU"]
    end

    APP --> CTRL
    APP --> ENG
    CTRL --> ENG
    ENG --> FFI
    CTRL --> FFI
    FFI --> HW
    CON -.-> ENG
```

目录职责表：

| 路径 | 规模 | 职责 |
| --- | ---: | --- |
| `src/engine/` | 66 文件 / 18,689 行 | 统一引擎：GGUF 解析、ModelSpec/arch spec、传输层、统一 op 层、PTX kernel、WeightPlane/reader、KV/块存储/快照、各模型设备 runner |
| `src/` root | 46 文件 / 19,660 行 | 主包：句柄/表/错误、采样/序列/调度、权重加载、模型 host 前向、服务/工作台、tokenizer、selfcheck、CLI |
| `src/console/` | 1 文件 / 316 行 | 类型化 HTML 构建器与 `/ui` 桌面工作台 |
| `ffi/` | C 3,811 行 + MoonBit 320 行 | 原子 ABI：动态加载 `nvcuda.dll`、PTX JIT、launch、显存/流/事件、pinned 拷贝、后台 reader、GGUF 反量化、文件 IO |
| `tools/` | 35 文件 / 4,557 行 | GGUF→MKW1/GIDX 导出、量化反量化参考、tokenizer、模型 bench、文档生成 |
| `docs/` | 54 md / 8,134 行 + 140 log / 11,021 行 | 蓝图、设计、实测证据、尺寸账本、论文素材 |
| `tests/` | 7 文件 | MKW1/GIDX/tiny fixture 与 spec sidecar |

### 2.3 运行时数据流

```mermaid
flowchart LR
    P["Prompt token ids / 文本"] --> T["tokenizer.mbt / tokenizer_sp.mbt"]
    T --> M["ModelSpec 能力树<br/>(sidecar .spec.json 或 legacy resolver)"]
    M --> EP["ExecutionPlan / exec_policy<br/>(GPU 或 CPU sim, Tier0/Tier1, 内核选择)"]
    EP --> WS["WeightStore<br/>GIDX 直连 GGUF 偏移 / MKW1 快照"]
    WS --> WP["WeightPlane<br/>Tier0 VRAM 常驻<br/>Tier1 VRAM 专家 LRU<br/>Tier2 pinned host LRU 300MB<br/>Tier3 GGUF 文件 + 后台 reader"]
    WP --> DEV["设备执行<br/>统一 op_layer + PTX JIT kernels<br/>RMSNorm / GEMV / RoPE / KV write / Attention / GELU / MoE"]
    DEV --> LOG["LM head + argmax / sampler"]
    LOG --> O["输出 tokens / HTTP 响应 / metrics"]
    M -.-> SC["selfcheck C1-C5 / 节点化自检"]
    DEV -.-> EVID["docs/evidence 日志与 benchmarks"]
```

### 2.4 声明式架构树（L42）

L42 之后，模型差异不再写进公共结构体或 `if arch == "..."` 分支，而是由 `ModelSpec` 数据 + 特征节点表达：

```mermaid
flowchart TB
    R["DecoderRoot（统一：embedding -> layer loop -> final norm -> lm_head -> sampling）"]
    R --> S["Schedule"]
    S --> S1["Uniform（同型层）<br/>Gemma4 / MedGemma / Hy-MT3"]
    S --> S2["Hybrid（full-attn + recurrent）<br/>Qwen3.8-0.8B / Qwen3.5-2B / Qwen4exp"]
    S --> S3["Looped（物理层复用 N 圈）<br/>Nanbeige 22x2"]
    R --> AT["Attention"]
    AT --> A1["Gqa（separate q/k/v/o）"]
    AT --> A2["GqaFusedQkvGate / fused qkv<br/>qwen35 / gemma"]
    AT --> A3["GqaQsa（稀疏窗口/indexer，Qwen4exp 后续）"]
    AT --> AX["AttentionExtras<br/>qk_norm / q_norm+k_norm / v_norm<br/>RoPE full/partial/sectioned/rope_freqs<br/>gate / bias / softcap"]
    R --> ST["State"]
    ST --> ST1["KvCache 每逻辑层 K/V"]
    ST --> ST2["GdnState conv1d + delta（qwen35）"]
    ST --> ST3["DeltaSsmState（Qwen4exp 设备常驻）"]
    R --> F["Ffn"]
    F --> F1["Dense：SiLU / GELU / GEGLU<br/>MiniCPM5 layer0 / Nanbeige / qwen35"]
    F --> F2["Moe：softmax/sigmoid 路由 + topk + norm/scale<br/>+ 可选 shared expert + 专家布局"]
    R --> RS["Residual / Embedding / Extras"]
    RS --> R1["Standard / HyperConnection（Qwen4exp）"]
    RS --> R2["tied / untied lm_head / PLE（Qwen4exp）"]
    RS --> R3["rope_freqs 表 / LoopNorm / block exclusions"]
```

模型在树上的实际落点（来自 L42 设计文档）：

| 模型 | 特征路径组合 | 相对父节点增量 |
| --- | --- | --- |
| `qwen35`（0.8B / 2B） | Hybrid(GDN+GQA) → Dense(SwiGLU) | 融合 qkv_gate、qk_norm、partial RoPE(64)、GDN 状态、tied head |
| `nanbeige` | Uniform(GQA) → Dense → Looped(22×2) | full RoPE(1.2e8)、独立 lm_head、per-loop final norm、每圈 KV 索引 |
| `gemma4` / `MedGemma` | Uniform(GQA + rope_freqs + V norm) → Dense/MoE(shared, GEGLU) | rope_freqs 表、V norm、per-expert scale、共享专家、SWA/full 混合几何 |
| `hy_v3` | Uniform(GQA) → MoE(sigmoid-normalized) | sigmoid 路由、`expert_weights_norm`、scale、qk_norm |
| `qwen4exp` | Hybrid(attention/DeltaSSM) → MoE(IQ1_S, shared) + HC + PLE + QSA | HC 宽残差、PLE n-gram、QSA indexer |
| `minicpm5_moe` | Uniform(GQA + attention_gate) → MoE(160/16 + shared) | gated attention、sigmoid router + bias、exp_probs_b |
| `DSpark` | 5 层 Qwen3 骨架 + fc + markov/confidence head | 投机 draft，复用 target hidden [1,7,13,19,25] 与共享 LM head |

### 2.5 统一 op 层与设备内核布局

- `src/engine/op_layer.mbt` 定义 `KernelHandle { mod_id, func }` 与统一发射器：`launch`、`launch2`、`launch_fused_gemv`、`launch_gemv_batch`、`launch_fused_gemv_dual`、`launch_fused_gemv_scaled_add`、`launch_gemv_bf16_batch`、`launch_dequant`。
- 统一数据布局约定（L45 后）：
  - 单 token decode：激活为 `F32[x_dev]`，输出 `y_dev[m]`；
  - prefill token-major：`X[n][k]`、`Y[n][m]`（n ≤ 8 或 32），GPU 端 `grid.x = m`、每行一个 warp、权重一次解码供多个 token；
  - Gemma4 K/V 统一 `[kh][cap][hd]`（V 不再转置），同时服务 FlashAttention prefill 与 decode 两遍 attention；
  - KV 快照/块存储：`block_store.mbt` 4 KiB 页、`kv_tier.mbt` 热页、`kv_snapshot_v2.mbt` 合并快照。
- 量化内核表（按 `FusedKind` 分发）：Q8_0、Q4_0、Q5_0、Q4_K、Q5_K、Q6_K、BF16、IQ1_S、IQ2_XXS、IQ2_XS、IQ1_M，另有专用 `gemv_q4k_dual`、`gemv_q6k_scaled_add`、设备反量化 `dequant_q4k/q6k`、Qwen4exp SSM delta/conv/gnorm/hc 小内核、Gemma4 FlashAttention/宽批 GEMM 内核。

---

## 3. 内存占用（实测、预算公式与分模型账本）

### 3.1 设备与带宽基线

| 项 | 实测值 |
| --- | --- |
| GPU | NVIDIA RTX 5060 Laptop，总显存 **8,518,369,280 B（约 8.52 GB / 8,123 MiB）**；启动时空闲约 4.4–4.6 GB |
| 主机 CPU/RAM | i7-14650HX（16C/24T），RAM 15.7 GB（可用约 3–8 GB） |
| 设备内 D2D | **147.4 GB/s**（128 MiB）/ **137.9 GB/s**（512 MiB） |
| Pinned H2D | **26.4 GB/s** |
| `E:` NVMe | 1 线程随机切片 ≈ **0.7 GB/s**；8–16 线程 × 256 KiB–1 MiB ≈ **2.4–3.0 GB/s**；warm OS page cache ≈ **5 GB/s** |
| 已退出 `F:` USB HDD | 顺序读 77–88 MB/s，顺序写 54–81 MB/s，4K 随机 ≈ 261 IOPS；比 `E:` 多线程切片慢约 30–37×，仅适合冷归档 |

### 3.2 四级内存层级与预算公式

```mermaid
flowchart TB
    GPU["8 GB VRAM"]
    GPU --> T0["Tier0 常驻 VRAM<br/>静态权重：attention / shared FFN / router / norm / LM head<br/>+ KV cache + 固定 scratch"]
    GPU --> T1["Tier1 专家 LRU VRAM<br/>WeightPlane + SlotRing + 后台 reader 预取<br/>预算 = clamp(free_VRAM - 768 MiB, cap 5.2/5.6 GB)"]
    GPU --> SCR["Prefill / 临时 scratch<br/>f.scratch_devs 统一登记，g4_target_free 释放<br/>Gemma4 家族: 约 15.8 MiB (n=64) / 119.6 MiB (n=512)"]
    HOST["Host RAM 15.7 GB"] --> P["Pinned 缓冲<br/>后台 reader 槽位:<br/>Gemma4: 64 x 2,293,760 B ≈ 140 MiB<br/>MiniCPM5: 256 slots 单次 216 MiB"]
    HOST --> T2["Tier2 pinned host LRU<br/>默认预算 300,000,000 B"]
    HOST --> STG["构建 staging<br/>Gemma4 32 MiB；MiniCPM5 target 224 MiB / draft 72 MiB<br/>在 reader attach 前释放"]
    DISK["E: NVMe GGUF / MKW1"] --> T3["Tier3 文件源<br/>GIDX 直连 GGUF 偏移<br/>专家按切片读取，不生成 FP32 中间快照"]
    T3 --> T2 --> T1 --> T0
    DISK --> READER["C 侧 reader worker 线程<br/>Gemma4: 64 槽 x 4 workers<br/>MiniCPM5: 256 槽 x 4 workers"]
    READER --> T1
```

关键预算规则（源码/实测一致）：

- Gemma4/MedGemma：`Tier1 budget = min(free_VRAM - 768 MiB, 5.6 GB)`，flat 与 paged KV 缓冲都在预算查询前分配（768 MiB 只覆盖 WDDM/scratch 预留）。不同提交/构建时刻实测值在 3.4–4.71 GB 之间波动；构建日志示例：`kv_cap=64` 时 Gemma4 `tier1=4,713,349,120 B`，MedGemma flat 与 paged 均 `tier1=3,727,687,680 B`（KV 容量同为 28,835,840 B）；`kv_cap=521` 时 MedGemma flat `3,398,434,816 B`、paged `3,461,349,376 B`（KV 容量 237,895,680 B）；`kv_cap=4096` 时 MedGemma paged `2,737,831,936 B`（分配 1,006,632,960 B = 960 MiB KV）对比 flat `1,898,971,136 B`（KV 线性占 1,845,493,760 B）。
- MiniCPM5：reserve 768 MiB、cap 从 4.2 GB 提到 **5.2 GB**；实测 DSpark 预算 **4,876,926,976 B**（4.54 GiB），填满 **4,852,580,352 B** 且 `evictions=0`；纯 target 预算 5.6 GB，填充 4,601,438,208 B，`evictions=0`。
- 模型权重文件大小、显存常驻与每 token 活跃流量的严格区分：
  - “权重文件大小”= 本地 GGUF/MKW1 文件字节；
  - “Tier0”= token 无关静态权重在 VRAM 的常驻字节（含 token_embd 或 lm_head 的取舍因模型而异）；
  - “每 token 活跃专家字节”= 按 top-k × 每专家 gu+down 切片字节计算；
  - “NVMe 读取字节”= `PLANE miss_bytes` 实测值（冷启动时近似唯一专家切片之和）。

### 3.3 分模型内存账本（实际数据）

| 模型 | 本地权重文件（精确字节 / 约 GB） | 量化 / 张量构成 | Tier0 / 静态显存 | Tier1 专家缓存 / 预算 | 每 token 活跃专家字节 | KV / 状态 | 其他固定/临时占用 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gemma4 26B-A4B QAT** | 14,439,363,264 B（14.44 GB / 13.45 GiB） | 658 张量：Q4_0 265、Q6_K 1、F32 392（QAT Q4_0） | **1,577,172,088 B**（≈1.47 GiB：token_embd Q6_K 605,552,640 B + 其余 971,619,448 B） | 上限 5.2 GB；本机实测预算 **4,713,349,120 B**；4-token 冷启动实际填充 3,626,422,272 B | **802,897,920 B**（≈766 MiB）：30×8×(2,230,272+1,115,136) | KV F32 **450,560 B/position**：25 SWA 层 16,384 B/token + 5 full 层 8,192 B/token；`kv_cap=64` → 28,835,840 B（27.5 MiB） | reader 64 槽 × 2,293,760 B ≈140 MiB pinned；32 MiB staging；prefill scratch 15.8 MiB@n=64 / 119.6 MiB@n=512 |
| **MedGemma 2 26B-A4B Q4_K_M** | 16,392,451,136 B（16.39 GB / 15.27 GiB） | 658 张量：Q8_0 206、Q4_K 30（expert gate_up）、Q5_0 30（expert down）、F32 392 | **2,578,676,856 B**（≈2.40 GiB：token_embd Q8_0 784,334,848 B + 其余 1,794,342,008 B） | 本机实测预算 **3,727,687,680 B**；32-token 运行 Tier1 3,727,527,936 B（hits1=14,254 / misses=3,506 / evictions=1,431） | **862,371,840 B**（≈822 MiB）：30×8×(2,230,272+1,362,944) | 同上 **450,560 B/position**；`kv_cap=521` → 234,741,760 B（≈223.9 MiB） | reader 槽 2,293,760 B；prefill scratch 15.8 MiB@64 / 119.6 MiB@512；PLANE 输出 140 份证据可查 |
| **MiniCPM5-15B-A2.5B + DSpark** | target 9,115,883,936 B（9.12 GB / 8.49 GiB）；draft 862,445,472 B | target：Q4_K/Q6_K/F32（28 层：1 dense + 27 MoE 160/top-16 + 1 shared，GQA 32/2×128）；draft：5 层 Qwen3 BF16 + fc + markov/confidence | target 静态 ~**754 MB**（attention 415MB + layer0 dense 32.6MB + MoE 静态 86.7MB + output Q6_K 219.3MB）；draft ~**796 MB**（markov_w1 66.8MB 移出，改为每槽 512B 行上传）；weights 合计 ~1.55 GB | 预算 5.2 GB cap / 768 MiB reserve；DSpark 实测 **4,876,926,976 B** 预算，填充 **4,852,580,352 B**、evictions=0；target-only 填充 4,601,438,208 B / 5.6 GB 预算 | 主机 GIDX 流式活跃 **1,634,887,680 B**（≈1.63 GB/token） | target KV ~7.3 MB + draft KV ~1.3 MB（seq_cap 小）；batch 缓冲（含 batch_vocab 4.18 MB）等 ~20 MB | reader 256 槽单次 `cuMemHostAlloc` 216.0 MiB（4 workers）；构建 staging target 224 MiB / draft 72 MiB（attach 前释放）；注入内容见 L44 日志 |
| **Hy-MT3-30B-A3B** | 19,502,694,048 B（19.50 GB / 18.16 GiB） | Q4_K_M 混合：Q4_K 13.36 GB、Q6_K 4.46 GB、BF16 1.52 GB、Q8_0 0.11 GB、F32 0.05 GB；48 层，128/top-8，dim 2048，heads 32/4，ffn_exp 768，sigmoid 路由 + bias + scale 2.826 | Tier0 常驻 ≈**2.33 GB** | WeightPlane 专家 LRU（`E:` 流式） | top-8 专家 ≈**1.064 GB**；活跃总流量 ≈**3.4 GB/token** | 按层独立 KV | 8 GB 机器 decode 2.91 tok/s（344 ms/token），受 `E:` 读链限制；host 单 token release 25.1 s 作为对照 |
| **Qwen4-35B-A3B** | 21,272,334,624 B（约 21.27 GB / 19.81 GiB；两分片 9,752,076,384 + 11,520,258,240 B） | IQ1_S 动态混合（IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/Q4_K/Q5_K/Q8_0/IQ4_NL/BF16 等）；41 层（40 trunk + blk.40 MTP 排除），256/top-8，RoPE dim=64；HC/PLE/QSA/delta SSM | Tier0 **1.464 GB**（475 切片，含 F32 router / PLE key/value）；token 无关 raw ≈1.71 GB | 专家流式（MoE 960 专家切片预取） | 活跃专家 ≈**0.25 GB/token** | SSM delta 状态 30 层 × 2 MiB = **60 MiB** 设备常驻 | 两分片 21.27 GB；L40 后 token 1 warm 0.30–0.36 s、token 2 0.47 s，约 2.1–3.4 tok/s |
| **Nanbeige4.3-3B** | F32 快照 16,679,202,816 B（16.68 GB）；Q8_0 导出 4,430,832,320 B（4.43 GB） | 22 物理层 × 2 圈 looped dense GQA+SwiGLU；dim 3072、ffn 10752、heads 48/8×128、vocab 166144、untied lm_head；Q8_0 矩阵 + F32 norm | GPU Q8 自动规划 22/22 层常驻，**alloc_bytes = 3,893,874,692 B**（含 lm_head Q8_0 542,294,016 B、逐层 span 152,100,864 B×22 = 3,346,219,008 B） | 强制 `resident=17/22`：alloc 3,286,556,036 B + 1 个 152,100,864 B 流式槽；5 层 NVMe 预取 | 强制 17/22 时流式读取 **1,521,008,640 B/token**（8 token 共 12,168,069,120 B） | KV F32 **360,448 B/token**（2 loops×22 layers×2×8×128×4 B）；seq_cap=8 总 2,883,584 B；seq_cap=11 总 3,964,928 B | SliceReader pinned 槽 2 × 152,100,864 B = 304,201,728 B（host）；Q8_0 单行 token_embd 3,264 B → 12,288 B F32/token |
| **Qwen3.8-0.8B / Qwen3.5-2B** | F32 MKW1 快照 3,009,588,950 B / 7,527,319,259 B | 24 层（18 SSM + 6 full-attn）+ MTP；Gated Delta Net；vocab 248,320 | 设备端测试：284 张量 **800,881,920 B** 原始量化字节逐字节驻留（回读 0 差异）；6 层 KV + 18 层 SSM 状态全驻留 | — | — | KV + SSM state 全设备 | 设备 decode 测试输出约 93 tok/s（10.75 ms/token 口径） |

### 3.4 KV 与 prefill scratch 公式（用于论文 Method 小节）

Gemma4/MedGemma 家族（30 层：25 SWA `n_kv=8, hd=256, window=1024`；5 full `n_kv=2, hd=512`）：

```text
每 position KV 字节 = 25 × (2 × 8 × 256 × 4) + 5 × (2 × 2 × 512 × 4)
                    = 25 × 16,384 + 5 × 8,192
                    = 409,600 + 40,960 = 450,560 B/position (≈0.43 MiB)
```

| `kv_cap` | KV 总字节 | 说明 |
| ---: | ---: | --- |
| 64 | 28,835,840 B（27.5 MiB） | 当前 g4gpu 默认最小 cap |
| 73 | 32,890,880 B | 64-token prompt + 1 生成 + 8 余量的实测构建 |
| 512 | 230,686,720 B | 512-token 单 chunk 边界 |
| 521 | 234,741,760 B | 512 prompt + max_new=1 + 8 余量 |
| 4096 | 1,845,493,760 B（1.72 GiB） | flat 路径仍线性分配；paged 路径见下表 |

P4 设备内 KV 分页（`G4_KV_PAGED=1` 默认，`G4_KV_PAGED=0` 回退 flat；页=16 token，页对 = K/V 两个 `[n_kv][16][hd]` plane，每层 u64 页表；每层一段连续页缓冲，容量 `min(pow2_table, ceil(kv_cap/16))` 页，表项按 token 触及惰性填入）：

| 模式 / `kv_cap`（场景） | 触碰页 / 字节（`pages`/`bytes`） | 容量分配 `alloc` | Tier1 预算（同次构建） | 说明 |
| --- | ---: | ---: | ---: | --- |
| paged, 64（8-token） | 30 页 / 7,208,960 B | 28,835,840 B | 3,727,687,680 B | 与 flat 容量/预算完全一致；PLANE hits1=2,456 / misses=2,664 / evictions=589 / miss_bytes=4,786,163,712 / replay_miss=120 与 flat 逐项一致；32-token 触碰 90 页 / 21,626,880 B，hits1=12,948 / misses=3,692 / evictions=1,617 / miss_bytes=6,633,076,736 / replay_miss=494 亦与 flat 相同 |
| paged, 4096（8-token） | 30 页 / 7,208,960 B | 1,006,632,960 B | 2,737,831,936 B | 容量 960 MiB = 25 SWA 层 ×128 页环（800 MiB，不随 cap 增长）+ 5 full 层 ×256 页（160 MiB，40,960 B/position）；flat 同 cap 预算 1,898,971,136 B（KV 1,845,493,760 B） |
| paged, 521（512-token 单 chunk） | 960 页 / 230,686,720 B | 237,895,680 B | 3,461,349,376 B | 512 prompt 每层 32 页；`gen_ms=9,266`，输出 `[5279]` 与 flat 一致 |
| paged, 1573（1563-token，4 chunk） | 2,940 页 / 706,478,080 B | 713,687,040 B | 2,995,781,632 B | 跨 window=1024；paged `gen_ms=24,125` vs flat `24,360`，输出 `[529, 7001]` 一致 |
| paged, 2060（2050-token，5 chunk） | 3,845 页 / 923,402,240 B | 923,402,240 B | 2,811,232,256 B | 跨 SWA 页表 128 块回绕（2,048 token）；paged `gen_ms=30,062` vs flat `29,782`，输出 `[7001, 563]` 一致 |

Prefill scratch 精确组成（`G4PrefillBufs` + h0/h1，单位 F32 元素）：

```text
12 × n × dim        (h0/h1 + attn/shared/rx/acc/sx/proj/r_tmp/r_n/combined/mixed)
+ 3 × n × ff        (shared gate/up/act)
+ n × n_exp         (router logits)
+ 2 × n × q_dim_max (q/aout；本模型 qmax=8192)
+ 2 × n × kv_dim_max(k/v；本模型 kvmax=2048)
+ 64 × dim + 96 × fe (32 行专家 gather/batch scratch)
```

- `n=64`：**16,539,648 B ≈ 15.77 MiB**；`n=512`：**125,378,560 B ≈ 119.57 MiB**；均登记在 `f.scratch_devs`，由 `g4_target_free` 统一释放；512-token 实测在 8 GB 卡上可成功分配且未 OOM（`kv_cap=521`，tier1 预算 3,398,434,816 B）。
- 论文解读：8 GB 预算下，先扣 768 MiB 给桌面/WDDM/scratch，再在 KV、Tier1 专家缓存、prefill scratch 之间动态平衡。P4 设备内 KV 分页落地后（2026-12-24）：SWA 层用 128 项（2 的幂，>=`ceil((window+chunk)/16)+1 = 97`）页表环形复用，长上下文时固定 800 MiB（25×128×256 KiB）；full 层页表按 `ceil(kv_cap/16)` 取 2 的幂，容量随 cap 线性但仅 40,960 B/position，最坏 160 MiB@4096；`kv_cap=4096` 总容量 960 MiB vs flat 1.72 GiB，`kv_cap=64` 容量与 flat 相同 28,835,840 B。内核用位掩码索引页表/页内偏移，每层连续页缓冲保证与 flat 同量级吞吐（早期共享 chunk arena 版本每层页分散到多个 2 MiB 对齐段，1563-token 退化到 85.5 s，改为连续缓冲后 24.1 s 与 flat 24.4 s 持平）。逻辑 `kv_cap` 与触碰页数解耦（`G4_KV_PAGED=0` 保留 flat 回退）。

### 3.5 主机内存与 pinned 预算

- 主存 15.7 GB，但可用仅 3–8 GB；大模型不整体装入主机内存，只保留：
  - pinned reader 槽位：Gemma4/MedGemma 64 × 2,293,760 B ≈ **140 MiB**；MiniCPM5 256 slots 单次分配 **216.0 MiB**（4 workers）；
  - 构建 staging：Gemma4 32 MiB；MiniCPM5 target 224 MiB / draft 72 MiB，并在 reader attach 前释放，避免峰值叠加；
  - Tier2 pinned LRU 预算默认 **300,000,000 B**；
  - Nanbeige 强制 17/22 时 2 个 SliceReader pinned 槽共 **304,201,728 B**。
- 论文可强调：内存工程不仅是“放得下”，还要处理 pinned 槽位复用竞争、staging/reader 峰值叠加、上下文/reader 生命周期（见第 6 节缺陷案例）。

---

## 4. 运行效率（实测数据与优化曲线）

### 4.1 口径说明

- 除特别标注 release 外，表中数据均为 **native debug** 构建；同一设备/模型多次运行存在页缓存、GPU 热态、桌面占用导致的波动（证据日志均保留区间）。
- `gen_ms` 包含 prompt prefill + 生成过程；`build_ms` 为模型元数据/静态权重上传/scratch 分配时间。
- “串行外推”是根据串行 5-token 退化的外推值（~206 ms/forward × 65 ≈ 13.4 s；512+1 ≈ 105 s），不是单独实测的 P0 数字，论文中应标注为外推。
- 所有 prefill 优化结果均验证输出 token 序列与既有基线逐 token 一致，PLANE 计数器与 miss 字节一致。

### 4.2 多模型运行效率总表

| 模型 / 路径 | 实测配置 | 吞吐 / 耗时（native debug，另有标注除外） | 关键观察 |
| --- | --- | --- | --- |
| Qwen3.8-0.8B 设备路径（引擎测试 P1-9b） | 24 层，全驻留设备 | prefill 3 tokens 16 ms + decode 16 tokens 172 ms → **10.75 ms/token，93 tok/s** | 全驻留后接近设备带宽/launch 上限口径 |
| Qwen3.8-0.8B host 标量路径对照 | release，3 轮中位 | **0.319 tok/s**（debug 0.145 tok/s）；GPU 档与强制 CPU 档曾同为 0.31220 tok/s | 证明早期瓶颈在 host 标量循环而非 GPU |
| Nanbeige4.3-3B Q8_0 GPU | 22/22 层常驻，seq_cap=8/11，F32 KV | 注意力融合后 **48.75 ms/token（20.5 tok/s）**；融合前 113.4 ms/token（8.8 tok/s） | 每 token launch ~9,200 → ~840；读 7.23 GB 设备权重 / 48.9 ms ≈ **148 GB/s**，贴近 D2D 峰值 145–149 GB/s |
| Nanbeige4.3-3B Q8_0 GPU | 强制 resident=17/22，5 层流式 | **414–457 ms/token（2.2–2.4 tok/s）**；读取 1.521 GB/token | IO bound（有效 3.2–3.7 GB/s，页缓存偏暖口径）；与 auto 22/22 形成常驻 vs 流式 A/B |
| Nanbeige4.3-3B host | Q8_0 / F32 MKW1 | ~55.3 s/token（Q8 GIDX）/ ~42.2 s/token（F32） | 作为设备加速对照 |
| MiniCPM5-15B-A2.5B GPU target | Q4_K_M，32 new tokens，p5 | **4,266 / 4,391 ms**（约 7.3–7.5 tok/s） | 同会话最终值；早期同 commit 前 6,016 ms |
| MiniCPM5 + DSpark GPU | 32 new tokens，p_min=0.7，batch=1 | **3,375 / 3,359 ms**（约 9.5 tok/s），相对 target 快 **21–24%**；8-token 1,484 vs 1,813 ms；12+4 1,438 vs 2,046 ms | 输出逐 token 一致；draft 187–203 ms / verify 2,578–2,594 ms / other 578 ms |
| MiniCPM5 DSpark 预算/缓存 | — | build 1,375 ms（原 1,640–1,755 ms）；DSpark Tier1 4.85 GB、evictions=0；VRAM 构建后 free 5,419 MiB | 4.2→5.2 GB 预算、256 槽 reader、双核融合（q4k_dual / q6k_scaled_add）共同贡献 |
| MiniCPM5 host 流式对照 | debug | target 13–14 s/token；8-token DSpark 471 s | GPU 路径相对 host 约快 50×（总时长口径） |
| Qwen4exp 35B-A3B GPU | IQ1_S，token 1/2 | 最终 **0.30–0.47 s/token（2.1–3.4 tok/s）**；host 34.2 s/token → 约 **70–110×** 加速 | L39 0.97–1.39 s → L40 0.30–0.47 s；syncs 1465→585；SSM 1073→127–153 ms；AUX 407→297 ms |
| Hy-MT3-30B-A3B GPU | Q4_K_M，48 层，8 GB 卡 | **2.91 tok/s（344 ms/token）** | 受 `E:` 读链 + 1.064 GB/token 专家流量限制 |
| Gemma4 QAT 26B-A4B GPU | 4-token 生成 / 64-token prompt | 4-token gen 1.39–2.38 s（跨版本/热态）；64-token prompt prefill **4.625 s**（max_new=1） | 64-token 仍需 6.10 GB 唯一专家读取（PLANE `miss_bytes=6,098,678,784`），偏 IO bound |
| MedGemma 2 26B-A4B Q4_K_M GPU | 8/32/64/512-token | 32-token **8.25 s**（P0 10.015 s）；64-token prefill **3.06 s**；512-token **7.44 s** | 详见 4.3 优化曲线；输出逐 token 与基线一致 |

> `qwen4exp` 的 0.30–0.47 s/token 与 hy-mt3 2.91 tok/s 均为本机 8 GB + 流式/分层供给 + 单流主机编排口径，不代表模型或 GPU 上限；论文应同时说明 roofline 上界（hy-mt3 每 token 活跃 3.4 GB，0.96 TB/s 带宽上界约 280 tok/s）与当前实测差距来源（NVMe 2.4–3.0 GB/s、主机编排、同步）。

### 4.3 L45 prefill 优化曲线（MedGemma Q4_K_M，gen_ms）

| 阶段 | 提交 | 关键改动 | 64-token prompt（max_new=1） | 512-token prompt（max_new=1） | 32-token 生成（prompt 5） | 8-token 生成（prompt 5） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| P0 基线（串行/外推） | 89d14c3 / a44c24a | 逐 token 前向；Tier1 profile | ~13,400 ms（外推） | ~105,000 ms（外推） | 10,015 ms | —（未单测） |
| P2 | 87c8f82 | layer-major batch prefill、专家 union 流式预取、每层一次 router sync | 8,063 ms | —（未测） | — | 3,703 ms |
| P3a | 1e4862b | token-major batch GEMV（Q4_0/Q5_0/Q8_0/F32 + 复用 Q4_K/Q6_K/BF16，n≤8）、批量 RMSNorm/RoPE/KV 写入/GELU/路由/专家 gather+batch+scatter | 3,844 ms（2.10× vs P2） | 16,172 ms | 8,921 ms | 3,593 ms |
| P3b | 31c7a2b | FlashAttention prefill（在线 softmax、因果+SWA+GQA、无全局 scores/probs）、K/V 统一 `[kh][cap][hd]`、decode `attn_g4_v` | 3,344 ms | 12,453 ms | 8,328 ms | 3,422 ms |
| P3c | 247eb4e | 32-token 宽寄存器 batch GEMM（Q4_0/Q5_0/Q8_0/Q4_K/F32 生成器）、32 行专家 gather/scatter（shared 广播）、批量 embedding H2D / router D2H | **3,063 ms**（≈4.4× vs 串行外推 / 2.63× vs P2） | **7,437 ms**（≈14.1× vs 串行外推 / 2.17× vs P3a） | **8,250 ms** | **3,187 ms** |

```mermaid
xychart-beta
    title "MedGemma prefill gen_ms 优化曲线（native debug）"
    x-axis ["64-tok P2", "64-tok P3a", "64-tok P3b", "64-tok P3c", "512-tok P3a", "512-tok P3b", "512-tok P3c"]
    y-axis "gen_ms" 0 --> 17000
    bar [8063, 3844, 3344, 3063, 16172, 12453, 7437]
```

Gemma4 QAT 同期数据（prompt 5 / max_new=4）：P2 2,375 ms → P3a 2,125 ms → P3b 1,984 ms → P3c 1,390 ms（输出 `[9079,236761,107,100]` 不变）；64-token prompt prefill：P3a 4,687 ms → P3b 4,765 ms → P3c 4,625 ms（I/O 主导，输出 `[7001]` 不变）。

P4 设备内 KV 分页（native debug，每层连续页缓冲 + 2 的幂位掩码页表）：MedGemma 8-token paged `gen_ms=4,828`（PLANE 与 flat 逐项一致：hits1=2,456 / misses=2,664 / evictions=589 / miss_bytes=4,786,163,712 / replay_miss=120）；32-token paged 12,016；64-token paged 7,297；512-token paged 9,266；Gemma4 4-token paged 3,000、64-token 9,031。长上下文：1563-token paged 24,125 vs flat 24,360；2050-token（跨 SWA 页表 128 块回绕）paged 30,062 vs flat 29,782。paged 与 flat 全部输出 token 一致（MedGemma 8/32/64/512/1563/2050 与 Gemma4 4/64-token）。P4 的收益是 KV 容量（kv_cap=4096 为 960 MiB vs flat 1.72 GiB，SWA 部分不随 cap 增长），吞吐与 flat 同量级。

### 4.4 优化前后瓶颈诊断（论文 Discussion 强素材）

| 阶段/场景 | 实测指标 | 瓶颈判断与对应动作 |
| --- | --- | --- |
| P0 32-token decode（MedGemma） | hits1=14,254 / misses=3,506 / evictions=1,431；hit1_pct=80.3%；first_miss=3,198 → 理论上限 82.0%；replay_miss=308 | 命中率已接近 Tier1 容量上限（80.3% vs 82.0%）；pair-aware 计数完全相同（0 收益），LFU 退化到 77%（replay_miss=752）→ 默认保留 plain LRU，转向 prefill 优化 |
| P2/P3 64-token prompt | misses=3,306，evictions=1,235，miss_bytes=5,939,586,048 B（5.94 GB）；gen_ms 3,063 ms → 有效读取 ≈1.94 GB/s，接近 `E:` 多线程切片带宽 2.4–3.0 GB/s | 64-token 已是专家 union I/O 主导，进一步算力优化空间有限（计算 ≈1 s 量级被 I/O 掩盖） |
| P3a 512-token prompt | misses=3,790，miss_bytes=6,809,144,320 B；gen_ms 16,172 ms（有效 0.42 GB/s，远低于 I/O 上限） | 计算/启动受限：逐 token GEMV（每组 8 token）重复解码权重、逐 token attention；引出 FlashAttention 与 32-token batch GEMM |
| P3b 512-token | 16,172 → 12,453 ms（1.30×） | FlashAttention 消除逐 token attention launch 与全局 scores/probs；V 合并访问 |
| P3c 512-token | 12,453 → 7,437 ms（1.67×，相对 P3a 2.17×） | 32-token 权重复用 + 32 行专家 gather/scatter 把专家权重解码次数从 ~8 token/次降到 ~32 token/次；注意 32-token 谓词空转问题通过“小组走 8-token、大组走 32-token”双宽度分派解决（中间实验 12,406→13,562 ms 的回退被定位并修复） |
| P4 paged KV（MedGemma） | 8/32/64/512/1563/2050-token 输出与 flat 逐 token 一致；kv_cap=4096 容量 960 MiB（触碰 30 页 / 7.2 MB），Tier1 2.74 GB（flat 同 cap 1.90 GB）；1563 paged 24.1 s vs flat 24.4 s；2050 wrap paged 30.1 s vs flat 29.8 s | 透明替换 flat。长 prompt 已是 4–5 个 chunk 的专家 union I/O + O(n·window) 注意力主导（2050-token miss_bytes=18.79 GB）；实现上连续页缓冲避免多分配段 L2 组/局部性退化（85.5 s→24.1 s），后续 query tiling / paged GEMM 降 TTFT |
| Nanbeige Q8 全常驻 | 48.75 ms/token，每 token 约 7.23 GB 设备权重读取 → 148 GB/s | 已贴近实测 D2D 峰值（145–149 GB/s），下一步要靠更低比特量化（Q4_K）或批量 prefill 摊销，而不是继续合并 launch |
| 混合精度兼容（MedGemma vs Gemma4） | 同一架构，Q4_0/Q6_K/F32 vs Q8_0/Q4_K/Q5_0/F32；同一设备路径输出均与 oracle 对齐 | 以 ggml type id 驱动的 kernel 选择表 + 按类型对齐回退，而不是为每个量化组合写独立模型路径 |

### 4.5 效率结论（可写入论文 Evaluation 总结）

1. **在 8 GB 卡上，容量与供给链决定上限**：对 14–21 GB 模型，Tier1 命中率/union 读取字节（NVMe 2.4–3.0 GB/s）比原始 GPU FLOPS 更直接决定 prefill/decode 延迟；64-token MedGemma 最终 3.06 s 仍主要受 5.94 GB 唯一专家读取约束。
2. **批处理把算力瓶颈从“逐 token 启动/重复解码”转向带宽与 I/O**：512-token 从 16.17 s 降到 7.44 s（2.17×），其中 FlashAttention 1.30×、32-token GEMM 1.67×；输出 token 与 PLANE 计数保持一致，证明优化未改变数值语义。
3. **设备带宽是可解释的验收锚点**：Nanbeige Q8 全常驻 148 GB/s 实测有效带宽与 D2D 145–149 GB/s 吻合；MiniCPM5/DSpark、Gemma4/MedGemma 的调优顺序（先缓存/预算/预取，后融合/批量）均可由带宽与计数器推算。
4. **debug 构建仍是主要口径**：所有优化收益在同机同口径对比，release 对照在部分模型（Nanbeige、MiniCPM5 历史基线）中给出相近或略好数值；论文应如实标注构建类型与运行热态。

---

## 5. 项目体现出的 MoonBit 语言优势

> 写法建议：这一节以“语言特性 → 在本项目中的具体落点 → 可量化证据”展开，避免泛泛而谈。以下均为仓库中可定位的事实。

### 5.1 控制面全部由 MoonBit 承载，C 侧保持极薄

- 45,229 行 MoonBit（144 文件）对比 3,811 行 C stub（1 文件），C 仅 7.8%；99 个 `extern "C"` 函数作为原子 ABI（`ffi/ffi.mbt` 320 行声明）。
- 调度、采样、序列状态、KV 账本、权重解析、模型能力树、执行策略、自检、HTTP 服务、工作台 HTML 构建（`src/console` 316 行）全部是 MoonBit；C 侧只做 `nvcuda.dll` 动态加载、PTX 模块加载、kernel 启动、memcpy、pinned 槽、reader 线程、GGUF 反量化。
- 论文论点：系统软件/SDK 的主要复杂度（策略、状态机、验证）可以放在高级系统语言中，而保持 C ABI 极小、可审计。

### 5.2 代数数据类型 / 模式匹配 / 显式错误处理

- 架构能力树用枚举组合表达（`ScheduleSpec` = Uniform | Hybrid | Looped；`FfnSpec` = Dense | Moe；`ResidualSpec` = Standard | HyperConnection；`FusedKind` 量化内核类型），层执行器按枚举分派，新增能力=加特征叶节点而不是复制层循环。
- `Result[T, TransportError]` + `suberror` + `guard ... is Ok(_) else { return Err(...) }` / `const ... else` 模式让设备/传输错误在每个调用点显式传播；kernel 启动、加载失败、非法 shape 都带定位信息（例如 `load failed: gemv_q4k_b32`、`g4 prefill router sync failed rc=...`）。
- 模式匹配对 JSON/元数据解析（`@json`）、`ModelSpec` 反序列化、`SpecError{path, reason}` 校验、`TensorRole` 匹配都很自然；L42 后公共结构体不再堆叠架构字段。
- 静态防回归：`tools/check_l42_rules.py` 扫描 115 源文件 / 39,077 行（P4 后），禁止收敛模块里的 `arch == "..."`、`model_key` 前缀分支，并检查公共结构体不得新增架构专属字段，0 违规。

### 5.3 原生编译、零 GC 负担的设备句柄与内存布局控制

- `preferred_target = "native"`，`moon build --target native` 产出单一原生可执行文件；引擎核心库包 `src/engine` 与主包 `src`、`src/console` 分层清晰，导入关系由 `moon.pkg` 显式声明。
- 设备指针用 `UInt64` 值透传 + `KernelHandle { mod_id, func }`，显存/流/事件生命周期由 MoonBit 表与显式 `free` 管理；权重字节用 `FixedArray[Float]` / `Bytes` / pinned 缓冲直接操作，避免中间对象与额外拷贝；F32/量化块布局计算（例如 `Q4_0 18B/32`、`Q5_0 22B/32`、`Q8_0 34B/32`、`Q4_K 144B/256`）全在强类型函数中计算并被测试覆盖。
- 实测表明 MoonBit native 编译后的 host 编排可以驱动高吞吐路径（Qwen4exp 从 34.2 s/token 优化到 0.30–0.47 s/token；MiniCPM5 设备路径 516 共享专家批量/融合），同时也如实显示 hot loop 仍应下沉 PTX（`qwen4exp` 仍有主机编排同步开销，README 明确记录 1515 次 GEMV/stream sync）。
- 字符串插值/`StringBuilder`/`FixedArray` 组合使测试、证据日志打印、JSON/HTML 生成和 PTX 元生成都在同一语言内完成；`moon check --deny-warn` 将未使用变量/字段/函数视为错误，长期保持 0 警告。

### 5.4 PTX 源码即数据：语言内元生成与快速内核迭代

- 29 个引擎文件内嵌 65 个 PTX 常量/生成器；例如 `gemma4_batch32_ptx.mbt` 仅 241 行源码，用一个公共 emitter `g4_emit_gemv_b32` 生成 Q4_0/Q5_0/Q8_0/Q4_K/F32 五个 32-token kernel；`gemma4_gather32_ptx.mbt` 117 行生成 gather/scatter 32 参数 PTX，避免手写重复。
- 直接构造 PTX 字符串并经 `cuModuleLoadDataEx` 在 `nvcuda.dll` 上 JIT，不需要 nvcc/CUDA Toolkit；经验证 `.version 8.0 / .target sm_90` 可在 sm_120（RTX 5060 Laptop）上 JIT 执行。
- 这让 kernel 粒度实验非常快：8-token→32-token 扩宽、shared-memory 跨 warp 归约、FlashAttention 在线 softmax、双宽度分派，都在单语言仓库内完成并即时用 `moon build + g4gpu` 验证。

### 5.5 测试与证据工程：语言工具链友好

- 30 个测试文件 / 6,244 行，176 项测试；`moon test --target native --no-parallelize` 可在无 GPU/有 GPU 环境下运行；`moon check --deny-warn` 快速给出类型/警告反馈；`moon ide doc` 可查核心库 API。
- 140 份证据日志与 36 份蓝图与源码同仓管理；README 782 行 + `docs/index.html`（111,255 B，translate.js 多语言），使论文中的每个数字都能回链到具体日志与命令。
- 与 Python 工具链互补：离线 GGUF 导出/量化参考、GIDX 生成、tokenizer 导出、文档生成仍用 `tools/` 下的 Python 脚本（35 文件 / 4,557 行），但运行时/验证路径全部由 MoonBit 原生产物执行。

### 5.6 诚实的边界（论文 Discussion 可写）

- PTX 文本仍是字符串拼接，缺少宏/强类型 PTX AST；kernel 源码可读性依赖注释与生成器（因此我们引入了公共 emitter）。
- GPU kernel 本身仍是手写 PTX，MoonBit 的优势体现在控制面、元生成、验证与工程组织，而非自动生成高性能 kernel。
- 主机编排在极端逐 GEMV/同步场景仍可能成为瓶颈（qwen4exp 早期 1515 次 GEMV/sync）；需要继续把批量/融合推到设备侧。
- C ABI 仍不可完全消除：驱动加载、pinned 内存、线程/文件 IO 等由 C stub 完成；但已收敛为 99 个原子入口、3,811 行。

---

## 6. 模型推理引擎开发实践经验

### 6.1 量化格式与块几何工程

| 格式 | 块结构 | 本项目中用途与备注 |
| --- | --- | --- |
| Q4_0 | 18 B / 32 values（fp16 d + 16 B nibbles，低/高半） | Gemma4 QAT 全链路；融合 GEMV + 8/32-token batch |
| Q5_0 | 22 B / 32 values（d + qh[4] + qs[16]） | MedGemma expert down；修复了 qh 非对齐读取与高半 5th-bit 索引 |
| Q8_0 | 34 B / 32 values（d + 32 int8） | MedGemma attention/shared、Nanbeige Q8_0、Qwen3.8 设备测试 |
| Q4_K | 144 B / 256 values（d/dmin + 12B scales + 128B qs） | MedGemma expert gate_up、MiniCPM5/Qwen4exp；4K 的 scale/min 编码细节按 ggml |
| Q6_K | 210 B / 256 values | MiniCPM5、Hy-MT3、Gemma4 token_embd（Q6_K）；NL 等混合 |
| BF16 | 2 B / value | Hy-MT3 部分张量、DSpark draft、Qwen4exp 混合 |
| IQ1_S / IQ2_XXS / IQ2_XS / IQ1_M | ggml 查表/块 | Qwen4exp 20.5 GB 两分片；设备查表融合 GEMV |
| F32 | 4 B / value | norm/scale/small weights/router；CPU sim 快照 |

经验：**先把块几何与反量化语义钉死，再谈性能**。所有量化块公式与 `ggml` 参考实现一致；`FusedKind` 表驱动 kernel 选择；类型 id 以真实 GGUF 为准（例如 Q5_0 id=6 的修正）。

### 6.2 正确性保障体系（可复用的工程方法）

1. **算子级三方对拍**：设备 PTX kernel ↔ MoonBit 标量孪生实现 ↔ ggml/llama.cpp 权威实现；测试块取自真实 GGUF 量化块（`Q5_0REALBLOCK oracle_vs_host=0 device_vs_oracle=0`，`FUSEDREL ... maxrel=0`）。
2. **自洽性契约 C1–C5**：角色存在性与维度（C1）、权重/反量化回放（C2）、路由/结构（C3）、输出有限性/连通性（C4）、生成确定性/可读性（C5）；未定义项显式 SKIPPED，避免用错误契约误判新架构（如 Gemma4 的融合 gate_up 布局、C2–C5 SKIPPED 说明）。
3. **模型级基线 token 对拍**：Gemma4 QAT 4-token `[9079,236761,107,100]`、MedGemma 8/32-token 固定前缀、Gemma4/MedGemma 64-token `[7001]`、512-token 模式延续 `[5279]`、MiniCPM5 `[8181,350,220,608]`、Nanbeige `[13,13]`、hy-mt3 与 llama.cpp 逐 token 一致（唯一分歧为 logit 差 0.033 的近平局）。
4. **文件/字节级验证**：权重量化字节直传显存并回读逐字节对比（0.8B 284 张量 800,881,920 B 回读 0 差异）；KV/SSM 状态分配回读测试。
5. **静态防回归检查**：`tools/check_l42_rules.py` 0 违规；fixture 必须带 `.spec.json`；`--deny-warn` 0 error。
6. **L45 纪律**：不新增外部 oracle 对拍测试，质量由 MoonBit 引擎自身 176 项回归 + selfcheck C1–C5 + 内部不变量 + 输出 token 序列保证。

### 6.3 真实缺陷与修复（论文“踩坑”素材）

| 缺陷 / 现象 | 根因 | 修复 / 验证 |
| --- | --- | --- |
| MedGemma 构建/加载失败 | Q5_0 的 ggml type id 误写为 4（实际为 6），`tensor_bytes`/`block_geom`/kernel 分发全部错位 | 统一修正为 6，并在 `FusedKind` + CPU oracle 中补 Q5_0；两个 Q5_0 测试（K=704 合成与真实块）通过 |
| CUDA rc=716（misaligned address） | Q5_0 22 B 块中 `qh` 位于 block+2，仅 2 字节对齐却用 `ld.global.u32` 读取 | 改为 4 次 `ld.global.u8` 逐字节组装 `qh`；同时修正高半 5th-bit 位索引；输出与 ggml 对齐 |
| 设备输出“不报错但算错” | ① pinned 缓冲复用与异步拷贝竞争（权重全脏）；② GGUF 层号按字典序（0,1,10,11…）导致第 15 层拿到第 1 层；③ 无独立 ffn norm 时与 post_attention_norm 共用张量 | 长度/总量/逐字节校验、按张量名解析层角色、融合投影布局兼容；由 selfcheck/回归锁定 |
| 0.8B 十处数值缺陷 | embedding/lm_head 布局、GEMV 转置、SSM 卷积窗口反向、张量命名/融合形态、KV 共用、RoPE 缺失、Q+gate 解包、分词 UTF-8 | 逐项修复并用 llama.cpp/ggml 对照；C5 从不可读恢复到稳定续写（`The capital of France is` → ` Paris, and the`） |
| hy-mt3 前向 5 个语义根因 | RoPE 配对、GEMV 转置、KV 层间 stride、双重 softmax、MoE bias 语义 | 对照上游源码修复，48 层前向跑通并 selfcheck PASS |
| 32-token 宽内核导致 512-token 变慢 | 小组（专家 N_e ≤8）仍走 32-slot 谓词内核，空转指令占主导：512 预填 12,406 → 13,562 ms | 引入双宽度分派：组 ≥16 用 32-token 内核，≤8 用 8-token 内核；修复后 7,437 ms |
| LFU 缓存策略回退 | 在 32-token MedGemma 上 hits1 从 80%（14,254）降到 77%（13,810），replay_miss 从 308 升到 752 | 默认保留 plain LRU，开关保留供未来轨迹实验；pair-aware 无变化（同访问成对顺序与 LRU 一致） |
| MiniCPM5 reader 并发崩溃（0xc0000005） | `plane_free` ring slot 二次 `dev_free`；reader 条件变量唤醒前后多余 Leave/Enter；3s 超时后 UAF；线程句柄泄漏 | 生命周期/幂等修复 + ring/Tier0 重复释放与 reader open/fetch/free 循环回归测试；连续 3/3 压测通过 |
| 显存预算反复 OOM/挤占 | KV/V 缓存、prefill scratch、Tier1 专家缓存、reader 槽各自估算 | 统一预算公式（free - 768 MiB、cap 5.2/5.6 GB）；scratch 登记到 `scratch_devs`；staging 在 reader attach 前释放；KV/预填缓冲按实际 chunk 分配 |

### 6.4 PTX / GPU 工程经验清单

- **寻址纪律**：`param base + u32 byte offset` 每次访问重算，避免缓存 u64 base 在复杂偏移下出错；`add.u64` 两侧同型，u32 偏移先 `cvt.u64.u32`。
- **PTX 子集约束**：寄存器显式声明；移位量放寄存器；掩码用 `rem.u32`；`ld.global.b16` + `cvt.f32.f16` 读 fp16；`tanh.approx.f32`/`ex2.approx.f32` 与参考实现对齐；`bar.sync` 前的分支必须保证块内所有线程到达。
- **布局决定带宽**：Gemma4 K/V 统一为 `[kh][cap][hd]`，使 FlashAttention prefill 的 Q/K/V/O 全部合并访问；decode 用等价两遍 kernel 保持求和顺序与数值结果。FP32 累加、相同 lane 步长与归约顺序让 batch 结果与单 token 路径逐位一致。
- **寄存器分块 vs 谓词开销**：8-token 内核→32-token 内核的收益来自权重一次解码供 32 token，但谓词关闭仍占发射槽；必须按组大小选择内核宽度。
- **融合与共享**：Q4_K gate+up 双 GEMV（`gemv_q4k_dual`）、Q6_K down+scale+add（`gemv_q6k_scaled_add`）、FlashAttention 的 warp 内 shfl + 跨 warp shared 归约（64-float ping-pong 缓冲，每位置一次 `bar.sync`）、gather/scatter 中由 thread 0 做 32 路分支选择并共享广播，均显著降低 launch 数/重复读取。
- **启动开销是真实的**：Nanbeige 注意力融合把每 token launch 从 ~9,200 降到 ~840，耗时 113.4→48.75 ms/token；MiniCPM5 专家双核融合 + 256 槽 reader + 预算调整带来 ~21–24% 端到端提升。

### 6.5 性能工程方法论（可写入 Method/Evaluation）

1. **先装仪表再优化**：L45 P0 在 `WeightPlane` 加 `hits1/misses/evictions/miss_bytes/evict_bytes/first_miss/replay_miss` 与命中率上限计算；没有这些计数器就无法区分“策略可优化”与“容量物理上限”。
2. **用流量/带宽算可解释上界**：`miss_bytes / gen_ms` 与 `E:` NVMe 实测带宽对比，判断是 I/O bound 还是 compute bound；Nanbeige Q8 用“每 token 7.23 GB / 48.9 ms ≈148 GB/s = D2D 峰值”解释为何无法再靠合并 launch 提升。
3. **批处理与布局先于微内核**：layer-major prefill + expert union 预取 + token-major batch GEMV + 32-token 分块 + FlashAttention，使 64-token 2.1×→最终 4.4×、512-token 达到 ~14×（相对串行外推）。
4. **数值一致性作为优化护栏**：所有 P3 改动都以既有 token 序列 + PLANE 计数不变为准；在线 softmax 的舍入差异被允许，但输出 token 必须一致。
5. **失败也记录**：LFU 回退、32-token 小分组变慢、F: 移动盘退出、强卡预测未实测等均在 README/蓝图中标明，避免论文过度承诺。

---

## 7. 硬件受限环境下的多模型兼容设计

### 7.1 约束与设计应对

| 约束 | 实测数据 | 架构应对 |
| --- | --- | --- |
| VRAM 8 GB，模型 9–21 GB | 8,518,369,280 B；free 约 4.4–4.6 GB；最大模型 21.27 GB | GIDX 直连 GGUF + Tier0 常驻 + Tier1 专家 LRU + 后台 reader 预取 + 动态预算（free−768 MiB） |
| RAM 15.7 GB（可用 3–8 GB） | 权重不入 host 常驻；pinned reader 槽 54–304 MiB；Tier2 300 MB 预算 | 原始量化字节流式；专家切片按需；staging 顺序复用并及时释放 |
| NVMe 2.4–3.0 GB/s，单线程 0.7 GB/s | `E:` 实测；`F:` HDD 仅 77–88 MB/s（退出热路径） | 256 槽 / 4 worker 后台 reader；按层 union 预取；KV/会话归档与热权重分离；snapshot 页对齐 4 KiB |
| 不同架构/量化混合 | 7 类模型；Q4_0/Q5_0/Q8_0/Q4_K/Q6_K/BF16/IQ 系列；Gemma4 QAT 全 Q4_0 vs MedGemma Q8_0/Q4_K/Q5_0 | 声明式 ModelSpec 特征树 + `FusedKind` 类型表 + 统一 op 层；模型路径仅按元数据/张量类型分派，不写死模型名 |
| 长上下文 KV 压力 | Gemma4 家族 450,560 B/position；flat kv_cap=4096 → 1.72 GiB | P4 已落地设备内 KV 分页：16-token 页 + u64 页表（2 的幂位掩码）+ SWA 128 页环形回收（800 MiB 固定）+ full 按 cap 线性（40,960 B/position）；kv_cap=4096 总容量 960 MiB，kv_cap=64 与 flat 同容量 28.8 MB；每层连续页缓冲保证与 flat 同吞吐；表项按触碰填充；`G4_KV_PAGED=0` 回退；`kv_snapshot_v2`/block_store 序列化留待后续 |
| 无 CUDA Toolkit / 仅驱动 | Windows 驱动 `nvcuda.dll` | PTX JIT 直接加载；C stub 动态加载驱动符号；无 nvcc 依赖；无驱动时显式报错/CPU sim 路径 |

### 7.2 多模型兼容矩阵（实际能力与边界）

| 模型 / 架构 | 权重量化 | 实际运行路径 | 内存策略 | 输出验证 / 限制 |
| --- | --- | --- | --- | --- |
| Gemma4 26B-A4B QAT | Q4_0/Q6_K/F32 | `g4gpu`（及 host `gfull`） | Tier0 1.577 GB；Tier1 4.71 GB 预算；64 槽 reader；KV 450,560 B/pos；prefill 32-token batch GEMM/FlashAttention | 4-token 与 llama.cpp oracle 逐 token 一致；需 `embedding_length_per_layer_input=0`、`shared_kv_layers=0`；E4B PLE/共享 KV 未支持 |
| MedGemma 2 26B-A4B Q4_K_M | Q8_0/Q4_K/Q5_0/F32 | 同一 `g4gpu` 路径；`G4GPU MODEL` 区分配置 | Tier0 2.579 GB；Tier1 3.73 GB 预算；Q4_K gu / Q5_0 down 混合同一路径 | 前缀与 oracle 一致；32-token 连贯；Q5_0 修复后测试通过；同样限制 PLE/shared_kv |
| MiniCPM5-15B-A2.5B | Q4_K_M（Q4_K/Q6_K/F32） | `m5gpu`、`m5full`、`m5prompt`，GPU target + DSpark | target 静态 ~754 MB + draft ~796 MB；Tier1 5.2 GB cap（实测 4.85 GB，evictions=0）；256 槽 reader；`gemv_q4k_dual`/`gemv_q6k_scaled_add` | 多组 greedy 输出与 target-only 逐 token 一致；DSpark 32-token 21–24% 加速；输出 token 与 host 基线一致 |
| DSpark draft | BF16（5 层 Qwen3 + fc + markov/confidence） | `m5dspark`（host）/ `m5dsparkgpu`（设备），greedy 验证、p_min 前缀截断、batch=0/1 | draft 静态 ~796 MB；markov_w1 移出显存（每槽 512B 行） | 32-token `proposals=11 accepted=20 forwards=38`；输出与 target-only 一致 |
| Hy-MT3-30B-A3B | Q4_K_M（Q4_K/Q6_K/BF16/Q8_0/F32） | `hyfull` / GPU 分层前向 / `selfcheck` | Tier0 2.33 GB；活跃 1.064 GB/token 专家；3.4 GB/token 总流量；`E:` reader | 与 llama.cpp 逐 token 一致（近平局除外）；selfcheck C1–C5 PASS；2.91 tok/s 受读链限制 |
| Qwen4-35B-A3B | UD-IQ1_S（多量化混合，两分片 21.27 GB） | `q4full`，GPU 融合 + 异步切片预取 + SSM delta 设备状态 | Tier0 1.464 GB；活跃专家 0.25 GB/token；SSM 状态 60 MiB；HC/PLE/QSA 节点 | host 34.2 s → 0.30–0.47 s/token（~70–110×）；selfcheck C1–C5 PASS；QSA 长上下文 pos≥4 未实现 |
| Nanbeige4.3-3B | F32 MKW1 / Q8_0 GGUF+GIDX | `nbfull`（host）/ `nbgpu`（22/22 常驻或 17/22 常驻+流式） | 自动层常驻规划；KV 360,448 B/token；强制 17/22 时 304 MB pinned 槽 | `[13,13]` 与 F32 参考一致；Q8_0 导出 4.43 GB；GPU 全常驻 48.75 ms/token（148 GB/s 有效） |
| Qwen3.8-0.8B / Qwen3.5-2B | F32 MKW1 快照 | host 完整层 / 设备端算子与层测试；`selfcheck` | 0.8B 设备驻留 800,881,920 B 逐字节 0 差异；6 层 KV + 18 层 SSM 状态设备 | 0.8B 设备测试 ~93 tok/s；host 0.319 tok/s → 设备化收益对照；HTTP 服务旧路径口径需注意 |

### 7.3 兼容设计的关键机制（论文可展开）

1. **声明式 ModelSpec + 特征树（L42）**：`ModelSpec` 只含语义（schema_version、tree_path、common、attention、schedule、state、ffn、residual、embedding、extras、tensor_roles），不含 Tier0/epref/GPU/prefetch 等执行策略；`SpecError{path, reason}` 在加载时校验维度乘积、层型一致性、MoE expert count、looped 物理层×圈数、tensor role 完整性；旧 MKW1/GIDX 用显式 Legacy 解析表兼容，不往公共结构体加字段。
2. **TensorRole 规范化 + legacy 兼容**：canonical role（token_embd、blk.N.attn_q/k/v/o、ffn_*、ffn_gate_inp、ffn_*_exps、ssm_* 等），转换器（`tools/export_*`）产出 `.spec.json` sidecar（如 Nanbeige/MiniCPM5）；GIDX/MKW1 loader 只按名字/偏移/类型取值，不认识架构。GIDX 索引保持 28–63 KB，不随权重体积增长（如 Nanbeige Q8 GIDX 13,102 B）。
3. **存储与执行解耦**：`WeightStore` 统一 MKW1/GIDX/GGUF；`ExecutionPlan`/`exec_policy` 统一 CPU/GPU、Tier0、逐层流式、预取、专家缓存、量化 kernel 选择，并支持环境开关回退（如 `MOONKUDA_Q4_PREFETCH/TIER0/BATCH/DELTA_GPU/AUX`）；`ModelRunner` 按 ModelSpec 特征选择 HostDecoder/SigmoidMoe/Qwen4Gpu/Unsupported，selfcheck 节点化由 `tensor_roles` + 特征节点生成 C1–C4。
4. **同架构多量化兼容（Gemma4/MedGemma 案例）**：同一 30 层架构，不同 GGUF 量化混合（QAT 全 Q4_0 vs Q8_0/Q4_K/Q5_0/F32）；`G4GPU MODEL` 输出模型族与张量类型标签；`g4_kernel_for`/`g4_batch_kernel_for`/`g4_wide_kernel_for` 按 ggml type 分派到 Q4_0/Q5_0/Q8_0/Q4_K/Q6_K/BF16/F32；`g4_target_variant` 区分模型；`attn_v` 缺失时复用 `attn_k` 作为 V 投影（匹配 llama.cpp gemma4）；`ffn_down_exps.scale` 缺失时回退 1.0。同一组 prefill 内核通过 8/32 分组覆盖两者的专家形状（gu=2*fe=1408、down k=fe=704）。
5. **按硬件能力的自适应驻留**：Nanbeige `mem_get_info` 动态规划常驻层（本机 22/22；强制 17/22 时 5 层经 SliceReader NVMe 预取）；MiniCPM5 根据上传后空闲显存重新推导预算并把 target/draft 共享给同一 Tier1；Gemma4 家族 KV 容量参与预算（kv_cap=521 时 Tier1 降到 3.40 GB）。
6. **显式边界，避免“假兼容”**：对于未实现架构/特性明确返回错误或标记 `forward-pending`/SKIPPED（如 Gemma4 需要 PLE=0/shared_kv=0；Qwen4exp pos≥4；Nanbeige 仅 Q8_0 矩阵 + F32 norm；最新 GPU CLI 未接 HTTP 服务），README/selfcheck 明示口径，不把未验证项当成通过。

---

## 8. 论文写作建议：可用图表清单与待补实验

### 8.1 章节结构建议

1. **Introduction**：本地 LLM 在 8 GB 消费级 GPU 上的容量约束；控制面复杂度为何应回到高级系统语言；MoonKUDA 贡献点（MoonBit 全控制面 + PTX JIT 无 nvcc + GIDX 直连 + 四级缓存 + 声明式架构树 + 系统化验证 + L45 prefill 优化）。
2. **Background & Related Work**：llama.cpp/ggml（参考与 oracle）、KUDA/EwokOS（句柄式 API + CPU sim 思想）、Ollama/LM Studio/MLX（许可与定位）；与它们的区别是 MoonBit 控制面与 8 GB 硬件约束下的分层供给。
3. **System Design**：2.x 架构图、ModelSpec 特征树、WeightPlane 四级缓存、统一 op 层、KV/snapshot；引用 3.2 预算公式。
4. **Implementation**：量化格式表、PTX JIT、batch GEMV/FlashAttention、selfcheck/测试；引用代码量统计（表 1.1）与 C/MoonBit 比例图。
5. **Evaluation**：代码统计、内存账本、多模型吞吐、L45 优化曲线（4.3 图 + 表）、消融（pair-aware/LFU、FlashAttention、32-token、双宽度分派）、带宽 roofline 对照。
6. **Discussion**：MoonBit 语言优势与边界（第 5 节）、硬件约束兼容设计（第 7 节）、实践经验/缺陷案例（第 6 节）、限制（KV 分页首版已落地；剩余：paged KV 快照/磁盘层、QSA 长上下文、release 强卡预测未测、单流/服务覆盖范围）。
7. **Conclusion & Future Work**：paged KV 的 snapshot/磁盘冷页与 5.x 跨模型统一、release 强卡基线、tensor-core/WGMMA 评估。

### 8.2 直接可用的图（本文件内）

| 编号 | 图 | 类型 | 素材/数据 |
| --- | --- | --- | --- |
| 图 1 | MoonBit 与 C 代码行分布 | 饼图（Mermaid pie） | 表 1.1 |
| 图 2 | 开发/架构演进时间线 | 时间线（Mermaid timeline） | 第 2.1 节、git 13 个提交日 |
| 图 3 | 分层架构与目录映射 | 分层流程图（Mermaid flowchart） | 2.2 节，代码行数来自第 1 节 |
| 图 4 | 运行时数据流 | 流程图（Mermaid flowchart） | 2.3 节 |
| 图 5 | ModelSpec 能力树 | 树状图（Mermaid flowchart） | 2.4 节，来自 L42 蓝图 |
| 图 6 | 四级内存层级与预算 | 内存层级流程图 | 3.2 节 + 各模型账本 |
| 图 7 | MedGemma prefill 优化曲线 | 柱状图（Mermaid xychart-beta） | 4.3 节表格（P2/P3a/P3b/P3c） |

### 8.3 论文中需要保留的口径与诚实声明

- **构建口径**：多数实测为 native debug；Nanbeige/部分历史数据给出 release 对照，论文中每个数字都应标注构建类型与测量日期。
- **预热/热态**：`E:` 页面缓存、GPU 热态、桌面占用会造成 10–30% 波动（如 Gemma4 4-token 1.39–2.38 s、MiniCPM5 多次运行区间）；优先引用同会话 A/B 与区间而非单点。
- **外推≠实测**：64/512-token 串行基线的 13.4 s / 105 s 是按 206 ms/forward 外推，不是单独测量；强卡预测数值均为推算上界，论文中不得写成实测。
- **未完成项**：设备内 KV 分页（P4 首版）已落地；1563-token（跨 window=1024）与 2050-token（跨 SWA 页表 128 块回绕，2,048 token）prompt 均验证 paged=flat 输出与吞吐；尚未做的有 paged KV 的 `kv_snapshot_v2`/block_store 冷页落盘、4K 以上超长上下文实测、Qwen4exp QSA 长上下文、Gemma4 PLE/共享 KV、HTTP 服务对最新 GPU CLI 的覆盖。
- **README 历史残留**：README 部分段落仍写“174/174”，当前实际测试为 **176/176**；论文与最终版 README 应统一为 176/176（并注明含 3 项 F: 盘块测试在无 F: 环境打印 SKIP 但计入通过的历史口径）。

### 8.4 待补实验/数据清单（论文后续）

1. **KV 分页（L45 P4）**：设备内 paged 页表 + paged attention 首版已落地（2026-12-24）；kv_cap 64/512/4096 输出一致，容量 28.8 MB / 238 MB / 960 MiB（flat 同 cap 1.72 GiB），8-token kv_cap=4096 只触碰 30 页 / 7.2 MB；数据见 3.4 与证据日志；剩余：paged KV 与 kv_snapshot_v2/block_store 的序列化/磁盘冷页、4K 超长上下文实测。
2. **长上下文/SWA 边界**：1563-token（4 chunk，跨 window=1024）paged/flat 输出均为 `[529,7001]`（24.1 vs 24.4 s）；2050-token（5 chunk，跨 128 块页表回绕）均为 `[7001,563]`（30.1 vs 29.8 s）；仍待补 4K 级长度与注意力 query tiling 后的 TTFT 数据。
3. **release 构建全量基线**：在 Gemma4/MedGemma/MiniCPM5/Nanbeige 上补 release 与 debug 对照，给出论文主表最终口径。
4. **强卡 roofline 实测**：如条件允许，在 24–32 GB 消费旗舰或 48–80 GB 工作站/数据中心卡上回填 L45 prefill/decode 实测，区分算力上限与当前 8 GB 瓶颈。
5. **跨模型统一接口（P5）**：把 batch prefill/GEMM/FlashAttention/paged KV 抽象到 engine 层，接入 qwen4exp / MiniCPM5 / Nanbeige，评估代码复用率与性能。
6. **服务面/并发**：连续批处理 + KV 分块账本 + 最新 GPU 路径接入 HTTP 服务的吞吐/延迟数据。

---

## 9. 证据与数据来源索引

| 主题 | 文件 |
| --- | --- |
| 总览/模型表/验证/证据索引 | `README.md`（782 行） |
| 硬件、带宽、模型尺寸账本 | `docs/runtime-model-sizes.md`、`README.md` §开发环境与性能边界 |
| 架构树与 L42 设计 | `docs/blueprints/L42-tree-engine-design.md`、`L42-adding-an-architecture.md` |
| 原始 KUDA 风格分层设计 | `docs/L3-moonkuda-design.md`、`docs/L4-full-engine-blueprint.md`、`docs/2026-12-06-moonkuda-delivery.md` |
| 存储/KV 分层/快照 | `docs/blueprints/L28-gpu-ssd-tier.md`、`L29-windows-block-kv-tier.md`、`L30-kv-snapshot-resume.md`、`L34-coalesced-snapshot-v2.md`、`L39-e-nvme-gpu-coop.md` |
| 模型 bring-up 与 GPU 路径 | `docs/evidence/gemma4-gpu-2026-12-21.log`、`medgemma-26b-gpu-2026-12-21.log`、`l44-nanbeige-q8-bench-2026-12-19.log`、`l44-nanbeige-attn-fusion-2026-12-19.log`、`l44-minicpm5-gpu-storage-reader-2026-12-21.log`、`l44-minicpm5-dspark-gpu-*.log`、`l37/l38/l39/l40-*.log` |
| L45 Tier1/prefill 优化 | `docs/blueprints/L45-tier1-prefill-optimization.md`、`docs/evidence/l45-p0-baseline-2026-12-21.log`、`l45-p2-batch-prefill-2026-12-21.log`、`l45-p3-batch-gemv-2026-12-21.log`、`l45-p3-flash-attn-2026-12-22.log`、`l45-p3-batch32-2026-12-22.log`、`l45-p4-paged-kv-2026-12-24.log` |
| 正确性契约/回归 | `docs/blueprints/self-consistency-contract.md`、`tools/check_l42_rules.py`、`docs/evidence/l42-phase*.log`、`l43-phase*.log` |
| 代码规模/PTX/测试统计 | 本次直接统计（2026-12-22，HEAD `247eb4e`）：`src/` 143 `.mbt` / 44,909 行；`ffi/` 3,811 C + 320 MoonBit；`moon test` 176/176；`check_l42_rules.py` 113 源文件 / 38,566 行；`docs/evidence` 140 log / 11,021 行 |
