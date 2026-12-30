# MoonKUDA

**语言 / Languages:** 简体中文 | [English](README.en.md)

[![CI](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml) [![Preprint DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--12206897%2Fv1-blue)](https://doi.org/10.21203/rs.3.rs-12206897/v1)

MoonKUDA 是 MoonBit 原生的本地大语言模型推理引擎核心。配置、句柄、算子目录、PTX 装载、decoder block / SSM / MoE 前向、采样、序列状态机、连续批处理与 KV 账本均由 MoonBit 控制；C 侧仅保留原子 ABI 桥接（`ffi/moonkuda_stub.c`，3,811 行，约 100 个 `moonku_*` 原子入口），负责 `nvcuda.dll` 动态加载、内存拷贝、文件读写、目录遍历、loopback socket 与 GGUF 张量按需反量化。GPU 路径通过 `nvcuda.dll` 直接做 PTX JIT 并发射 kernel，不依赖 CUDA Toolkit；无 GPU 或驱动不可用时，CPU sim 后端执行同一套 MoonBit 逻辑。

权重侧提供两条路径：MKW1 快照用于小模型加载与逐阶段数值对拍；GIDX 直连用于大 MoE 模型，只记录张量在原始 GGUF 中的偏移、维度与 ggml 类型，读取时按专家切片分块反量化，避免生成数十 GB FP32 中间文件。正确性由 MoonKUDA 自洽性契约 C1–C5、算子级对拍与真实权重证据日志验收，不以 llama.cpp 逐层数值对齐为目标。

- GitHub：<https://github.com/Across2005/moonkuda> · GitLink：<https://gitlink.org.cn/Across2005/moonkuda>
- 当前发布：mooncakes `Across2005/moonkuda@0.1.8` · CI（windows-latest）绿色 · MIT 许可

## 📄 论文与案例演示材料 / Paper & Case Study

本项目以论文作为完整的案例与演示材料：设计原则、架构、容量账本、L45 优化曲线、全引擎审查结论与边界说明均在论文中系统化呈现，并可回溯到仓库 `docs/evidence/` 的实测日志。预印本已发布于 Research Square（2026-12-22）：

> **MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU**
> Yue Zheng — DOI: [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)

- 预印本链接：<https://doi.org/10.21203/rs.3.rs-12206897/v1>
- 论文源文件与 PDF：`docs/paper/submission/`（`main.pdf`、`main.tex`；匿名审稿版 `main_anonymous.pdf` / `main_anonymous.tex`），说明见 [`docs/paper/README.md`](docs/paper/README.md)。
- 引用信息：[`CITATION.cff`](CITATION.cff)（软件与预印本）。
- **版本说明**：论文撰写与投稿所基于的仓库基线为提交 `247eb4ee02e7b58a4ae17551e5a77f4304398ea3`（2026-12-22，L45 P3c，`moon.mod` 0.1.0），**早于当前最终版本 0.1.8**。论文中的实测数据与模型状态对应撰写时版本；当前仓库在其后继续完成 L46/L47 等改动（MiniCPM5 Q3_gud-LCO、Qwen4exp QSA 长上下文、全模型 GPU 路径服务化），两处存在版本差：论文以预印本/投稿版本为准，仓库以最终版本为准。

## 最新进展（截至 2026-12-29）

- **MoonBit 引擎开发 skill 发布**：`skills/moonbit-engine-dev/`（`SKILL.md` + `references/` + `scripts/host_probe.py`）：新增硬件上限探索、代码优化上限探索、主机环境分档、Roofline/容量/带宽/launch/磁盘公式、用户想法五段式回复模板，以及反懒惰/反「方向无收益」幻觉硬约束（任何「已到上限/不值得做」必须附主机实测 + 代码路径计数 + 定量上界/最小实验）。
- **L47：Qwen4exp QSA 长上下文 + 全模型 GPU 推理上线**（证据 `docs/evidence/l47-qsa-gpu-service-2026-12-27.log`）：
  - `src/qwen4_forward.mbt` 实现 QSA k-pool indexer：raw/pooled indexer key cache、mean→RMSNorm→sectioned RoPE、lightning-indexer 头评分（`sum_h ReLU(q_h·k_pool)/sqrt(indexer_dim)`）、top-2048-cell 池选择 + 不完整 tail 拼接；在 2048-cell 预算内（`pos <= 2050`）与 dense causal GQA 等价。`q4full` / `ModelRunner` 已解除 `pos<4` 限制。
  - `ModelRunner` 专用 GPU 后端完整接入 HTTP 服务与 workbench：`Qwen4Gpu`（qwen4exp）、`Gemma4Gpu`（Gemma4/MedGemma）、`MuseGpu`、`NanbeigeGpu`，以及 `SigmoidMoe` 下的 hy_v3 GPU 与 `GpuPtx` 策略下 MiniCPM5 GPU（失败可回退宿主路径）；DSpark 双模型投机对仍以 CLI 运行。
  - 完整套件 **180/180 PASS**、`tools/check_l42_rules.py` **119 源文件 / 42,346 行 / 0 违规**；CI 绿色；当前发布 `Across2005/moonkuda@0.1.8`。
- **L46：MiniCPM5-15B-A2.5B 端侧 Q3_gud-LCO 与内置专家预测器**（证据 `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log`）：
  - 从 ModelScope 拉取 `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（Q3_gud 6.82 GB + 专家预测器 safetensors）；新增 Q3_K 单/dual/scaled_add PTX kernel、CPU oracle 与 LCO expert-major packed 布局读取（`stride=1,351,680 = 3×450,560 B`）；`q3k_test` 对拍 maxrel=0。
  - 接入文件内专家预测器（`ffn_gate_inp_pred` / `_pred_prev`）：按 `sigmoid(W_pred·ffn_norm[b-1](t) + W_prev·ffn_norm[b](t-1)) + exp_probs_b[b]` 预测下一层 top-16 并跨层预取；实测预测与真实路由重叠 **85.61%**，只影响预取，输出逐 token 不变。
  - `plane_prefetch_expert` 跳过 Tier1 已驻留切片的修复推广到 MiniCPM5、hy_v3/MoE 与 Gemma4 全部预取路径。
  - 本机 RTX 5060 Laptop 8GB（native debug，32 tokens，同会话）：LCO+预测器 gen **2.07 s**（15.5 tok/s）vs Q4_K_M 3.16 s（10.1 tok/s）vs Q4+DSpark 2.47 s（13.0 tok/s）；LCO 专家冷读 3.21 GB vs Q4 4.60 GB（-30.2%）。
- **L45：Tier1 / prefill / 注意力 / KV 分页与多模型 GPU 路径**（证据 `docs/evidence/l45-*.log`）：
  - Gemma4 / MedGemma：layer-major 批处理 prefill（chunk ≤512）、token-major batch GEMV / 32-token 宽寄存器 GEMM、FlashAttention prefill（在线 softmax + causal/SWA/GQA）、设备内 paged KV（16-token 页、u64 页表、SWA 128 页环形回收）；MedGemma 64-token `gen_ms` 8.06→3.06 s，512-token 16.17→7.44 s（native debug）；paged 与 flat 输出逐 token 一致，`kv_cap=4096` 容量 960 MiB（flat 1.72 GiB）。
  - Muse-Glimmer 1.5 30B：52 层稠密文本解码器 GPU 路径（16/52 层常驻 + 36 层 SliceReader 流式，alloc≈6.36 GB）；`The capital of France is` → ` Paris. The capital` 与独立 GGUF 参考首 token argmax 一致；chunk=32 批处理 prompt prefill 使 13-token `gen_ms` 136.3→10.6 s（12.8×）。
  - 全引擎代码审查与加固：覆盖 118 非测试源文件与 37 PTX 文件；修复反量化寄存器声明、HTTP UTF-8/请求长度、MKW1/MKT1/GIDX/GGUF 边界防护、构建器失败显存泄漏与 WeightPlane ring 生命周期等缺陷。
- **验收准备与发布**：`.github/workflows/ci.yml`（windows-latest：`moon check --deny-warn`、`moon build`、`check_l42_rules.py`、CPU-only 43 项子集、CPU sim 端到端示例）；`examples/cpu_sim_smoke.ps1/.sh`；`CITATION.cff`、中英文 README 与 `docs/index.html`；mooncakes 已发布至 `0.1.8`；GitHub / GitLink 双仓库同步。
- **当前验收口径**：`moon check --target native --deny-warn` PASS；`moon build --target native` PASS；`moon test --target native --no-parallelize` **180/180 PASS**（其中 2 项 F: 盘块测试按既有口径 SKIP）；`tools/check_l42_rules.py` **PASS（119 源文件 / 42,346 行 / 0 违规）**；CI 运行 CPU-only 子集（43/43）+ CPU sim 端到端（`OVERALL: PASS` / `BLOCK OVERALL: PASS`）。
- 历史阶段（L42/L43/L44 与更早日志）的详细实测保留在 `docs/evidence/` 与 `docs/blueprints/`。

## 已测试模型与架构（实测覆盖）

下列为仓库内已有真实权重或 tiny fixture 实测覆盖的模型与架构（权重文件不随仓库分发，索引与路径见 `docs/evidence/moonkuda/weights/` 及各证据日志）：

| 模型 / 架构 | 结构与规模 | 量化 / 权重格式 | 已验证路径与结果 |
| --- | --- | --- | --- |
| **MiniCPM5-15B-A2.5B**（`minicpm5_moe`） | 28 层：layer 0 dense + 27 层 MoE（160 专家 / top-16，expert_ffn=512，1 共享专家），GQA 32/2×128，attention gate，FullNeoX RoPE，vocab 130560 | Q4_K_M（9.12 GB GGUF，GIDX 直连按专家切片流式）；Q3_gud-LCO（6.82 GB + 专家预测器） | `m5full`/`m5gen`/`m5prompt`/`m5dspark`（主机）；`m5gpu`/`m5dsparkgpu`（GPU 原生，Tier0 常驻 + WeightPlane 专家流式）；`selfcheck` C1–C5 PASS。GPU 同会话 A/B：32-token DSpark **3.36–3.38 s** vs 纯 target 4.27–4.39 s（快约 21–24%）；LCO+预测器 32-token **2.07 s**（15.5 tok/s） |
| **DSpark draft**（`dflash`） | 5 层 Qwen3 骨架（dim=2048，ff=8192，nh=32/nkv=2×128）+ `fc[10240,2048]` + `markov_w1/w2[256,130560]` + confidence head，`block_size=7`，共享 target LM head | BF16 draft GGUF 862,445,472 B（GIDX） | 与 MiniCPM5 配对做贪心投机解码（`m5dspark`/`m5dsparkgpu`，`batch=0/1`，`p_min` 前缀截断）；32-token `p_min=0.7`：11 proposals / 20 accepted / 38 target forwards |
| **Qwen4-35B-A3B**（`qwen4exp`） | 40 trunk 层 MoE（30 SSM + 10 full-attention QSA 层，256 专家 / top-8，HC 4 路，PLE n-gram，RoPE sections `[11,11,10,0]`） | IQ1_S 两分片共 21.27 GB（GIDX 专家切片流式） | GPU 加速前向 `q4full`（融合 GEMV + 异步切片预取 + Tier0 + SSM delta + QSA k-pool indexer 长上下文）；单 token warm 约 0.30–0.47 s；`selfcheck` C1–C5 PASS；服务/workbench 经 `Qwen4Gpu` 接入 |
| **Hy-MT3-30B-A3B**（`hy_v3`） | 48 层 MoE（top-8，sigmoid gating，scale=2.826，dim=2048，heads=32/4，expert_ffn=768） | Q4_K_M 19.5 GB GGUF（GIDX） | 主机 `hyfull` / GPU 分层常驻前向（`hy_forward_build` + `hy_generate_dev`）与自检 C1–C5 PASS；8 GB 主机 GPU decode 约 2.91 tok/s（344 ms/token，受 `E:` NVMe 流式供给限制）；服务经 `SigmoidMoe` 接入 |
| **gemma4 MoE**（旧 Gemma 4 26B-A4B QAT Q4_0） | 30 层 MoE（128 专家 / top-8，expert_ffn=704，共享 FFN 2112，融合 gate/up）；25 SWA + 5 full 层；hd=256/512 | Q4_0/Q6_K/F32；14.44 GB | `gfull` 主机完整前向；GPU `g4gpu`/`gemma4gpu`（Tier0 + WeightPlane + 后台 reader）：4-token 贪心输出与 llama.cpp CPU oracle 逐 token 一致（`The capital of France is` → ` Paris.\n<|channel>`），debug 约 270–310 ms/forward；batch prefill / FlashAttention / paged KV；服务/workbench 经 `Gemma4Gpu` 接入 |
| **MedGemma 2 26B-A4B** | 同 Gemma 4 架构，独立权重/量化混合（Q8_0/Q4_K/Q5_0/F32）；25 SWA + 5 full 层 | 16.39 GB Q4_K_M | `G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m`；Tier0 2.58 GB、Tier1 实测 3.73 GB、每 token 活跃专家 862 MB；前缀与 llama.cpp oracle 一致；32-token 生成 37 forward 7.63 s（约 206 ms/forward，4.2 tok/s）；服务经 `Gemma4Gpu` 接入 |
| **Muse-Glimmer 1.5 30B Coder393 EfficientThink** | 52 层稠密文本解码器：39 SWA（window=2048，interleaved RoPE θ=500000）+ 13 full（NoPE），GQA 32/2×128，dim=6656，ffn=19968，sigmoid attention gate，centered RMSNorm | Q4_LynnStyle 17,896,096,224 B（Q4_K/Q5_K/Q6_K/Q8_0/F32，731 张量） | GPU `muse`/`musegpu`（层 span + SliceReader 预取；8 GB 本机 16/52 层常驻、alloc≈6.36 GB）：首 token 与独立 GGUF 参考一致；batch prompt prefill chunk=32（13-token `gen_ms` 136.3→10.6 s，12.8×）；服务/workbench 经 `MuseGpu` 接入 |
| **Nanbeige4.3-3B** | Looped Transformer 22×2 层（dim=3072，heads=48/8，SwiGLU，独立 lm_head） | F32 MKW1 快照 16.68 GB / Q8_0 GGUF 4.43 GB | 主机 `nbfull`/`full`，GPU `nbgpu`（Q8_0 looped，22/22 或 17/22 层常驻 + NVMe 预取）；主权重输出 `[13,13]`，tiny Q8_0 fixture 对拍 `[17,31]`；约 48.75 ms/token（20.5 tok/s）全常驻；服务/workbench 经 `NanbeigeGpu` 接入（`GpuPtx` 策略） |
| **Qwen3.8-0.8B / Qwen3.5-2B 等 dense/SSM** | 24 层（18 SSM + 6 full-attention）+ MTP；Qwen3.5-2B 真实权重 | F32 MKW1 快照（3.01 GB / 7.53 GB 等） | 主机完整层、统一 Host Runner 与 `full`/`bench`；设备端算子逐位对拍与 0.8B 全部 284 张量（800,881,920 B）驻留回读 0 差异；设备层循环 `P1-7d GEN` 与 host anchor 一致（`P1-9b PERF` 约 60 tok/s debug）；服务入口为 `HostDecoder` |

更细的模型尺寸、每 token 活跃字节与层常驻公式见 [`docs/runtime-model-sizes.md`](docs/runtime-model-sizes.md)。

### 全模型 GPU 推理实现与上线状态（2026-12-29）

仓库已完整包含各模型 GPU 推理实现（设备端算子、KV/SSM 状态、PTX 内核与专用 runner）。具备专用 GPU runner 的模型均通过统一 `ModelRunner` 接入 HTTP 服务与 workbench，在 `GpuPtx` 策略下选择相应 GPU 后端（服务一次绑定一个模型）；Qwen3.8-0.8B / Qwen3.5-2B 的设备层 GPU 路径由引擎测试 `P1-x` 验收，服务入口为主机 `HostDecoder`；DSpark 为 MiniCPM5 配对的双模型投机路径，仍以 CLI 运行：

| 模型 | GPU 推理路径 | HTTP 服务 / workbench（ModelRunner） |
| --- | --- | --- |
| Qwen4-35B-A3B | `q4full`（融合 GEMV/预取/Tier0/SSM delta + QSA indexer 长上下文） | 已上线：`Qwen4Gpu` → `gidx-qwen4-gpu` |
| MiniCPM5-15B-A2.5B（含 Q3_gud-LCO） | `m5gpu`（Tier0 常驻 + WeightPlane 专家流式，`GpuPtx` target） | 已上线：`SigmoidMoe` → `gidx-multi-token`（失败回退 host） |
| DSpark draft | `m5dsparkgpu`（与 MiniCPM5 配对的 GPU 投机解码） | CLI 双模型投机对（服务目录一次绑定一个模型） |
| Gemma4 26B-A4B / MedGemma 2 26B-A4B | `g4gpu`/`gemma4gpu`（Tier0 + WeightPlane，batch prefill/FlashAttention/paged KV） | 已上线：`Gemma4Gpu` → `gidx-gemma4-gpu` |
| Hy-MT3-30B-A3B | `hy_forward_build`/`hy_generate_dev`（分层驻留 + 专家流式） | 已上线：`SigmoidMoe` → `gidx-multi-token` |
| Muse-Glimmer 1.5 30B | `muse`/`musegpu`（52 层 GPU，chunk=32 batch prefill） | 已上线：`MuseGpu` → `gidx-muse-gpu` |
| Nanbeige4.3-3B | `nbgpu`（Q8_0 GPU looped，层常驻 + NVMe 预取） | 已上线：`NanbeigeGpu` → `gidx-nanbeige-gpu`（`GpuPtx` 策略） |
| Qwen3.8-0.8B / Qwen3.5-2B | 设备层循环、设备端注意力/SSM/KV 经引擎测试 `P1-x` 验收 | `HostDecoder` → `full-stack` / `gidx-host-decoder`（主机 FP32 参考路径） |

## 状态快照

| 维度 | 当前状态 |
| --- | --- |
| 控制层 | MoonBit 单包 `src/`，句柄表、算子目录、模型层、采样与调度均在 MoonBit 侧；`src/engine/` 为引擎库包，`src/console/` 为类型化 HTML 工作台 |
| 系统桥接 | 极小 C ABI（`ffi/moonkuda_stub.c` 3,811 行，约 100 个原子入口）；无引擎策略下沉 |
| 后端 | Windows `nvcuda.dll` PTX JIT；CPU sim 同语义后端（`MOONKUDA_FORCE_SIM=1`） |
| 权重格式 | MKW1 v2/v3 快照；GGUF 直连索引 GIDX v1/v2（手写偏移/维度/ggml 类型 + v3 sidecar 扩展） |
| 反量化 | F32、Q4_0、Q8_0、Q4_K、Q5_K、Q6_K、BF16、Q3_K、IQ1_S、IQ2_XXS、IQ2_XS、IQ1_M；专家切片按需读取 |
| 设备算子 | 9 个通用 PTX 算子 + 量化融合 GEMV 核（含设备查表）+ qwen4exp SSM delta/HC 小算子 + Muse interleaved RoPE/attention gate；Gemma4/MedGemma batch GEMV / 32-token GEMM / FlashAttention / paged KV |
| 模型覆盖 | MiniCPM5-15B-A2.5B（含 Q3_gud-LCO）+ DSpark、Qwen4-35B-A3B、Hy-MT3-30B-A3B、Gemma4 26B-A4B、MedGemma 2 26B-A4B、Muse-Glimmer 1.5 30B、Nanbeige4.3-3B、Qwen3.8-0.8B / Qwen3.5-2B |
| 验证 | `selfcheck` C1–C5（qwen4exp / hy_v3 / gemma4moe 等 PASS，节点化 C1–C4）；完整测试 180/180（GPU 测试需 Windows + NVIDIA 驱动）；`check_l42_rules.py` 119 文件 / 42,346 行 / 0 违规；证据日志在 `docs/evidence/` |
| 许可 | MIT；仅参考 KUDA 设计思想，不包含其源码 |

## 设计原则

1. **控制层与策略归属 MoonBit。** C 侧只做原子操作，不维护模型状态、路由规则或采样逻辑。
2. **大权重不落 FP32 中间快照。** GIDX 记录元数据，读取张量时按块反量化；MoE 专家按单个专家切片反量化，而非整块 3D 张量。
3. **新架构不强套旧断言。** 契约未定义的项标记 SKIPPED，避免用 hy_v3 的张量命名误判 gemma4 的融合 gate_up 布局。
4. **开放性与许可分开判断。** 引擎、运行时内核与模型权重许可是三类问题，不能笼统归为开源或闭源。
5. **逐层数值一致不是前向正确性条件。** llama.cpp 保留为算子级对拍基线，RoPE 施加位置与残差次序等实现细节不作为判定标准。

## 与 KUDA 的关系

本项目明确参考了 EwokOS 中的 CUDA Driver API 源码级兼容层 `projects/kuda`（<https://github.com/MisaZhu/ewokos>，Apache-2.0）：`ku*` 前缀的句柄式 API 风格、控制核心与 CPU 仿真后端并置的分层思想，以及同一套上层代码在 GPU / CPU 后端上得到一致结果的验证方式。未复制 KUDA 源代码；本仓库为独立实现，采用 MIT 许可。上游 KUDA 的 M0 范围不含 PTX JIT；MoonKUDA 在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT。NVIDIA CUDA 本体并未开源；开源的是第三方兼容层与驱动实现。

## 架构

```text
MoonBit 控制层
  配置 / 句柄 -> 算子目录 -> decoder block / SSM / MoE -> 采样 -> 序列 / KV -> HTTP 服务
        |                         |
   GIDX / MKW1 权重解析      selfcheck C1-C5
        |                         |
   GGUF 原始文件            C ABI stub
                                  |
                      nvcuda.dll PTX JIT / CPU sim
```

## 已实现能力

| 层 | 内容 |
| --- | --- |
| 算子 | `vec_add` / `vec_mul` / `vec_scale` / `silu` / `rope` / `gelu` / `rmsnorm` / `softmax` / `gemv`，每个算子均有 PTX 与 sim 孪生实现 |
| Block | pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差；Qwen4exp QSA k-pool indexer 长上下文 |
| 运行时 | greedy / temperature / top-p 采样、EOS / max_tokens 停止、独立 PRNG、序列状态机、KV 分块账本、前缀共享与写时复制 |
| 调度 | 多请求连续批处理；请求到达顺序不影响 token；KV 耗尽显式终止并回收 |
| 权重 | MKW1 快照加载与 FNV-1a 校验；GIDX 直连偏移索引；按专家切片反量化；GIDX `.spec.json` sidecar |
| 完整层 | Qwen3.8-0.8B 24 层（18 SSM + 6 全注意力，trunk）、Qwen3.5-2B 真实权重前向；Nanbeige 22×2 Looped Transformer |
| MoE | softmax / sigmoid 路由、top-k、偏置与权重归一化、共享专家 + 路由专家；Gemma4/MedGemma 30 层、hy_v3 48 层、MiniCPM5 28 层、Qwen4exp 40 trunk 层 |
| 设备路径 | PTX JIT 与 CPU sim 双后端；Tier0 常驻 + WeightPlane 专家流式 + 预取；Gemma4/MedGemma 批处理 prefill、FlashAttention、设备内 paged KV；Muse chunk=32 prefill；MiniCPM5 Q3_K/LCO 与专家预测器 |
| 服务 | 本地 GGUF 发现、catalog 持久化、loopback HTTP `/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`（含 SSE/CORS/OPTIONS） |
| 工作台 | `/ui` 桌面工作台：全盘模型检索、可用性分级、三级连通性探测（meta / load / generate）；专用 GPU 路径经 `ModelRunner` 接入 |

## 目录结构

源码集中在 `src/`，根目录保留 `moon.mod`、`moonrun.sh`、README、许可、`CITATION.cff` 与生成接口摘要 `pkg.generated.mbti` 等。

```text
src/
  api.mbt table.mbt error.mbt                 句柄表、错误码与 C ABI 封装
  kernels.mbt block.mbt                       基础算子目录与 decoder block
  runtime.mbt sequence.mbt runner.mbt         采样、序列状态机、连续批处理
  weights.mbt lazy_weights.mbt weight_store.mbt  MKW1/GIDX 权重加载与存储
  ssm.mbt stack.mbt full_forward.mbt          Gated Delta Net、完整层堆叠与文本前向
  moe.mbt gemma4.mbt hy_v3.mbt minicpm5.mbt dspark.mbt qwen4_forward.mbt  各架构前向
  model_spec.mbt spec_json.mbt exec_policy.mbt model_configs.mbt  ModelSpec 与执行策略
  discover.mbt catalog.mbt catalog_load.mbt workbench.mbt  模型发现、目录与工作台
  server.mbt service.mbt tokenizer.mbt tokenizer_sp.mbt    HTTP 服务与两套 tokenizer
  selfcheck.mbt selfcheck_nodes.mbt main.mbt  自洽性契约、节点化自检与 CLI
  model_runner.mbt spec_capability.mbt        统一后端选择、能力报告与服务生成
  engine/     引擎库包：GGUF/ModelSpec/架构描述、WeightPlane 分层驻留与专家流式、
              设备状态、PTX kernel（基础/量化融合/批处理/FlashAttention/paged KV）、
              各模型 GPU runner（hy_v3/gemma4/minicpm5+dspark/qwen4exp/muse/nanbeige）
  console/    独立库包：类型化 HTML 构建与 /ui 工作台页面
ffi/         原子 C ABI stub 与 MoonBit 声明
tools/       GGUF 导出、量化张量、tokenizer、GIDX、下载与批处理脚本
docs/        蓝图、调研、交付报告、论文与证据日志
tests/       MKW1/Q8_0 测试夹具（tiny Nanbeige 等）
examples/    最小可运行示例（CPU sim smoke .ps1/.sh）
.github/     GitHub Actions CI 工作流（windows-latest）
skills/      MoonBit 引擎开发 skill：SKILL.md + references/（含 hardware-ceilings.md 等）+ scripts/（host_probe.py、build_probe.py、verify_moonbit_engine.sh）
```

## 快速开始

需要 MoonBit 工具链（`moon` / `moonc` / `moonrun`）；GPU 路径另需 Windows 与 NVIDIA 驱动（`nvcuda.dll`）。

```bash
# 类型检查 / 构建
moon check --target native --deny-warn
moon build --target native

# CPU-only 单测子集（无需 GPU，CI 同款，43 项）
moon test --target native --no-parallelize \
  src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt \
  src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt \
  src/tokenizer_sp.mbt src/spec_json.mbt

# 完整测试（180 项；GPU 测试需 Windows + NVIDIA 驱动）
moon test --target native --no-parallelize

# CPU sim 端到端最小示例（无需 GPU/权重）
pwsh examples/cpu_sim_smoke.ps1    # Windows PowerShell
bash examples/cpu_sim_smoke.sh     # Git Bash / WSL
# 等价命令：
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/src/src.exe

# GPU 端到端（驱动可用时）
./_build/native/debug/build/src/src.exe
```

免记产物路径可使用包装脚本，未构建时自动 build，参数原样转发：

```bash
./moonrun.sh ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx
```

### 真实权重

仓库不包含 `.bin` 与 `.gguf` 文件；小体积 GIDX / `.idx` 索引与 tokenizer 生成脚本可入库。

```bash
# 1. 编辑 tools/export_gguf_weights.py 顶部 MODELS，指向本地 GGUF
python tools/export_gguf_weights.py

# 2. 用快照运行
MOONKUDA_WEIGHTS=docs/evidence/moonkuda/weights/qwen08b.bin \
  ./_build/native/debug/build/src/src.exe
```

模型配置可用 `python tools/export_model_configs.py [输出路径]` 从 GGUF 重新生成，默认写入 `src/model_configs.mbt`。完整快照导出需加 `--full`；索引 `.idx` 必须与快照同目录。

### 本地发现与 HTTP 服务

```bash
# 发现本机 GGUF，写出 catalog.json
./_build/native/debug/build/src/src.exe discover --root E:/model/_snapshots

# 导出 tokenizer
python tools/export_tokenizer.py <model.gguf> E:/model/_snapshots/.moonkuda/<key>.mkt1

# 启动服务：零预加载，模型随请求唤醒
./_build/native/debug/build/src/src.exe serve \
  --catalog E:/model/_snapshots/catalog.json \
  --host 0.0.0.0 --port 8642 --idle-unload 300
```

服务启动时只读取 catalog 元数据，请求到达时按 `model` 字段查找 `snapshot_ready=true` 的条目并唤醒；不同 `model` 触发切换，未知或未就绪 id 返回 503。空闲超过 `--idle-unload` 秒后释放当前模型与权重缓存，`--idle-exit <秒>` 可让进程空闲后退出（`0` 表示保持监听）。

快照与 tokenizer 放在 `<root>/.moonkuda/`，文件名与 catalog 中的 `key` 对应。`serve` 通过 `ModelRunner` 选择后端：MKW1 快照 HostDecoder 返回 `engine_scope=full-stack`，GIDX HostDecoder 返回 `gidx-host-decoder`，SigmoidMoe（hy_v3 宿主/GPU、MiniCPM5 宿主及 `GpuPtx` 下 MiniCPM5 GPU）返回 `gidx-multi-token`，专用 GPU 后端 `Qwen4Gpu` / `Gemma4Gpu` / `MuseGpu` / `NanbeigeGpu` 分别返回 `gidx-qwen4-gpu` / `gidx-gemma4-gpu` / `gidx-muse-gpu` / `gidx-nanbeige-gpu`；未支持后端返回空 token 并标记 `forward-pending`/`runner-error`。DSpark 双模型投机对仍以 CLI `m5dspark`/`m5dsparkgpu` 为准。`/v1/chat/completions` 的 `engine_scope` 字段目前固定为历史值 `single-full-attention-layer`，不代表实际前向后端。

### 控制台与开关

```bash
./tools/moonkuda-ctl.sh start        # 启动；已运行则跳过
./tools/moonkuda-ctl.sh stop         # 停止监听 8642 的进程
./tools/moonkuda-ctl.sh restart      # 重启
./tools/moonkuda-ctl.sh status       # 健康状态
./tools/moonkuda-ctl.sh models       # 模型清单与 ready 状态
./tools/moonkuda-ctl.sh test [model] # 唤醒测试
./tools/moonkuda-ctl.sh ui           # 打印控制台地址
```

控制台是 MoonBit 库包 `src/console/`，由 `moon check`、`moon test` 与 `moon build` 一并校验和构建；页面由类型化 HTML 构建器生成，不依赖外部静态资源。浏览器打开 `http://127.0.0.1:8642/ui`。

### 常用环境变量与开关

- `MOONKUDA_FORCE_SIM=1`：强制 CPU sim 后端。
- `MOONKUDA_GIDX` / `MOONKUDA_WEIGHTS` / `MOONKUDA_MODEL`：选择 GIDX、MKW1 快照与模型配置。
- `G4_KV_PAGED=0` / `G4_KV_CAP=<n>`：Gemma4/MedGemma flat KV 回退与逻辑容量覆盖。
- `MUSE_BATCH=0` / `MUSE_RESIDENT` / `MUSE_KV_CAP`：Muse 串行 prefill 回退、常驻层数与 KV 容量。
- `MOONKUDA_Q4_BATCH` / `MOONKUDA_Q4_AUX` / `MOONKUDA_Q4_PREFETCH` / `MOONKUDA_Q4_TIER0` / `MOONKUDA_Q4_DELTA_GPU`：qwen4exp 执行策略开关。
- `G4_KV_CAP`、`MUSE_KV_CAP` 与 CLI 参数 `resident_layers` 等细节见各模型入口。

## 桌面工作台

`/ui` 工作台由 `src/console/` 生成，支持全盘模型检索、可用性分级（`ready` / `meta-only` / `forward-pending` / `unreadable`）与三级连通性探测（meta / load / generate）。HTTP 端点：`/api/workbench/models`、`/api/workbench/scan`、`/api/workbench/scan/<id>`、`/api/workbench/connect`，均带 CORS 与 OPTIONS 预检。生成探针通过 `ModelRunner` 选择对应后端（含专用 GPU 后端）。

## CLI 验收入口

下表中的 `moonkuda` 指 `./_build/native/debug/build/src/src.exe` 或 `./moonrun.sh`。

| 子命令 | 作用 |
| --- | --- |
| `runmodel <snapshot.bin> [token_id] [steps]` | 统一 Host Runner 前向（ModelSpec 调度：Uniform/Hybrid/Looped） |
| `runnercheck <snapshot.bin> [token_id]` | Host Runner vs 旧路径 A/B 对拍（Nanbeige / qwen35） |
| `specdump <snapshot.bin\|model.gidx> [--json]` | 只读 ModelSpec schema v1 dump |
| `specwrite <snapshot.bin\|model.gidx> [out.spec.json]` | 写出 schema v1 `.spec.json` 边车 |
| `ginfo <gidx>` | 解析 GIDX v1/v2 元数据与 MoE 扩展字段 |
| `dvec` | 反量化向量与 Python 参考实现对拍 |
| `selfcheck <gidx>` | 一次运行 C1–C5 自洽性契约 |
| `gfull <gidx> <token>` | Gemma4 30 层主机完整前向 |
| `g4gpu <target.gidx\|model.gguf> <id1,id2,...> [max_new_tokens]`（别名 `gemma4gpu`） | Gemma4/MedGemma GPU 贪心生成（Tier0 常驻 + WeightPlane 专家流式；`G4_KV_PAGED`/`G4_KV_CAP`） |
| `hyv3 <gidx>` / `hyfull <gidx> <token>` | hy_v3 路由/专家 FFN probe 与 48 层完整前向 |
| `q4full <gidx> <token>` | qwen4exp 40 trunk 层 GPU 加速前向（融合 GEMV/预取/SSM delta/Tier0；QSA k-pool indexer 长上下文） |
| `layerdump <gidx> <token>` | hy_v3 分层 hidden/RMS 诊断输出 |
| `discover --roots <a;b> --gidx-dir <dir> --out <file>` | 扫描多个根目录 GGUF，关联 GIDX，写出 catalog |
| `serve --catalog <path> --host <addr> --port <n> --idle-unload <sec>` | 零预加载 HTTP 服务；按请求唤醒模型，空闲释放 |
| `full <snapshot> <prompt> <tokenizer>` | MKW1 全量快照完整层前向 |
| `nbfull <snapshot.bin\|model.gidx> [token_id] [steps]` | Nanbeige Looped Transformer 主机完整前向（MKW1 F32 或 Q8_0 GIDX） |
| `nbgpu <model.gidx> [token_id] [steps] [resident_layers]` | Nanbeige Q8_0 GIDX GPU looped 前向（层常驻 + NVMe 预取） |
| `m5full` / `m5gen` / `m5prompt` | MiniCPM5 主机前向 / 贪心生成 |
| `m5gpu <target.gidx> <id1,id2,...> [max_new_tokens]` | MiniCPM5 GPU 贪心生成 |
| `m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min]` | MiniCPM5 + DSpark 主机投机解码 |
| `m5dsparkgpu <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min] [batch]` | MiniCPM5 + DSpark GPU 投机解码 |
| `muse <model.gguf> <id1,id2,...> [max_new_tokens] [resident_layers]`（别名 `musegpu`） | Muse-Glimmer 1.5 30B 稠密 GPU 贪心生成（`MUSE_*` 覆盖） |
| `wbscan --roots <a;b> --depth <n> --timeout <ms> --cache <file>` | 全盘模型发现与缓存 |
| `bench <snapshot.bin\|gidx> --tokens <n> --rounds <r>` | 完整层生成度量 |

## 自洽性契约 C1–C5

验收权收归引擎自身。一个前向是否正确，由可独立复现的不变量判定，而不是由外部实现的中间张量判定。契约定义见 `docs/blueprints/self-consistency-contract.md`。

| 编号 | 不变量 | 判据 |
| --- | --- | --- |
| C1-META | 索引元数据自洽 | `layers` / `dim` / `vocab` / `head_dim` / `heads` / `n_kv` 大于 0；MoE 下 `expert_used <= expert_count` |
| C1-TENSORS | 必需张量齐备 | embedding / output_norm / output / qkv / 双 norm 存在 |
| C2-DIMS | 形状与声明一致 | `emb=[dim,vocab]`；q/k 内积维为 `dim`；`gate_exps=[dim,ffn_exp,E]` |
| C3-REPLAY | 反量化可重放 | 同一专家切片两次读取逐元素一致、全有限、非零 |
| C4-ROUTE | 路由不变量 | top-k 数量等于 `expert_used`；索引在 `[0,E)`；权重有限；不同 probe 选出不同专家 |
| C5-FORWARD | 前向健康与区分度 | 两个 token 完整前向 RMS 有界且非零；hidden 与 logits 全有限；top-10 有区分度 |

SKIPPED 表示该架构的对应契约尚未定义；引擎不对其下结论，记为通过而非失败。`selfcheck` 全项通过时输出 `SELF-CONTRACT: PASS`。

## 验证状态

| 检查项 | 结果 | 证据 |
| --- | --- | --- |
| `moon check --target native --deny-warn` | PASS（0 error；仅有主包 blackbox 测试的既有提示） | 本地构建输出；CI |
| `moon build --target native` | PASS | 本地构建输出；CI |
| `moon test --target native --no-parallelize` | **180/180 PASS**（其中 2 项 F: 盘块测试按既有口径 SKIP） | 本地完整测试输出；CI CPU-only 子集 43/43 |
| CPU sim 端到端示例 | `OVERALL: PASS` / `BLOCK OVERALL: PASS` | `examples/cpu_sim_smoke.ps1/.sh`；CI |
| `tools/check_l42_rules.py` | **PASS（119 源文件 / 42,346 行，0 违规）** | 本地输出；CI |
| 自洽性契约 | C1–C5 PASS（qwen4exp / hy_v3 / gemma4moe，未定义项 SKIPPED） | `docs/evidence/selfcheck.log` 等 |
| L47 QSA 长上下文 / GPU 服务接入 | `L47 Q4 QSA` 6-token 测试 PASS；`NanbeigeGpu` tiny `[17,31]`；Gemma4 workbench ready | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| 历史阶段验证 | L42/L43/L44/L45/L46 全部记录保留在 `docs/evidence/` | 证据日志与蓝图 |

关键实测摘要：
- 0.8B 全驻留：284 张量 800,881,920 B 原始量化字节直传设备、回读 0 差异；设备层 `P1-7d GEN` 与 host anchor 一致；`P1-9b PERF` 约 60 tok/s（native debug）。
- qwen4exp：`q4full` 约 0.30–0.47 s/token（相对 host 34 s/token 约 70–110×）；QSA 长上下文 indexer 已实现。
- hy_v3：8 GB 主机 GPU decode 约 2.91 tok/s（受 `E:` NVMe 读链限制）。
- Gemma4 / MedGemma：4-token 贪心输出与 llama.cpp CPU oracle 逐 token 一致；MedGemma 512-token prompt `gen_ms` 7.44 s（native debug，P3c+）。
- MiniCPM5：LCO+预测器 32-token 2.07 s（15.5 tok/s）；DSpark GPU 32-token 3.36–3.38 s（快约 21–24%）。
- Muse-Glimmer 1.5 30B：`The capital of France is` → `[13796,26,589,7963]`；chunk=32 prefill 12.8×。
- Nanbeige Q8_0：全常驻中位 48.75 ms/token（~20.5 tok/s）；强制 17/22 常驻 + NVMe 预取 414–453 ms/token。

## 模型尺寸与工作集（摘要）

仓库跟踪的 `docs/evidence/moonkuda/weights/*.gidx` 只有 28–63 KB，是索引而非权重；真实 GGUF / MKW1 快照被 `.gitignore` 忽略。完整分解、每层尺寸、KV 与层常驻/预取公式见 [`docs/runtime-model-sizes.md`](docs/runtime-model-sizes.md)。

| 模型 | 本地权重文件大小 | 推理时工作集 / 流量（当前实现） |
| --- | --- | --- |
| `hy_v3` Hy-MT3-30B-A3B | 19,502,694,048 B（19.50 GB，Q4_K_M） | Tier0 ≈2.33 GB；每 token top-8 专家 ≈1.064 GB（活跃总流量 ≈3.4 GB/token） |
| `qwen4exp` Qwen4-35B-A3B | 两分片 21,272,334,624 B（约 21.27 GB，IQ1_S） | Tier0 1.464 GB（token 无关 raw ≈1.71 GB）；每 token 活跃专家 ≈0.25 GB；SSM delta 状态 60 MiB |
| `gemma4` 26B-A4B QAT | 14,439,363,264 B（14.44 GB，Q4_0/Q6_K/F32） | Tier0 1,577,172,088 B；KV F32 450,560 B/position；每 token 活跃专家 802,897,920 B；batch prefill/FlashAttention/paged KV |
| `gemma4` MedGemma 2 26B-A4B | 16,392,451,136 B（16.39 GB，Q8_0/Q4_K/Q5_0/F32） | Tier0 2,578,676,856 B；每 token 活跃专家 862,371,840 B；Tier1 实测 3,727,687,680 B |
| `nanbeige` Nanbeige4.3-3B | F32 MKW1 16,679,202,816 B；Q8_0 GGUF 4,430,832,320 B | Q8_0 GPU 22/22 常驻 alloc 3,893,874,692 B；强制 17/22 时每 token 流式约 1.521 GB；KV 360,448 B/token |
| `minicpm5_moe` MiniCPM5-15B-A2.5B | Q4_K_M 9,115,883,936 B；Q3_gud-LCO 6,819,610,624 B；DSpark draft 862,445,472 B | 主机流式约 1.63 GB/token；GPU target Tier0 常驻 + WeightPlane 专家流式；LCO 专家冷读 3.21 GB / 32 tokens |
| `muse-glimmer` Muse-Glimmer 1.5 30B | 17,896,096,224 B（Q4_LynnStyle） | 8 GB 规划 16/52 层常驻 + Q6_K LM head + scratch alloc ≈6.38 GB；layer span 329,366,528 B；36 层流式 |
| MKW1 F32 快照 | `qwen08b-full.bin` 3.01 GB；`qwen2b-full.bin` 7.53 GB | F32 载荷读取；0.8B 设备全驻留 800,881,920 B |

## 边界与已知限制

- **性能优化边界**：qwen4exp / hy-mt3 尚未实现批量 prefill、FlashAttention 与设备侧 PagedAttention；其余模型也尚无 tensor-core/WMMA、CUDA Graph 与并发批处理；Gemma4/MedGemma 与 Muse 已有批处理 prefill（后者 chunk=32），Gemma4/MedGemma 已有 FlashAttention 与 paged KV。
- **qwen4exp**：QSA k-pool indexer 长上下文已实现（dense 预算内与 dense causal GQA 等价，超出后 top-2048-cell 池选择 + tail）；长上下文性能优化仍未完成。
- **Qwen3.8-0.8B / Qwen3.5-2B**：设备层 GPU 路径由引擎测试 `P1-x` 验收，服务入口仍为主机 `HostDecoder`。
- **服务边界**：HTTP 服务一次只绑定一个 ready 模型；DSpark 双模型投机对（`m5dspark`/`m5dsparkgpu`）以 CLI 为准，未接入单模型服务目录。`/v1/chat/completions` 的 `engine_scope` 字段固定为历史值 `single-full-attention-layer`。
- **硬件与权重依赖**：GPU 测试需 Windows + NVIDIA 驱动（`nvcuda.dll`）；完整 180 项测试与真实模型 smoke 需要本地自备 GGUF/MKW1 权重（不入库，GIDX 记录本机绝对路径）；无权重环境可跑 CPU-only 43 项与 CPU sim 端到端示例。
- **模型变体限制**：Gemma4 家族要求 `embedding_length_per_layer_input=0`、`attention.shared_kv_layers=0`；Nanbeige GPU runner 仅支持 Q8_0 矩阵 + F32 norm、F32 KV、未做 F16 KV / 批量 prefill，Q4_K 导出待补；MiniCPM5/DSpark 仅贪心验证，无概率拒绝采样/置信度调度器；Muse 未接入 mmproj 视觉塔与 DFlash-2 草稿。
- **Token 与文本**：生成 token 来自真实权重；两套 tokenizer 均先拼接各 token 原始字节再统一 UTF-8 解码（跨 token UTF-8 边界已处理），文本连贯性与困惑度未纳入契约。
- **构建提示**：`moon check` 会提示主包使用 blackbox 测试（MoonBit 未来版本将调整），当前不影响构建与测试。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| 设计与总览 | `docs/L3-moonkuda-design.md`、`docs/2026-12-06-moonkuda-delivery.md` |
| 全引擎蓝图 | `docs/L4-full-engine-blueprint.md` |
| 量化权重加载 | `docs/L5-quantized-weight-loading.md` |
| 自洽性契约 | `docs/blueprints/self-consistency-contract.md` |
| L42 树状兼容引擎 | `docs/blueprints/L42-tree-engine-design.md`、`docs/blueprints/L42-adding-an-architecture.md` |
| L43 统一运行时闭环 | `docs/blueprints/L43-runtime-closure.md` |
| L45 Tier1/prefill/FlashAttention/paged KV | `docs/blueprints/L45-tier1-prefill-optimization.md`、`docs/evidence/l45-*.log` |
| L46 MiniCPM5 Q3_gud-LCO + 专家预测器 | `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log` |
| L47 QSA 长上下文 + GPU 服务/workbench | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| 模型尺寸与 Nanbeige 预取账本 | `docs/runtime-model-sizes.md` |
| 论文与案例演示（预印本、PDF、源文件） | DOI [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)、`docs/paper/README.md`、`docs/paper/submission/main.pdf` |
| 论文素材与数据账本 | `docs/paper/MoonKUDA-paper-preparation.md` |
| 引用元数据（软件与预印本） | `CITATION.cff` |
| 英文版仓库说明 | `README.en.md` |
| MoonBit 引擎开发 skill（硬件/优化上限、主机探测、反懒惰约束） | `skills/moonbit-engine-dev/SKILL.md`、`references/hardware-ceilings.md`、`scripts/host_probe.py` |
| 多语言文档页（translate.js） | `docs/index.html`、`tools/build_i18n_docs.py` |
| 验收与历史证据日志 | `docs/evidence/` |
| ModelScope / DSpark / Nanbeige 调研 | `docs/evidence/modelscope-candidates-2026-12-18.md`、`docs/evidence/minicpm5-dspark-research-2026-12-19.md`、`docs/evidence/nanbeige-research-2026-12-18.md` |

## 持续集成、最小示例与发布

- **CI**：`.github/workflows/ci.yml` 在 `windows-latest` 上运行：安装 MoonBit、`moon check --target native --deny-warn`、`moon build --target native`、`python tools/check_l42_rules.py`、CPU-only 单测子集（43 项）以及 CPU sim 端到端示例（断言 `OVERALL: PASS` / `BLOCK OVERALL: PASS`）。
- **最小可运行示例**：`examples/cpu_sim_smoke.ps1` 与 `examples/cpu_sim_smoke.sh`，无需 GPU 和权重，构建后以 `MOONKUDA_FORCE_SIM=1` 运行 CPU 标量孪生 harness。
- **Mooncakes**：模块名 `Across2005/moonkuda`，当前已发布版本 **0.1.8**（`moon.mod` 设置 `description`/`readme`/`repository`/`license = "MIT"`）；发布校验命令 `moon publish --dry-run`。
- **测试覆盖**：CPU-only 测试 43 项；完整套件 180 项（GPU 测试需要 Windows + NVIDIA 驱动）；本机 RTX 5060 Laptop 8GB 上通过。

## 第三方许可与致谢

MoonKUDA 自有代码采用 MIT 许可（见仓库根目录 `LICENSE`）。以下第三方项目与本仓库的关系一并声明，其上游版权与许可文本保存在 `LICENSE.ggml`：

| 上游 | 许可 | 关系 |
| --- | --- | --- |
| [ggml](https://github.com/ggml-org/ggml) | MIT，(c) 2023-2024 The ggml authors | `ffi/moonkuda_stub.c` 的 IQ1_S 查表 `ku_iq1s_grid[2048*8]` 取自 `ggml/src/ggml-common.h`；Q4_0 / Q8_0 / Q4_K / Q6_K / Q3_K / BF16 / IQ1_S 的块反量化实现遵循 `ggml/src/ggml-quants.c` 的块几何与结构；`tools/export_gguf_weights.py` 的 `dequant_*` 与 fp16 转换对齐 `dequantize_row_*` 与 `ggml_fp16_to_fp32` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT，(c) 2023-2024 The ggml authors | `src/ssm.mbt`、`src/stack.mbt`、`src/moe.mbt`、`src/gemma4.mbt`、`src/hy_v3.mbt` 的前向算法（Gated Delta Net 递推、RoPE 配置、GQA 缩放、SwiGLU 门控、MoE 路由）按上游公开规范独立实现，**未内嵌任何 llama.cpp 源文件** |
| [ewokos](https://github.com/MisaZhu/ewokos) | Apache-2.0 | 仅作 KUDA 句柄式 API 风格与 CPU 仿真并置分层的**设计参考**，仓库内不含其源码 |
| [translate.js](https://github.com/xnx3/translate) | **MIT**，(c) 2025 xnx3 | 文档多语言翻译；`docs/index.html` 通过 `docs/vendor/translate.js/translate.js` 接入（MIT 原文见 `docs/vendor/translate.js/LICENSE`），引擎代码不依赖该脚本 |

上游 MIT 条款要求「版权声明与许可声明应包含在软件的所有副本或实质性部分中」，因此 `tools/export_gguf_weights.py` 与 `ffi/moonkuda_stub.c` 的文件头均已附上 ggml 的完整版权与许可声明，`LICENSE.ggml` 亦保留了同一份文本。

## 许可

MIT，详见 `LICENSE`。上游 KUDA / EwokOS 为 Apache-2.0；本项目仅参考其设计思想，不包含其代码。
