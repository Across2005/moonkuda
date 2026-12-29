# MoonKUDA

**语言 / Languages:** 简体中文 | [English](README.en.md)

[![CI](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml) [![Preprint DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--12206897%2Fv1-blue)](https://doi.org/10.21203/rs.3.rs-12206897/v1)

MoonKUDA 是 MoonBit 原生的本地大语言模型推理引擎核心。配置、句柄、算子目录、PTX 装载、decoder block 前向、采样、序列状态机、连续批处理与 KV 账本均由 MoonBit 控制；C 文件仅保留原子 ABI 桥接，包括动态加载 `nvcuda.dll`、文件读写、目录遍历、loopback socket 与 GGUF 张量按需反量化。GPU 路径通过 `nvcuda.dll` 做 PTX JIT 并发射 kernel；无 GPU 或驱动不可用时，CPU sim 后端执行同一套 MoonBit 代码。

权重侧提供两条路径。MKW1 快照用于小模型加载与逐阶段数值对拍；GIDX 直连用于大 MoE 模型，只记录张量在原始 GGUF 中的偏移、维度与 ggml 类型，读取时按专家切片分块反量化，避免为 MoE 生成数十 GB FP32 中间文件。正确性判定采用 MoonKUDA 自洽性契约 C1-C5，不以 llama.cpp 逐层数值对齐为目标。

仓库地址：GitHub <https://github.com/Across2005/moonkuda> · GitLink <https://gitlink.org.cn/Across2005/moonkuda>

当前发布：mooncakes `Across2005/moonkuda@0.1.6` · CI（windows-latest）绿色 · MIT 许可

## 📄 论文与案例演示材料 / Paper & Case Study

本项目以论文作为完整的案例与演示材料：设计原则、架构、容量账本、L45 优化曲线、全引擎审查结论与边界说明均在论文中系统化呈现，并可回溯到仓库 `docs/evidence/` 的实测日志。预印本已发布于 Research Square（2026-12-22）：

> **MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU**
> Yue Zheng — DOI: [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)

- 预印本链接：<https://doi.org/10.21203/rs.3.rs-12206897/v1>
- 论文源文件与 PDF：`docs/paper/submission/`（`main.pdf`、`main.tex`；匿名审稿版 `main_anonymous.pdf` / `main_anonymous.tex`），说明见 [`docs/paper/README.md`](docs/paper/README.md)。
- 引用信息：[`CITATION.cff`](CITATION.cff)（软件与预印本）。
- **版本说明**：论文撰写与投稿所基于的仓库基线为提交 `247eb4ee02e7b58a4ae17551e5a77f4304398ea3`（2026-12-22，L45 P3c，`moon.mod` 版本 0.1.0），**早于当前最终版本 0.1.6**。论文中的实测数据与模型状态对应撰写时版本；当前仓库在论文之后继续完成了 L46/L47 等改动（MiniCPM5 Q3_gud-LCO、Qwen4exp QSA 长上下文、GPU 路径服务化），因此两处存在版本差：论文以预印本/投稿版本为准，仓库以最终版本为准。

## 🌐 多语言支持（感谢 translate.js）

感谢 [translate.js](https://github.com/xnx3/translate) 作者 **管雷鸣（xnx3）** 对 MoonKUDA 项目的关注与宣传帮助。

- **它能做什么**：translate.js 是面向网页的开源 AI i18n 插件（npm 包 `i18n-jsautotranslate`），只需在页面中加入几行 JavaScript，即可自动扫描 DOM，将中文页面翻译为上百种语言，无需改造页面、无需语言配置文件、无需申请 API Key；支持浏览器语言自动识别、翻译术语/区域定制、缓存预加载、SEO 友好与私有化部署。
- **开源许可**：**MIT License**（Copyright (c) 2025 xnx3）— 永久开源免费，允许使用、修改、分发与商业使用；本仓库保留了上游许可原文 `docs/vendor/translate.js/LICENSE`。
- **项目仓库路径**：<https://github.com/xnx3/translate>（Gitee 镜像：<https://gitee.com/mail_osc/translate>）
- **本仓库如何接入**：文档页 `docs/index.html` 由 `tools/build_i18n_docs.py` 从 `README.md` 自动生成，页面右上角固定语言菜单已接入 translate.js（本地副本 `docs/vendor/translate.js/translate.js`，配置本地语种 `chinese_simplified`、翻译通道 `client.edge`）；启用 GitHub Pages（仓库 `/docs` 目录）后，海外开发者可直接在浏览器右上角“🌐 语言 / Language”菜单切换外文阅读。README 更新后可运行 `python tools/build_i18n_docs.py` 重新生成该页面。仓库同时提供英文版总览 [`README.en.md`](README.en.md)。

## 最新进展（截至 2026-12-27）

- **L47：Qwen4exp QSA 长上下文 + 全模型 GPU 推理上线**（证据 `docs/evidence/l47-qsa-gpu-service-2026-12-27.log`）：
  - `src/qwen4_forward.mbt` 实现 QSA k-pool indexer（raw/pooled key cache、mean→RMSNorm→sectioned RoPE、lightning-indexer 头评分、top-2048-cell 池选择 + tail；2048-cell 预算内与 dense causal GQA 等价）；`q4full` / `ModelRunner` 解除 `pos<4` 限制。
  - `ModelRunner` 专用 GPU 后端完整接入 HTTP 服务与 workbench：`Qwen4Gpu`（qwen4exp）、`Gemma4Gpu`（Gemma4/MedGemma）、`MuseGpu`、`NanbeigeGpu`，以及 `SigmoidMoe` 下的 hy_v3 GPU 与 MiniCPM5 GPU（`GpuPtx` 策略，失败回退 host）；DSpark 双模型投机对仍以 CLI 运行。
  - 完整套件 **180/180 PASS**、L42 规则 **119 文件 / 42,346 行 / 0 违规**；CI 绿色；mooncakes 发布 `Across2005/moonkuda@0.1.6`。
- **MiniCPM5-15B-A2.5B 端侧 Q3_gud-LCO 与内置专家预测器已接入**（证据 `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log`）：
  - 从 ModelScope 拉取 `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`（Q3_gud 6.82 GB + 专家预测器 safetensors）；新增 Q3_K 单/dual/scaled_add PTX kernel、CPU oracle 与 LCO expert-major packed 布局读取（`stride=1,351,680 = 3×450,560 B`）；`q3k_test` 对拍 maxrel=0。
  - 接入文件内专家预测器（`ffn_gate_inp_pred` / `_pred_prev`）：按 `sigmoid(W_pred·ffn_norm[b-1](t) + W_prev·ffn_norm[b](t-1)) + exp_probs_b[b]` 预测下一层 top-16 并跨层预取；实测预测与真实路由重叠 **85.61%**，只影响预取，输出逐 token 不变。
  - `plane_prefetch_expert` 跳过 Tier1 已驻留切片的修复推广到 MiniCPM5、hy_v3/MoE 与 Gemma4 全部预取路径，避免每层重复读盘。
  - 本机 RTX 5060 Laptop 8GB（native debug，32 tokens，同会话）：LCO+预测器 gen **2.07 s**（15.5 tok/s）vs Q4_K_M 3.16 s（10.1 tok/s）vs Q4+DSpark 2.47 s（13.0 tok/s）；LCO 专家冷读 3.21 GB vs Q4 4.60 GB（-30.2%）。
  - LCO 已可原生运行于 `m5gpu`（以及 `m5dsparkgpu` 组合，见证据第 7 节）；标准 Q4_K_M 路径与既有输出保持逐 token 一致。
- **验收准备**：新增 `.github/workflows/ci.yml`（windows-latest：`moon check --deny-warn`、`moon build`、`tools/check_l42_rules.py`、CPU-only 单测子集、CPU sim 端到端示例）；新增 `examples/cpu_sim_smoke.ps1/.sh` 最小可运行示例；`moon.mod` 补齐 `readme`/`repository` 并将模块名对齐 mooncakes 账号 `Across2005/moonkuda`；新增 `MOONKUDA_FORCE_SIM=1` 强制 CPU 标量孪生开关。
- **L45 Tier1 / prefill / 注意力 / KV 分页优化已落地 P0–P4**（详细数据见 `docs/blueprints/L45-tier1-prefill-optimization.md` 与 `docs/evidence/l45-*.log`）：
  - Gemma4 / MedGemma 路径支持 layer-major **批处理 prefill**（chunk ≤512）、token-major **batch GEMV / 32-token 宽寄存器 GEMM**、**FlashAttention prefill**（在线 softmax + causal/SWA/GQA，无全局 scores/probs）与 **设备内 paged KV**（16-token 页、u64 页表、SWA 128 页环形回收、每层连续页缓冲）。
  - MedGemma 64-token prompt `gen_ms` 从 P2 8.06 s 降到 3.06 s，512-token 从 16.17 s 降到 7.44 s（native debug）；paged KV 与 flat 输出逐 token 一致，`kv_cap=4096` 容量 960 MiB（flat 1.72 GiB），1563/2050-token 长 prompt 验证输出与吞吐持平。
  - 回退开关：`G4_KV_PAGED=0`（flat KV）、`G4_KV_CAP=<n>`（覆盖逻辑 cap）；Muse 另支持 `MUSE_BATCH=0`（回退串行 prefill）、`MUSE_RESIDENT`/`MUSE_KV_CAP`。
- **Muse-Glimmer 1.5 30B Coder393 EfficientThink（Q4_LynnStyle 17.90 GB GGUF）GPU 首版已落地**（详见 `docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log`）：
  - 新增 `muse`/`musegpu` 路径（`src/engine/muse_ptx.mbt`、`src/engine/muse_dev.mbt`、`src/muse_gpu.mbt`）：52 层稠密文本解码器（39 SWA window=2048 + interleaved RoPE、13 full NoPE）、GQA 32/2×128、attention 输出 sigmoid gate、centered RMSNorm（pre 1e-5 / post 1e-8）、SwiGLU FFN；Q4_K/Q5_K/Q6_K/Q8_0/F32 均走现有融合 GEMV，Q6_K LM head 常驻 + 设备端三段 argmax（logit_scale 0.196116 与 tanh softcap 20 对贪心选择单调，不改变 argmax）。
  - 8 GB RTX 5060 Laptop 默认规划 16/52 层常驻 VRAM、36 层经 SliceReader 双槽预取流式（layer_span=329,366,528 B，alloc≈6.36 GB）；`MUSE_RESIDENT`/`MUSE_KV_CAP` 可覆盖。
  - 验证：`The capital of France is` → `[13796,26,589,7963]` = ` Paris. The capital`（独立 Python GGUF 参考前向首 token argmax `13796` 一致）；`2 + 2 =` → ` 4\n2 + `；12-token 连续生成连贯；`resident=0` 全 52 层流式与默认输出逐 token 一致。边界：decode 仍为单 token；prompt prefill 支持 chunk=32 批处理（`MUSE_BATCH=0` 回退串行）并复用 `attn_g4_flash`，尚无 paged KV/并发批处理；未接入 mmproj 视觉塔与 DFlash-2 草稿，CLI 输入为 token id 数组，8 GB 本机单 token forward 约 10 s。
  - **批处理 prompt prefill 已落地（chunk=32）**：复用既有 token-major batch GEMV（Q4_K/Q6_K/Q8_0/F32，内部仍按 ≤8 token 分组；Q5_K 回退单 token 循环）与 `attn_g4_flash`（causal/SWA/GQA 在线 softmax），按层共享一次权重读取；新增 `MUSE_BATCH`（默认开，`0` 回退串行）与 `MUSE STATS` 的 `prefill_chunks`。密集模型不做 MoE 专家缓存/paged KV 等重优化：13-token prompt max_new=1 与串行一致（`[20589]`），`gen_ms` 136,328→10,641（12.8×；chunk=8 为 20,391）；9-token prompt max_new=4 `[7963,323,11698,373]`（`gen_ms` 52,547→39,469）；6-token `The capital of France is` max_new=4 仍为 `[13796,26,589,7963]`（1 chunk，144 reads）；34-token 双 chunk（32+2）→ ` Tokyo.`（`prefill_chunks=2`）。证据 `docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log`。
- **全引擎代码审查与加固已完成**（证据 `docs/evidence/l45-p5-engine-audit-2026-12-24.log`）：
  - 覆盖 118 个非测试源文件与 37 个 PTX 文件（寄存器声明/使用自动审计 + 二进制头解析器、HTTP 服务/UTF-8、Tokenizer、KV/快照、WeightPlane、各模型 GPU 构建与执行路径定向审查）。
  - 已修确认缺陷：dequant_q4k 缺 `%w`、dequant_q6k 缺 `%sb`/重复声明（潜在于已关闭的 F32 中间路径，公开 API 启用时会 JIT 失败）；HTTP 请求 UTF-8 解码、代理对 UTF-8 编码与长度、JSON 控制字符转义；MKW1/MKT1/GIDX/.idx 与 GGUF 发现的越界/溢出/挂起防护（损坏 sidecar 返回错误而非 panic）；`upload_all` 与 8 个 scratch 分配器、`alloc_device_states` 的部分失败显存泄漏；`hy_layer` Tier0 同步失败释放与专家形状校验；`plane_fetch_expert` 预算/几何校验；GGUF `general.alignment` 与层索引排序；MiniCPM5/Hy GPU 前向 token/位置边界校验。
  - 残余项已全部修复（证据 `docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log`）：gemma4/minicpm5/dspark/nanbeige 大型构建器改为 wrapper + tracker，失败时释放全部设备缓冲、scratch、reader、pinned staging 与 stream；`nb_dev_generate` 起始自动 `nb_dev_reset`；WeightPlane ring 驱逐兼容混入的 legacy 条目并释放其缓冲；HTTP 按 Content-Length 循环接收（4 MiB 上限，超限 413、损坏 400）；`read_gguf_meta` 的 `head_bytes` 改为初始窗口，不足时自动倍增至文件大小（上限 512 MiB）。
- **当前验收口径**：`moon check --target native --deny-warn`、`moon build --target native`、`moon test --target native --no-parallelize`（GPU 全量 180 项）、`tools/check_l42_rules.py` **PASS（119 源文件 / 42,346 行，0 违规）**；CI 运行 CPU-only 子集（43 项）+ CPU sim 端到端示例（`examples/cpu_sim_smoke.ps1`）；本机 2026-12-27 复核 CPU-only 43/43 PASS、CPU sim 输出 `OVERALL: PASS` / `BLOCK OVERALL: PASS`。
- 下方保留此前各阶段（L42/L43/L44 与历史验证日志）的原始说明与实测记录。

## 已测试模型与架构（实测覆盖）

下列为仓库内已有真实权重或 tiny fixture 实测覆盖的模型与架构（截至 2026-12-21；权重文件不随仓库分发，索引与路径见 `docs/evidence/moonkuda/weights/` 及各证据日志）：

| 模型 / 架构 | 结构与规模 | 量化 / 权重格式 | 已验证路径与结果 |
| --- | --- | --- | --- |
| **MiniCPM5-15B-A2.5B**（`minicpm5_moe`） | 28 层：layer 0 dense + 27 层 MoE（160 专家 / top-16，expert_ffn=512，1 共享专家），GQA 32/2×128，attention gate，FullNeoX RoPE，vocab 130560 | Q4_K_M（9.12 GB GGUF，GIDX 直连按专家切片流式） | `m5full`/`m5gen`/`m5prompt`/`m5dspark`（主机）；`m5gpu`/`m5dsparkgpu`（GPU 原生，Tier0 常驻 + WeightPlane 专家流式）；`selfcheck` C1–C5 PASS。GPU 同会话 A/B（native debug，8 GB 卡）：32-token DSpark **3.36–3.38 s** vs 纯 target 4.27–4.39 s（快约 21–24%）；8-token 1.48 vs 1.81 s；12-token prompt + 4 token 1.44 vs 2.05 s；输出与 target 逐 token 一致 |
| **DSpark draft**（`dflash`） | 5 层 Qwen3 骨架（dim=2048，ff=8192，nh=32/nkv=2×128）+ `fc[10240,2048]` + `markov_w1/w2[256,130560]` + confidence head，`block_size=7`，共享 target LM head | BF16 draft GGUF 862,445,472 B（GIDX） | 与 MiniCPM5 配对做贪心投机解码（`m5dspark`/`m5dsparkgpu`，`batch=0/1`，`p_min` 前缀截断）；32-token `p_min=0.7`：11 proposals / 20 accepted / 38 target forwards；证据 `docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log` 等 |
| **Qwen4-35B-A3B**（`qwen4exp`） | 40 trunk 层 MoE（含 QSA/SSM 结构；QSA k-pool indexer 长上下文：dense 预算 + top-k 池选择 + tail） | IQ1_S 两分片共 20.5 GB（GIDX 专家切片流式） | GPU 加速前向 `q4full`，多 token 长上下文（QSA indexer）PASS（warm 约 0.30–0.47 s/token）；`selfcheck` C1–C5 PASS；服务/workbench 经 `Qwen4Gpu` 接入；`docs/evidence/l40-*` 等 |
| **Hy-MT3-30B-A3B**（`hy_v3`） | 48 层 MoE（top-8，Q4_K_M） | 19.5 GB GGUF（GIDX） | 主机 `hyfull` / GPU 分层常驻前向与自检 C1–C5 PASS；8 GB 主机 GPU decode 实测约 2.91 tok/s（344 ms/token，受 `E:` NVMe 流式供给限制） |
| **gemma4 MoE（旧 Gemma 4 26B-A4B QAT Q4_0）** | 30 层 MoE（128 专家 / top-8，expert_ffn=704，共享 FFN 2112，融合 gate/up 布局）；25 个 SWA 层（hd=256、n_kv=8、窗口 1024）+ 5 个 full 层（hd=512、n_kv=2、rope_freqs 比例 NeoX RoPE） | Q4_0/Q6_K/F32 | GGUF（GIDX 或直接 `.gguf`） | 主机 `gfull` 完整前向 PASS；GPU 原生 `g4gpu`/`gemma4gpu`（Tier0 常驻 attention/shared/router/token_embd + WeightPlane 专家流式 + 后台 reader 预取；`G4GPU MODEL: gemma4-qat-q4_0`）：4-token 贪心输出与 llama.cpp CPU oracle（`llama-completion -no-cnv --temp 0`）逐 token 一致（`The capital of France is` → ` Paris.\n<|channel>`），debug 约 270–310 ms/forward；`selfcheck` 中 C2–C5 按契约 SKIPPED；元数据与 C1–C3 覆盖。限制：需 `embedding_length_per_layer_input=0`、`attention.shared_kv_layers=0` |
| **MedGemma 2 26B-A4B**（同 Gemma 4 架构，独立权重/量化路径） | 30 层 MoE（128 专家 / top-8，expert_ffn=704，共享 FFN 2112）；25 SWA + 5 full 层；`general.name = medgemma-2-26B-A4B-it` | Q8_0/Q4_K/Q5_0/F32（16.39 GB Q4_K_M） | GGUF（直接 `.gguf`） | `G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m`；同一 GPU 路径跑通（修复 Q5_0 类型 id=6、PTX `gemv_q5_0` 22B 块 qh 未对齐读取 rc=716 及高半 5th-bit 索引；静态 2.58 GB、Tier1 实测 3.73 GB、每 token 活跃专家 862 MB）；前缀贪心 token 与 llama.cpp oracle 一致（` Paris` `.` `<turn|>`），32-token 连续生成连贯（37 forward 7.63 s，约 206 ms/forward，4.2 tok/s）。限制：需 `embedding_length_per_layer_input=0`、`attention.shared_kv_layers=0`（E4B 的 PLE / 共享 KV 尚未支持） |
| **Muse-Glimmer 1.5 30B Coder393 EfficientThink**（`muse-glimmer`） | 52 层稠密文本解码器：39 SWA（window=2048，interleaved RoPE θ=500000）+ 13 full（NoPE），GQA 32/2×128，dim=6656，ffn=19968，attention 输出 sigmoid gate，centered RMSNorm（pre 1e-5 / post 1e-8），vocab=202048；冻结 50 层视觉塔（未接入） | Q4_LynnStyle GGUF 17,896,096,224 B（Q4_K/Q5_K/Q6_K/Q8_0/F32，731 张量） | GPU `muse`/`musegpu`（层连续 span + SliceReader 预取流式；8 GB 本机默认 16/52 层常驻、alloc≈6.36 GB）：`The capital of France is` → `[13796,26,589,7963]` = ` Paris. The capital`（独立 Python GGUF 参考首 token argmax `13796` 一致）；`2 + 2 =` → ` 4\n2 + `；12-token 连续生成连贯；batch prompt prefill（chunk=32，`MUSE_BATCH=0` 回退串行）+ FlashAttention 复用：13-token prompt `gen_ms` 136.3 s→10.6 s（12.8×），9-token 52.5→39.5 s，34-token 双 chunk 输出 ` Tokyo.`；`resident=0` 全流式与默认输出一致。限制：decode 仍为单 token（无 paged KV/并发批处理），未接入 mmproj 视觉与 DFlash-2 草稿 |
| **Nanbeige4.3-3B** | Looped Transformer 22×2 层 | F32 MKW1 快照 / Q8_0 GGUF 4.43 GB | 主机 `nbfull`/`full`，GPU `nbgpu`（22/22 或 17/22 层常驻 + NVMe 预取）；主权重输出 `[13,13]`，tiny Q8_0 fixture 对拍 `[17,31]` |
| **Qwen3.8-0.8B / Qwen3.5-2B 等 dense/SSM** | 24 层（18 SSM + 6 full-attention）+ MTP；Qwen3.5-2B 真实权重 | F32 MKW1 快照（`qwen08b` 3.01 GB / `qwen2b` 7.53 GB 等） | 主机完整层、统一 Host Runner 与 `full`/`bench`；设备端算子逐位对拍与 0.8B 全部 284 张量（800,881,920 B）驻留回读 0 差异（设备层循环已接入：`moon test` P1-x 设备前向/生成，native debug 实测约 60 tok/s）；Qwen3.5-2B 真实权重前向 PASS；`selfcheck` 覆盖 |

更细的模型尺寸与每 token 活跃字节见 `docs/runtime-model-sizes.md`；完整测试计数与证据见下方「验收」与 `docs/evidence/`。

### 全模型 GPU 推理实现与上线状态（2026-12-27）

仓库已完整包含各模型 GPU 推理实现（设备端算子、KV/SSM 状态、PTX 内核与专用 runner）；具备专用 GPU runner 的模型均通过统一 `ModelRunner` 接入 HTTP 服务与 workbench，在 `GpuPtx` 策略下可直接选择相应 GPU 后端（一次绑定一个模型）。Qwen3.8-0.8B / Qwen3.5-2B 的设备层 GPU 路径由引擎测试 `P1-x` 验收，服务入口为主机 `HostDecoder`；下表如实区分：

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

| 维度 | 当前状态 |
| --- | --- |
| 控制层 | MoonBit 单包 `src/`，句柄表、算子目录、模型层、采样与调度均在 MoonBit 侧 |
| 系统桥接 | 极小 C ABI；无引擎策略下沉 |
| 后端 | Windows `nvcuda.dll` PTX JIT；CPU sim 同语义后端 |
| 权重格式 | MKW1 快照；GGUF 直连索引 GIDX v1 / v2 |
| 反量化 | F32、Q4_0、Q8_0、Q4_K、Q6_K、BF16、IQ1_S；专家切片按需读取 |
| 设备算子 | 基础 PTX 算子 + 量化融合 GEMV 核（Q4_K/Q8_0/Q5_K/Q6_K/BF16/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M，设备查表）+ qwen4exp SSM delta GPU 核 + Muse interleaved RoPE / attention gate 核；量化融合核与 CPU/ggml 对拍一致 |
| 模型覆盖 | 实测覆盖清单已前置到 `已测试模型与架构` 一节：MiniCPM5-15B-A2.5B（MoE 28 层）+ DSpark draft（GPU `m5gpu`/`m5dsparkgpu`）、Qwen4-35B-A3B（40 层 MoE）、Hy-MT3-30B-A3B（48 层 MoE）、gemma4 MoE（30 层，主机 `gfull` + GPU `g4gpu`）、Muse-Glimmer 1.5 30B（52 层稠密，GPU `muse`/`musegpu`）、Nanbeige4.3-3B（Looped Transformer 22×2）、Qwen3.8-0.8B/Qwen3.5-2B dense/SSM 与通用算子/量化融合核 |
| 验收 | `selfcheck` 五项自洽性契约（qwen4exp / hy_v3 / gemma4moe 等全 PASS，并由 ModelSpec 输出 `SC SPEC` 与节点化 C1-C4）；180 项测试（GPU 测试需 Windows + NVIDIA 驱动）；`tools/check_l42_rules.py` 防回归检查 PASS；证据日志留在 `docs/evidence/` |
| 许可 | MIT；仅参考 KUDA 设计思想，不包含其源码 |

## 开发环境、性能边界与性能充沛主机档位（2026-12-17）

### 当前开发 / 验证环境

- **平台与仓库**：Windows；工作区 `E:/A3.8`，活跃仓库 `E:/A3.8/release/moonkuda`；MoonBit 原生工具链（`moon check/test/build --target native`），日常验证使用 native debug 构建 `_build/native/debug/build/src/src.exe`，部分历史基线为 release。
- **主机硬件**：i7-14650HX（16C/24T），RAM 15.7 GB（可用约 3–8 GB），GPU 为 NVIDIA RTX 5060 Laptop 8 GB（8,518,369,280 B，空闲约 4.4–4.6 GB），通过 `nvcuda.dll` 做 PTX JIT（sm_120 兼容路径）。数据面只有内部 NVMe `E:`（1 TB；`F:` 已退出，不参与任何热路径）。
- **实测链路带宽**：VRAM D2D ≈145–149 GB/s；pinned H2D ≈15–26 GB/s；`E:` NVMe 1 线程随机切片 ≈0.7 GB/s，8–16 线程 × 256 KiB–1 MiB ≈2.4–3.0 GB/s；warm OS cache 重放约 5 GB/s。
- **已退出的原 F: 移动硬盘**：外置 USB HDD（EAGET PHDD，非 NVMe），实测顺序读 77–88 MB/s、写 54–81 MB/s，随机 4K 约 261 IOPS；比 `E:` 多线程切片慢约 30–37×。重新接入不会提速 decode，只适合作为冷 KV/会话快照/归档的容量层（评估见 `docs/blueprints/L40-next-steps-and-storage.md`），热权重与热 KV 保持在 `E:`/RAM/VRAM。
- **模型规模与资源矛盾**：hy-mt3（Hy-MT3-30B-A3B，Q4_K_M）权重 19.5 GB；qwen4exp（Qwen4-35B-A3B，IQ1_S 两分片）20.48 GB。两者都远超 8 GB VRAM 与 15.7 GB RAM，只能通过 GIDX 按张量切片/专家切片流式供给：qwen4exp token 无关 raw ≈1.7 GB + 每 token 活跃专家 ≈0.25 GB；hy-mt3 token 无关 Tier0 ≈2.33 GB + 每 token top-8 专家 ≈1.064 GB。

### 明确的性能受限

1. **不是 GPU 算力受限**：5060 Laptop 的 D2D 带宽（≈148 GB/s）远高于当前实际权重供给链路；qwen4exp 融合 GEMV 的 GPU 部分 `ms_fused≈0.45 s`，SSM 阶段已压到 127–153 ms。
2. **容量受限导致流式供给**：约 20 GB 权重无法驻留本机，只能走 `E:` NVMe 与 PCIe 切片搬运（≈2.4–3.0 GB/s NVMe、15–26 GB/s pinned H2D）。hy-mt3 纯 GPU decode 实测 2.91 tok/s（344 ms/token）主要受 `E:` 读链与 1.064 GB/token 专家流量限制；qwen4exp 冷 token 2 曾出现 `ms_wait=702 ms`。
3. **主机编排与同步受限**：qwen4exp 当前仍是 MoonBit 主机编排 + 1515 次独立 GEMV/stream sync；最新 token1 profile 中 `ms_sync≈352 ms`、`moe≈490 ms`、`hc≈194 ms`、`lm≈77 ms`，且日常为 native debug 构建，进一步放大了主机标量循环成本。
4. **功能与调度边界**：decode 仍为单流、单 token；Gemma4 / MedGemma 已在 L45 P0–P4 落地批处理 prefill、batch GEMV/32-token GEMM、FlashAttention prefill 与设备内 paged KV（`G4_KV_PAGED`），Muse 有 chunk=32 批处理 prompt prefill，MiniCPM5/DSpark 有 layer-major 批量验证（B≤8）；qwen4exp 已实现 QSA 长上下文 indexer（dense 预算 + top-k 池选择 + tail），qwen4exp / hy-mt3 仍无批量 prefill / FlashAttention / PagedAttention；但尚无 tensor-core/WMMA、CUDA Graph 与并发批处理。因此 qwen4exp 0.30–0.47 s/token（约 2.1–3.4 tok/s，L40 P1–P3 后）与 hy-mt3 2.9 tok/s 是“8 GB 主机 + 流式/分层供给 + 单流主机编排”的口径，不代表模型或 GPU 上限。

### 主机档位区分与两个 MoE 模型的带宽上界

先澄清硬件口径：**“单卡 ≥32 GB VRAM + HBM 1.5–3.0 TB/s + ≥64 GB RAM”不是单一档位，原来的组合把消费旗舰与企业级混在了一起**。32 GB 消费旗舰（RTX 5090）用的是 GDDR7 而不是 HBM；HBM 1.5–3.0 TB/s 对应 A100/H100 级数据中心卡；64 GB 系统内存对普通主流偏高，但相对显卡便宜。按当下个人/机构可获得性可分四档：

| 档位 | 代表配置（约值） | 可获得性 | 能否容纳两模型之一（约 20 GB 权重） |
| --- | --- | --- | --- |
| 普通主流消费级 | 8–16 GB VRAM（RTX 5060/5070 级）、32–64 GB RAM、显存带宽约 0.3–1.0 TB/s | 普通人常规购买 | 不能；必须流式供给（本机 RTX 5060 Laptop 8 GB 属于此档偏低） |
| 消费旗舰 / 发烧友 | RTX 4090 24 GB（≈1.0 TB/s GDDR6X）、RTX 5090 32 GB（≈1.8 TB/s GDDR7）、64 GB RAM | 预算较高的发烧友/个人开发者；非普通主流，旗舰卡价格与功耗高 | 4090 24 GB 紧装；5090 32 GB 可单模型常驻，两模型不能同时 |
| 专业工作站 / 小工作室 | RTX PRO 6000 Blackwell 96 GB（≈1.8 TB/s GDDR7）、RTX 6000 Ada 48 GB（≈0.96 TB/s）、Mac Studio 大统一内存（带宽较低） | 专业用户/小工作室；单价远高于消费卡 | 48–96 GB 宽裕，可常驻单模型并留 KV/激活余量 |
| 企业 / 数据中心（或云租） | A100 80 GB HBM2e（≈2.0 TB/s）、H100 80 GB HBM3（≈3.35 TB/s）、H200/B200 更高 | 企业采购或按小时云租；普通人自购不现实 | 80 GB+ 非常宽裕；多卡可做并发与大上下文 |

**结论**：≥64 GB RAM 属于发烧友/工作站配置；≥32 GB VRAM 可以是消费旗舰（RTX 5090 32 GB）或工作站/企业卡；**HBM 1.5–3.0 TB/s 本身属于企业/数据中心档，不是普通人日常配置**。普通人当下更常见的是 8–16 GB VRAM + 32–64 GB RAM（第一档），仍需走 `E:`/NVMe 或 PCIe 流式供给。

按“实际量化 raw 权重字节”计算两个完整权重 MoE 模型的**带宽上界（roofline，仅作为上界，不是当前引擎的吞吐预测）**：

| 模型 | 每 token 活跃权重流量（实际 raw） | 带宽 roofline 上界（假设全权重驻显存、每 token 只读一次、忽略内核/启动/主机/激活开销） | 普通主流 8–16 GB（不能全驻，当前实测） | 其它强卡当前状态 |
| --- | --- | --- | --- | --- |
| hy-mt3 30B-A3B（Q4_K_M，19.5 GB） | ≈3.4 GB/token（token 无关 ≈2.33 GB + top-8 专家 ≈1.06 GB） | 0.96 TB/s → ≈280 tok/s；1.8 TB/s → ≈530；2.0 TB/s → ≈590；3.35 TB/s → ≈985 | 现状 2.91 tok/s（344 ms/token，受 `E:` 读链限制） | 未在本仓库实测；上表 roofline 不等于当前引擎可达吞吐 |
| qwen4exp 35B-A3B（IQ1_S，20.5 GB） | ≈1.71 GB/token raw（实测 Tier0 1.464 GB 含 router/PLE/静态行切片 + 活跃专家 ≈0.25 GB）；另注：profile 的 `bytes=13.23 GB` 是 `m*k*4` 的 F32 等价逻辑计算量，不是显存/HBM 真实流量，不能用于 roofline | 0.96 TB/s → ≈565 tok/s；1.8 TB/s → ≈1060；2.0 TB/s → ≈1180；3.35 TB/s → ≈1970 | 现状 0.30–0.47 s/token（约 2.1–3.4 tok/s，Tier0 1.46 GB + 专家预取 + GPU 小算子） | 未在本仓库实测；上表 roofline 不等于当前引擎可达吞吐 |

**为什么之前的“现实单流 80–500 tok/s”不能当预测（已删除该列）**

- 之前表里的 `80–250 / 100–300 / 150–400 / 200–500 tok/s` 只是在 roofline 上乘了一个没有实测依据的比例（约 10–50%），并不是从本仓库代码或强卡实验推导出的结果，和同一行的“普通主流现状”也不是同一口径。这里改为只保留可复算的带宽上界。
- 当前 qwen4exp 在 8 GB 主机上每 token 仍有约 **725 次 stream sync / 1395 次 GEMV** 以及 MoonBit 主机编排；即使把权重搬到 H100/A100/RTX 5090 的显存，**直接搬运当前实现**也会先被主机调度、逐 GEMV 同步与 kernel 启动限制，不会自动达到上表 roofline。要达到上表量级需要完成 L41 P1–P3（MoE 全设备流水线、激活驻留、LM top-k、减少 sync）以及后续更激进的层融合/CUDA Graph，并在目标机实测。
- 当前 hy-mt3 的 2.91 tok/s 与 qwen4exp 的 0.30–0.47 s/token 都来自本机 8 GB/15.7 GB RAM + E: NVMe 实测；强卡（32 GB / HBM）上没有本仓库实测数据，因此不给出“现实单流”承诺值，待 L41 完成并实测后再回填。
- 消费旗舰/工作站 24–32 GB 档只能一次装一个模型：权重 19.5–20.5 GB 加状态、激活与 KV（qwen4exp 30 层 SSM delta 状态就 60 MiB，长上下文 KV 另计）会挤压显存；24 GB 卡（如 RTX 4090）余量很紧，可能需要限制上下文或部分卸载。64 GB RAM 可做 host 缓存，但装不下两模型全部权重。
- qwen4exp / hy-mt3 当前没有 prefill 批处理、并发调度和设备侧 PagedAttention（Gemma4 / MedGemma 已在 L45 P0–P4 具备批处理 prefill、FlashAttention 与设备内 paged KV）；上表仅描述单流 decode 的权重带宽上界，不等于服务吞吐。qwen4exp 的 QSA 长上下文 indexer/top-k 选择已实现，可利用高显存主机的更大上下文；但批量 prefill 与设备侧 PagedAttention 仍未完成。

### 更充裕环境下的推理速度预测（含 MiniCPM5 / DSpark）

以下为基于当前实测与瓶颈结构的外推预测，**不是在强卡上的实测值**；当前实测环境为 RTX 5060 Laptop 8 GB + 15.7 GB RAM + NVMe + native debug 构建。

当前 MiniCPM5 GPU 实测（同会话 A/B）：纯 target 32-token 4.27–4.39 s（约 7.3–7.5 tok/s）；DSpark 32-token 3.36–3.38 s（约 9.5 tok/s）；8-token DSpark 1.48 s；12-token prompt + 4 token 1.44 s；上下文建 build 约 1.38 s。瓶颈排名：① 专家切片仍逐 (token,expert) 做 gate/up + silu + down 三次 launch（当前约占总 verify 时间大头，属 launch 受限）；② 8 GB 显存下 Tier1 专家缓存约 4.85 GB，仍有首轮专家从磁盘/页缓存载入（32-token `misses=7635`、`evictions=0`）；③ 主机侧 router 同步、argmax D2H、debug 构建。

| 环境档位 | 相比当前的变化 | 32-token DSpark 预测（单流） | 32-token 纯 target 预测 | 说明 |
| --- | --- | ---: | ---: | --- |
| 当前 8 GB Laptop（实测） | debug，Tier1 4.85 GB，流式专家 | 3.36–3.38 s（≈9.5 tok/s） | 4.27–4.39 s（≈7.3–7.5 tok/s） | 实测；DSpark 快 21–24% |
| 16–24 GB 桌面 GPU + release | 全部专家与 draft 常驻显存，去掉 NVMe/页缓存补载；显存带宽约 2–4×（0.3–0.4→1–1.8 TB/s）；host/launch 约 1.3–1.8× | **≈1.5–3.0 s（≈11–21 tok/s）** | ≈2.0–3.8 s（≈8–16 tok/s） | 预测；DSpark 仍领先约 10–30%；实际取决于桌面卡带宽与 launch 延迟 |
| 32–48 GB 工作站 GPU + release | 在上档基础上扩大 KV/上下文与预取余量，仍为单流当前内核 | ≈0.8–1.8 s（≈18–40 tok/s，需先做多 token/多专家批处理与进一步融合，否则仍受 launch 限制） | ≈1.2–2.5 s | 预测；长上下文还需把当前按头扫描的注意力 kernel 换成 tiled/FlashAttention |
| 80 GB HBM 数据中心 / 批处理服务 | 权重带宽 2–3 TB/s + 多请求连续批处理 | 当前单流实现不给出硬预测；完成专家批处理、CUDA Graph/层融合后才有望进入数十~百 tok/s 量级 | — | MiniCPM5 活跃读取约 1.63 GB/token，2 TB/s 的纯带宽上界约 1,200 tok/s（仅 roofline 上界，不是当前引擎可达吞吐） |

口径说明：上表的预测假设当前融合 kernel 结构不变，仅换更大显存/更高带宽 GPU 与 release 构建；DSpark 的收益来自批量验证共享静态权重与专家切片（平均 B≈3），在显存充足、带宽更高时相对纯 target 的领先会保留但不会线性放大；若把逐 (token,expert) 的 MoE 计算改成多 token/多专家批处理，预计在当前预测基础上再提升 1.5–2×。所有强卡数字均需在目标机用 `m5gpu` / `m5dsparkgpu` 的 `TIMING/STATS/PHASES/PLANE` 输出实测回填。

## GPU 引擎路径现状（2026-12-27）

早期（L14）以 0.8B 全驻留显存与 13 个基础/量化融合 PTX kernel 为起点；L37–L47 已把设备端路径扩展到生产入口，并将全部专用 GPU runner 接入 `ModelRunner` 的 HTTP 服务与 workbench：

- **基础算子与量化融合内核**：9 个通用 PTX 算子 + Q4_0/Q8_0/Q5_0/Q4_K/Q5_K/Q6_K/BF16/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M 融合 GEMV（含设备查表）+ qwen4exp SSM delta / HC 小算子 + Muse interleaved RoPE / attention gate，均与 MoonBit/ggml 对拍；0.8B 284 张量共 800,881,920 B 原始量化字节全驻留显存、回读 0 差异，6 个注意力层 KV 与 18 个 recurrent 层 SSM 状态同在设备（`docs/evidence/p1-*.log`）。
- **0.8B / qwen35**：设备端注意力、SSM step、LM head 与统一层循环已接入引擎测试（`moon test` P1-x；`P1-7d GEN` 与 host anchor 逐 token 一致；native debug `P1-9b PERF` 约 60 tok/s）；`bench`/`full` CLI 仍保留主机 FP32 参考路径用于逐阶段对拍。
- **大模型 GPU 路径**：hy_v3 30B（`hy_forward_build` + `hy_generate_dev`，ModelRunner 在 `GpuPtx` 下选用；另有 `hyfull` 主机路径）、qwen4exp（融合 GEMV + 异步切片预取 + Tier0 常驻 + SSM delta 设备状态）、MiniCPM5/DSpark（批量验证、融合 Q4_K/Q6_K/BF16 GEMV、融合注意力与 reader 预取）、Gemma4/MedGemma（批处理 prefill、FlashAttention、paged KV）、Nanbeige（Q8_0 looped GPU 路径 `nbgpu`）、Muse-Glimmer 30B（52 层 GPU 路径，chunk=32 批处理 prefill）。
- 详细演进与实测见 `docs/blueprints/L14-pure-gpu-path.md`、L37–L45 蓝图与 `docs/evidence/l37-*.log`–`l45-*.log`。

## 设计原则

1. 控制层与策略归属 MoonBit。C 侧只做原子操作，不维护模型状态、路由规则或采样逻辑。
2. 大权重不落 FP32 中间快照。GIDX 记录元数据，读取张量时按块反量化；MoE 专家按单个专家切片反量化，而非整块 3D 张量。
3. 新架构不强套旧断言。契约未定义的项标记 SKIPPED，避免用 hy_v3 的张量命名误判 gemma4 的融合 gate_up 布局。
4. 开放性与许可分开判断。引擎、运行时内核与模型权重许可是三类问题，不能笼统归为开源或闭源。
5. 逐层数值一致不是前向正确性条件。llama.cpp 保留为算子级对拍基线，RoPE 施加位置与残差次序等实现细节不作为判定标准。

## 与 KUDA 的关系

本项目明确参考了 KUDA：

- 上游：EwokOS 中的 CUDA Driver API 源码级兼容层 `projects/kuda`，仓库 <https://github.com/MisaZhu/ewokos>，整体采用 Apache-2.0。
- 参考内容：`ku*` 前缀的句柄式 API 风格、控制核心与 CPU 仿真后端并置的分层思想，以及同一套上层代码在 GPU / CPU 后端上得到一致结果的验证方式。
- 未复制 KUDA 源代码；本仓库为独立实现，采用 MIT 许可。
- 差异：上游 KUDA 的 M0 范围不含 PTX JIT；MoonKUDA 在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT。
- 术语澄清：NVIDIA CUDA 本体并未开源；开源的是第三方兼容层与驱动实现。

详细取舍见 `docs/2026-12-06-moonkuda-delivery.md`。

## 引擎开放性判断

| 对象 | 性质 | 对 MoonKUDA 的含义 |
| --- | --- | --- |
| LM Studio Desktop | 闭源专有应用；CLI / SDK 另为 MIT | 可作黑盒对照，不作可审计基座 |
| Ollama | 核心 MIT，Cloud 闭源；后端复用 llama.cpp / MLX | 适合作 harness 与 API 兼容性参考 |
| llama.cpp | MIT 开源且活跃；含 MoE expert cache、FP8 KV cache | 内核级对拍基线，不是过时参考 |
| Meta Llama | 模型许可，非引擎；社区许可证非 OSI 开源 | 开放权重不等于开源，需单独合规审查 |

判断引擎是否适合作为设计模板，看三条：源码可审计性、新架构覆盖（MoE / SSM / 多模态 / 新量化）、服务语义（连续批处理、前缀缓存、投机解码、TP / EP）。LM Studio 与 Ollama 作为产品并未过时，但作为引擎设计模板已不适合直接复制；llama.cpp 并未过时，但不是生产级多租户服务。MoonKUDA 的路线是 MoonBit 原生控制层、极小 C ABI、GIDX 直连与 MoE 显式验证。详细条款与来源见 `docs/research/engine-licensing-and-obsolescence.md`。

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
| Block | pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差 |
| 运行时 | greedy / temperature / top-p 采样、EOS / max_tokens 停止、独立 PRNG、序列状态机、KV 分块账本、前缀共享与写时复制 |
| 调度 | 多请求连续批处理；请求到达顺序不影响 token；KV 耗尽显式终止并回收 |
| 权重 | MKW1 v2 / v3 快照加载与 FNV-1a 校验；GIDX v1 / v2 偏移索引；按专家切片反量化 |
| 完整层 | Qwen3.8-0.8B 24 层（18 SSM + 6 全注意力，trunk；另有 1 个 MTP 层不参与主前向）、Qwen3.5-2B 真实权重前向 |
| MoE | softmax / sigmoid 路由、top-k、偏置与权重归一化、共享专家 + 路由专家双路径；gemma4 30 层、hy_v3 48 层 |
| 服务 | 本地 GGUF 发现、catalog 持久化、loopback HTTP `/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions` |
| 工作台 | `/ui` 桌面工作台：全盘模型检索、可用性分级、三级连通性探测（meta / load / generate） |

## 目录结构

源码集中在 `src/`，根目录保留 `moon.mod`、`moonrun.sh`、README、许可与生成接口摘要 `pkg.generated.mbti` 等。

```text
src/
  api.mbt table.mbt error.mbt                 句柄表、错误码与 C ABI 封装
  kernels.mbt block.mbt                       基础算子目录与 decoder block
  runtime.mbt sequence.mbt runner.mbt         采样、序列状态机、连续批处理
  weights.mbt lazy_weights.mbt weight_store.mbt  MKW1/GIDX 权重加载与存储
  ssm.mbt stack.mbt full_forward.mbt          Gated Delta Net、完整层堆叠与文本前向
  moe.mbt gemma4.mbt hy_v3.mbt minicpm5.mbt dspark.mbt qwen4_forward.mbt  各架构主机前向
  model_spec.mbt spec_json.mbt exec_policy.mbt model_configs.mbt  ModelSpec 与执行策略
  discover.mbt catalog.mbt catalog_load.mbt workbench.mbt  模型发现、目录与工作台
  server.mbt service.mbt tokenizer.mbt tokenizer_sp.mbt    HTTP 服务与两套 tokenizer
  selfcheck.mbt selfcheck_nodes.mbt main.mbt  自洽性契约、节点化自检与 CLI
  engine/     引擎库包：GGUF/ModelSpec/架构描述、WeightPlane 分层驻留与专家流式、
              设备状态、PTX kernel（基础/量化融合/批处理/FlashAttention/paged KV）、
              各模型 GPU runner（hy_v3/gemma4/minicpm5+dspark/qwen4exp/muse/nanbeige）
  console/    独立库包：类型化 HTML 构建与 /ui 工作台页面
ffi/         原子 C ABI stub 与 MoonBit 声明
tools/       GGUF 导出、量化张量、tokenizer、GIDX、下载与批处理脚本
docs/        蓝图、调研、交付报告、论文素材与证据日志
tests/       MKW1 加载器测试夹具
examples/    最小可运行示例（CPU sim smoke .ps1/.sh）
.github/     GitHub Actions CI 工作流（windows-latest）
```

`docs/` 内的蓝图与报告保留原工作区视角的路径写法：原 `tir-moon/moonkuda/` 对应本仓库根目录，原 `docs/evidence/moonkuda/` 对应本仓库 `docs/evidence/`。

## 快速开始

需要 MoonBit 工具链；GPU 路径另需 Windows 与 NVIDIA 驱动（`nvcuda.dll`）。

```bash
# 类型检查 / 构建
moon check --target native --deny-warn
moon build --target native

# CPU-only 单测子集（无需 GPU，CI 同款）
moon test --target native --no-parallelize src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt src/tokenizer_sp.mbt src/spec_json.mbt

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

服务不预加载任何模型：启动时只读取 catalog 元数据。请求到达时按 `model` 字段查找 `snapshot_ready=true` 的条目并唤醒；不同 `model` 触发切换，未知或未就绪 id 返回 503。空闲超过 `--idle-unload` 秒后释放当前模型与权重缓存，下次请求再唤醒。`--idle-exit <秒>` 可让进程在空闲后退出（`0` 表示保持监听）。`--model` 参数仅为旧命令兼容而保留，实际模型选择权在 harness 请求。

监听地址默认 `0.0.0.0`，本机与局域网均可接入：

```text
base_url: http://127.0.0.1:8642/v1
base_url: http://10.11.105.100:8642/v1   # 示例局域网地址，按实际网卡替换
```

harness 中的多个模型条目共用同一 `base_url`，以 `model` 字段区分：

```text
qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf
qwen3-5-2b-qwen3-5-2b-q4-k-m-gguf
```

快照与 tokenizer 放在 `<root>/.moonkuda/`，文件名与 catalog 中的 `key` 对应；`snapshot_ready=false` 的模型不参与服务。`serve` 通过 `ModelRunner` 选择后端：MKW1 快照 HostDecoder 返回 `engine_scope=full-stack`，GIDX HostDecoder 返回 `gidx-host-decoder`，SigmoidMoe（hy_v3 宿主/GPU、MiniCPM5 宿主，策略为 `GpuPtx` 时启用 MiniCPM5 GPU 路径）返回 `gidx-multi-token`，专用 GPU 后端 `Qwen4Gpu` / `Gemma4Gpu` / `MuseGpu` / `NanbeigeGpu` 分别返回 `gidx-qwen4-gpu` / `gidx-gemma4-gpu` / `gidx-muse-gpu` / `gidx-nanbeige-gpu`；未支持后端返回空 token 并标记 `forward-pending`/`runner-error`。DSpark 双模型投机解码仍以 CLI `m5dspark`/`m5dsparkgpu` 为准（服务目录一次绑定一个模型）。`/v1/chat/completions` 的 `engine_scope` 字段目前固定为历史值 `single-full-attention-layer`，不代表实际前向后端。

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

控制台是 MoonBit 库包 `src/console/`，由 `moon check`、`moon test` 与 `moon build` 一并校验和构建；页面由类型化 HTML 构建器生成，不依赖外部静态资源。浏览器打开 `http://127.0.0.1:8642/ui`：显示服务健康、backend、活动模型与 base_url。模型列表默认不加载，点击"检索模型"后才向 `/v1/models` 请求并展示；每个 ready 模型可点击"测试"触发一次真实唤醒，返回 token、耗时与完整响应。仅服务状态每 5 秒刷新，模型列表不会被后台自动刷新。

HTTP 层已补齐 CORS 响应头与 OPTIONS 预检，并同时接受 `/v1/...` 与无前缀的 `/models`、`/completions`、`/chat/completions`，便于 harness 按不同 base_url 约定接入。


## 桌面工作台

控制台 `/ui` 现在是引擎自带的桌面工作台，分三块：

1. **全盘检索**：点“检索全盘模型”才启动后台扫描（页面初始化不扫描）。扫描覆盖所有固定盘与可移动盘，递归限深、单盘限时，扫描在服务循环的间隙推进，`/health` 始终毫秒级响应。
2. **模型清单**：路径、大小、架构、量化、分片数与可用性徽标。分片文件（`-00001-of-00002`）聚合为一个逻辑模型并显示分片数与合计大小。
3. **连通性测试**：每个模型三级可点 —— `meta`（GGUF 头可解析）、`load`（GIDX 或 MKW1 快照可加载）、`generate`（真生成 token）。结果显示每级结论与耗时。

对应 HTTP 接口（均带 CORS，OPTIONS 预检返回 200）：

| 端点 | 方法 | 作用 |
| --- | --- | --- |
| `/api/workbench/models` | GET | 全盘模型清单（无扫描结果时读缓存） |
| `/api/workbench/scan?roots=<a;b>&depth=<n>&timeout_ms=<ms>` | POST | 启动后台扫描，返回 scan id |
| `/api/workbench/scan/<id>` | GET | 扫描进度：已扫目录数、已发现文件数、状态 |
| `/api/workbench/connect` | POST | 三级连通性探测，body `{"path":"...","level":"meta\|load\|generate"}` |

可用性分级：`ready` 可生成、`meta-only` 仅元数据、`forward-pending` 元数据可用但该架构/量化尚无前向实现、`unreadable` 头部不可读。

离线扫描（不启服务）：

```bash
./_build/native/debug/build/src/src.exe wbscan --roots "E:/model;E:/A3.8/release/moonkuda/models/moe" --depth 6 --timeout 60000 --cache E:/model/_snapshots/workbench-index.json
```

把 MoE 模型并入服务清单：

```bash
./_build/native/debug/build/src/src.exe discover \
  --roots "E:/model/_snapshots;E:/A3.8/release/moonkuda/models/moe" \
  --gidx-dir E:/A3.8/release/moonkuda/docs/evidence/moonkuda/weights \
  --out E:/model/_snapshots/catalog.json
```

目录里的 GIDX 索引通过索引内记录的 GGUF 路径与 catalog 条目关联（路径分隔符会归一化），因此 `hy-mt3.gidx` 与 `qwen4-exp.gidx` 会自动挂到对应模型上，`/v1/models` 的 `gidx_ready` 字段即为真。


## 质量状态与度量

服务的生成路径已接到**真实完整层**（HostDecoder 的 `engine_scope=full-stack`；GIDX HostDecoder 为 `gidx-host-decoder`；SigmoidMoe 为 `gidx-multi-token`）：真实权重、真实词表 LM head、增量 KV，不再是早期 16 词表代理头。响应携带 `metrics`：`ttft_ms`、`tpot_ms`、`tokens_per_s`、`bytes_per_token`。

```bash
# 单模型生成度量（引擎侧）
./_build/native/debug/build/src/src.exe bench docs/evidence/moonkuda/weights/qwen08b-full.bin --tokens 8 --rounds 1
# 全量分层验收：53 个模型 L1 元数据 + 可加载模型 L2/L3 + nvidia-smi 采样
pwsh tools/bench_models.ps1
```

以下为历史 CLI 主机 FP32 路径（`bench`/`full`；与设备层循环入口不同）的本机基线（RTX 5060 Laptop 8GB，release 构建、3 轮中位数、权重预热后）：

| 项 | 实测值 |
| --- | --- |
| 0.8B 吞吐（release / debug） | 0.319 / 0.145 tok/s |
| hy-mt3 30B 单 token 全前向（release） | 25.1 s（层 17.3 s + LM head 7.3 s），top-10 与 debug 逐位一致 |
| 历史 GPU 档 vs 强制 CPU 档（0.8B CLI host 路径，交替 3 轮） | 0.31220 vs 0.31220 tok/s，四位小数相同 |
| 设备内拷贝带宽 | 147.4 GB/s（128 MiB）/ 137.9 GB/s（512 MiB） |
| PCIe pinned H2D | 26.4 GB/s |

设备层循环已在引擎测试中接入（native debug `P1-9b PERF` 当前约 60 tok/s；`P1-7d GEN` 与 host anchor 逐 token 一致），0.8B 284 张量 800,881,920 B 全驻留回读 0 差异。历史 12-12 审计中 GPU 档与强制 CPU 档同速只反映当时 CLI host 路径，不代表当前设备路径；12-08 的 0.205 tok/s 读数经 worktree A/B 证明为机器状态差异而非代码回退。

**C5 状态（2026-12-09）**：回复可读性已恢复。`The capital of France is` 现在贪心输出 ` Paris, and the`；`Japan` / `Germany` / `2 + 2 =` 分别得到 ` Tokyo` / ` Berlin.` / ` 4`，同一提示两次运行逐位一致。根因是两处前向语义错误：SSM 卷积窗口的 kernel tap 顺序反向（`src/ssm.mbt`），以及 `post_attention_norm` 的输入漏掉 attention 残差（`src/stack.mbt`、`src/ssm.mbt`）。修复与前后证据见 `docs/evidence/c5-root-cause-2026-12-09.log`。

### 早期主机前向修复记录（八处）

1. `moonku_emb_token` 与 `moonku_emb_dot` 的权重布局：GGUF 的 `[dim, vocab]` 是 dim 最快维，原实现按 vocab-major 读取，嵌入与 LM head 全部取错元素。
2. `stack.mbt` / `ssm.mbt` 的 gemv：原为 `w[o + i*out_dim]`（转置），应为 GGML 的 `w[i + o*in_dim]`。
3. `ssm.mbt` 的 conv1d 窗口顺序：ggml 的窗口是 [最旧..最新]，核索引与窗口索引一一对应。
4. `ssm.mbt` 的 SSM 张量名：Qwen3.8 用融合式 `attn_qkv_gate`/`ssm_beta_alpha`，Qwen3.5 用拆分式，两种都要支持。
5. `stack.mbt` 此前所有注意力层共用一个 KV 缓冲，现改为每层独立。
6. `stack.mbt` 此前完全没有 RoPE，现按 `qwen35.rope` 元数据补齐（n_rot=64，base=1e7）。
7. `stack.mbt` 的 Q+gate 解包：融合 Q 投影按 head 交错排布，原实现当成两段。
8. `tokenizer.mbt` 词表按 UTF-8 正确解码，并实现 GPT-2 字节↔Unicode 双向映射（此前空格被整体丢弃、中文变乱码）。

## 如何使用与验证实际能力（2026-12-17）

### 0. 当前测试方式与边界（无独立安装包 / 无本地路由）

MoonKUDA 目前是 **MoonBit 源码 + 原生 CLI/测试工程**：尚未打包为独立安装包/发行版二进制分发，也不提供本地模型自动路由或通用 model-picker；专用 GPU 路径（MiniCPM5 `m5gpu`、qwen4exp `q4full`、gemma4/MedGemma `g4gpu`、Muse `muse`、Nanbeige `nbgpu`）已通过 `ModelRunner` 接入 HTTP 服务与 workbench（服务目录一次绑定一个模型）；DSpark 双模型投机路径（`m5dspark`/`m5dsparkgpu`）仍需成对指定 target/draft，以 CLI 为准。仓库里的 `serve --catalog` 是基于 `ModelRunner` 的 loopback HTTP 服务，不等于通用本地路由或通用 model-picker。

因此当前测试仍由开发者或 agent 在工作区终端直接调用命令完成：agent 负责确认模型/索引路径存在、选择具体 CLI 与参数、运行 `moon check/build/test` 或模型 smoke，并解析输出中的 `TOKENS`、`TIMING`、`STATS`、`PHASES`、`PLANE` 与 PASS/SKIP 标记做逐 token 对拍。仓库**没有** `moonkuda test --model ...` 这类自动发现/路由测试入口，也没有可直接交给外部 harness 的统一运行接口；纯逻辑/算子测试不需要真实大模型权重，但完整模型 CLI smoke 需要本地自备 GGUF/MKW1 权重（权重不入库，GIDX 内记录的是本机绝对路径）。

```bash
# 无权重回归（CPU-only 子集无需 GPU；GPU 全量 180 项；F: 盘不存在的 3 项块测试会 SKIP）
moon check --target native --deny-warn
moon build --target native
python tools/check_l42_rules.py
moon test --target native --no-parallelize src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt src/tokenizer_sp.mbt src/spec_json.mbt
moon test --target native --no-parallelize  # 需要 GPU 的全量回归（Windows + NVIDIA）

# 最小 GPU/模型自检示例（需本机已准备对应权重与 GIDX）
./_build/native/debug/build/src/src.exe m5gpu \
  docs/evidence/moonkuda/weights/minicpm5-moe.gidx 608,4894,304,6918,357 32
# 期望输出 TOKENS 与下方 DSpark 相同，TIMING/PLANE 给出 build/gen 与专家缓存统计
./_build/native/debug/build/src/src.exe m5dsparkgpu \
  docs/evidence/moonkuda/weights/minicpm5-moe.gidx \
  docs/evidence/moonkuda/weights/minicpm5-dspark.gidx \
  608,4894,304,6918,357 32 0.7 1
# 32 token 期望 greedy 输出：
# [8181,350,220,608,4894,304,5505,357,23594,350,220,608,4894,304,16699,357,
#  79821,61041,350,220,608,4894,304,12140,357,87738,350,220,608,4894,304,7728]
# 参数：[max_new_tokens=8] [p_min=0.7] [batch=1]；batch=0 为顺序 early-stop；max_new<=8 自动走免 draft 短生成路径
```

### 1. 快速自检（不依赖具体大模型权重）

```bash
moon check --target native --deny-warn
moon build --target native
pwsh examples/cpu_sim_smoke.ps1    # 无 GPU/权重最小示例（OVERALL: PASS / BLOCK OVERALL: PASS）
moon test --target native --no-parallelize src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt src/tokenizer_sp.mbt src/spec_json.mbt  # CPU-only 45 项
moon test --target native --no-parallelize  # 180 项；包含 GPU 算子、qwen35 0.8B 设备路径、qwen4 配置/router、Nanbeige tiny F32/Q8_0 fixture 与 GPU 层常驻/预取、MiniCPM5 ModelSpec sidecar/ids 解析、DSpark draft GIDX 元数据、统一 tokenizer 分派、L42 ModelSpec/specdump、统一 Host Runner、ExecPolicy/ExecutionPlan、SpecCapability/workbench 缺失节点、L42 防回归、L43 sidecar、ModelRunner（含 hy_v3 设备后端）与节点化自检测试
```

`moon test` 默认并行执行测试可执行文件（需要 GPU 的测试在 RTX 5060 8 GB 上已可通过；
引擎 GPU 测试本身会占用较大显存，运行其他 GPU 程序时可用 `moon test --target native --no-parallelize` 或 `-j 1`）。

### 2. 用现有权重复现 MoE 模型能力

仓库跟踪的权重索引在 `docs/evidence/moonkuda/weights/`（`.gidx` 与少量 `.idx`）；
真实 `.gguf` 权重与 MKW1 `.bin` 快照不随仓库分发（被 `.gitignore` 忽略），需按索引中记录的
本地 GGUF 路径自行准备。当前工作区已有可用的 `qwen4-exp.gidx`、`hy-mt3.gidx`、
`gemma4moe.gidx` 与 `qwen08b-full.bin` / `qwen2b-full.bin` 本地文件。

```bash
# 先确认索引与本地 GGUF 元数据匹配
./_build/native/debug/build/src/src.exe ginfo docs/evidence/moonkuda/weights/qwen4-exp.gidx
./_build/native/debug/build/src/src.exe ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx

# qwen4exp（MoE，40 trunk 层，QSA 长上下文 indexer）：完整前向 + 阶段/prof 输出
./_build/native/debug/build/src/src.exe q4full docs/evidence/moonkuda/weights/qwen4-exp.gidx 1
# 期望：Q4 FULL: PASS；token1 rms≈1.8035543–1.8035545
#       top10=[1, 220, 13, 63, 332, 487, 83, 294, 2, 510]
./_build/native/debug/build/src/src.exe q4full docs/evidence/moonkuda/weights/qwen4-exp.gidx 2
# 期望：token2 rms≈1.855236–1.8552363
#       top10=[12, 198, 6, 2, 11668, 504, 19, 24, 41982, 46701]
# 当前本机 warm 约 0.30–0.47 s/token（冷专家读盘 ms_wait 波动时 0.5–0.7 s）

# 自洽性契约 C1–C5（qwen4exp / hy-mt3）
./_build/native/debug/build/src/src.exe selfcheck docs/evidence/moonkuda/weights/qwen4-exp.gidx
./_build/native/debug/build/src/src.exe selfcheck docs/evidence/moonkuda/weights/hy-mt3.gidx
# 期望：SELF-CONTRACT: PASS / SELFCHECK: PASS

# hy_v3（Hy-MT3-30B-A3B，48 层 MoE）：单 token 完整前向
./_build/native/debug/build/src/src.exe hyfull docs/evidence/moonkuda/weights/hy-mt3.gidx 1

# gemma4（MoE，30 层）：完整前向（C2–C5 在自洽性契约中标记 SKIPPED）
./_build/native/debug/build/src/src.exe gfull docs/evidence/moonkuda/weights/gemma4moe.gidx 1

# gemma4 GPU 原生前向（Tier0 常驻 + WeightPlane 专家流式；prompt token ids 含 BOS=2）
./_build/native/debug/build/src/src.exe g4gpu \
  docs/evidence/moonkuda/weights/gemma4moe.gidx 2,818,5279,529,7001,563 4
# 期望：G4GPU: PASS；MODEL=gemma4-qat-q4_0 (token_embd=Q6_K, shared_ffn=Q4_0, expert_gate_up=Q4_0, expert_down=Q4_0)
#       TOKENS=[9079,236761,107,100]（" Paris.\n<|channel>"）
#       build≈1.2–1.6 s，gen≈2.4–2.7 s（6-token prompt + 4 输出；debug 约 270–310 ms/forward）

# MedGemma 2 26B-A4B Q4_K_M（同架构，Q8_0/Q4_K/Q5_0 混合）：可直接传 .gguf
./_build/native/debug/build/src/src.exe g4gpu \
  E:/A3.8/model_downloads/medgemma-2-26B-A4B-it-Q4_K_M.gguf \
  2,818,5279,529,7001,563 8
# 期望：G4GPU: PASS；MODEL=medgemma-2-26b-a4b-q4_k_m (token_embd=Q8_0, shared_ffn=Q8_0, expert_gate_up=Q4_K, expert_down=Q5_0)
#       TOKENS=[9079,236761,106,107,818,5279,529,9405]（" Paris.<turn|>\nThe capital"；前 3 token 与 llama.cpp oracle 一致）
#       静态 2.58 GB，Tier1≈3.73 GB，debug 约 206–278 ms/forward

# MiniCPM5-15B-A2.5B（minicpm5_moe，28 层，160/16 MoE + gated attention）
# 权重：models/candidates/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf（9.12 GB）
python tools/export_minicpm5_gidx.py \
  --gguf models/candidates/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
python tools/export_gguf_weights.py \
  --gidx-from=models/candidates/MiniCPM5-15B-A2.5B-DSpark/MiniCPM5-15B-A2.5B-DSpark.gguf \
  --gidx-out=docs/evidence/moonkuda/weights/minicpm5-dspark.gidx
./_build/native/debug/build/src/src.exe m5full docs/evidence/moonkuda/weights/minicpm5-moe.gidx 1
./_build/native/debug/build/src/src.exe selfcheck docs/evidence/moonkuda/weights/minicpm5-moe.gidx
# GPU target 前向（Tier0 常驻 + WeightPlane 专家流式）
./_build/native/debug/build/src/src.exe m5gpu \
  docs/evidence/moonkuda/weights/minicpm5-moe.gidx 608,4894,304,6918,357 4
# 期望：M5GPU: PASS；tokens=[8181,350,220,608]（build≈0.9–1.5 s，gen≈2.9–5.6 s，随机器热态波动）

# DSpark 原生贪心投机解码（target hidden [1,7,13,19,25] + 5 层 draft + Markov/Confidence head）
# 主机 GIDX 流式路径
./_build/native/debug/build/src/src.exe m5dspark \
  docs/evidence/moonkuda/weights/minicpm5-moe.gidx \
  docs/evidence/moonkuda/weights/minicpm5-dspark.gidx 608,4894,304,6918,357 4
# 期望：M5DSPARK: PASS；tokens=[8181,350,220,608] 与无 draft 的 m5prompt 一致
# GPU 原生路径（target + draft 均在设备；默认 batch=1 + p_min=0.7）
./_build/native/debug/build/src/src.exe m5dsparkgpu \
  docs/evidence/moonkuda/weights/minicpm5-moe.gidx \
  docs/evidence/moonkuda/weights/minicpm5-dspark.gidx 608,4894,304,6918,357 32
# 期望：M5DSPARKGPU: PASS；32-token 与 m5gpu 32-token 逐 token 一致
#       proposals=11 accepted_draft=20 target_forwards=38（gen≈7.7 s）
# 纯 target m5gpu 32-token 约 8.8–9.1 s；batched DSpark 快约 14%
# 可选参数 [p_min] [batch]：batch=0 用顺序 early-stop，p_min 控制置信度截断
# 主机流式 debug 约 13–14 s/token（target），8-token DSpark 471 s；GPU 路径快约 50 倍

# MiniCPM5-15B-A2.5B 端侧 Q3_gud-LCO（ModelScope OpenBMB/...-Q3_gud-LCO-GGUF，6.82 GB）
# 含 Q3_K expert-major packed 专家、内置专家预测器；本地目录 models/candidates/MiniCPM5-15B-A2.5B-Q3_gud-LCO/
python tools/export_minicpm5_gidx.py \
  --gguf models/candidates/MiniCPM5-15B-A2.5B-Q3_gud-LCO/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf \
  --gidx docs/evidence/moonkuda/weights/minicpm5-moe-q3gud-lco.gidx
./_build/native/debug/build/src/src.exe m5gpu \
  docs/evidence/moonkuda/weights/minicpm5-moe-q3gud-lco.gidx 608,4894,304,6918,357 32
# 期望：M5GPU: PASS；32-token 文本 ' Paris.\nThe capital of Germany is Berlin...'；
# 本机 RTX 5060 Laptop 8GB debug：build≈0.77 s，gen≈2.07 s（预测器开启，15.5 tok/s）
```

qwen4exp 可用环境开关做 A/B 与回退：
`MOONKUDA_Q4_PREFETCH=0`（关闭切片预取）、`MOONKUDA_Q4_TIER0=0`（关闭 1.46 GB 权重常驻）、
`MOONKUDA_Q4_BATCH=0`（关闭 MoE/shared 批处理）、`MOONKUDA_Q4_DELTA_GPU=0`（关闭 SSM delta GPU 状态）、
`MOONKUDA_Q4_AUX=0`（关闭 HC/SSM 小 kernel 回退 host 循环）。

### 3. 非 MoE 模型是否支持与如何测试

**支持**。当前非 MoE 前向覆盖 **Qwen3.8-0.8B** 与 **Qwen3.5-2B**（`qwen35` 架构：全注意力 +
Gated Delta Net SSM 完整层，使用 MKW1 快照 `.bin` + 同目录 `.idx`），且引擎测试覆盖 0.8B
全驻显存纯 GPU 路径（`moon test --target native` 内 P1-x 测试，native debug `P1-9b PERF` 约 60 tok/s）。
另已接入 **Nanbeige4.3-3B**（`nanbeige` Looped Transformer：22 物理层 ×2 圈、hidden 3072、
48/8 heads、head_dim 128、full-head RoPE theta=1.2e8、SwiGLU、独立 lm_head；MKW1 v2 F32
快照 16.68 GB，主机 F32 流式前向），使用 `nbfull` 或 `full`（按 ModelSpec.arch_id 自动识别，
优先读取转换器产出的 `<snapshot>.spec.json` 边车、缺省回退 legacy resolver；文本 prompt 需
`tokenizer.mkt1`，可由 `tools/export_hf_tokenizer.py` 生成；
该 tokenizer 为 SentencePiece 风格（Metaspace/byte fallback/add_bos），文本入口使用
`src/tokenizer_sp.mbt` 的 `encode_sp`/`decode_sp`，token id 与 HF `add_special_tokens=true` 对齐）。

非 MoE CLI 验证命令：

```bash
# 0.8B 完整层生成度量（需要 qwen08b-full.bin 与 .idx；可用 --rounds 多次）
./_build/native/debug/build/src/src.exe bench docs/evidence/moonkuda/weights/qwen08b-full.bin --tokens 8 --rounds 1
# 2B 快照同理
./_build/native/debug/build/src/src.exe bench docs/evidence/moonkuda/weights/qwen2b-full.bin --tokens 8 --rounds 1
# 文本完整前向（第三个参数为 tokenizer.mkt1 路径，可用 tools/export_tokenizer.py 生成）
./_build/native/debug/build/src/src.exe full docs/evidence/moonkuda/weights/qwen08b-full.bin \
  "The capital of France is" <tokenizer.mkt1>
# Nanbeige4.3-3B：先导出 MKW1 F32 快照与 tokenizer.mkt1（权重被 gitignore，需本地下载）
python tools/export_nanbeige_snapshot.py models/candidates/Nanbeige4.3-3B \
  models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin
python tools/export_hf_tokenizer.py models/candidates/Nanbeige4.3-3B \
  models/candidates/Nanbeige4.3-3B/tokenizer.mkt1
./_build/native/debug/build/src/src.exe nbfull \
  models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin 1 2
./_build/native/debug/build/src/src.exe full \
  models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin "The capital of France is Paris." \
  models/candidates/Nanbeige4.3-3B/tokenizer.mkt1
```

注意：MKW1 快照的 CLI `bench`/`full` 当前仍走主机 FP32 编排（0.8B release 约 0.319 tok/s、
debug 约 0.145 tok/s），与引擎测试中的纯 GPU 设备层循环（native debug 约 60 tok/s）不是同一条入口；
不要用 CLI host 吞吐误解设备算子能力。

### 4. 模型适用范围与“允许用别的模型吗”

- **代码许可**：仓库代码为 MIT，不含模型白名单或锁定；**你可以用本引擎加载自己合法拥有/许可允许的权重**。
  模型权重本身不随仓库分发，其许可（Apache-2.0/MIT/自定义等）独立于代码 MIT，请遵守上游模型卡与权重许可。
- **支持架构**（当前实现并验证过的完整前向）：
  - `qwen4exp`（Qwen4-35B-A3B，MoE，`q4full` / `selfcheck`）
  - `hy_v3`（Hy-MT3-30B-A3B，MoE，`hyfull` / `selfcheck`）
  - `qwen35`（Qwen3.8-0.8B / Qwen3.5-2B，非 MoE，`bench` / `full`；引擎测试）
  - `gemma4`（Gemma4 26B A4B MoE，`gfull` 主机 + `g4gpu`/`gemma4gpu` GPU 原生，部分契约 SKIPPED；E4B 的 PLE / 共享 KV 尚未支持）
  - `nanbeige`（Nanbeige4.3-3B，Looped Transformer 22 物理层 ×2 圈，非 MoE；`nbfull` / `full` 主机 F32/Q8_0 与 `nbgpu` Q8_0 GPU looped 前向；tiny fixture 单测 + 真实权重冒烟）
  - `minicpm5_moe`（MiniCPM5-15B-A2.5B，28 层，160/16 MoE + gated attention；`m5full` / `m5gen` / `m5prompt` / `selfcheck` 主机 Q4_K_M GIDX 流式前向；`m5gpu` GPU 原生前向：Tier0 常驻 + WeightPlane 专家流式）；配对 `dflash` DSpark draft 由 `m5dspark`（主机）与 `m5dsparkgpu`（GPU 原生）贪心投机解码（目标层 hidden 提取 + 5 层 Qwen3 draft + 7-token 块 + Markov/Confidence head）
- **不支持任意 GGUF 通用推理**：没有实现 Llama / Mistral / 通用 Qwen2 dense / DeepSeek 等架构的
  tensor 映射与完整前向；`ginfo` 只能读元数据，workbench 会把这类模型标为 `forward-pending`，
  `selfcheck` 的 C5 不会对其给出通过结论。要支持新架构必须新增 arch 解析、tensor 名称映射、前向实现与测试，
  不能仅把文件名改掉就运行。
- **支持量化类型**：F32/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/BF16/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M；
  其他 ggml 类型（如 F16/IQ4_NL 等）在缺 kernel/反量化路径时会显式失败或回退，并非任意量化 GGUF 可直接跑。
- **同架构的新 checkpoint**：理论上可复用对应架构路径，但需要与本地 GGUF 路径/元数据匹配的 GIDX/MKW1 索引
  （当前仓库未附带通用“任意 GGUF→GIDX”导出 CLI，且 fused 权重路径对张量名/维度/类型有断言）；
  更换量化/分片后请先 `ginfo`、`selfcheck` 并核对 top10/RMS 基线，未验证模型不支持服务化声称。

### 5. 服务与工作台边界

- HTTP 服务通过 `ModelRunner` 生成：MKW1 快照 HostDecoder 的 `/v1/completions` 响应 `engine_scope=full-stack`，GIDX HostDecoder 为 `gidx-host-decoder`，SigmoidMoe（hy_v3 宿主/GPU、MiniCPM5 宿主；`GpuPtx` 时 MiniCPM5 走 GPU target）为 `gidx-multi-token`，专用 GPU 后端 `Qwen4Gpu`/`Gemma4Gpu`/`MuseGpu`/`NanbeigeGpu` 分别为 `gidx-qwen4-gpu`/`gidx-gemma4-gpu`/`gidx-muse-gpu`/`gidx-nanbeige-gpu`；未支持后端返回空 token 并标记 `forward-pending`/`runner-error`。`/v1/chat/completions` 的 `engine_scope` 字段目前固定为历史值 `single-full-attention-layer`，不代表实际后端。
- qwen4exp 已实现 QSA 长上下文 indexer（k-pool pooled keys、lightning-indexer top-k 池选择与 tail 拼接；dense 预算内与 dense causal GQA 等价），并通过 `Qwen4Gpu` 接入服务/workbench；批量 prefill、FlashAttention、设备侧 PagedAttention 与其余 host 侧编排优化未包含在本版本。
- Nanbeige4.3-3B 有两条路径：`nbfull`/`full` 主机 F32/Q8_0 流式前向（单 token 约 27 GB F32 权重读取，正确性冒烟口径）与 `nbgpu` Q8_0 GPU looped 前向（层常驻 + 流式层 NVMe 预取）；`GpuPtx` 策略下 `ModelRunner` 已选择 `NanbeigeGpu` 并接入 HTTP 服务/workbench（CPU host 策略仍走 HostDecoder）。
- MiniCPM5-15B-A2.5B 提供主机 GIDX 流式（`m5full`/`m5gen`/`m5prompt`/`m5dspark`，本机 debug 目标约 13–14 s/token）与 GPU 原生路径（`m5gpu`/`m5dsparkgpu`：target Tier0 常驻 + WeightPlane 专家流式，draft 与上下文 KV/Markov 链在设备执行）。`m5dsparkgpu` 在 layer-major 批量验证（B 个验证位置共享静态权重与并集专家切片，B≤8）+ 批量 prompt prefill 之上，加入融合多头因果 GQA+门控 kernel、融合 SiLU/scale-add、批量 Q4_K/Q6_K/BF16 GEMV（权重跨 token 复用）、融合专家 gate/up（`gemv_q4k_dual`）与 down+scale+accumulate（`gemv_q6k_scaled_add`）、draft 块批量投影与融合非因果注意力、置信度前缀早停，默认 `p_min=0.7, batch=1`；`max_new<=8` 短生成走批量 prompt prefill + 纯 target 贪心快路径（跳过 draft）。显存侧将 draft 的 `markov_w1`（66.8 MB）移出常驻（每槽位只从 host 反量化并上传 512 B 行），expert Tier1 预算改为保留 768 MiB 后上限 5.2 GB，后台 reader 扩为 256 槽 × 4 worker（单一 pinned 分配），同层专家并集可整层预取且 32-token 生成中 evictions=0；构建期 staging 缩为 224/72 MiB 并先释放再挂 reader。同会话 A/B（native debug）：32-token DSpark 3.36–3.38 s vs 纯 target 4.27–4.39 s（快约 21–24%，输出逐 token 一致）；12-token prompt+4 token 1.44 s vs 2.05 s（快约 30%）；8-token 1.48 s vs 1.81 s（快约 18%）。GPU 原生路径（`m5gpu`）已通过 `ModelRunner` 的 SigmoidMoe 后端在 `GpuPtx` 策略下接入服务/workbench，host 策略可回退宿主前向；DSpark 双模型投机对（`m5dspark`/`m5dsparkgpu`）仍以 CLI 为准；DSpark 仅贪心验证，无概率拒绝采样/置信度调度器，且 `sample_from_anchor=false` 格式未处理。

## CLI 验收入口

下表中的 `moonkuda` 指 `./_build/native/debug/build/src/src.exe` 或 `./moonrun.sh`。

| 子命令 | 作用 |
| --- | --- |
| `runmodel <snapshot.bin> [token_id] [steps]` | L42 Phase 2 统一 Host Runner 前向（ModelSpec 调度：Uniform/Hybrid/Looped） |
| `runnercheck <snapshot.bin> [token_id]` | 统一 Host Runner vs 旧路径双跑对拍（nanbeige / qwen35） |
| `specdump <snapshot.bin\|model.gidx> [--json]` | L42 Phase 0 只读 ModelSpec schema v1 dump（树路径/能力校验/JSON，不改前向） |
| `specwrite <snapshot.bin\|model.gidx> [out.spec.json]` | L43 Phase 0 写出 schema v1 `.spec.json` 边车（默认 `<path>.spec.json`） |
| `ginfo <gidx>` | 解析 GIDX v1 / v2 的架构元数据与 MoE 扩展字段 |
| `dvec` | 反量化向量与 Python 参考实现对拍 |
| `hyv3 <gidx>` | hy_v3 sigmoid 路由与专家 FFN probe |
| `gfull <gidx> <token>` | gemma4 30 层主机完整前向 |
| `g4gpu <target.gidx|model.gguf> <id1,id2,...> [max_new_tokens]`（别名 `gemma4gpu`） | gemma4 GPU 原生前向/贪心生成（Tier0 常驻 + WeightPlane 专家流式；prompt token ids 需含 BOS=2）；`G4GPU MODEL:` 行区分旧 Gemma 4 QAT Q4_0 与 MedGemma 2 26B-A4B Q4_K_M |
| `hyfull <gidx> <token>` | hy_v3 48 层完整前向 |
| `q4full <gidx> <token>` | qwen4exp 40 trunk 层 GPU 加速完整前向（融合 GEMV/预取/SSM delta/Tier0；支持 QSA k-pool indexer 长上下文） |
| `layerdump <gidx> <token>` | hy_v3 分层 hidden/RMS 诊断输出 |
| `selfcheck <gidx>` | 一次运行 C1-C5 自洽性契约 |
| `discover --roots <a;b> --gidx-dir <dir> --out <file>` | 扫描多个根目录的 GGUF，关联 GIDX 索引，写出 catalog |
| `serve --catalog <path> --host <addr> --port <n> --idle-unload <sec>` | 零预加载 HTTP 服务；按请求唤醒模型，空闲释放 |
| `full <snapshot> <prompt> <tokenizer>` | MKW1 全量快照完整层前向（`full <snapshot>` 在 model_key 为 `nanbeige*` 时自动路由到 Nanbeige 前向） |
| `nbfull <snapshot.bin|model.gidx> [token_id] [steps]` | Nanbeige Looped Transformer 主机完整前向（MKW1 F32 或 Q8_0 GIDX；默认 token 1 / 2 步） |
| `nbgpu <model.gidx> [token_id] [steps] [resident_layers]` | Nanbeige Q8_0 GIDX GPU looped 前向（层常驻 + 流式层 NVMe 预取；`resident_layers` 省略/-1 为按空闲 VRAM 自动规划，`17` 可强制 17/22 常驻） |
| `m5full <model.gidx> [token_id]` | MiniCPM5-15B-A2.5B MoE 28 层主机完整前向（gated attention + 160/16 MoE） |
| `m5gen <model.gidx> [token_id] [steps]` | MiniCPM5-15B-A2.5B 主机贪心生成（单 token prompt） |
| `m5prompt <model.gidx> <id1,id2,...> [steps]` | MiniCPM5-15B-A2.5B 主机贪心生成（逗号分隔 prompt token ids） |
| `m5gpu <target.gidx> <id1,id2,...> [max_new_tokens]` | MiniCPM5-15B-A2.5B GPU 原生前向/贪心生成（Tier0 常驻 + WeightPlane 专家流式） |
| `m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min]` | MiniCPM5-15B-A2.5B + DSpark 原生主机贪心投机解码（目标层 hidden → draft 7-token 块 → Markov/Confidence → 目标验证） |
| `m5dsparkgpu <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min] [batch]` | MiniCPM5-15B-A2.5B + DSpark GPU 原生贪心投机解码（target 与 draft 均在设备执行；默认 `p_min=0.7, batch=1`：融合注意力 + 批量 Q4_K/Q6_K/BF16 GEMV 的 layer-major 批量验证与并集专家共享加载，`batch=0` 为顺序 early-stop 验证；`max_new<=8` 自动走批量 prompt prefill + target 贪心快路径） |
| `muse <model.gguf> <id1,id2,...> [max_new_tokens] [resident_layers]`（别名 `musegpu`） | Muse-Glimmer 1.5 30B 稠密文本 GPU 贪心生成（`<id>` 为含 BOS=200000 的 token id 数组；层 span 驻留/流式自动规划，`resident_layers` 省略/-1 自动、`0` 全 52 层流式；`MUSE_KV_CAP`/`MUSE_RESIDENT`/`MUSE_BATCH` 可覆盖（`MUSE_BATCH=0` 回退串行 prefill，默认 chunk=32 批处理 prefill）；输出 `MUSE BUILD/INFO/TOKENS/TIMING/STATS`） |
| `wbscan --roots <a;b> --depth <n> --timeout <ms> --cache <file>` | 全盘模型检索：多盘符、限深、限时、结果落缓存 |
| `bench <snapshot.bin\|gidx> --tokens <n> --rounds <r>` | 完整层生成度量：tokens/s、每 token 权重字节、有效带宽 |

## 自洽性契约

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
| `moon check` / `moon test` | 0 error；完整套件 180 项（GPU 测试需 Windows + NVIDIA 驱动；CI CPU 子集 43/43 PASS，CPU sim 端到端 PASS）；`check_l42_rules.py` 119 文件 / 42,346 行 0 违规 | 本地构建输出；L45 证据 `docs/evidence/l45-p4-paged-kv-2026-12-24.log`、`docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log`、`docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log`、`docs/evidence/l45-p5-engine-audit-2026-12-24.log`、`docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log` |
| L42 Phase 4 收敛 | tokenizer 统一分派、service bind/completion 收敛、catalog/workbench 保存 tree_path/capability/missing_nodes、selfcheck 由 spec 生成 `SC SPEC`；qwen4exp/hy_v3/gemma4 selfcheck PASS | `docs/evidence/l42-phase4-service-tokenizer-selfcheck-2026-12-18.log` |
| L42 Phase 5 清理与防回归 | `tools/check_l42_rules.py` 扫 92 个源文件/10 个收敛结构文件 0 违规；fixture 必须带 `.spec.json`；旧 legacy 分支降级并留说明；`runnercheck`/`selfcheck` 回归 PASS | `docs/evidence/l42-phase5-cleanup-guard-2026-12-18.log` |
| L43 Phase 0 sidecar 迁移 | `LazySnapshot.source_path` + `specwrite`；qwen4-exp/hy-mt3/gemma4moe GIDX 全部 `META: source=*.spec.json`；162/162，selfcheck/q4full 基线不变 | `docs/evidence/l43-phase0-spec-sidecar-2026-12-19.log` |
| L43 Phase 1a 统一 ModelRunner | HostDecoder/SigmoidMoe/Qwen4Gpu/Unsupported 按 ModelSpec 特征选择；service 生成路径委托 ModelRunner；qwen4exp 单 token greedy 通过；165/165 | `docs/evidence/l43-phase1-model-runner-2026-12-19.log` |
| L43 Phase 1b hy_v3 GPU backend | `SigmoidMoe` 在 `GpuPtx` 下走 `hy_forward_build` + `hy_generate_dev`，缓存设备 context、支持 fallback host 与 `bound_free` 释放；`[120029,120030]` 锚点；166/166 | `docs/evidence/l43-phase1b-hyv3-gpu-2026-12-19.log` |
| L43 Phase 2 节点化自检 | C1-C4 由 ModelSpec `tensor_roles` + 特征节点生成（角色存在性/维度/去量化回放/路由）；selfcheck 无模块硬分支；qwen4exp/hy_v3/gemma4moe 全部 PASS；167/167 | `docs/evidence/l43-phase2-selfcheck-nodes-2026-12-19.log` |
| L44 Nanbeige Q8_0 GPU | `export_nanbeige_gguf.py` 导出 Q8_0 GGUF 4,430,832,320 B + GIDX；主机/GPU looped 前向均输出 `[13,13]`；`nbgpu` 自动 22/22 层常驻或强制 17/22 常驻 + 5 层 NVMe 预取；tiny Q8_0 fixture 对拍 `[17,31]`；169/169 | `docs/evidence/l44-nanbeige-q8-gpu-2026-12-19.log` |
| L44 MiniCPM5-15B-A2.5B / DSpark | Q4_K_M 9,115,883,936 B + DSpark draft 862,445,472 B；`ginfo`/`specdump` PASS；`m5full` 28 层 12.8 s + LM head 1.7 s；`m5prompt` `The capital of France is` → ` Paris.\n\nThe`；`selfcheck` C1–C5 PASS；DSpark GGUF 62 张量静态校验 PASS；原生 `m5dspark` 目标层 hidden（[1,7,13,19,25]）+ 5 层 draft + Markov/Confidence head + 贪心验证跑通：4-token 输出与无 draft 完全一致（3 proposals/1 accepted/14 target forwards）；8-token 输出 `" Paris.\n\nThe capital of Japan is"`（4 proposals/4 accepted/28 target forwards，连续接受 3 个 draft）；174/174 | `docs/evidence/l44-minicpm5-dspark-deploy-2026-12-19.log`、`docs/evidence/l44-minicpm5-dspark-spec-2026-12-19.log` |
| L44 MiniCPM5 / DSpark GPU | GPU 原生 target（Tier0 常驻 + WeightPlane 专家流式）+ GPU DSpark；`m5gpu` 4-token 输出 `[8181,350,220,608]`；初版 `m5dsparkgpu` 8-token 输出 `[8181,350,220,608,4894,304,5505,357]`（4 proposals/4 accepted/28 forwards，build 1,594 ms + gen 8,906 ms），逐 cycle 与主机日志完全一致；early-stop 优化后 32-token 与纯 target 都是 36 次 target forward、输出逐 token 一致，gen 11.70–11.94 s vs 纯 target 11.20–11.33 s（仅慢 3–5%，未净加速，需批量验证）；`moon check --deny-warn`/`check_l42_rules`/`moon test --no-parallelize` 全过（174/174） | `docs/evidence/l44-minicpm5-dspark-gpu-2026-12-19.log`、`docs/evidence/l44-minicpm5-dspark-gpu-early-stop-2026-12-19.log` |
| L44 GPU DSpark 批量验证 | layer-major 批量验证 + 并集专家切片共享加载 + 批量 prompt prefill；默认 `p_min=0.7, batch=1`；32-token 重复 A/B DSpark 7,672–7,750 ms vs 纯 target 8,844–9,125 ms（快约 14%，输出逐 token 一致）；12-token prompt+4 token 快约 26%；8-token 短生成略慢约 6%；p_min 0.2–0.75 输出均一致；`moon check --deny-warn`/`check_l42_rules`/`moon test --no-parallelize` 全过（174/174） | `docs/evidence/l44-minicpm5-dspark-gpu-batch-2026-12-19.log` |
| L44 GPU DSpark 融合内核与批量 GEMV | 融合多头因果 GQA+门控（1 launch/layer 替代 3*32+2）、融合 SiLU/scale-add、批量 Q4_K/Q6_K/BF16 GEMV（≤8 token 权重跨 token 复用）、draft 块批量投影+融合非因果注意力+置信度早停、批量 LM head/共享专家、单位置快路径、`max_new<=8` 短生成免 draft 快路径（自适应验证模式实测更慢已移除）；同会话 A/B 32-token 4.61–4.72 s vs 纯 target 5.28–5.83 s（快约 11–21%），12+4 2.03–2.17 s vs 2.34–2.45 s，8-token 2.06 s vs 2.44 s，输出逐 token 一致；`moon check --deny-warn`/`check_l42_rules`/`moon test --no-parallelize` 全过（174/174） | `docs/evidence/l44-minicpm5-dspark-gpu-fused-2026-12-21.log` |
| L44 GPU 存储/缓存审计与 reader/专家融合优化 | 全仓库 105.65 GB 中 85.3 GiB 为忽略的 `models/`、13.05 GiB 为忽略的 `docs/evidence/moonkuda/weights/*.bin`、tracked 源码+`.git` 仅数 MiB；运行期 target 静态 ~754 MB + draft ~796 MB（`markov_w1` 66.8 MB 移出显存改为 512 B 行上传），Tier1 预算 4.2→5.2 GB（768 MiB 余量，32-token 实测 tier1=4.85 GB、evictions=0），reader 64 槽/2 worker/64 次 pinned 分配 → 256 槽/4 worker/单次 216 MiB pinned 分配，staging 256+128 → 224+72 MiB；新增 `gemv_q4k_dual`（gate/up 1 launch）与 `gemv_q6k_scaled_add`（down+scale+add 1 launch）用于顺序与批量 MoE；同会话 A/B 32-token DSpark 3.36–3.38 s vs target 4.27–4.39 s（快 21–24%），8-token 1.48 vs 1.81 s，12+4 1.44 vs 2.05 s，输出逐 token 一致；build 1.64→1.38 s；`moon check --deny-warn`/`check_l42_rules`/`moon test --no-parallelize` 全过（174/174） | `docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log` |
| L44 并发/资源生命周期崩溃修复 | 定位并修复 `engine.blackbox_test.exe` 偶发 0xc0000005：`plane_free` ring slot 二次 `dev_free`、后台 reader `SleepConditionVariableCS` 前后多余 Leave/Enter、`reader_free` 3s 超时后 UAF、线程句柄泄漏、上下文 free 幂等、draft `block_size+1 <= max_batch` 校验；其他模型 free 幂等（NbDev/Q4Forward/Q4State/ResidentWeights）；新增 ring/Tier0 重复释放与 reader open/fetch/free 循环回归测试；engine 65/65 连续压测 3/3，完整 `moon test --target native --no-parallelize` 174/174 | `docs/evidence/l44-minicpm5-dspark-gpu-batch-2026-12-19.log` |
| 量化融合 GEMV 设备核 | 4 核与 CPU 孪生、ggml 权威实现三方逐位一致（真实 GGUF 块） | `docs/evidence/r1-02-q4k-fix-2026-12-11.log` |
| 设备带宽基准 | D2D 147.4/137.9 GB/s；pinned H2D 26.4 GB/s（CUDA event 计时） | `docs/evidence/p1-0-reconcile-2026-12-12.log` |
| 0.8B 权重驻留显存 | 284 张量 800,881,920 B，逐字节回读 0 差异 | `docs/evidence/p1-2-weight-residency-2026-12-12.log` |
| 设备端状态 | 6 层 KV cache + 18 层 SSM 状态分配与回读通过 | `docs/evidence/p1-3-device-state-2026-12-12.log` |
| hy-mt3 oracle 对拍 | 与 llama.cpp 逐 token 一致（唯一分歧 logit 差 0.033 近平局） | `docs/evidence/hymt3-m2-2026-12-10.log` |
| 性能口径审计 | GPU/强制 CPU 同会话交替 0.31220 同速；历史读数漂移为机器状态 | `docs/evidence/perf-audit-2026-12-12.log` |
| 标准基线四组 | 0.8B / 2B × GPU / sim，八项全 PASS | `docs/evidence/e2e-*.log` |
| 真实权重四组 | 同上八项全 PASS，GPU 与 sim token 一致 | `docs/evidence/e2e-real-*.log` |
| 反量化向量 | Q4_K / Q8_0 / BF16 / IQ1_S 与参考实现一致 | `docs/evidence/selfcheck.log` |
| GIDX 解析 | v1 gemma4 与 v2 hy_v3 均 PASS | `docs/evidence/moe-revolution-hy-v3.log` |
| gemma4 完整前向 | 30 层 RMS 0.98 → 4.85，无爆炸；top-10 随 token 变化 | `docs/evidence/gemma4-full-forward.log` |
| hy-mt3 A/B/C | 大小精确匹配；路由有区分度；48 层前向跑通；`selfcheck` 全项 PASS | `docs/evidence/hy-mt3-batch-tests.md` |
| qwen4exp 批次 D | 两分片 20.48 GB 匹配；GIDX、IQ1_S 切片、F32 路由与元数据 PASS | `docs/evidence/qwen4-batch-d.md` |
| qwen4exp L37 前向基线 | trunk=40 / 10 attn + 30 SSM；`q4full` token 1/2 finite、top10 有区分、重复一致；selfcheck C1–C5 PASS | `docs/evidence/l37-qwen4-forward-2026-12-17.log` |
| qwen4exp GPU 前向（P1/P2） | GPU F32 GEMV + 并行反量化 + Q4_K/Q8_0 融合内核；`q4full` token 1/2 约 3.92/3.97 s/token（host 基线 34.2 s，约 8.7×），RMS/top10 与基线一致；selfcheck 与 146 测试全过 | `docs/evidence/l37-qwen4-gpu-2026-12-17.log` |
| qwen4exp L38 全量融合 | Q5_K + IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M 融合 kernel + 设备查表 + expert 原始切片上传 + GGUF 句柄缓存；`q4full` token 1/2 约 3.34/3.89 s/token（`fused=1473/1513`、`ms_dequant≈42 ms`），RMS/top10 与 host 基线一致；selfcheck 与 146 测试全过 | `docs/evidence/l38-qwen4-fused-2026-12-17.log` |
| qwen4exp L39 E盘/GPU 协同 | E: NVMe 异步切片 reader（多线程/pinned 槽）+ token-independent 513 切片与 MoE 960 专家切片预取（`pref_hits=513`、`exp_hits=960`、`ms_raw≈0`）+ PLE BF16 融合 GEMV + SSM delta 两遍融合并上 GPU（设备常驻转置状态，`ssm` 1073→127–153 ms，30 层 60 MiB VRAM）；`q4full` token 1/2 **0.97–1.39 / 0.99 s/token**（L38 3.9 s，host 34.2 s），top10 一致，RMS 容差内；147 测试全过 | `docs/evidence/l39-io-profile-2026-12-17.log` |
| qwen4exp L40 P1/P2 | MoE gate/up 批处理 + down 分组发射 + shared expert 双核单 sync + HC down_inject 合并；Tier0 `t0_dev` 1.38 GB 常驻（435 切片含 PLE key/value），`t0_hits=435`、`pref_hits=0/0`、`exp_hits=960/0`；`syncs` 1465→585；token 1 **0.56–0.59 s**、token 2 **0.625 s**（token1 Tier0 A/B 1141→563 ms），top10 一致，RMS 容差内，147 测试与双模型 selfcheck 全过 | `docs/evidence/l40-p1-p2-2026-12-17.log` |
| qwen4exp L40 P2b/P3 | F32 router 进 Tier0（Tier0 1.46 GB、`t0_hits=475`、`ms_dequant≈0`）；新增 `q4_hc_mix`/`q4_ssm_conv`/`q4_ssm_gnorm` 小 kernel（`MOONKUDA_Q4_AUX=0` 可回退）；AUX A/B 407→**297 ms**（hc 78→60、ssm 94→62），token 1 **0.30–0.36 s**（warm；冷专家 ms_wait 波动时 0.48–0.70 s）、token 2 **0.47 s**；top10 一致，RMS 相对差 ≤2e-7；147 测试与 selfcheck 全过；GPU/Tier0 改为惰性初始化修复并行测试显存叠加 | `docs/evidence/l40-p3-2026-12-17.log` |
| Nanbeige4.3-3B 架构与前向 | 22 物理层×2 圈 looped dense GQA+SwiGLU，201 张量/4.17B BF16；MKW1 F32 快照 16.68 GB + SentencePiece tokenizer；`nbfull` token1 top10/RMS 与流式 Python F32 参考一致（tokens=[13,13]），文本入口 `Hi` 编码为 `[166100,15050]` 与 HF 对齐；tiny fixture 与官方 PyTorch 一致 | `docs/evidence/nanbeige-research-2026-12-18.md`、`docs/evidence/nanbeige43-3b-full-2026-12-18.log` |
| 工作台与 MoE 接入 | 全盘检索 99 个 GGUF / 53 个逻辑模型；hy-mt3 三级探测全 PASS 且服务生成 token；qwen4exp 元数据 PASS、端到端标未实现 | `docs/evidence/workbench-and-moe.log` |

hy-mt3 Q4_K_M 为 19,502,694,048 字节。48 层前向单次约 25.1 s（层 17.3 s + LM head 7.3 s，release），层 RMS 平滑无爆炸，两次不同 token 的 top-10 完全不同。批量复跑：

```bash
bash tools/run_batch_tests.sh \
  models/moe/hy-mt3-30b-a3b-q4km.gguf \
  docs/evidence/moonkuda/weights/hy-mt3.gidx \
  hy-mt3 19502694048
```

关键工程修复是 GIDX 直连下按专家切片反量化：`moonku_gguf_dequant_expert`、`lazy_expert_slice` 与 `hv_gemv_slice` 避免把整个 3D 专家张量（约 800 MB）反复反量化，这是 48 层前向从超时到跑通的前提。

## 模型覆盖与边界

| 模型 | 状态 |
| --- | --- |
| Qwen3.8-0.8B / Qwen3.5-2B | 完整层堆叠真实权重前向通过；SSM 按 Gated Delta Net 公式在 MoonBit 侧实现 |
| gemma4 26B A4B（旧版 Gemma 4 26B-A4B QAT Q4_0） | 30 层、128 专家 / top-8、GELU GEGLU、共享专家 + 路由专家；25 个 SWA 层（hd=256/n_kv=8/window=1024，NeoX RoPE θ=1e4）+ 5 个 full 层（hd=512/n_kv=2，rope_freqs 比例 NeoX RoPE θ=1e6）、attention scale=1.0、Q/K/V norm、post_attention_norm、ffn_down_exps.scale[e]、layer_output_scale；Q4_0/Q6_K/F32；`G4GPU MODEL: gemma4-qat-q4_0`；主机 `gfull` 完整前向与 token 区分度通过；GPU 原生 `g4gpu`/`gemma4gpu` 4-token 贪心输出与 llama.cpp CPU oracle（`-no-cnv --temp 0`）逐 token 一致；GIDX v1 未定义 hy_v3 张量名，C2-C5 为 SKIPPED；E4B 的 PLE / 共享 KV 尚未支持 |
| MedGemma 2 26B-A4B（同 Gemma 4 架构，独立权重） | 30 层、128 专家 / top-8、GELU GEGLU、共享专家 + 路由专家；25 SWA + 5 full 层；Q8_0/Q4_K/Q5_0/F32 混合；`G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m`；同一 GPU 路径跑通（Q5_0 类型 id=6、`gemv_q5_0` 未对齐读取与高半 5th-bit 索引修复，Q5_0 内核通过 host-dequant 对拍测试）；前缀贪心输出与 llama.cpp oracle 一致，32-token 连续生成连贯 |
| hy_v3 / Hy-MT3-30B-A3B | 48 层、dim=2048、heads=32/4、128 专家 / top-8、ffn_exp=768、sigmoid gating、`expert_weights_norm=1`、scale=2.826、RoPE base=11158840；`selfcheck` 全项 PASS |
| nanbeige / Nanbeige4.3-3B | 22 物理层 ×2 圈 Looped Transformer、hidden=3072、heads=48/8、head_dim=128、full-head RoPE theta=1.2e8、SwiGLU、独立 lm_head（tie=false）、每圈后共享 RMSNorm；201 张量 4.17B BF16；MKW1 F32 快照 16.68 GB + tokenizer.mkt1；新增 `tools/export_nanbeige_gguf.py` 导出 Q8_0 GGUF/GIDX（4,430,832,320 B）与 `.spec.json`，主机 `nbfull` 与 GPU `nbgpu` 都支持 Q8_0 GIDX；GPU looped runner 复用 RMSNorm/fused Q8 GEMV/RoPE/plain GQA/SwiGLU/LM-head argmax，按 `mem_get_info` 动态规划常驻层（本机 auto 22/22；强制 `resident=17` 时 5 层经 `SliceReader` NVMe 预取），真实 Q8_0 tokens=[13,13] 与 F32 锚点一致；tiny Q8_0 fixture 输出 [17,31] 与 F32 tiny 对拍一致；HTTP 服务/catalog 接入待后续 |
| qwen4exp / Qwen4-35B-A3B | 41 层（40 trunk + blk.40 MTP 排除）、256 专家 / top-8、RoPE dim=64；两分片下载完成；元数据、IQ1_S 切片、反量化、HC/PLE/SSM/短窗口注意力/MoE 与 selfcheck C1–C5 全 PASS。端到端已 GPU 化（`q4full` 约 0.30–0.47 s/token，相对 host 34 s/token 约 70–110×；Q4_K/Q8_0/Q5_K/IQ/BF16 融合 + MoE/共享专家批处理 + Tier0 1.46 GB 权重常驻 VRAM + PLE BF16 GPU GEMV + SSM delta 设备常驻 + HC/SSM 小算子 GPU）；QSA 长上下文 indexer（k-pool pooled keys + lightning-indexer top-k）与服务/workbench `Qwen4Gpu` 接入已完成；剩余 host 侧 SSM/HC/MoE 编排、批量 prefill/FlashAttention 与设备侧 PagedAttention 待后续 |
| minicpm5_moe / MiniCPM5-15B-A2.5B | 28 层，layer 0 dense + 27 层 MoE（160 专家 / top-16、expert_ffn=512、1 共享专家）、sigmoid router + exp_probs_b.bias、weights_norm、scale=3.66、GQA 32/2×128、attention_gate、FullNeoX RoPE theta=5e6、tie=false、vocab=130560；Q4_K_M GIDX 主机流式前向 `m5full`/`m5gen`/`m5prompt` 与 `selfcheck` C1–C5 全 PASS；配对 dflash DSpark draft（5 层 Qwen3 骨架 + fc[10240,2048] + enc norm + markov_w1/w2[256,130560] + conf_proj[2304,1]，block_size=7、mask=5、target_layers=[1,7,13,19,25]）已原生接入 `m5dspark`：目标层 hidden 收集、draft 上下文 KV 注入、非因果块前向、Markov 链式 bias、置信度头与贪心验证；另有 GPU 原生路径 `m5gpu`/`m5dsparkgpu`（Tier0 常驻 + WeightPlane 专家流式 + DSpark 设备验证）；GPU target 路径已通过 `ModelRunner` 的 SigmoidMoe 后端接入服务/workbench（`GpuPtx`），DSpark 双模型对仍以 CLI 为准；仍仅贪心验证，无概率拒绝采样/置信度调度器 |

能力边界如下：

- 生成 token 来自真实权重；tokenizer 两套 `decode` 均先拼接各 token 的原始字节再统一进行 UTF-8 解码（跨 token UTF-8 边界已处理），但文本连贯性与困惑度未纳入契约。
- MKW1 快照的 CLI `bench`/`full` 仍走主机 FP32 参考路径；hy_v3 提供主机与 GPU（`hy_forward_build`/`hy_generate_dev`，ModelRunner 在 `GpuPtx` 下选用）两条路径；qwen4exp 已完成 GPU 加速前向（融合 GEMV + 异步切片预取 + SSM delta 设备常驻），但 HC/MoE/SSM 其余段仍有主机编排；qwen4exp / hy-mt3 尚无批量 prefill、FlashAttention 与量化 GEMM；Gemma4 / MedGemma 已有批处理 prefill、batch GEMV/32-token 宽寄存器 GEMM 与 FlashAttention prefill，但仍无 tensor-core/WMMA。
- KV 块表与写时复制是管理层；Gemma4 / MedGemma 已实现设备内 paged KV（u64 页表、SWA 环形回收、paged flash/decode，`G4_KV_PAGED=0` 可回退 flat），其余模型的 device 侧 PagedAttention、抢占换出与 CUDA Graph 尚未实现。
- Gemma4 / MedGemma 支持按 chunk ≤512 的批处理 prefill；其余模型全量前向仍为单 token 串行、prompt 逐 token 重算，复杂度 O(n²)。
- HTTP 服务一次只绑定一个 ready 模型，并通过 `ModelRunner` 选择后端：MKW1 快照 HostDecoder 返回 `full-stack`，GIDX HostDecoder 返回 `gidx-host-decoder`，SigmoidMoe（hy_v3 宿主/GPU、MiniCPM5 宿主及 `GpuPtx` 下 MiniCPM5 GPU）返回 `gidx-multi-token`，`Qwen4Gpu`/`Gemma4Gpu`/`MuseGpu`/`NanbeigeGpu` 分别返回 `gidx-qwen4-gpu`/`gidx-gemma4-gpu`/`gidx-muse-gpu`/`gidx-nanbeige-gpu`；仅 `Unsupported` 架构 `service_ready=false`，仍以 CLI/引擎测试验收；`/v1/chat/completions` 的 `engine_scope` 字段目前固定为历史值 `single-full-attention-layer`。
- 小快照旧 harness 保留，用于 GPU / sim 逐阶段数值验证，但不作为新架构前向验收门槛。
- Nanbeige4.3-3B 现有两条路径：`nbfull`（MKW1 F32 或 Q8_0 GIDX 主机流式）和 `nbgpu`（Q8_0 GIDX GPU looped 前向，层常驻 + 流式层 NVMe 预取）；`GpuPtx` 策略下 `ModelRunner` 选择 `NanbeigeGpu` 并接入 HTTP 服务/workbench（CPU host 策略仍走 HostDecoder）；GPU runner 仅支持 Q8_0 矩阵 + F32 norm、F32 KV（未做 F16 KV / 批量 prefill），Q4_K 导出待补。尺寸账本与实现细节见 `docs/runtime-model-sizes.md`。

## 推理时模型实际尺寸（权重账本）

仓库跟踪的 `docs/evidence/moonkuda/weights/*.gidx` 只有 28–63 KB，是索引而不是权重；真实 GGUF / MKW1 快照被 `.gitignore` 忽略，实际大小如下（完整分解、每层尺寸、KV 与层常驻/NVMe 预取公式见 `docs/runtime-model-sizes.md`）：

| 模型 | 本地权重文件实际大小 | 推理时工作集 / 流量（当前实现） |
| --- | --- | --- |
| `hy_v3` Hy-MT3-30B-A3B | `hy-mt3-30b-a3b-q4km.gguf`：19,502,694,048 B（19.50 GB，Q4_K_M） | VRAM Tier0 ≈2.33 GB；每 token top-8 专家 ≈1.064 GB（活跃总流量 ≈3.4 GB/token） |
| `qwen4exp` Qwen4-35B-A3B | 两分片 9,752,076,384 + 11,520,258,240 B = 21,272,334,624 B（约 21.27 GB；文档旧口径约 20.5 GB，UD-IQ1_S） | VRAM Tier0 1.464 GB（token 无关 raw ≈1.71 GB）；每 token 活跃专家 ≈0.25 GB；SSM delta 状态 60 MiB |
| `gemma4` 26B-A4B | `gemma-4-26B-A4B-it-QAT-Q4_0.gguf`：14,439,363,264 B（14.44 GB，QAT Q4_0） | GPU 原生 `g4gpu`：Tier0 静态 1,577,172,088 B（≈1.47 GiB：token_embd Q6_K 605,552,640 B + 其余常驻 971,619,448 B）；KV F32 450,560 B/position（kv_cap=64 约 27.5 MiB）；每 token 活跃专家 30×8×(2,230,272+1,115,136)=802,897,920 B（≈766 MiB）；Tier1 预算按空闲 VRAM（本机 4.71 GB），reader 64 槽×2.29 MB；4-token 输出与 llama.cpp oracle 一致，debug 约 270–310 ms/forward |
| `gemma4` MedGemma 2 26B-A4B | `medgemma-2-26B-A4B-it-Q4_K_M.gguf`：16,392,451,136 B（16.39 GB，Q8_0/Q4_K/Q5_0/F32 混合） | GPU 原生 `g4gpu`：Tier0 静态 2,578,676,856 B（≈2.40 GiB：token_embd Q8_0 784,334,848 B + 其余 1,794,342,008 B）；KV F32 450,560 B/position（kv_cap=64 约 27.5 MiB）；每 token 活跃专家 30×8×(2,230,272+1,362,944)=862,371,840 B（≈822 MiB）；Tier1 实测 3,727,687,680 B，reader 64 槽×2,293,760 B；32-token 生成 37 forward 7.63 s（约 206 ms/forward，4.2 tok/s），前缀与 llama.cpp oracle 一致 |
| `nanbeige` Nanbeige4.3-3B | MKW1 F32 快照 `nanbeige43-3b-full.bin`：16,679,202,816 B（16.68 GB）= emb 2.042 GB + lm_head 2.042 GB + 22 层 × 572.55 MB；Q8_0 导出 `nanbeige43-3b-q8_0.gguf`：**4,430,832,320 B**（4.43 GB，GIDX 13,102 B） | F32 主机：每 token 两圈读约 25.19 GB 层权重 + 2.04 GB lm_head ≈27.23 GB；Q8_0 GPU（seq_cap=8）：层 span 152.10 MB，lm_head 0.542 GB；本机 auto **22/22 层常驻**（alloc 3,893,874,692 B，free_after_fixed 6.84 GB）；强制 17/22 常驻 + 5 层 NVMe 预取时 `bytes_read=3,042,017,280 B`/2 token；Q4_K/BF16 尚未导出（估算整模型 Q4_K 2.35 GB / BF16 8.34 GB） |
| `minicpm5_moe` MiniCPM5-15B-A2.5B | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`：9,115,883,936 B（8.49 GiB）= token_embd 150.41 MB + output 219.34 MB + 28 层 attn 415.00 MB + layer0 dense 32.65 MB + 27 层 MoE 静态 86.70 MB + 专家全量 8.21 GB（Q4_K/Q6_K/F32）；DSpark draft `MiniCPM5-15B-A2.5B-DSpark.gguf` 862,445,472 B | 主机 GIDX 流式：每 token 活跃 1,634,887,680 B（≈1.63 GB）；debug 约 13–14 s/token（28 层 12.8 s + LM head 1.7 s）。GPU 路径（`m5gpu`/`m5dsparkgpu`）：target Tier0 常驻 + WeightPlane 专家流式，draft 5 层/上下文 KV/Markov 链设备执行；32-token DSpark 3.36–3.38 s vs 纯 target 4.27–4.39 s（native debug，同会话 A/B） |
| MKW1 F32 快照（本机验证） | `qwen08b-full.bin`：3,009,588,950 B（3.01 GB）；`qwen2b-full.bin`：7,527,319,259 B（7.53 GB）；Sage 2B：7,527,319,262 B（7.53 GB） | 不量化，推理按 F32 载荷读取 |

## 实测参数与速度（Nanbeige Q8_0，2026-12-19）

环境：Windows / i7-14650HX / RAM 15.7 GB / RTX 5060 Laptop 8 GB / E: NVMe；native debug 与 release；单流短序列 smoke（`prompt_len=1`，`seq_cap=8/11`，KV F32），重复运行时 GGUF 可能命中 Windows 页缓存。完整输出见 `docs/evidence/l44-nanbeige-q8-bench-2026-12-19.log`（融合前）与 `docs/evidence/l44-nanbeige-attn-fusion-2026-12-19.log`（融合后）。

注意力融合（`nanbeige_attn_ptx.mbt`：scores+softmax 与 weighted-sum 两个 kernel，每层 2 次 launch 取代每头 48×4=192 次）后复测：

| 模式 | 常驻 / 流式 | VRAM alloc | tokens | build_ms | gen_ms | ms/token | tok/s | NVMe 读取/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPU auto（debug，融合前） | 22 / 0 | 3,894,959,492 B | 8 | 1406–1453 | 891–938 | 111.4–117.3（中位 113.4） | 8.53–8.98 | 0 |
| GPU auto（debug，融合后） | 22 / 0 | 3,894,959,492 B | 8 | 1641–1688 | 375–391 | **46.9–48.9（中位 48.75）** | **20.46–21.33** | 0（仅 emb 行 3,264 B） |
| GPU auto（release，融合后） | 22 / 0 | 3,894,959,492 B | 8 | 1469–1516 | 375–390 | 46.9–48.75 | 20.51–21.33 | 0 |
| GPU `resident=17`（debug，融合后） | 17 / 5 | 3,286,556,036 B | 8 | 1344–1421 | 3312–3625 | 414–453 | 2.21–2.42 | 1,521,008,640 B |
| GPU `resident=17`（release，融合后） | 17 / 5 | 3,286,556,036 B | 8 | 1422 | 3625–3656 | 453–457 | 2.19–2.21 | 1,521,008,640 B |
| 主机 Q8_0 GIDX `nbfull` | host | — | 2 | — | 110,656 ms 总 | ~55.3 s | 0.018 | 4.43 GB×44 层反量化 |
| 主机 F32 MKW1 `nbfull` | host | — | 2 | — | 84,328 ms 总 | ~42.2 s | 0.024 | 约 27 GB/token |

- 关键实测参数：Q8_0 GGUF 4,430,832,320 B；层 span 152,100,864 B × 22；`lm_head` 542,294,016 B 常驻；`token_embd` 不入 VRAM（每 token 读/反量化一行 3,264 B → 12,288 B F32）；KV F32 360,448 B/token（seq_cap=8 总 2.88 MB，seq_cap=11 总 3.96 MB）。
- `resident=17`：17 层 + `lm_head` + 1 个复用流式槽（152,100,864 B）+ 2 个 SliceReader pinned 槽（304,201,728 B host pinned）；8 token 共 `streamed_reads=80`、`bytes_read=12,168,069,120 B`。
- 融合后 auto 22/22 常驻中位 **48.75 ms/token（~20.5 tok/s）**，比融合前 113.4 ms/token 提升 **2.33×**；每 token launch 从约 9.2k 降到约 840（44 层 × ~19 launch）。全常驻每 token 读取约 7.23 GB 设备权重（22 层 × 2 圈 × 152.10 MB + lm_head 542 MB），48.9 ms 对应约 **148 GB/s**，已贴近实测 D2D 峰值（145–149 GB/s）；下一步要靠 Q4_K 减字节或批量 prefill 摊销，而不是继续合并 launch。
- `resident=17` 仍是 IO bound：每 token 1.521 GB 流式读取，414–457 ms/token（~3.2–3.7 GB/s 有效，页面缓存偏暖口径）。

## 文档索引

| 主题 | 文档 |
| --- | --- |
| 设计与总览 | `docs/L3-moonkuda-design.md`、`docs/2026-12-06-moonkuda-delivery.md` |
| 全引擎蓝图 | `docs/L4-full-engine-blueprint.md` |
| 量化权重加载 | `docs/L5-quantized-weight-loading.md` |
| 本地发现与服务 | `docs/blueprints/L6-local-discovery-and-service.md` |
| 完整层与 MoE | `docs/blueprints/L7-full-stack-and-moe.md` |
| 自洽性契约 | `docs/blueprints/self-consistency-contract.md` |
| 引擎许可与生命周期 | `docs/research/engine-licensing-and-obsolescence.md` |
| 魔搭 MoE 调研 | `docs/research/modelscope-moe-2months.md` |
| Hy-MT3 分批测试 | `docs/evidence/hy-mt3-batch-tests.md` |
| Qwen4 批次 D | `docs/evidence/qwen4-batch-d.md` |
| Qwen4 L37 GPU 前向 | `docs/evidence/l37-qwen4-gpu-2026-12-17.log` |
| Qwen4 L38 全量融合 | `docs/evidence/l38-qwen4-fused-2026-12-17.log` |
| Qwen4 L39 E盘/GPU 协同 | `docs/evidence/l39-io-profile-2026-12-17.log` |
| 下一步规划与移动硬盘评估 | `docs/blueprints/L40-next-steps-and-storage.md` |
| L40 P1/P2 证据 | `docs/evidence/l40-p1-p2-2026-12-17.log` |
| L40 P2b/P3 证据 | `docs/evidence/l40-p3-2026-12-17.log` |
| 下一步规划（P3 之后） | `docs/blueprints/L41-next-steps-after-p3.md` |
| Tier1 命中率与 prefill 优化规划（批处理 prefill / 量化 GEMM / FlashAttention / KV 分页，L45） | `docs/blueprints/L45-tier1-prefill-optimization.md` |
| 树状兼容引擎设计规划（L42） | `docs/blueprints/L42-tree-engine-design.md` |
| L42 Phase 3 执行策略壳层证据 | `docs/evidence/l42-phase3-exec-policy-2026-12-18.log` |
| L42 Phase 4 服务/tokenizer/自检收敛证据 | `docs/evidence/l42-phase4-service-tokenizer-selfcheck-2026-12-18.log` |
| L42 Phase 5 清理与防回归证据 | `docs/evidence/l42-phase5-cleanup-guard-2026-12-18.log` |
| 新增架构流程指南（L42） | `docs/blueprints/L42-adding-an-architecture.md` |
| 统一运行时闭环蓝图（L43） | `docs/blueprints/L43-runtime-closure.md` |
| L43 Phase 0 sidecar 迁移证据 | `docs/evidence/l43-phase0-spec-sidecar-2026-12-19.log` |
| L43 Phase 1a ModelRunner 证据 | `docs/evidence/l43-phase1-model-runner-2026-12-19.log` |
| L43 Phase 1b hy_v3 GPU backend 证据 | `docs/evidence/l43-phase1b-hyv3-gpu-2026-12-19.log` |
| L43 Phase 2 节点化自检证据 | `docs/evidence/l43-phase2-selfcheck-nodes-2026-12-19.log` |
| L44 Nanbeige Q8_0 GPU / 层常驻 / NVMe 预取证据 | `docs/evidence/l44-nanbeige-q8-gpu-2026-12-19.log` |
| L44 Nanbeige Q8_0 实测参数与速度 | `docs/evidence/l44-nanbeige-q8-bench-2026-12-19.log` |
| L44 Nanbeige 注意力融合与复测 | `docs/evidence/l44-nanbeige-attn-fusion-2026-12-19.log` |
| L44 MiniCPM5-15B-A2.5B / DSpark 部署测试 | `docs/evidence/l44-minicpm5-dspark-deploy-2026-12-19.log` |
| L44 MiniCPM5 + DSpark 原生投机解码证据 | `docs/evidence/l44-minicpm5-dspark-spec-2026-12-19.log` |
| L44 MiniCPM5 / DSpark GPU 原生路径证据 | `docs/evidence/l44-minicpm5-dspark-gpu-2026-12-19.log` |
| L44 GPU DSpark early-stop 验证优化证据 | `docs/evidence/l44-minicpm5-dspark-gpu-early-stop-2026-12-19.log` |
| L44 GPU DSpark 批量验证与专家共享加载证据 | `docs/evidence/l44-minicpm5-dspark-gpu-batch-2026-12-19.log` |
| L44 GPU DSpark 融合内核与批量 GEMV 优化证据 | `docs/evidence/l44-minicpm5-dspark-gpu-fused-2026-12-21.log` |
| L44 GPU 存储/缓存审计与 reader/专家融合优化证据 | `docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log` |
| Gemma4 GPU 原生路径与 llama.cpp oracle 对拍 | `docs/evidence/gemma4-gpu-2026-12-21.log` |
| MedGemma 2 26B-A4B Q4_K_M GPU 路径（Q5_0 修复、oracle 对拍、速度） | `docs/evidence/medgemma-26b-gpu-2026-12-21.log` |
| L45 P0 Tier1 baseline 与策略实验（pair-aware / LFU） | `docs/evidence/l45-p0-baseline-2026-12-21.log` |
| L45 P2 Gemma4/MedGemma 批处理 prefill 首版 | `docs/evidence/l45-p2-batch-prefill-2026-12-21.log` |
| L45 P3 token-major batch GEMV + 批量 prefill 编排（64-token 2.1×、512-token 16.2 s） | `docs/evidence/l45-p3-batch-gemv-2026-12-21.log` |
| L45 P3 FlashAttention prefill + `[kh][cap][hd]` V 布局（64-token 3.34 s、512-token 12.45 s） | `docs/evidence/l45-p3-flash-attn-2026-12-22.log` |
| L45 P3 32-token 宽寄存器 batch GEMM + 32 行专家 gather/scatter（64-token 3.06 s、512-token 7.44 s） | `docs/evidence/l45-p3-batch32-2026-12-22.log` |
| L45 P4 设备内 KV 分页（u64 页表、SWA 128 页环形回收、连续页缓冲、paged flash/decode；paged vs flat 输出一致，kv_cap 4096 容量 960 MiB vs flat 1.72 GiB） | `docs/evidence/l45-p4-paged-kv-2026-12-24.log` |
| L45 P5 Muse-Glimmer 1.5 30B Q4_LynnStyle GPU 首版（52 层稠密、39 SWA interleaved RoPE + 13 full NoPE、16/52 层驻留 + 36 层流式、首 token 与独立 GGUF 参考一致） | `docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log` |
| L45 P5 Muse-Glimmer 批处理 prompt prefill（chunk=32、token-major batch GEMV + FlashAttention 复用、13-token 12.8×、34-token 双 chunk、输出与串行一致） | `docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log` |
| L45 全引擎审查与加固证据 | `docs/evidence/l45-p5-engine-audit-2026-12-24.log` |
| L45 全引擎审查残余修复证据（构建器清理/HTTP 循环/GGUF 自适应头部） | `docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log` |
| L46 MiniCPM5 Q3_gud-LCO + 内置专家预测器证据 | `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log` |
| L47 Qwen4exp QSA 长上下文 indexer 与 GPU 路径服务/workbench 接入证据 | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| 英文版仓库说明 | `README.en.md` |
| 多语言文档页（README → HTML + translate.js） | `docs/index.html`、`tools/build_i18n_docs.py` |
| DSpark 开源实现调研与 MoonKUDA 对齐 | `docs/evidence/minicpm5-dspark-research-2026-12-19.md` |
| ModelScope 候选模型调研（2026-12-18） | `docs/evidence/modelscope-candidates-2026-12-18.md` |
| Nanbeige4.3-3B 架构与前向 | `docs/evidence/nanbeige-research-2026-12-18.md` |
| 推理时模型实际尺寸与 Nanbeige 层常驻/NVMe 预取账本 | `docs/runtime-model-sizes.md` |
| 论文与案例演示（预印本、PDF、源文件） | DOI [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)、`docs/paper/README.md`、`docs/paper/submission/main.pdf` |
| 论文素材：代码量、架构思路与布局、内存/效率实测、MoonBit 优势、引擎实践、兼容设计 | `docs/paper/MoonKUDA-paper-preparation.md` |
| 引用元数据（软件与预印本） | `CITATION.cff` |
| 验收日志 | `docs/evidence/selfcheck.log`、`docs/evidence/batch-hy-mt3.log` |

## 持续集成、最小示例与发布

- **CI**：`.github/workflows/ci.yml` 在 `windows-latest` 上运行：安装 MoonBit、`moon check --target native --deny-warn`、`moon build --target native`、`python tools/check_l42_rules.py`、CPU-only 单测子集（spec/minicpm5/dequant/api/error/table/runtime/sequence/sp/spec_json，共 43 项）以及 CPU sim 端到端示例（检查 `OVERALL: PASS` / `BLOCK OVERALL: PASS`）。
- **最小可运行示例**：`examples/cpu_sim_smoke.ps1` 与 `examples/cpu_sim_smoke.sh`，无需 GPU 和权重，构建后以 `MOONKUDA_FORCE_SIM=1` 运行 CPU 标量孪生端到端 harness。
- **Mooncakes**：模块名 `Across2005/moonkuda`，当前已发布版本 **0.1.6**（`moon.mod` 已设置 `description`/`readme`/`repository`/`license = "MIT"`）；发布校验命令 `moon publish --dry-run`。
- **测试覆盖**：CPU-only 测试 43 项（spec/dequant/api/table/runtime/sequence/cli 等）；完整套件 180 项，其中 GPU 测试需要 Windows + NVIDIA 驱动；本机 RTX 5060 Laptop 8GB 上通过。

## 第三方许可与致谢

MoonKUDA 自有代码采用 MIT 许可（见仓库根目录 `LICENSE`）。以下第三方项目与本仓库的关系一并声明，其上游版权与许可文本保存在 `LICENSE.ggml`：

| 上游 | 许可 | 关系 |
| --- | --- | --- |
| [ggml](https://github.com/ggml-org/ggml) | MIT，(c) 2023-2024 The ggml authors | `ffi/moonkuda_stub.c` 的 IQ1_S 查表 `ku_iq1s_grid[2048*8]` 取自 `ggml/src/ggml-common.h`；Q4_0 / Q8_0 / Q4_K / Q6_K / BF16 / IQ1_S 的块反量化实现遵循 `ggml/src/ggml-quants.c` 的块几何与结构；`tools/export_gguf_weights.py` 的 `dequant_*` 与 fp16 转换对齐 `dequantize_row_*` 与 `ggml_fp16_to_fp32` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT，(c) 2023-2024 The ggml authors | `src/ssm.mbt`、`src/stack.mbt`、`src/moe.mbt`、`src/gemma4.mbt`、`src/hy_v3.mbt` 的前向算法（Gated Delta Net 递推、RoPE 配置、GQA 缩放、SwiGLU 门控、MoE 路由）按上游公开规范独立实现，**未内嵌任何 llama.cpp 源文件** |
| [ewokos](https://github.com/MisaZhu/ewokos) | Apache-2.0 | 仅作 KUDA 句柄式 API 风格与 CPU 仿真并置分层的**设计参考**，仓库内不含其源码 |
| [translate.js](https://github.com/xnx3/translate) | **MIT**，(c) 2025 xnx3 | 文档多语言翻译；`docs/index.html` 通过 `docs/vendor/translate.js/translate.js` 接入（MIT 原文见 `docs/vendor/translate.js/LICENSE`），引擎代码不依赖该脚本 |

上游 MIT 条款要求「版权声明与许可声明应包含在软件的所有副本或实质性部分中」，因此 `tools/export_gguf_weights.py` 与 `ffi/moonkuda_stub.c` 的文件头均已附上 ggml 的完整版权与许可声明，`LICENSE.ggml` 亦保留了同一份文本。

## 许可

MIT，详见 `LICENSE`。上游 KUDA / EwokOS 为 Apache-2.0；本项目仅参考其设计思想，不包含其代码。
