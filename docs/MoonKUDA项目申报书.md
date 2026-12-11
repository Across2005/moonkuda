# MoonKUDA 项目申报书

## 基本信息

- 项目名称：MoonKUDA：基于 MoonBit 的本地推理引擎核心
- 参赛者：郑越/Across2005
- 联系方式：across2005@163.com
- GitHub 仓库链接：<https://github.com/Across2005/moonkuda>
- GitLink 仓库链接：<https://gitlink.org.cn/Across2005/moonkuda>
- 项目方向：面向 LLM 的推理或服务框架的moonbit语言探索（系统软件 / AI 基础设施）
- 是否为移植项目：否。参考 KUDA 的接口风格与双后端验证思路，代码独立实现，未复制上游源码。

## 项目简介

本地跑模型时，推理引擎的核心逻辑通常落在 C/C++/Rust等传统语言，MoonBit一般只负责配置和控制，未能充分开发冷启动迅速、占用内存小、算力还算可观以及端云协同的优势。MoonKUDA 把这件事反过来：配置、句柄生命周期、算子目录、PTX 装载、decoder block 前向、采样、序列状态机、连续批处理、KV 账本和权重索引解析（MKW1 快照与 GIDX 直连索引）都由 MoonBit 实现。C 侧只保留无策略的原子 ABI 桥接，共 52 个入口，分为 CUDA 驱动调用转发、文件与目录读写、驱动器枚举、loopback socket、GGUF 张量按需反量化五类；这些入口不维护模型状态、不决定调度顺序、不承载任何引擎策略。

GPU 路径通过 `nvcuda.dll` 发射 PTX JIT 生成的 kernel。没有 NVIDIA 驱动时，CPU sim 后端执行同一份 MoonBit 代码，两条路径逐阶段比对数值。项目自带 GGUF 量化张量导出器与 MKW1 快照加载器，能加载反量化后的 F32、Q4_0、Q8_0、Q4_K、Q6_K、BF16、IQ1_S 张量。GIDX 直连索引只记录张量在原始 GGUF 中的偏移、维度与 ggml 类型，读取时按块或按专家切片反量化，避免为 MoE 生成数十 GB 的 FP32 中间文件，30B 级 MoE（hy_v3 48 层、gemma4 30 层）按此加载。引擎同时以 OpenAI 兼容 HTTP/SSE 服务常驻，配套全盘模型工作台做发现、分片归组与连接管理。

参赛者可以用它做两件事：在 MoonBit 中验证推理核心的每一步数值，或者在无 GPU 机器上跑出与 GPU 一致的结果，作为后续接入 harness 的推理底座。

当前真实权重运行状态：0.8B、2B、hy-mt3 30B 三个模型的服务路径均输出可读续写并绑定确定性门禁，其中 hy-mt3 30B 的贪心续写与 llama.cpp 参考实现逐 token 对拍一致；Qwen4-35B-A3B 的元数据与形状契约已通过，完整前向按阶段推进（见「模型运行情况」）。

## 项目目标与应用场景

MoonBit 生态缺少一个把调度、算子和权重路径都放在语言侧的小型推理核心，现有的本地推理方案大多把 MoonBit 当作外层胶水。项目走另一条路径。用 MoonBit 的类型和模块边界管理引擎状态，把不稳的部分收敛到几个可替换的 ABI 上。

主要场景是本地运行 0.8B 到 30B 量级（含 MoE）的量化模型，以及为 Agent harness 提供可复现的推理后端。同一输入在 GPU 与 CPU 上得到相同 token，便于定位问题。项目本身也可以当作 MoonBit 系统编程案例，展示句柄表、状态机、批次调度与 FFI 边界如何组织。后续开发推进 Qwen4-35B-A3B 完整前向、参数上限拓展与 GPU 化性能优化。

## 核心功能范围

### 已实现

- 算子目录：`vec_add`、`vec_mul`、`vec_scale`、`silu`、`rope`、`gelu`、`rmsnorm`、`softmax`、`gemv`，每个算子都有 PTX 与 CPU sim 孪生实现。
- decoder block 前向：pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差连接，GPU 与 sim 逐阶段比对。
- 引擎循环：配置驱动，支持 greedy、temperature、top-p 采样，EOS 与 max_tokens 停止，序列状态机，KV 分块账本，前缀共享与写时复制。
- 连续批处理：多请求各自持有 PRNG，请求到达顺序不影响输出；KV 耗尽时显式终止并回收。
- 权重加载：从真实 GGUF 反量化导出 MKW1 快照，MoonBit 侧解析并做 FNV-1a 校验；有快照时 embedding 与 LM head 走真实张量。
- 模型配置与服务目录：Qwen3.8-0.8B-Distill-Q8_0、Qwen3.5-2B-Q4_K_M 的维度参数由本地 GGUF 头部导出，避免手写配置与模型文件脱节；服务目录另绑定 hy-mt3-30B MoE，按请求懒加载。
- OpenAI 兼容服务：`/v1/completions` 接受字符串与 token 数组两种 prompt，另有 chat、SSE 流式与逐请求 `metrics`（ttft/tpot/token 数）和 `engine_scope` 执行范围标注。证据：`docs/evidence/p1-http-service.log`、`p2-completions.log`、`p3-chat-tokenizer.log`。
- 全盘模型工作台：C/D/E 三盘限深限时后台扫描（可配深度、超时与缓存）、分片归组（qwen4-35b 两分片共 21,272,334,624 B）、可用性分级与三级连接。证据：`docs/evidence/workbench-and-moe.log`。
- SSM 与 MoE 前向：qwen35/qwen3.8 混合架构的 SSM 完整层（conv1d、融合与拆分两套张量命名均支持）；gemma4 MoE 30 层、hy_v3 MoE 48 层前向路径。证据：`docs/evidence/moe-gemma4.log`、`moe-revolution-hy-v3.log`、`batch-hy-mt3.log`。
- 分层模型验收：全盘 53 个逻辑模型中 52 个 L1 元数据通过，1 个（`$IG9MJR6`，182 字节不可读文件）标记 FAIL；3 个就绪模型（0.8B、2B、hy-mt3 30B）L2 加载与 L3 生成全部 PASS；qwen4-35b 已归组、前向待实现。证据：`docs/evidence/model-tiers.log`，脚本 `tools/bench_models.ps1`。
- 字节级 tokenizer 与 10 处数值缺陷修复：embedding/LM head 的 GGML `[dim,vocab]` 布局、gemv 转置、conv1d 窗口序、双套 SSM 张量命名、逐层 KV 缓存、缺失的 RoPE、Q+gate 逐 head 交错切分、词表 UTF-8 解码与 GPT-2 字节映射，逐项对照 llama.cpp/ggml 源码定位并验证。证据：`docs/evidence/quality-fixes-2026-12-08.log`。
- 自洽性契约：`selfcheck` 按 C1–C5 分层判定，契约未定义项标 SKIPPED，不以 llama.cpp 逐层数值对齐为验收标准。证据：`docs/blueprints/self-consistency-contract.md`、`docs/evidence/selfcheck.log`。
- 前向语义根因修复（C5 回复可读性）：SSM 卷积窗口 kernel tap 顺序反向、`post_attention_norm` 输入漏掉 attention 残差，两处根因对照 llama.cpp 图语义定位并修复；0.8B 贪心续写恢复可读（France→` Paris, and the`、Japan→` Tokyo, and the`、Germany→` Berlin.`、`2 + 2 =`→` 4`，同提示两次运行逐位一致）。证据：`docs/evidence/c5-root-cause-2026-12-09.log`、`docs/evidence/mvp-service-2026-12-10.log`。
- hy-mt3 30B 前向语义五根因修复与外部 oracle 对拍（C5 闭环）：对照 fork hy-v3.cpp/llama-model.cpp/llama-graph.cpp 一手证据，定位并修复 RoPE 配对（NEOX）、GEMV 权重转置读取、KV 层间 stride、注意力双重 softmax、MoE 选择 bias 语义五处缺陷；修复后服务路径贪心续写可读、四次重复逐位一致，首个续写 token 与 llama.cpp 参考实现逐 token 对拍一致（单 token 提示亦一致，唯一分歧为 logit 差 0.03274 的空白近平局）。证据：`docs/evidence/hymt3-m2-2026-12-10.log`、`hymt3-oracle-rawfull-bytes-2026-12-10.log`。
- qwen4exp 兼容性（分阶段推进）：六种量化核补齐并逐位对拍；GIDX v3 头携带 SSM/分段 RoPE/indexer/PLE 架构参数；selfcheck 对 qwen4exp 的 C1-META 与 C2-DIMS 形状契约 PASS；前向架构定案——40 层 trunk（blk.0–39）+ blk.40 MTP 草稿块不参与主前向，终端由 output_hc 混合器替代 output_norm（依据 `nextn_predict_layers=1` 与 fork 图构建）；HC 超连接混合器与 PLE n-gram 注入核已实现（按流 rmsnorm 门控、2·sigmoid 散射合成、n-gram hash 行号与深度因果卷积），配套单测含真实 GGUF 常数 golden 对拍，selfcheck 新增 C1-HCPLE 契约项。证据：`docs/evidence/qwen4-quant-kernels-2026-12-10.log`、`qwen4-gidx-v3-2026-12-10.log`、`qwen4-ssm-reuse-2026-12-10.log`、`qwen4-p204-2026-12-10.log`。

### 功能边界

- SSM 完整层已实现并进入验收。qwen4exp（Qwen4-35B-A3B）兼容性分阶段推进中：六种缺失量化核（Q5_K/IQ2_XXS/IQ2_XS/IQ1_M/IQ4_NL/F16）已补齐并经真实 GGUF 块逐位对拍，类型门从 234 条不支持推进为 0；GIDX v3 架构头与 C1-META/C1-HCPLE/C2-DIMS 形状契约已 PASS；HC 超连接与 PLE 注入核已实现并经单测验证，完整前向（层循环接线、sectioned RoPE、indexer/kpool attention）实现中，当前为 forward-pending。qwen4exp 的分片布局与 fork 张量命名存在错位（如合并存储的 `hc_attn_down_inject`、`per_layer_token_embd` 位于第二分片），外部 oracle 对拍以自洽性契约为准，端到端金标准对拍适用于 hy-mt3 路径。证据：`docs/evidence/qwen4-quant-kernels-2026-12-10.log`、`qwen4-gidx-v3-2026-12-10.log`、`qwen4-p204-2026-12-10.log`。
- 融合 `attn_q` 的 gate 半段已按逐 head 交错布局参与计算；QK-norm 按每个 256 维子段施加。
- 没有量化 GEMM、tensor-core 或 FlashAttention，attention 仍按逐 head GEMV 编排。
- KV 块表与写时复制属于管理层，device 侧 PagedAttention、抢占换出与 CUDA Graph 未实现。
- 全量权重快照已接通全栈前向（0.8B 2,870 MB、2B 7,179 MB）。自洽性契约 C5（回复可读性）已通过：修复根因 A（SSM conv tap 反向）与根因 B（post_attention_norm 漏 attention 残差）后，0.8B 贪心续写可读，服务路径（HTTP `/v1/completions`，`engine_scope=full-stack`）4 条代表性提示 France→` Paris, and the`、Japan→` Tokyo, and the`、Germany→` Berlin.`、`2 + 2 =`→` 4`，同提示两次运行 token 逐位一致。证据：`docs/evidence/c5-root-cause-2026-12-09.log`、`docs/evidence/mvp-service-2026-12-10.log`。
- 性能为 **纯 host 侧 FP32 编排**的实测口径（口径：release 构建、3 轮中位数、权重预热后）：0.8B debug 0.145 tok/s / release 0.319 tok/s、2B 0.088 tok/s（bench 8-token）、hy-mt3 30B CLI 单 token 全前向 25.1 s（2026-12-12 复测，层 17.3 s + LM head 7.3 s；服务路径 decode 0.012 tok/s，即 81–85 s/token，热态整请求 381 s，冷启动首请求另含 18.6 GB 权重加载）。这些数字对应的前向**不含任何 GPU 算子执行**——实测依据：`bench` 默认路径（GPU 后端可用）与 `MOONKUDA_FORCE_SIM=1`（强制 CPU）同速，说明该路径与 GPU 无关；hy_v3 前向为纯 MoonBit 标量 CPU 循环（不走 GPU 算子、无 SIMD），按需反量化不驻留权重。该 bench 对页缓存敏感，冷缓存下数字可低至 0.082 tok/s，且历史记录（12-08 的 0.205 tok/s）经 worktree A/B 证明为机器状态差异而非代码回退（见 `docs/evidence/perf-audit-2026-12-12.log`）。GPU 后端当前覆盖范围为**算子级双后端对拍**（9 个 PTX kernel 与其 CPU 孪生逐算子比对，另新增 4 个量化融合 GEMV 核已逐位精确），真实权重路径的设备化（权重流过式有序加载、量化融合 GEMV、统一架构层循环）按引擎重写阶段推进。

### 使用方式

仓库根目录是 MoonBit 包，构建不需要 CUDA Toolkit。GPU 路径另需 Windows 与 NVIDIA 驱动。

```bash
moon check --target native
moon test --target native          # 80/80 通过

moon build --target native
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/src/src.exe

# 驱动可用时走 GPU 路径
./_build/native/debug/build/src/src.exe

# 常驻 OpenAI 兼容服务（默认 0.0.0.0:8642，--host/--port/--catalog 可配）
./_build/native/debug/build/src/src.exe serve

# 全盘模型扫描与三层验收
./_build/native/debug/build/src/src.exe wbscan --roots "E:/model" --depth 6
pwsh tools/bench_models.ps1
```

使用真实权重时，先编辑 `tools/export_gguf_weights.py` 顶部的模型路径，运行导出脚本生成 MKW1 快照，再设置 `MOONKUDA_WEIGHTS` 环境变量运行。README 列出了完整命令与预期输出。

### 测试规划

测试分成三层并另配分层模型验收。单测覆盖句柄表、参数校验、序列状态机、KV 账本、MKW1/GIDX 解析、tokenizer 字节往返，以及 SSM conv tap 窗口序、ConvRing 因果窗口、qwen4 六类量化的 7 条真实块逐位 round-trip、HC 混合器零注入残差性质与缩放不变性、PLE n-gram hash 三组真实常数 golden，当前 80/80 通过（`docs/evidence/warning-gate-2026-12-09.log`、`qwen4-quant-kernels-2026-12-10.log`、`qwen4-p204-2026-12-10.log`）。端到端测试跑 0.8B 与 2B 两个配置，各在 GPU 与 sim 后端执行，比对算子、decoder block、generate 与 batch 的结果。真实权重测试用全量 MKW1 快照（0.8B 2,870 MB、2B 7,179 MB）重复这组比对，服务路径以 `engine_scope` 标注实际执行范围。模型级验收另分三层：L1 元数据（全盘 53 个逻辑模型）、L2 加载、L3 生成，3 个就绪模型全部 PASS，qwen4-35b 的 L1/L2 已 PASS（类型门 234→0），因前向实现中仍标 forward-pending（`tools/bench_models.ps1`，证据 `docs/evidence/model-tiers.log`）。端到端金标准对拍已落地于 hy-mt3 路径：外部 llama.cpp 参考实现驱动同一 GGUF 贪心采样，与引擎续写逐 token 比对，口径与近平局判据（logit 差 <0.05）写入证据日志（`docs/evidence/hymt3-m2-2026-12-10.log`）。所有输出保存在 `docs/evidence/`，关键行包括 `OVERALL`、`BLOCK OVERALL`、`generate: deterministic` 与 `batch: deterministic`。

## 模型运行情况

截至 2026-12-10，四个模型在本仓库真实权重路径上的运行状态如下（证据均在 `docs/evidence/`）：

| 模型 | 规模 / 架构 | 运行状态 | 关键证据 |
| --- | --- | --- | --- |
| Qwen3.8-0.8B-Distill-Q8_0 | 0.8B dense | 服务路径可读 + 确定性：France→` Paris, and the`、Japan→` Tokyo, and the`、Germany→` Berlin.`、`2 + 2 =`→` 4`，同提示重复运行逐位一致；bench 基线 `[15,1,198,2,3]` | `mvp-service-2026-12-10.log`、`c5-root-cause-2026-12-09.log` |
| Qwen3.5-2B-Q4_K_M | 2B dense | 全栈前向可读，MKW1 快照（7,179 MB）接通 | `quality-fixes-2026-12-08.log` |
| hy-mt3-30B-A3B | 30B MoE，hy_v3 48 层 | **服务路径可读 + 外部 oracle 逐 token 对拍 + 确定性**（下节详述） | `hymt3-m2-2026-12-10.log`、`hymt3-oracle-rawfull-bytes-2026-12-10.log` |
| Qwen4-35B-A3B (qwen4exp) | 35B MoE，41 层 | 元数据与形状契约 PASS（C1-META、C1-HCPLE、C2-DIMS），六类缺失量化核补齐（类型门 234→0），完整前向实现中（forward-pending） | `qwen4-p204-2026-12-10.log`、`qwen4-gidx-v3-2026-12-10.log` |

### hy-mt3 30B：可读性与外部金标准对拍

**服务路径输出可读且可复现。** HTTP `/v1/completions` 对提示 `The capital of France is` 的贪心续写为 `[13847, 13, 286, 628, 6801, 279]`，解码为 ` Paris.\n\nThe capital of`；同请求四次重复运行 token 逐位一致。

**续写结果与外部实现逐 token 对拍。** 对拍基准为 llama.cpp 分叉中的 hy-v3.cpp 参考实现驱动同一份 GGUF，`llama-cli` 贪心采样（`-s 1 --temp 0`）。对拍采用最小模板等效原始续写口径——默认 chat 模板会把 prompt 包裹为带特殊 token 的对话形式，与引擎接收的原始 token 路径不同，两种口径分别留档。结果：

- 主提示首个续写 token `13847`（`ĠParis`）与金标准逐位一致；
- 单 token 提示 `The` 的首个续写 token `317`（`il`）与金标准一致；
- 6 枚续写 token 中 5 枚文本一致，第 3 枚引擎为 `ĊĊ`（286）、oracle 为单 `Ċ`（185）——逐步 logits 实测差值 0.03274，低于 0.05 判据，定性为独立实现与 ggml 累加顺序的数值近平局，不构成语义缺陷。

**五个语义根因经 fork 源码一手证据定位并修复**，修复前服务输出为乱码重复（`ĠMartinez`×4），修复后可读：

1. RoPE 配对：HY_V3 在 fork 中归入 `LLAMA_ROPE_TYPE_NEOX` 组，引擎原用交错配对，改为 (i, i+hd/2)；
2. GEMV 权重布局：GGML 二维权重 ne0 为最快维，引擎原按转置读取，波及 q/k/v/投影与全部 FFN；
3. KV 缓冲层间 stride：48 层原共享同一窗口，高层覆写低层历史；
4. 注意力双重 softmax：预指数化后再次进入 softmax 内部指数化，pos≥1 分布被破坏（pos0 单元素恰为恒等，长期掩盖该缺陷）；
5. MoE 选择 bias 语义：fork 为先 sigmoid、bias 只加在 top-k 选择侧、专家权重取无 bias 概率，引擎原为 `sigmoid(logits+bias)` 双侧共用。

**门禁全绿。** `moon check --deny-warn` exit=0、`moon test` 80/80、`verify_all.ps1` 四阶段 PASS（含 selfcheck C1–C5 与 bench 基线回归）。

### 实测性能口径

| 模型 | 实测吞吐（debug 构建） | release 构建实测 | 说明 |
| --- | --- | --- | --- |
| 0.8B | 0.145 tok/s（bench 8-token，3 轮中位数，权重预热后；2026-12-12 复核） | 0.319 tok/s（3 轮中位数，权重预热后） | **纯 host 侧 FP32 编排**（实测：该路径强制 CPU 与默认同速，无 GPU 参与），有效带宽约 0.43 GB/s（debug）/ 0.96 GB/s（release）。注：该 bench 对页缓存敏感——冷缓存下 debug 档为 0.082 tok/s，权重预热后为 0.145 tok/s；12-08 曾记 0.205 tok/s，经 worktree A/B 证明为**机器状态差异而非代码回退**（旧提交今天编译同速 0.144 tok/s），故一律以「release 构建 + 3 轮中位数 + 预热后」为口径 |
| 2B | 0.088 tok/s（bench 8-token） | — | 同上 |
| hy-mt3 30B | 服务 decode 81–85 s/token（0.012 tok/s，4 次 POST 的 tpot）；CLI 单 token全前向约 46 s（= 40.1 s 前向 + 5.6 s LM head，单位为**秒/token**，非 tok/s） | CLI 单 token 全前向 26.4 s（层 19.6 s + LM head 6.9 s）；2026-12-12 复测 **25.1 s（层 17.3 s + LM head 7.3 s）**，top-10 与 debug 逐位一致 | 首 token 时间 345–497 s（ttft），其中 idle 5 分钟后的首个请求含 18.6 GB 权重懒加载——热态整请求（5-token 预填充 + 2 token）实测 381 s。瓶颈三层：hy_v3 前向为纯 MoonBit 标量 CPU 循环（未走 GPU 算子、无 SIMD）、量化核按需反量化无权重驻留、LM head 标量点积；GPU 化与向量化属后续阶段 |

## 技术路线说明

### 整体架构

系统分三层。最上层是 MoonBit 引擎核心，包含配置、接口、主循环、采样、序列、调度、KV cache、算子编排、模型前向、权重、执行上下文、验证和边界处理十三个部分，后续扩展为 29 个源文件模块（新增 SSM、MoE、tokenizer、服务、工作台、自洽性校验、qwen4exp 兼容层等）。中间层是原子 C ABI 桥接，共 52 个入口，分为 CUDA 驱动调用转发、文件与目录读写、驱动器枚举、loopback socket 与 GGUF 按需反量化五类。最下层是后端：Windows 上动态加载 `nvcuda.dll` 做 PTX JIT，或者执行 CPU sim。

这个分层让 GPU 相关的不确定性停在 ABI 边界以内。引擎策略、调度顺序和采样逻辑都在 MoonBit 里，可以用同一组测试覆盖两个后端。

### 模块划分

| 模块                      | 职责                                |
| ----------------------- | --------------------------------- |
| `api.mbt` / `table.mbt` | `ku*` 生命周期、参数打包、launch 校验、u64 句柄表 |
| `kernels.mbt`           | PTX 源码与同语义的 sim 算子                |
| `block.mbt`             | Tensor 编排、decoder block 前向、真实权重接入 |
| `runtime.mbt`           | 采样器、参数校验、xorshift64* PRNG         |
| `sequence.mbt`          | 序列状态机、KV 表、写时复制标记                 |
| `runner.mbt`            | 调度器、主循环、generate / generate_batch |
| `weights.mbt`           | MKW1 快照加载与 FNV-1a 校验              |
| `ssm.mbt` / `stack.mbt`  | SSM 完整层（conv1d、双套张量命名）与混合架构层编排、逐层 KV / RoPE |
| `moe.mbt` / `gemma4.mbt` / `hy_v3.mbt` | MoE 专家路由与 30B 级模型前向          |
| `full_forward.mbt` / `lazy_weights.mbt` | 全栈前向与按需权重加载             |
| `tokenizer.mbt`          | UTF-8 词表解码与 GPT-2 字节映射编解码          |
| `server.mbt` / `service.mbt` | OpenAI 兼容 HTTP/SSE 服务、metrics 与 engine_scope |
| `workbench.mbt` / `catalog*.mbt` / `discover.mbt` | 全盘扫描、分片归组、目录与模型发现 |
| `selfcheck.mbt`          | C1–C5 自洽性契约判定                    |
| `model_configs.mbt`     | 从 GGUF 头部导出的模型配置                  |
| `main.mbt`              | 算子、block、全引擎与真实权重 harness         |
| `ffi/`                  | 原子 C ABI stub 与 MoonBit 声明        |

MoonBit 源码 10,473 行（`src/` 下 29 个 `.mbt` 文件行数合计，含 test 块，不含生成的接口文件），达到赛事 10,000 行参考规模；主路径、异常路径和双后端比对全部接通。

### 大模型与智能体工具在开发中的作用

代码由参赛者与大模型协作合成，工程判断由参赛者负责。大模型承担初稿生成、样板代码补齐和测试框架搭建；架构边界、功能范围和验收标准由参赛者确定。

开发过程中出现过几类需要人工裁定的问题：句柄 id 与槽位错位、GQA 的 K/V 输入维度误用 `kv_dim`、host 侧 scatter 缺少上传、prompt 数组别名污染、GGUF offset 基准理解错误、Q6_K 布局中 scale 与 d 的排列、MKW1 的 `n_elems` 位宽。这些问题都靠逐阶段数值比对定位，没有依靠模型猜测。保留下来的依赖都经过来源核对。

验收时以日志为准，不以生成代码的多少为准。每次改动都要重跑单测和双后端一致性检查。

### 关键技术选型

- 用 MoonBit native 后端，不引入运行时依赖。
- 不依赖 CUDA Toolkit，直接通过 `nvcuda.dll` 做 PTX JIT，降低部署门槛；驱动不可用时回退到 sim。
- GGUF 不直接进引擎，先由 Python 标准库工具导出 MKW1 快照，把格式解析和数值校验留在可单独检查的环节。
- `head_dim=256`、`full_attn=6` 等参数从模型文件导出，配置与权重保持一致。
- 许可选 MIT；KUDA 与 EwokOS 是 Apache-2.0，项目只参考设计思路，不引入其代码。衍生自 ggml/llama.cpp 的实现细节以上游 MIT 声明落地：根目录 `LICENSE.ggml` 保存上游许可全文，`tools/export_gguf_weights.py` 与 `ffi/moonkuda_stub.c` 文件头附完整声明，README 第三方许可表逐项说明（提交 `7cde3ef`）。

## 风险分析与应对

| 风险               | 表现                               | 应对                                     |
| ---------------- | -------------------------------- | -------------------------------------- |
| 验收环境没有 NVIDIA 驱动 | GPU 路径无法启动                       | CPU sim 执行同一份 MoonBit 代码，用环境变量切换，结果可复现 |
| 驱动版本差异           | PTX JIT 行为不一致                    | kernel 保持最小集，失败时回退 sim，并保留逐阶段日志        |
| 权重快照体积大          | 无法随仓库分发                          | 快照不入库，提供导出脚本和校验方式，README 写明步骤          |
| 功能范围扩张           | SSM、量化 GEMM、PagedAttention 等不断加入 | 申报书明确边界，先保证已声明路径可构建、可运行、可复现            |
| 许可证合规            | 参考实现与上游代码混淆                      | README 单独列明参考来源和许可，代码独立实现，不复制上游文件；`LICENSE.ggml` 与分发文件头承载上游 MIT 声明 |
| 回复质量回归风险   | 前向语义缺陷曾导致 hy-mt3 输出乱码重复、0.8B 输出不可读 | hy-mt3 五根因已修并完成外部 oracle 逐 token 对拍，0.8B 根因 A/B 已修；`verify_all.ps1` 四阶段门禁与确定性复测守住回归；qwen4exp 因 fork 张量命名错位无外部 oracle，以 C1–C5 自洽契约验收（`docs/evidence/hymt3-m2-2026-12-10.log`、`c5-oracle.log`） |
| 性能口径被误读         | 实测 0.012–0.319 tok/s 远低于独显预期         | 逐模型标注**纯 host 侧 FP32 编排**（该路径无 GPU 参与，以强制 CPU 同速实验为证）、瓶颈位置（主机侧反量化与标量 GEMV），并单列 GPU 后端当前覆盖范围（算子级对拍）；真实权重路径的设备化列入引擎重写阶段。性能数字统一以「release 构建 + 3 轮中位数 + 权重预热后」记录，并对页缓存敏感性作显式标注，避免不可复现的历史读数被误读为回退 |

## 相关研究与实践基础

KUDA 是 EwokOS 中的 CUDA Driver API 源码级兼容层，位于 `projects/kuda`，上游仓库采用 Apache-2.0。它的价值在于把控制核心与 CPU 仿真后端并置，让同一套上层代码在两种后端上得到一致结果。MoonKUDA 借鉴了句柄式 API 风格和这种验证方式，但没有复制其代码。上游 KUDA 的 M0 阶段不含 PTX JIT，离线编译 cubin；本项目在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT，后端与平台假设不同。

NVIDIA CUDA 本体并未开源。开源的是第三方兼容层与驱动实现，项目 README 对此有明确说明。

权重格式方面，GGUF 与 llama.cpp 生态提供了成熟的量化存储方式。项目用 Python 标准库工具读取张量并做反量化 round-trip 校验，再把结果交给 MoonBit 加载器。工具链的这一层独立于引擎，便于单独检查。正确性判定采用项目自有的 C1–C5 自洽性契约，逐层数值对齐不作验收目标；llama.cpp 生态承担两级基线——10 处质量缺陷逐项对照其源码定位（`docs/evidence/quality-fixes-2026-12-08.log`），hy-mt3 五根因修复后进一步与 fork 中 hy-v3.cpp 参考实现做端到端贪心逐 token 对拍（`docs/evidence/hymt3-m2-2026-12-10.log`）。

MoonBit 官方的 fastcc 与 wasmoon 项目展示了大模型参与大型系统软件合成的做法。本项目沿用其中的基本约束：设计、边界和质量由人掌握，AI 用于加速实现。

## 个人背景与项目匹配度

参赛者长期在本地维护多个量化模型与运行环境，熟悉 GGUF 量化格式、Windows 驱动部署和模型参数校对。项目中几处关键修正来自实际运行暴露的问题：架构参数与模型文件不符、量化张量布局与预期不一致、双后端数值偏差。这些经历与项目需要处理的底层细节直接相关。

## 补充材料

- 仓库根目录 README 包含构建命令、真实权重导出步骤与功能边界说明
- 分层蓝图与契约：`docs/blueprints/L6-local-discovery-and-service.md`、`L7-full-stack-and-moe.md`、`L8-workbench-and-moe-intake.md`、`self-consistency-contract.md`
- 验收证据：`docs/evidence/`（`model-tiers.log`、`quality-fixes-2026-12-08.log`、`workbench-and-moe.log`、`selfcheck.log`、`hymt3-m2-2026-12-10.log`、`hymt3-oracle-rawfull-bytes-2026-12-10.log`、`qwen4-p204-2026-12-10.log` 及双后端 e2e 日志）
- 许可声明：根目录 `LICENSE`（MIT）与 `LICENSE.ggml`（ggml/llama.cpp 上游声明）
- 双仓库同步：GitHub 与 GitLink 均在提交 `90d4b0e`
