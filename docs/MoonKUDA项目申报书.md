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

本地推理引擎的核心逻辑通常落在 C/C++，MoonBit 只被当作外层胶水。MoonKUDA 把这件事反过来：调度、采样、序列状态机、KV 账本、权重解析与算子编排全部在 MoonBit 内实现，C 侧只保留 100 个无策略的原子 ABI 入口。引擎通过 `nvcuda.dll` 直接做 PTX JIT，不依赖 CUDA Toolkit；量化模型直接把 GGUF 原始量化字节送进显存，反量化在设备端融合 GEMV 核内完成。

本项目的立场是：每一步数值都可验证。GPU kernel 与 MoonBit 孪生实现逐算子对拍，端到端与外部 llama.cpp 参考实现逐 token 对拍，权重进出显存逐字节比对。0.8B、2B、hy-mt3 30B 等模型的 CLI/服务路径与数值验证记录保留在 `docs/evidence/`，并通过 `selfcheck` C1–C5 自洽性契约。

## GPU 成果

设备侧算子与 GPU 路径已从早期 13 个 PTX kernel 扩展到多模型完整执行：

**基础与量化融合算子逐位对拍。** 9 个通用 PTX 算子（向量加乘缩放、silu、gelu、rope、rmsnorm、softmax、gemv）+ Q4_0/Q8_0/Q5_0/Q4_K/Q5_K/Q6_K/BF16/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M 融合 GEMV（含设备查表）+ qwen4exp SSM delta / HC 小算子 + Muse interleaved RoPE / attention gate；均与 MoonBit 孪生实现、ggml 权威实现或独立参考对拍。

**0.8B 模型整体驻留显存，逐字节无损。** 284 个张量共 800,881,920 B（763.8 MiB）的原始量化字节直传设备，不解量化、不落 F32，逐字节回读比对 0 差异；6 个注意力层的 KV cache 与 18 个 recurrent 层的 SSM 状态同在设备。

**设备能力实测基准。** 设备内拷贝带宽 147.4 GB/s（128 MiB）/ 137.9 GB/s（512 MiB），pinned 主机到设备 26.4 GB/s（CUDA event 计时）；native debug 下 qwen35 0.8B 设备层循环测试 `P1-9b PERF` 实测约 60 tok/s。

**已落地的 GPU 路径。** qwen35/qwen08b 设备层循环与生成、hy_v3 30B 主机/GPU（`hy_forward_build` + `hy_generate_dev`）、qwen4exp GPU 加速前向（融合 GEMV + 异步切片预取 + SSM delta 设备状态，已实现 QSA k-pool indexer 长上下文）、Gemma4/MedGemma 批处理 prefill + FlashAttention + paged KV、MiniCPM5/DSpark GPU 投机解码、Nanbeige Q8_0 GPU looped（层常驻 + NVMe 预取）、Muse-Glimmer 1.5 30B 52 层 GPU 路径（chunk=32 批处理 prefill）。实测与演进见 `README.md`、`docs/runtime-model-sizes.md` 与 `docs/evidence/l37-*.log`–`l45-*.log`。

## 引擎实现

### 引擎核心（MoonBit，119 个非测试源文件，42,346 行；`tools/check_l42_rules.py` 口径）

| 组件 | 实现内容 |
|---|---|
| 架构描述器 | 层类型序列、GQA 映射、RoPE、SSM 参数、embedding 绑定关系全部从 GGUF 元数据推导，不硬编码模型名；张量按「角色 + 候选名」解析，融合 qkv+gate 投影与分离式 q/k/v、beta/alpha 融合与拆分两种形态都支持 |
| GGUF 读取器 | 直接解析 GGUF 头与张量索引（本模型的 metadata 块含 tokenizer 词表，达 10.4 MiB），逐字节边界检查，越界返回解析失败而非崩溃 |
| 分层驻留器 | 原始量化字节直传显存；上传经 pinned 缓冲与流序异步拷贝，逐张量同步防复用竞争 |
| 设备端状态 | KV cache 与 SSM 状态按层分配、按请求隔离；请求失败不污染下一次请求 |
| 传输层 | pinned 主机内存、流序异步双向拷贝、设备间拷贝、event 同步；GPU 路径需驱动，CPU sim 后端可执行同一套 MoonBit 逻辑（`MOONKUDA_FORCE_SIM=1` 强制） |
| 既有引擎 | decoder block 前向、greedy/temperature/top-p 采样、序列状态机、连续批处理、权重快照与直连索引、OpenAI 兼容 HTTP/SSE 服务、全盘模型工作台 |

### 数值正确性的工程保障

三个「不报错但算错」的缺陷在本轮开发中被对拍机制逐个钉住：pinned 缓冲复用与异步拷贝竞争（长度与总量都正确，但每个权重都是脏数据）；GGUF 按字典序存层号（0,1,10,11,…，按文件位置建层表会让第 15 层拿到第 1 层的结构）；本架构无独立的前馈归一化（该归一化与注意力后归一化共用同一张量）。同类方法此前定位了 hy-mt3 30B 前向的五个语义根因（RoPE 配对、GEMV 转置、KV 层间 stride、双重 softmax、MoE bias 语义）与 0.8B 的十处数值缺陷，全部对照 llama.cpp/ggml 源码修复并经对拍验证。

## 主机路径基线（对照）

主机 FP32 CLI 参考路径仍保留用于逐阶段对拍与无设备场景：0.8B 主机路径 0.319 tok/s（release，3 轮中位）、hy-mt3 30B 单 token 全前向 25.1 s（层 17.3 s + LM head 7.3 s），top-10 与 debug 构建逐位一致。历史 12-12 审计中 GPU 档与强制 CPU 档同速（0.31220 tok/s）只反映当时 CLI host 路径，不代表当前设备层路径；当前设备路径与各模型 GPU 入口见上节与 `README.md`。

## 当前状态与版本边界

- 已完成：架构描述驱动的引擎骨架、边界安全 GGUF/MKT1/GIDX 解析、分层驻留器与 WeightPlane、设备端状态、基础/量化融合/批处理/FlashAttention/paged KV PTX kernel 及对拍、带宽基准；qwen35/qwen08b 设备层循环与生成、hy_v3 30B 主机/GPU 前向、qwen4exp GPU 加速前向（QSA k-pool indexer 长上下文（dense 预算 + top-k 池选择 + tail））、Gemma4/MedGemma 批处理 prefill + FlashAttention + paged KV、MiniCPM5/DSpark GPU 投机解码、Nanbeige Q8_0 GPU looped、Muse-Glimmer 1.5 30B GPU 路径（含 chunk=32 批处理 prefill）；专用 GPU 路径已接入 ModelRunner 的 HTTP 服务与 workbench（`Qwen4Gpu`/`Gemma4Gpu`/`MuseGpu`/`NanbeigeGpu` 与 `GpuPtx` 下 MiniCPM5 GPU）。
- 当前版本未包含：qwen4exp/hy-mt3 批量 prefill/FlashAttention、其余模型设备侧 PagedAttention、CUDA Graph、更多模型权重导出/量化。
- GPU 推理上线：Qwen4Gpu、Gemma4Gpu、MuseGpu、NanbeigeGpu 与 SigmoidMoe（hy_v3 GPU / `GpuPtx` 下 MiniCPM5 GPU）均通过 `ModelRunner` 暴露给 HTTP `serve` 与 workbench；DSpark 双模型投机对（`m5dspark`/`m5dsparkgpu`）仍以 CLI 运行。
- 当前边界：HTTP `serve` 通过 ModelRunner 提供 service-ready 的 HostDecoder/SigmoidMoe/Qwen4Gpu/Gemma4Gpu/MuseGpu/NanbeigeGpu 路径（`GpuPtx` 下 MiniCPM5 走 GPU target）；DSpark 双模型投机路径以 CLI 为准；Qwen3.8-0.8B / Qwen3.5-2B 的 GPU 推理实现已完整入库并由引擎测试 `P1-x` 验收，服务入口为主机 `HostDecoder`。
- 版本说明：论文撰写与投稿所基于的仓库基线为提交 `247eb4ee02e7b58a4ae17551e5a77f4304398ea3`（2026-12-22，L45 P3c，`moon.mod` 0.1.0），早于当前最终版本 `0.1.8`；论文中的实测数据对应撰写时版本，仓库当前内容对应最终版本。

质量门禁：`moon check --target native --deny-warn`、`moon build --target native`、`moon test --target native --no-parallelize` **180/180**、`tools/check_l42_rules.py` **PASS（119 源文件 / 42,346 行，0 违规）**；全引擎审查证据 `docs/evidence/l45-p5-engine-audit-2026-12-24.log` 与 `docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log`。

## 使用方式与补充材料

构建与测试只需 MoonBit 工具链；GPU 路径另需 Windows 与 NVIDIA 驱动（`nvcuda.dll`），无驱动时可用 CPU sim 后端（`MOONKUDA_FORCE_SIM=1`）运行同一套 MoonBit 控制逻辑。

- 架构与验收细节见仓库蓝图表与 `docs/evidence/`；L42/L43 为树状引擎与统一运行时蓝图，L45 为最新 Tier1/prefill/FlashAttention/paged KV 优化路径，历史 L14 蓝图保留背景
- 许可：MIT；ggml/llama.cpp 衍生实现细节以上游 MIT 声明落地
- 双仓库同步：GitHub 与 GitLink（`main` 分支）
