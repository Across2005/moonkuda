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

本地跑模型时，推理引擎的核心逻辑通常落在 C/C++/Rust等传统语言，MoonBit一般只负责配置和控制，未能充分开发冷启动迅速、占用内存小、算力还算可观以及端云协同的优势。MoonKUDA 把这件事反过来：配置、句柄生命周期、算子目录、PTX 装载、decoder block 前向、采样、序列状态机、连续批处理、KV 账本和量化权重解析都由 MoonBit 实现。C 侧只保留三个原子 ABI，负责动态加载 `nvcuda.dll`、查询文件精确大小、单次读取文件，不承载任何引擎策略。

GPU 路径通过 `nvcuda.dll` 发射 PTX JIT 生成的 kernel。没有 NVIDIA 驱动时，CPU sim 后端执行同一份 MoonBit 代码，两条路径逐阶段比对数值。项目自带 GGUF 量化张量导出器与 MKW1 快照加载器，能加载 Q8_0、Q4_K、Q5_K、Q6_K 反量化后的张量。

参赛者可以用它做两件事：在 MoonBit 中验证推理核心的每一步数值，或者在无 GPU 机器上跑出与 GPU 一致的结果，作为后续接入 harness 的推理底座。

## 项目目标与应用场景

MoonBit 生态缺少一个把调度、算子和权重路径都放在语言侧的小型推理核心，现有的本地推理方案大多把 MoonBit 当作外层胶水。项目走另一条路径。用 MoonBit 的类型和模块边界管理引擎状态，把不稳的部分收敛到几个可替换的 ABI 上。

主要场景是本地运行 0.8B 到 2B 量级的量化模型，以及为 Agent harness 提供可复现的推理后端。同一输入在 GPU 与 CPU 上得到相同 token，便于定位问题。项目本身也可以当作 MoonBit 系统编程案例，展示句柄表、状态机、批次调度与 FFI 边界如何组织。后续开发将进一步拓展参数上限

## 核心功能范围

### 已实现

- 算子目录：`vec_add`、`vec_mul`、`vec_scale`、`silu`、`rope`、`gelu`、`rmsnorm`、`softmax`、`gemv`，每个算子都有 PTX 与 CPU sim 孪生实现。
- decoder block 前向：pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差连接，GPU 与 sim 逐阶段比对。
- 引擎循环：配置驱动，支持 greedy、temperature、top-p 采样，EOS 与 max_tokens 停止，序列状态机，KV 分块账本，前缀共享与写时复制。
- 连续批处理：多请求各自持有 PRNG，请求到达顺序不影响输出；KV 耗尽时显式终止并回收。
- 权重加载：从真实 GGUF 反量化导出 MKW1 快照，MoonBit 侧解析并做 FNV-1a 校验；有快照时 embedding 与 LM head 走真实张量。
- 双模型配置：Qwen3.8-0.8B-Distill-Q8_0 与 Qwen3.5-2B-Q4_K_M 的维度参数由本地 GGUF 头部导出，避免手写配置与模型文件脱节。

### 功能边界

- qwen35 是 SSM 与 attention 混合架构，项目只覆盖纯全注意力层（如 `blk.3`），SSM 层未实现。
- 融合 `attn_q` 的 gate 半段会加载但不参与计算；QK-norm 按每个 256 维子段施加。
- 没有量化 GEMM、tensor-core 或 FlashAttention，attention 仍按逐 head GEMV 编排。
- KV 块表与写时复制属于管理层，device 侧 PagedAttention、抢占换出与 CUDA Graph 未实现。
- 权重快照只导出首个纯全注意力层与少量 embedding / output 行，不是完整模型推理。
- 常驻 OpenAI 兼容 API 与 SSE 服务不在当前交付范围内，引擎以库和命令行 harness 形式提供。

### 使用方式

仓库根目录是 MoonBit 包，构建不需要 CUDA Toolkit。GPU 路径另需 Windows 与 NVIDIA 驱动。

```bash
moon check --target native
moon test --target native          # 50/50 通过

moon build --target native
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/moonkuda.exe

# 驱动可用时走 GPU 路径
./_build/native/debug/build/moonkuda.exe
```

使用真实权重时，先编辑 `tools/export_gguf_weights.py` 顶部的模型路径，运行导出脚本生成 MKW1 快照，再设置 `MOONKUDA_WEIGHTS` 环境变量运行。README 列出了完整命令与预期输出。

### 测试规划

测试分成三层。单测覆盖句柄表、参数校验、序列状态机、KV 账本和 MKW1 解析，当前 50/50 通过。端到端测试跑 0.8B 与 2B 两个配置，各在 GPU 与 sim 后端执行，比对算子、decoder block、generate 与 batch 的结果。真实权重测试再用导出的 MKW1 快照重复这组比对。所有输出保存在 `docs/evidence/`，关键行包括 `OVERALL`、`BLOCK OVERALL`、`generate: deterministic` 与 `batch: deterministic`。

## 技术路线说明

### 整体架构

系统分三层。最上层是 MoonBit 引擎核心，包含配置、接口、主循环、采样、序列、调度、KV cache、算子编排、模型前向、权重、执行上下文、验证和边界处理十三个部分。中间层是原子 C ABI 桥接，只有动态库加载、文件大小查询、单次文件读取三个入口。最下层是后端：Windows 上动态加载 `nvcuda.dll` 做 PTX JIT，或者执行 CPU sim。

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
| `model_configs.mbt`     | 从 GGUF 头部导出的模型配置                  |
| `main.mbt`              | 算子、block、全引擎与真实权重 harness         |
| `ffi/`                  | 原子 C ABI stub 与 MoonBit 声明        |

MoonBit 源码约 3,900 行，不含生成的接口文件和测试夹具。规模低于赛事建议的 10,000 行参考值，但主路径、异常路径和双后端比对都已接通。

### 大模型与智能体工具在开发中的作用

代码由参赛者与大模型协作合成，工程判断由参赛者负责。大模型承担初稿生成、样板代码补齐和测试框架搭建；架构边界、功能范围和验收标准由参赛者确定。

开发过程中出现过几类需要人工裁定的问题：句柄 id 与槽位错位、GQA 的 K/V 输入维度误用 `kv_dim`、host 侧 scatter 缺少上传、prompt 数组别名污染、GGUF offset 基准理解错误、Q6_K 布局中 scale 与 d 的排列、MKW1 的 `n_elems` 位宽。这些问题都靠逐阶段数值比对定位，没有依靠模型猜测。保留下来的依赖都经过来源核对。

验收时以日志为准，不以生成代码的多少为准。每次改动都要重跑单测和双后端一致性检查。

### 关键技术选型

- 用 MoonBit native 后端，不引入运行时依赖。
- 不依赖 CUDA Toolkit，直接通过 `nvcuda.dll` 做 PTX JIT，降低部署门槛；驱动不可用时回退到 sim。
- GGUF 不直接进引擎，先由 Python 标准库工具导出 MKW1 快照，把格式解析和数值校验留在可单独检查的环节。
- `head_dim=256`、`full_attn=6` 等参数从模型文件导出，配置与权重保持一致。
- 许可选 MIT；KUDA 与 EwokOS 是 Apache-2.0，项目只参考设计思路，不引入其代码。

## 风险分析与应对

| 风险               | 表现                               | 应对                                     |
| ---------------- | -------------------------------- | -------------------------------------- |
| 验收环境没有 NVIDIA 驱动 | GPU 路径无法启动                       | CPU sim 执行同一份 MoonBit 代码，用环境变量切换，结果可复现 |
| 驱动版本差异           | PTX JIT 行为不一致                    | kernel 保持最小集，失败时回退 sim，并保留逐阶段日志        |
| 权重快照体积大          | 无法随仓库分发                          | 快照不入库，提供导出脚本和校验方式，README 写明步骤          |
| 功能范围扩张           | SSM、量化 GEMM、PagedAttention 等不断加入 | 申报书明确边界，先保证已声明路径可构建、可运行、可复现            |
| 许可证合规            | 参考实现与上游代码混淆                      | README 单独列明参考来源和许可，代码独立实现，不复制上游文件      |

## 相关研究与实践基础

KUDA 是 EwokOS 中的 CUDA Driver API 源码级兼容层，位于 `projects/kuda`，上游仓库采用 Apache-2.0。它的价值在于把控制核心与 CPU 仿真后端并置，让同一套上层代码在两种后端上得到一致结果。MoonKUDA 借鉴了句柄式 API 风格和这种验证方式，但没有复制其代码。上游 KUDA 的 M0 阶段不含 PTX JIT，离线编译 cubin；本项目在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT，后端与平台假设不同。

NVIDIA CUDA 本体并未开源。开源的是第三方兼容层与驱动实现，项目 README 对此有明确说明。

权重格式方面，GGUF 与 llama.cpp 生态提供了成熟的量化存储方式。项目用 Python 标准库工具读取张量并做反量化 round-trip 校验，再把结果交给 MoonBit 加载器。工具链的这一层独立于引擎，便于单独检查。

MoonBit 官方的 fastcc 与 wasmoon 项目展示了大模型参与大型系统软件合成的做法。本项目沿用其中的基本约束：设计、边界和质量由人掌握，AI 用于加速实现。

## 个人背景与项目匹配度

参赛者长期在本地维护多个量化模型与运行环境，熟悉 GGUF 量化格式、Windows 驱动部署和模型参数校对。项目中几处关键修正来自实际运行暴露的问题：架构参数与模型文件不符、量化张量布局与预期不一致、双后端数值偏差。这些经历与项目需要处理的底层细节直接相关。

## 补充材料

- 仓库根目录 README 包含构建命令、真实权重导出步骤与功能边界说明
