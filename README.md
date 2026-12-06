# MoonKUDA

用 MoonBit 写的本地推理引擎核心：MoonBit 负责配置、句柄生命周期、算子目录、PTX 装载、decoder block 前向、采样、序列状态机、连续批处理与 KV 账本；C 文件只保留原子 ABI 桥接（动态加载 `nvcuda.dll`、文件精确大小查询、单次文件读取），不承载引擎策略。

GPU 路径通过 `nvcuda.dll` 做 PTX JIT 并发射 kernel；无 GPU 或驱动不可用时用同语义的 CPU sim 后端跑同一份 MoonBit 代码。项目自带真实 GGUF 量化权重导出器与 MKW1 快照加载器，可加载 Q8_0 / Q4_K / Q5_K / Q6_K 反量化后的张量。

## 与 KUDA 的关系

本项目**明确参考了 KUDA**：

- 上游：EwokOS 中的 CUDA Driver API 源码级兼容层，位于 `projects/kuda`，仓库 <https://github.com/MisaZhu/ewokos>，整体采用 Apache-2.0。
- 参考内容：`ku*` 前缀的句柄式 API 风格、控制核心与 CPU 仿真后端并置的分层思想，以及“同一套上层代码在 GPU / CPU 后端上得到一致结果”的验证方式。
- **未复制 KUDA 的源代码**；本仓库的代码为独立实现，采用 MIT 许可。
- 差异：上游 KUDA 的 M0 范围不含 PTX JIT（离线编译 cubin）；MoonKUDA 在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT，后端与平台假设不同。
- 术语澄清：NVIDIA CUDA 本体并未开源；开源的是第三方兼容层与驱动实现。

详细取舍见 `docs/2026-12-06-moonkuda-delivery.md` 第 1 节。

## 已实现

- 算子目录：`vec_add` / `vec_mul` / `vec_scale` / `silu` / `rope` / `gelu` / `rmsnorm` / `softmax` / `gemv`，每个算子均有 PTX 与 sim 孪生实现。
- decoder block：pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差；GPU 与 sim 逐阶段比对。
- 引擎循环：配置驱动、greedy / temperature / top-p 采样、EOS / max_tokens 停止、序列状态机、KV 分块账本、前缀共享与写时复制。
- 连续批处理：多请求独立 PRNG，请求到达顺序不影响 token；KV 耗尽显式终止并回收。
- 权重：从真实 GGUF 反量化导出 MKW1 快照，MoonBit 侧解析并做 FNV-1a 校验；有快照时 embedding 与 LM head 走真实张量。
- 双模型配置：Qwen3.8-0.8B 与 Qwen3.5-2B 的 `dim` / `ffn` / `head_dim=256` / `n_heads=8` / `n_kv_heads=2` / `full_attn=6` / `eps=1e-6`。

## 目录

```
api.mbt             ku* 生命周期、参数打包、launch 校验
table.mbt           u64 句柄表
kernels.mbt         PTX 源与 sim 算子
block.mbt           Tensor 编排、decoder block 前向、真实权重接入
runtime.mbt         采样器、参数校验、PRNG
sequence.mbt        序列状态机、KV 表、COW 标记
runner.mbt          调度器、主循环、generate / generate_batch
weights.mbt         MKW1 快照加载与校验
main.mbt            算子 / block / 全引擎 / 真实权重 e2e harness
ffi/                原子 C ABI stub 与 MoonBit 声明
tools/              GGUF 配置与量化张量导出（Python 标准库）
docs/               蓝图、交付报告、证据日志
tests/fixtures/     MKW1 加载器单测夹具
```

`docs/` 内的蓝图与报告保留原工作区视角的路径写法：原 `tir-moon/moonkuda/` 对应本仓库根目录，原 `docs/evidence/moonkuda/` 对应本仓库 `docs/evidence/`。

## 快速开始

需要 MoonBit 工具链；GPU 路径另需 Windows + NVIDIA 驱动（`nvcuda.dll`）。

```bash
# 类型检查 / 单测（不需要 GPU）
moon check --target native
moon test --target native          # 50/50

# CPU sim 端到端
moon build --target native
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/moonkuda.exe

# GPU 端到端（驱动可用时）
./_build/native/debug/build/moonkuda.exe
```

筛选结果可加 `| grep -E "OVERALL|BLOCK OVERALL|generate:|batch:"`。

### 使用真实权重

权重快照体积较大，仓库不包含 `.bin` 文件。需要自行导出：

1. 编辑 `tools/export_gguf_weights.py` 顶部 `MODELS`，把 `path` 指向本地 GGUF 文件。
2. 运行 `python tools/export_gguf_weights.py`，生成 `docs/evidence/moonkuda/weights/{key}.bin`；脚本会用 `ggml-base.dll` 的 `ggml_quantize_chunk` 做反量化 round-trip 校验。
3. 运行：

```bash
MOONKUDA_WEIGHTS=docs/evidence/moonkuda/weights/qwen08b.bin \
  ./_build/native/debug/build/moonkuda.exe
```

可见 `WEIGHTS: loaded ...`、`REAL WEIGHTS BLOCK OVERALL: PASS`、`REAL LM HEAD ... deterministic=PASS`。

模型配置可用 `python tools/export_model_configs.py [输出路径]` 从 GGUF 重新生成，默认覆盖仓库根目录的 `model_configs.mbt`。

## 验证

- `moon test --target native`：50/50 通过。
- 标准基线四组：0.8B / 2B × GPU / sim，`OVERALL`、`BLOCK OVERALL`、`generate: deterministic`、`batch: deterministic` 全 PASS。
- 真实权重四组：同上八项全 PASS，GPU 与 sim token 一致。
- 证据日志在 `docs/evidence/`，含算子、decoder block、全引擎与真实权重各阶段输出。

## 明确边界

- qwen35 是 SSM + attention 混合架构；本仓库只覆盖纯全注意力层（如 `blk.3`），SSM 层未实现。
- 融合 `attn_q` 的 gate 半段会加载但不参与计算；QK-norm 按每个 256 维子段施加。
- 无量化 GEMM / tensor-core / FlashAttention；attention 仍按逐 head GEMV 编排。
- KV 块表与写时复制是管理层；device 侧 PagedAttention、抢占换出与 CUDA Graph 未实现。
- 权重快照只导出首个纯全注意力层与少量 embedding / output 行，不是完整模型推理。

## 许可

MIT，详见 `LICENSE`。上游 KUDA / EwokOS 为 Apache-2.0，本项目仅参考其设计思想，不包含其代码。
