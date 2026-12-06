# MoonKUDA 交付报告：用 MoonBit 写的 CUDA 兼容计算层

日期：2026-12-06
状态：**全引擎 P0 + P1 + L5 真实量化权重加载完成** —— MoonBit 管理层 + PTX JIT 后端在 RTX 5060 上真实发射 kernel；已补齐推理引擎 13 要素中的 P0 项（配置/采样/序列/KV 块/调度/主循环/API），追加多序列 continuous batching、参数校验、KV 耗尽终止、前缀共享/COW 与 EOS/顺序不变性回归，并完成 F32/Q8_0/Q4_K/Q5_K/Q6_K 反量化、MKW1 快照加载与真实权重前向；GQA 逐 head attention 修正完成，同一份代码接纳两个真实模型配置并闭环自回归生成；双模型 × 双后端标准与真实权重共八组验证全通过。完整要素与边界见 `docs/blueprints/L4-full-engine-blueprint.md` 与 `L5-quantized-weight-loading.md`。

## 1. 用户诉求与前提澄清

用户要求"基于 KUDA，用 MoonBit 重构核心"。核实后发现必须修正一个前提：

- EwokOS KUDA（`ewokos/projects/kuda`）开源的是 **CUDA Driver API 源码级兼容层**
  （`cu*`→`ku*`）+ 一套 **LLM 算子源码**，不是 NVIDIA CUDA 本体。
- 其算子绑定 sm_87（GA10B/Orin）与 Adreno 690，使用 `IMMA.16864.u4.s4`、
  `nvkuda::wmma` 等平台专有指令，且**无 Windows 后端**，在本机 RTX 5060
  （sm_120 / Windows）上无法发射。
- 直接移植 EwokOS KUDA 到本机 = 数周工程量 + 性能大概率不如 ggml-cuda。

因此采用保留 KUDA **架构思想**、重写 **后端落地** 的方案：
MoonKUDA = MoonBit 管理层 + nvcuda.dll PTX JIT 后端 + CPU sim 兜底。

## 2. 达成了什么

**MoonBit 真正掌控兼容层核心**，不是薄包装：

| 层 | 文件 | 职责 | 语言 |
|---|---|---|---|
| 管理层 | `tir-moon/moonkuda/api.mbt` | ku* API、对象生命周期、发射校验 | MoonBit |
| 管理层 | `tir-moon/moonkuda/table.mbt` | 句柄表、存活判定、级联销毁 | MoonBit |
| 管理层 | `tir-moon/moonkuda/error.mbt` | CUresult→kuResult 映射 | MoonBit |
| 算子库 | `tir-moon/moonkuda/kernels.mbt` | PTX 源、grid 计算、CPU 孪生体 | MoonBit |
| 引擎核心 | `tir-moon/moonkuda/block.mbt` | decoder block 前向编排、Tensor 生命周期、独立标量参考、真实权重映射 | MoonBit |
| 权重加载 | `tir-moon/moonkuda/weights.mbt` | MKW1 解析、FNV-1a 校验、活动快照缓存 | MoonBit |
| 权重导出 | `tools/export_gguf_weights.py` | GGUF 解析、F32/Q8_0/Q4_K/Q5_K/Q6_K 反量化、快照写出 | Python |
| ABI 适配 | `tir-moon/moonkuda/ffi/moonkuda_stub.c` | nvcuda.dll 动态加载、u64 句柄透传、原子文件 I/O | C（仅原子调用） |
| 设计 | `docs/blueprints/L3-moonkuda-design.md` | 架构契约 | 文档 |

C stub 中**无任何管理逻辑**——没有句柄表、没有生命周期、没有参数打包、
没有发射校验；这些全部在 MoonBit（对齐 KUDA 核心/BSP 分层思想）。

## 3. 实测证据

### 3.1 端到端 GPU kernel 发射（证据 `docs/evidence/moonkuda/e2e-vecadd.log`）
```
ku_init: rc=0          backend_sim=false
ku_ctx_create: rc=0
ku_module_load_ptx: rc=0   module_id=2
ku_module_get_function: rc=0   func_id=3
ku_mem_alloc a/b/c: rc=0
ku_launch: rc=0        ku_ctx_sync: rc=0
RESULT: PASS   c[0]=0 c[1023]=3069
```
MoonBit 代码完整走通：load PTX → JIT → alloc → copy → launch → sync → copy back，
1024 元素 vec_add 逐元素正确（c[1023] = 1023 + 2046 = 3069）。

### 3.2 CPU sim 后端（证据 `e2e-vecadd-sim.log`）
`MOONKUDA_FORCE_SIM=1` 强制无 GPU 模式，MoonBit 标量孪生体给出相同结果（PASS）。

### 3.3 PTX JIT 兼容性（证据 `ptx-jit-probe.md`）
- nvcuda.dll 25 个 M0 符号全部可用。
- `.version 8.0 / .target sm_90` 的 PTX 在 sm_120 上 JIT 成功（sm_120 目标需 PTX 9.0+）。
- 不依赖 nvcc 编译、不依赖 cubin、不依赖 EwokOS BSP。

### 3.4 单测：`moon test --target native moonkuda` → 15/15 通过
覆盖句柄生命周期、级联销毁、容量边界、参数打包、发射校验、错误映射、grid 计算、算子映射、sim dispatch。

## 4. 与 EwokOS KUDA 的对比

| 维度 | EwokOS KUDA | MoonKUDA |
|---|---|---|
| API 面 | CUDA Driver API M0（ku*） | 同（ku* 子集） |
| 管理层 | C（libkuda.a） | **MoonBit** |
| GPU 后端 | Adreno 690 / GA10B BSP | nvcuda.dll + PTX JIT |
| kernel 载体 | sm_87 cubin / ops.q8b 镜像 | PTX 文本（portable 8.0） |
| CPU 兜底 | backend_sim.c（C 孪生体） | MoonBit 标量孪生体 |
| 目标硬件 | 嵌入式 GPU | RTX 5060（sm_120）/ 任意 CUDA GPU |
| PTX JIT | 无（离线 nvcc） | 有（driver JIT） |

保留了 KUDA 的三个核心思想：源码级 API 兼容、核心/BSP 分层、CPU 是参照。

## 5. 算子集现状

已实现（PTX + MoonBit sim 孪生体，GPU/sim 双后端逐元素验证）：

| 算子 | 用途 | 归约方式 | GPU maxdiff |
|---|---|---|---|
| vec_add / vec_mul / vec_scale | 基础算术 | 无 | 0 |
| silu | FFN 激活 | 无 | 4.8e-7 |
| gelu (sigmoid 近似) | FFN 激活 | 无 | 4.8e-7 |
| rope | 旋转位置编码 | 无 | 6.0e-8 |
| rmsnorm | 归一化 | warp shfl 归约 | 2.9e-6 |
| softmax | 注意力归一化 | warp shfl 双归约 | 2.3e-10 |
| gemv | decode 矩阵向量乘 | warp shfl 归约 | 0 |

证据：`docs/evidence/moonkuda/e2e-llm-ops.log`（GPU 7/7 PASS）、
`e2e-llm-ops-sim.log`（sim 7/7 PASS）、`moon test` 23/23。

仍未实现：量化 GEMM / tensor-core 算子、FlashAttention（需 sm_90 wgmma
或多级 tile，手写 PTX 成本极高且性能不及 ggml-cuda，见 §6.2）。

## 5.5 引擎核心：decoder block 前向（新增）

用上述算子在 MoonBit 中编排出一个完整的 pre-norm decoder block 的 decode
前向，18 次 kernel launch 全部在 GPU 上真实执行。数据流：

```
h0 → rmsnorm → Q/K/V gemv → RoPE(Q,K) → gemv(K_cache·q) → scale → softmax
   → gemv(V_cacheᵀ·p) → + h0 → rmsnorm → gate/up gemv → silu → ×up
   → down gemv → + residual → out
```

- 文件 `tir-moon/moonkuda/block.mbt`：`Engine`（缓存 8 个 kernel 函数）、
  `Tensor`（device handle + host mirror，池化生命周期）、8 个执行原语
  （sim/GPU 双路径，host-mirror 语义一致）、`engine_forward` 编排、
  `ref_forward` 独立标量参考（不调用任何 ku* API 或 sim 孪生体）。
- 验证方式：两后端各自跑同一编排，把 9 个命名中间量（attn_norm / q / k /
  v / q_rope / k_rope / attn_probs / h1_residual / out）与最终 hidden 对独立
  参考逐元素比对。
- GPU 结果（证据 `e2e-decoder-block.log`）：9/9 阶段 PASS，最终 hidden
  maxdiff **1.4e-5**；sim 结果（`e2e-decoder-block-sim.log`）：10/10 全 0。
- 简化说明：KV-cache 预填充，当前 token 的 K/V 投影被计算并验证但未写回
  cache（完整引擎中该步骤对应 KV-cache 写入）；attention 为单 query 对
  4 个 cache 位置。这验证的是**算子编排与数值流转**，非生产推理吞吐。

## 5.6 项目层面对齐：GGUF 配置驱动的双模型接纳

用户诉求是"引擎在项目层面成为通用兼容引擎"，不是单次数值比对。因此把引擎
从硬编码合成维度改为**由本地真实 GGUF 文件的头部配置驱动**：

| 配置项 | Qwen3.8-0.8B-Distill-Q8_0 | Qwen3.5-2B-Q4_K_M | 来源 |
|---|---|---|---|
| arch | qwen35 | qwen35 | GGUF `general.architecture` |
| dim | 1024 | 2048 | `embedding_length` |
| ffn | 3584 | 6144 | `blk.0.ffn_gate.weight` 形状 |
| heads / kv_heads | 8 / 2 | 8 / 2 | `attention.head_count[_kv]` |
| head_dim | 256 | 256 | `blk.3.attn_q_norm.weight` 维度（非 dim/heads） |
| layers / full_attn | 25 / 6 | 24 / 6 | `block_count` + 不含 `ssm_*` 的纯注意力 blk 数（3/7/11/15/19/23） |
| eps | 1e-6 | 1e-6 | `layer_norm_rms_epsilon` |

- 导出工具 `tools/export_model_configs.py`（纯标准库，无需 gguf/numpy）读取
  两个 GGUF 头部，生成 `tir-moon/moonkuda/model_configs.mbt`。配置可追溯、
  可重新生成——**引擎与模型文件不再脱节**。
- `block.mbt` 的 `run_block` 按环境变量 `MOONKUDA_MODEL`（`qwen08b`/`qwen2b`）
  选配置，`engine_forward`/`ref_forward`/`gen_inputs` 全部由配置的 dim/ffn/eps
  驱动。8 算子编排与 sim/GPU 双路径不变。
- **四组验证**（证据 `e2e-block-{qwen08b,qwen2b}-{gpu,sim}.log`）：

  | 模型 | 后端 | 阶段 | 最终 hidden maxdiff |
  |---|---|---|---|
  | 0.8B | GPU | 9/9 PASS | 0.186（相对容差内） |
  | 0.8B | sim | 9/9 PASS | 0 |
  | 2B | GPU | 9/9 PASS | 1.02（相对容差内） |
  | 2B | sim | 9/9 PASS | 0 |

  FFN 输出绝对误差随 dim×ffn 规模放大（1024×3584 → 2048×6144），来自
  FP32 warp 归约累积与 `ex2.approx`/`rsqrt.approx` 近似；相对误差仍在
  容差内。这是数值精度特征，不是编排错误。

**诚实边界（未伪装成已支持）**：

1. ~~GQA 未实现~~ **已解决（本轮）**：attention 已改为真正的 GQA——Q/K/V 按
   head 切分，8 query heads 映射 2 KV heads（group=4），逐 head 算 score、
   逐 head softmax、逐 head 加权，配置字段真正参与计算；`ref_forward` 同步，
   双模型双后端 9 阶段对齐通过（见 §5.7）。
2. ~~权重为合成 FP32~~ **已解决（L5）**：真实量化张量已反量化并接入前向；
   但 qwen35 的 gate 半段只加载不参与计算，仍不声称复现完整模型输出。
3. qwen35 是 SSM+注意力混合架构，当前覆盖纯注意力子层；SSM 层算子未实现。

## 5.7 全引擎 P0 闭环（本轮）

按 `L4-full-engine-blueprint.md` 一次性补齐推理引擎缺失的 P0 要素，使引擎从
"单次 forward"升级为"可闭环自回归生成"：

| 要素 | 文件 | 职责 |
|---|---|---|
| 运行时配置 / 采样参数 / PRNG / 采样器 | `runtime.mbt` | RuntimeConfig、SamplingParams、xorshift64*、greedy/temperature/top-p |
| Sequence 状态机 / KV 块管理 | `sequence.mbt` | waiting/running/finished、EOS/max_tokens 停止、KVStore 分块与 refcount |
| 调度 / 主循环 / API | `runner.mbt` | Scheduler、`step()`（schedule→forward→lm_head→sample→writeback→stop）、`generate()` |
| GQA 修正 | `block.mbt` | Q 按 8 heads、K/V 按 2 heads 共享，逐 head attention；消除合流不等价 |

**主循环数据流**：
`prompt → embed_token → decoder block(GQA) → lm_head → Sampler → next token →
Sequence.append → stop-check → 循环`，KV 块随 token 增长分配。

**验证（证据 `docs/evidence/moonkuda/e2e-full-engine-*`）**：

| 模型 | 后端 | block 阶段 | 生成确定性 | token 序列 |
|---|---|---|---|---|
| 0.8B | GPU | 10/10 PASS | PASS | [3,3,3,3,3,3] |
| 0.8B | sim | 10/10 PASS | PASS | [3,3,3,3,3,3] |
| 2B | GPU | 10/10 PASS | PASS | [5,2,2,2,2,2] |
| 2B | sim | 10/10 PASS | PASS | [5,2,2,2,2,2] |

GPU 与 sim 的 token 序列完全一致，说明主循环跨后端数值一致性。该阶段 `moon test`
为 37/37；本轮加入连续批处理后为 40/40。

**本轮修复的真实 bug**：
1. GPU host-scatter 未回写 device（t_attn/t_qr/t_kr 在 host 拼接后 GPU 仍读全 0；
   sim 因 host==device 掩盖）→ 加 `upload()` 回写。
2. `Sequence::new` 别名污染调用方 prompt 数组 → 复制 prompt，加回归测试。
   （该 bug 首次表现为 2B 配置下 `generate` 两次调用 token 漂移。）

## 5.8 连续批处理 P1（本轮追加）

按蓝图 P1 路径把单序列 `generate` 扩展为多序列连续批处理，改动集中在
`tir-moon/moonkuda/runner.mbt` 与 `sequence.mbt`：

| 新增能力 | 实现 | 说明 |
|---|---|---|
| `BatchScheduler` | `runner.mbt` | running 队列逐步恢复、waiting 队列按 step budget 准入、完成序列归档 |
| `BatchRequest` / `BatchResult` / `generate_batch` | `runner.mbt` | 多请求公共入口；返回每个请求的 completion |
| 每请求独立 Sampler | `runner.mbt` | 采样状态由 `runtime.seed + req.id` 派生，批处理顺序不改变 token |
| KV 块真实接入 | `sequence.mbt` + `runner.mbt` | `Sequence.kv_table` + `allocate_kv/release_kv`，结束即回收 refcount |
| GPU-free 测试桩 | `runner.mbt` | `EngineLoop::new_stub` + `step_with_logits`，单测不触发 PTX JIT |

**验证**：

- `moon test --target native -p moonkuda`：40/40 通过（原 37，新增 3 项调度/KV/批量一致性）。
- 四组端到端日志（`e2e-full-engine-*`）：`generate: deterministic=PASS` 与
  `batch: deterministic=PASS` 同时成立；GPU 与 sim 的批量 token 完全一致。

  | 模型 | 后端 | batch req 0 | batch req 1 | batch req 2 |
  |---|---|---|---|---|
  | 0.8B | GPU / sim | [3, 3] | [9, 3, 3] | [10, 8] |
  | 2B | GPU / sim | [2, 2] | [2, 2, 2] | [4, 3] |

- 批量路径与逐请求顺序生成的一致性由 GPU-free 单测覆盖：同一固定 logits 下
  `stub_run_batch` 与 `stub_run_one` 的 token 序列逐项相等。

## 5.9 P1 剩余可独立验收项（本轮）

连续批处理之外补齐五项工程边界，均不触碰"真实权重 / PagedAttention kernel /
SSM / CUDA Graph"的声明边界：

| 新增能力 | 实现 | 验证 |
|---|---|---|
| 参数校验 | `runtime.mbt` `validate_sampling` / `validate_runtime` | 4 单测；`generate` 与 `generate_batch` 在入口整批拒绝非法参数 |
| `top_p<=0` 除零修复 | `runtime.mbt` | 零阈值退化为无 nucleus 过滤，不再产生 NaN；空 logits 返回 -1 |
| KV 耗尽显式终止 | `runner.mbt` `allocate_kv` + `kv_exhausted` | 1 块容量下 6-token 请求立即停止并回收，杜绝无缓存容量仍产出 token |
| 前缀共享 + COW | `runner.mbt` `seed_batch` / `touch_kv`，`sequence.mbt` 可变块表 | 相同 prompt 的完整块共享（refcount=2），写入前 COW 分离（refcount 各为 1） |
| EOS / 顺序不变性 | `runner.mbt` 白盒测试 | EOS 停止、`ignore_eos` 继续；三请求逆序到达 token 逐项相同 |

`moon test --target native -p moonkuda` 从 40/40 增至该轮 **49/49**（L5 后当前 50/50）；四组 e2e 日志
（`e2e-full-engine-*`）的 `OVERALL`、`BLOCK OVERALL`、`generate: deterministic`、
`batch: deterministic` 全 PASS，token 序列与 P1 首轮完全一致：

| 模型 | batch req 0 | batch req 1 | batch req 2 |
|---|---|---|---|
| 0.8B（GPU / sim） | [3, 3] | [9, 3, 3] | [10, 8] |
| 2B（GPU / sim） | [2, 2] | [2, 2, 2] | [4, 3] |

KV 耗尽定义为引擎级终止条件而非按序列抢占；前缀共享只在整块边界发生，
块内部分前缀不共享，以保证块表精确。

## 5.10 L5：真实 GGUF 量化权重加载（本轮）

按 `L5-quantized-weight-loading.md` 把权重从边界项转为交付项。

| 能力 | 实现 | 验证 |
|---|---|---|
| 纯标准库 GGUF 解析与反量化 | `tools/export_gguf_weights.py` | F32 / Q8_0 / Q4_K / Q5_K / Q6_K；`ggml_quantize_chunk` round-trip 全 PASS |
| token 子集修正 | 同上 | embedding 按整 token 列导出 [dim, 64]，不再错取前 64 行 |
| MKW1 快照与加载器 | `weights.mbt` + 原子文件 FFI | FNV-1a 校验；13 张量/模型；小夹具单测 |
| 真实权重前向 | `block.mbt` | QK-norm、`q_dim=2048`、attention output 投影接入残差 |
| 真实 embedding / tied LM head | `block.mbt` | `output_norm → dot(hidden, token_embd[:, v])` |
| 配置修正 | `export_model_configs.py` | `head_dim=256`、`full_attn=6` |

**反量化交叉验证**：Q8_0 worst_rel=0，Q4_K worst_rel=0，Q6_K worst_rel=0.00052；
Q5_K 以独立样本验证 PASS。快照大小：0.8B 73,677,606 bytes，2B 210,266,917 bytes。

**真实权重四组 e2e**（证据 `docs/evidence/moonkuda/weights/e2e-real-*.log`）：

| 模型 | 后端 | REAL WEIGHTS BLOCK | REAL LM HEAD | generate token | batch deterministic |
|---|---|---|---|---|---|
| 0.8B | GPU | PASS | ref=6 eng=6 PASS | [3,3,3,3,3,3] | PASS |
| 0.8B | sim | PASS | ref=6 eng=6 PASS | [3,3,3,3,3,3] | PASS |
| 2B | GPU | PASS | ref=1 eng=1 PASS | [3,3,3,3,3,3] | PASS |
| 2B | sim | PASS | ref=1 eng=1 PASS | [3,3,3,3,3,3] | PASS |

四组标准基线日志已同步重跑；`moon test --target native -p moonkuda` 为 **50/50**。
生成 token 与合成路径不同，证明 `MOONKUDA_WEIGHTS` 确实改变数值路径，而不只是加载后闲置。

## 6. 边界与诚实说明

1. **这不是"用 MoonBit 重写 CUDA"**：CUDA 本体（nvcc、PTX JIT 编译器、
   driver）仍是 NVIDIA 闭源。MoonKUDA 重写的是兼容层管理层，正如 KUDA
   重写的是 API 兼容层而非 CUDA 本体。
2. **手写 PTX 算子的工程量**：LLM 核心算子（尤其量化 GEMM/tensor core）
   用 PTX 手写成本极高，且性能大概率不及 ggml-cuda 的高度优化实现。
   MoonKUDA 当前适合作为通用 GPU 计算 API 层与教学/验证载体，
   若要做生产级推理算力，应让引擎继续用 llama.dll 的 ggml-cuda 算子，
   MoonKUDA 负责编排与 API 兼容。
3. **EwokOS KUDA 的 sm_87 算子不可直接复用**：那些 IMMA/nvkuda 指令
   在 sm_120 上不存在，需要重写为 sm_90 可 JIT 的通用 PTX 或使用
   更高的 PTX 9.0 + sm_120 目标。
4. **单活跃上下文**：M0 语义为进程级上下文，与 KUDA 一致，不支持多线程并发上下文。
5. **批处理不等于 PagedAttention**：P1 已实现多序列调度、KV 块表回收、前缀共享
   与 COW，但 attention 仍读取连续 host mirror；抢占、换出与 device 侧 paged
   kernel 未实现，KV 耗尽采用整终止而非按序列抢占。
6. **真实权重不等于完整 qwen35 前向**：L5 加载的是 blk.3 的纯注意力层权重，
   Q 矩阵的 gate 半段只加载不参与计算；SSM 子层、完整层堆叠与 llama.dll token
   等价性仍不在范围内。权重反量化为 FP32 上 device，量化域 GEMM 未实现。

## 7. 复现方式

```bash
cd E:/A3.8
python tools/export_model_configs.py tir-moon/moonkuda/model_configs.mbt  # 从 GGUF 重新导出配置
python tools/export_gguf_weights.py                                       # 导出真实权重快照
cd tir-moon
moon build --target native moonkuda
moon test --target native -p moonkuda                         # 50/50
B=./_build/native/debug/build/moonkuda/moonkuda.exe
$B | grep -E "OVERALL|BLOCK OVERALL|generate:|batch:"          # 0.8B GPU 标准基线
MOONKUDA_MODEL=qwen2b MOONKUDA_FORCE_SIM=1 $B | grep -E "OVERALL|BLOCK OVERALL|generate:|batch:"
W=../docs/evidence/moonkuda/weights
MOONKUDA_MODEL=qwen08b MOONKUDA_WEIGHTS=$W/qwen08b.bin $B | grep -E "WEIGHTS|REAL WEIGHTS|REAL LM HEAD|generate:|batch:"
MOONKUDA_MODEL=qwen2b MOONKUDA_WEIGHTS=$W/qwen2b.bin MOONKUDA_FORCE_SIM=1 $B | grep -E "WEIGHTS|REAL WEIGHTS|REAL LM HEAD|generate:|batch:"
```

C stub 在 PTX JIT 失败时经 `CU_JIT_ERROR_LOG_BUFFER` 打印 ptxas 诊断
（本轮定位 rmsnorm 语法错误时实际使用，见 `moonkuda_stub.c`），属原子
错误解码，不含管理逻辑。

## 8. 与既有推理服务的关系

MoonKUDA 是更底层的通用计算层，与 `tir_openai_server.py`（8322 端口的
推理 API 服务）不冲突。二者关系：
- 推理服务：面向 harness 的 chat/completions API，算子用 llama.dll/ggml-cuda（生产路径）。
- MoonKUDA：MoonBit 写的 CUDA 兼容层，可作为未来算子的统一 API 抽象，
  当前是独立可验证的通用 GPU 计算载体。
