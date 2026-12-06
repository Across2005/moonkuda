# L4 全引擎构建蓝图：一个推理引擎需要哪些要素

日期：2026-12-06
状态：**P0、P1 与 L5 真实量化权重加载全部完成** —— 主循环、采样器、序列状态机、
KV 块管理、GQA 修正、多序列 batch、参数校验、KV 耗尽、前缀共享/COW、EOS 与
到达顺序不变性均已落地；GGUF 量化张量经反量化快照进入真实权重前向，双模型
双后端验证通过。
关联：`L3-moonkuda-design.md`（计算层契约）、`2026-12-06-moonkuda-delivery.md`（现状）
方法：对齐 nano-vllm 四层架构（接口层 / 引擎层 / 调度层 / 执行层），
结合本项目约束（MoonBit 重写管理层、PTX JIT 后端、双模型对齐、不碰量化 GEMM）。

## 1. 为什么需要这份蓝图

MoonKUDA 已走完三层：管理层（ku* API）→ 算子层（8 个 PTX + sim）→ 引擎核心
（单 decoder block 前向）。但"引擎"与"能跑一次 forward 的算子集合"不是一回事。
本蓝图先把**一个推理引擎的完整要素**列清楚，标注每项的当前状态，再据此一次性
落地缺失的 P0 要素，避免继续挤牙膏式推进。

## 2. 引擎要素全景（13 项 / 四层）

下表是对"一个引擎需要包含什么"的直接回答。`状态`列为本轮开始时的状态。

### 层一：接口层（用户/服务看到的）

| # | 要素 | 职责 | 状态 | 本轮 |
|---|---|---|---|---|
| 1 | 引擎配置 Config | 全局约束：显存比例、token budget、最大序列、块大小、模型路径 | 部分：只有 ModelConfig（架构参数），无运行时 Config | 补 RuntimeConfig |
| 2 | 采样参数 SamplingParams | temperature / top-p / max_tokens / eos / seed | 缺失 | 补 |
| 3 | 对外 API | `generate(prompt, params)` 风格入口 | 缺失；Python 侧有 OpenAI 兼容服务 | 补 MoonBit `generate` |

### 层二：引擎层（主循环）

| # | 要素 | 职责 | 状态 | 本轮 |
|---|---|---|---|---|
| 4 | 主循环 step() | 调度 → 前向 → 采样 → 写回 → 停止判定，逐 token 推进 | 缺失；只有单次 forward | 补 |
| 5 | 采样器 Sampler | logits → 下一 token（greedy / temperature / top-p） | 缺失 | 补 |

### 层三：调度层（算谁、KV 放哪）

| # | 要素 | 职责 | 状态 | 本轮 |
|---|---|---|---|---|
| 6 | Sequence 状态机 | 单请求 token 累积、长度/EOS 停止、阶段标记 | 缺失 | 补 |
| 7 | Scheduler | waiting/running 队列、prefill/decode 决策、token budget | 缺失 | 先补单序列最小调度；P1 补多序列 BatchScheduler |
| 8 | KV Cache 管理 | 分块分配/回收、槽位映射、前缀共享 | 部分：KV 预填充数组，无块管理 | 补 KVStore；P1 接入真实分配/回收 |

### 层四：执行层（怎么算）

| # | 要素 | 职责 | 状态 | 本轮 |
|---|---|---|---|---|
| 9 | 算子库 | 矩阵乘、归一化、激活、位置编码、softmax | 已有：8 个 PTX + sim 孪生体 | 保持 |
| 10 | 模型前向 | 层堆叠、注意力（含 GQA）、FFN | 部分：单 block，attention 合流单流（非 GQA） | 补 GQA |
| 11 | 执行上下文 | kernel 缓存、device tensor 池、host mirror | 已有：Engine + Tensor pool | 保持 |
| 12 | 权重加载 | GGUF 张量 → device（含反量化） | 部分：GGUF 配置导出；权重为合成 FP32 | L5 已交付：Q8_0/Q4_K/Q5_K/Q6_K 反量化 + MKW1 快照 + 真实权重前向 |
| 13 | 数值验证 | 独立标量参考、逐阶段比对、双后端对齐 | 已有：ref_forward + 9 阶段 trace | 扩展到主循环 |

**横切**：错误处理（kuResult 映射）、生命周期（句柄表级联销毁）、证据固化
（日志）、配置可追溯（GGUF 导出）——已具备，贯穿各层。

## 3. 分层架构与数据流

```
L1 接口层   RuntimeConfig / SamplingParams / generate()
              │ add_request(prompt)          ▲ token ids
              ▼                              │
L2 引擎层   EngineLoop.step() ── 采样器 Sampler
              │ schedule(batch)              ▲ logits
              ▼                              │
L3 调度层   Scheduler ─ Sequence 状态机 ─ KVStore
              │ 选序列 + 分配 KV 槽           ▲ K/V 写回
              ▼                              │
L4 执行层   ModelRunner ─ block.mbt ─ kernels.mbt ─ ku* API
              │ PTX JIT (sm_120) / CPU sim 孪生体
              └──────────── 数值回流 ────────────┘
```

请求生命周期（对齐 nano-vllm）：
`add_request → Sequence(waiting) → step{schedule → forward(写KV) → sample →
writeback → stop-check}* → decode → 输出`

## 4. 本轮落地范围（P0，一次性完成）

按优先级一次补齐以下 6 项，使引擎从"单次 forward"升级为"可闭环自回归的引擎"：

1. **runtime.mbt**：`RuntimeConfig`、`SamplingParams`、确定性 PRNG（xorshift）、
   `Sampler`（greedy / temperature / top-p）。
2. **sequence.mbt**：`Sequence` 状态机（waiting/running/finished）、token 累积、
   `can_stop`（max_tokens / eos）、`KVStore` 分块表（alloc/free、槽位映射、
   copy-on-write 前缀共享的最小实现）。
3. **runner.mbt**：`EngineLoop` 主循环——`add_request`、`step`、
   `generate`；ModelRunner 把 Sequence 转成 block 输入，跑 `engine_forward`，
   用合成 LM head 得 logits（见 §5 边界），采样写回，逐 token 推进。
4. **GQA 修正**：block.mbt 的 attention 从合流单流改为真正的 GQA——
   Q 按 `n_heads` 分段、K/V 按 `n_kv_heads` 分段共享，逐 head 算 score、
   逐 head softmax、逐 head 加权；`ref_forward` 同步。消除上一版诚实边界 #1。
5. **端到端验证**：双模型（qwen08b / qwen2b）× 双后端（GPU / sim），
   验证 GQA 前向逐阶段对齐 + 主循环生成确定性（同 seed 同输出）。
6. **文档与证据**：固化日志、更新交付报告与工作日志。

## 4.1 本轮落地结果（对照 §4）

| 要素 | 交付文件 | 验证结果 |
|---|---|---|
| RuntimeConfig / SamplingParams / PRNG / Sampler | `runtime.mbt` | 6 单测；greedy + temperature + top-p |
| Sequence 状态机 / KVStore 分块 | `sequence.mbt` | 6 单测；含 prompt 别名回归 |
| Scheduler / EngineLoop.step / generate | `runner.mbt` | 2 单测；四组生成确定性全 PASS |
| GQA 逐 head attention | `block.mbt`（engine_forward + ref_forward） | 双模型双后端 9/9 阶段 PASS |
| 端到端证据 | `docs/evidence/moonkuda/e2e-full-engine-*` | 四组 OVERALL/BLOCK/deterministic 全 PASS；单测 37/37 |

**本轮发现并修复的两个真实 bug**：
1. GPU host-scatter 未回写 device：`t_attn`/`t_qr`/`t_kr` 在 host 侧拼接后，GPU
   路径的 `e_add` 仍读 device 全 0（sim 因 host==device 掩盖）。加 `upload()` 回写。
2. `Sequence::new` 别名污染：直接持有调用方的 prompt 数组，`append` 改写了它，
   导致第二次 `generate` 输入被污染、token 序列漂移。改为复制 prompt，加回归测试。

## 4.2 P1：连续批处理闭环（本轮追加）

在 P0 基础上，`runner.mbt` 新增 `BatchScheduler`、`BatchRequest/BatchResult` 与
`generate_batch(...)`：running 队列逐步恢复，waiting 队列按每步 token budget 准入；
每个请求持有独立 Sampler，token 流不受批处理顺序影响。`Sequence` 新增 `kv_table`，
`EngineLoop::allocate_kv/release_kv` 把 KV 块的真实分配与结束回收接入主循环，
替换 P0 中仅更新 `cached` 计数的占位逻辑。

| 新增项 | 文件 | 验证结果 |
|---|---|---|
| BatchScheduler / BatchRequest / BatchResult | `runner.mbt` | 2 单测：恢复优先、准入、回收与完成归档 |
| 每请求独立 Sampler | `runner.mbt` | 批量 token 与逐请求顺序生成一致 |
| KV 块真实分配与释放 | `sequence.mbt` + `runner.mbt` | 1 单测：结束后 refcount 归零、表清空 |
| GPU-free 测试桩 | `runner.mbt` | `new_stub` + `step_with_logits`，单测不触发 PTX JIT |
| 端到端批处理 | `main.mbt` + `e2e-full-engine-*` | 双模型双后端 3 请求确定性全 PASS |

单测从 37 增至 40；四组端到端日志中 `generate: deterministic=PASS` 与
`batch: deterministic=PASS` 同时成立。

## 4.3 P1 剩余可独立验收项（本轮完成）

连续批处理之外，把不触碰 §5 边界的五项工程边界一次补齐：

| 新增项 | 文件 | 验证结果 |
|---|---|---|
| `validate_sampling` / `validate_runtime` | `runtime.mbt` | 4 单测：拒绝 `max_tokens<=0`、`temperature<0`、`top_p` 越界；`generate`/`generate_batch` 整批拒绝非法参数 |
| `top_p<=0` 除零修复、空 logits 防御 | `runtime.mbt` | 单测：零阈值不再把概率归一化成 NaN，空 logits 返回 -1 |
| KV 耗尽显式终止 | `runner.mbt` | 单测：1 块容量下 6-token 请求立即停止，表清空、refcount 归零 |
| 前缀共享 + 写时复制 | `runner.mbt` / `sequence.mbt` | `seed_batch` 只共享完整块；`touch_kv` 按 refcount COW；单测验证 refcount 2→1 且物理块分离 |
| EOS 主循环 + 到达顺序不变性 | `runner.mbt` | 2 单测：EOS 停止、`ignore_eos` 继续；三请求逆序到达 token 逐项相同 |

单测从 40 增至 49；四组 e2e 的 token 序列与 P1 首轮完全一致，说明新增账本逻辑
未改变数值路径。KV 耗尽被定义为**引擎级终止条件**：一旦触发，当前 EngineLoop
不再继续生成，避免无缓存容量的请求静默产出 token。

## 4.4 L5：真实 GGUF 量化权重加载（本轮完成）

专项蓝图见 `L5-quantized-weight-loading.md`。本轮把"真实量化权重加载"从
边界项转为交付项：

| 新增项 | 文件 | 验证结果 |
|---|---|---|
| F32/Q8_0/Q4_K/Q5_K/Q6_K 反量化与 MKW1 快照导出 | `tools/export_gguf_weights.py` | 两模型导出成功；`ggml_quantize_chunk` round-trip 全 PASS |
| MoonBit MKW1 加载器、FNV-1a 校验、活动快照缓存 | `weights.mbt` + `ffi/moonkuda_stub.c` | 1 单测解析小夹具；四组真实权重 e2e 加载 13 张量成功 |
| 真实权重 decoder block：QK-norm、q_dim=2048、attention output 投影 | `block.mbt` | 双模型 × 双后端 `REAL WEIGHTS BLOCK OVERALL: PASS` |
| 真实 embedding / tied LM head | `block.mbt` | `REAL LM HEAD deterministic=PASS`，GPU/sim token 一致 |
| 配置修正 | `tools/export_model_configs.py` | `head_dim=256`、`full_attn=6`（原误计 18） |

单测从 49 增至 50；四组真实权重日志在
`docs/evidence/moonkuda/weights/e2e-real-*.log`，四组标准基线日志同步重跑。
qwen35 的 gate 半段仍只加载不参与当前前向；完整 SSM 层与量化 GEMM 仍是边界。

## 5. 明确边界（本轮不做，不伪装成已支持）

- **完整 qwen35 模型前向**：L5 已加载真实纯注意力层权重，但 gate 半段只加载
  不参与计算，SSM 层未实现；因此不声称复现 llama.dll 的 token 输出。
- **量化 GEMM / tensor-core / FlashAttention**：反量化后的 FP32 权重上 device，
  matvec 仍走既有 FP32 gemv PTX；量化域计算手写 PTX 成本极高且性能不及
  ggml-cuda；生产算力继续走 llama.dll，MoonKUDA 保持通用计算层定位。
- **qwen35 的 SSM 层**：混合架构的 SSM 子层算子未实现，当前只覆盖全注意力层。
- **抢占 / 分页 attention 内核**：多序列 batching、前缀共享与 COW 账本已在 P1
  完成，但抢占、换出、真正的 PagedAttention 内核仍未实现；当前 KVStore 是块表
  与 refcount 管理层，attention 仍按连续 host mirror 读取，不是 device 侧 paged
  kernel。KV 耗尽采用整终止而非按序列抢占。
- **CUDA Graph**：M0 不实现，eager 路径逐 launch。

## 6. 验收标准

1. `moon test --target native -p moonkuda` 全通过（当前 50/50，含 runtime/sequence/
   sampler/batch/KV 回收/参数校验/KV 耗尽/前缀共享 COW/EOS/顺序不变性与 MKW1 加载单测）。
2. GQA 前向：双模型 × 双后端，逐阶段 maxdiff 在容差内；`BLOCK OVERALL: PASS`。
3. 主循环：给定 seed 与 max_tokens，`generate` 在 GPU 与 sim 上产出相同 token 序列；
   Sequence 状态机正确停止（EOS / max_tokens），EOS 与 `ignore_eos` 有独立回归。
4. 连续批处理：同一批请求在 GPU 与 sim 上产出相同 token；批量结果与逐请求顺序
   生成一致；请求逆序到达 token 不变；完成后 KV refcount 归零。
5. 相同 prompt 前缀的请求共享完整 KV 块，写入前 COW；KV 耗尽显式终止并回收。
6. 真实权重：两模型导出快照 checksum 与 ggml round-trip 通过；双模型 × 双后端
   `REAL WEIGHTS BLOCK OVERALL: PASS` 与 `REAL LM HEAD deterministic=PASS`。
7. 证据日志固化到 `docs/evidence/moonkuda/` 与 `docs/evidence/moonkuda/weights/`，
   报告与蓝图状态更新。
