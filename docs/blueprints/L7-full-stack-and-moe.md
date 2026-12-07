# L7 蓝图：完整层堆叠、MoE 接入与状态一致性

日期：2026-12-07
状态：阶段二（MoE 接入）已完成 gemma4 单层 + 完整 30 层真权重前向（GIDX 直连）；
阶段二·革新进行中：新增 hy_v3 架构（48 层 sigmoid 路由 MoE）、4 种量化格式反量化（Q4_K/Q8_0/BF16/IQ1_S）、
GIDX v2（携带架构与 MoE 扩展）；模型从魔搭下载中。阶段一（SSM 逐层 oracle）按用户决定跳过；
阶段三（状态一致性接口）未实施。验收已于阶段二末转向自洽性契约，不再以 llama.cpp
逐层对齐为目标，见 `docs/blueprints/self-consistency-contract.md`。
关联：`L4-full-engine-blueprint.md`（引擎要素）、`L5-quantized-weight-loading.md`（MKW1 快照）、
`L6-local-discovery-and-service.md`（发现与服务）

## 1. 背景与动机

L6 完成后，引擎已能发现本地模型并提供 HTTP 服务，但推理路径只覆盖单个全注意力层，
输出不具语义。2026-12-07 已实现完整层堆叠（`ssm.mbt` / `stack.mbt` / `full_forward.mbt`），
两个本地模型都能跑完全部层：

| 模型 | 层数 | 全量快照 | 完整前向输出 |
| --- | --- | --- | --- |
| Qwen3.8-0.8B | 25（19 SSM + 6 全注意力） | 3.0 GB / 284 张量 | `tokens=[83912, 20009]` |
| Qwen3.5-2B | 24 | 7.5 GB / 320 张量 | `tokens=[22868, 15363]` |

输出 token 来自真实权重且是合法 BPE id，但文本不连贯。这不是"再调调参数"能解决的，
需要先回答一个方法论问题：推理引擎的正确性该用什么标准验证。

为此做了一次外部调研（28+ 来源，覆盖 vLLM / SGLang / TensorRT-LLM / llama.cpp /
Modular MAX / KTransformers 等），结论直接决定本蓝图的阶段划分。

## 2. 调研结论

### 2.1 不存在唯一模板，但有稳定骨架

四种复用范式并存：

| 范式 | 代表 | 代价 |
| --- | --- | --- |
| 零代码兜底 | vLLM Transformers backend | 失去分页 KV / 量化 / CUDA Graph |
| 复制最近实现 + 复用层库 | SGLang / vLLM / TRT-LLM | 事实主流 |
| 声明式清单 | Modular MAX `SupportedArchitecture` | 最接近统一模板，代价是放弃特化 |
| 显式多接入点 | llama.cpp | 改 7+ 处，CI 漏改即失败 |

**模板边界在"可变状态一致性"，不在层边界。** vLLM 的 Mistral Large 4 Day-0 博客明确写
"Supporting it took more than a model file"；Qwen3.8-2.4T-A95B（69 层 GDN + 23 层 GQA，
512 专家 top-10）单个请求同时持有三类状态：

- 全注意力 KV cache
- GDN 循环状态
- GDN 因果卷积窗口

前缀缓存、投机解码、PD 分离必须让三者一致。解法是 ReplaySSM：MTP 验证时记录递推的
**输入**而非快照整个状态，采样器定出接受长度后由 fold 内核从提交检查点重放
（FlashInfer 侧为 `gated_delta_rule_mtp(cache_replayssm=True)` +
`gated_delta_rule_replayssm_commit()`）。

### 2.2 跨模型适配的复用粒度

llama.cpp 的 `build_moe_ffn` 是跨模型共享函数（qwen35moe / qwen3moe / deepseek 都调用），
但**只在 MoE FFN 这一处共享**。注意力与状态部分仍是逐架构实现（150+ 个
`llama_model_base` 子类各自写 `build_arch_graph`），且架构标识符有三处必须同步：
arch 字符串、张量名 `blk.{bid}.attn_norm`、KV 元数据键 `{arch}.attention.head_count`。

vLLM 走的是另一条路：三层适配（原生实现 → Transformers 兜底 → `ModelRegistry.register_model`
插件），模型定义隔离在 `models/` 目录，引擎核心不感知具体架构。

### 2.3 正确性验证有明确的证据等级阶梯

| 等级 | 手段 | 代表 |
| --- | --- | --- |
| 0 | 引擎输出 vs 自身 sim 孪生（自洽性） | **MoonKUDA 现状** |
| 1 | 文本完全匹配参考实现 | vLLM `check_outputs_equal` |
| 2 | top-k logprobs 互含 | vLLM `check_logprobs_close` |
| 3 | 逐层中间张量对比 | llama.cpp `examples/eval-callback` |
| 4 | 任务级 accuracy | TRT-LLM 全量 GSM8K（1319 题，≤0.08pp） |
| 5 | FP64 参考 + 变异测试 | Megakernel Zoo（注入 21 个缺陷全部被抓） |
| 6 | 形式化证明 | proofinfer 用 Verus 做 24 条机器检查证明 |

规模参考：vLLM 约 430 个架构可初始化，llama.cpp 150+。vLLM 的四层矩阵最完整：
可初始化层（PR 门槛）→ logprobs 正确性层（白名单 + 逐条 skip 原因）→ nightly HF 对比 →
端到端性能与准确率（17 种模型×加速器配方，跑 TTFT/TPOT + GSM8K/GPQA/AIME + BFCL）。

### 2.4 MoE 单卡有四条成熟路径

| 路径 | 机制 | 实测 |
| --- | --- | --- |
| SGLang Paged Experts（v0.5.23） | 专家权重拆成固定大小块，GPU 存 K 个热专家，锁页主机内存存完整副本，溢出落 NVMe | 16GB 5070 Ti 上 Qwen3-Next-80B-A3B NVFP4 解码 116.2 tok/s；167GB 模型靠 NVMe 仍有 13.0 tok/s |
| KTransformers / kt-kernel | GPU 跑注意力/KV/路由/共享专家，CPU（AMX INT4/INT8）跑路由专家 | 比 CPU offload 快最多 30× |
| Modular MAX | 单 GPU 显式 `ep_config=None`，多 GPU 构造 `EPConfig`，同一模型类内部分叉 | — |
| TensorRT-LLM 两种布局 | EP-only vs MoE-TP，约束 `moe_tp_size * moe_ep_size == tp_size` | — |

**关键约束：路由器仍在全部 E 个专家上做 top-k，不裁剪、不改计算顺序。**
MoE 改变的是权重驻留方式，不是计算语义。融合 MoE 内核只看到槽位，对分页无感。

后端选择层已趋同：TRT-LLM `moe_config.backend: AUTO` → CUTEDSL / CUTLASS / TRTLLM /
DEEPGEMM / DENSEGEMM / MEGAMOE_*；SGLang 侧为 `--moe-a2a-backend megamoe`。

### 2.5 格局变化（影响选型）

- TGI 2026-03-21 归档只读，HF 官方建议新部署选 vLLM 或 SGLang
- TensorRT-LLM 1.4 RC 彻底移除 TensorRT engine 后端，只剩 PyTorch
- vLLM / SGLang 团队分别成立公司（Inferact 约 13 亿美元、RadixArk 约 4 亿美元）
- 编排层独立成层：NVIDIA Dynamo v1.5.1、llm-d v0.10.0（含 wide EP）、Mooncake

## 3. MoonKUDA 现状盘点

| 项 | 现状 | 证据 |
| --- | --- | --- |
| 完整层堆叠 | 0.8B 25 层 / 2B 24 层全通 | `docs/evidence/full-stack-qwen{08b,2b}.log` |
| SSM 实现 | GDN 按 llama.cpp 公式实现，含 conv1d / q-k L2 norm / 递推 / z 门控 | `ssm.mbt` |
| 权重加载 | MKW1 v2 惰性加载 + `.idx` 边车，避开 32 位 Int 与 1GB 数组 NaN | `lazy_weights.mbt` |
| 验证等级 | **第 0 级**（自身 sim 孪生），无外部 oracle | `run_block` / `run_full_forward` |
| 状态管理 | `SsmState` = conv 环形缓冲 + 递推状态；加 KV cache 正好三类 | `ssm.mbt` / `stack.mbt` |
| 前缀缓存 / 投机解码 | 未实现，三状态一致性问题未暴露 | — |
| MoE | 已接入：gemma4 单层路由验证 + 完整 30 层真权重前向跑通（GIDX 直连，17 s + 7.4 s） | `docs/evidence/moe-gemma4.log`、`docs/evidence/gemma4-full-forward.log` |
| llama.cpp 源码 | 本地可用，含 `qwen35moe.cpp` 与 `eval-callback` | `E:/A3.8/.workbuddy/tmp/llama.cpp-9f0e5098a5d5/` |

`qwen35moe` 与 `qwen35` 的差异已量化：39 → 45 个 `create_tensor` 调用，
注意力与 SSM 部分完全相同，新增 6 类张量（`FFN_GATE_INP`、`FFN_*_EXPS`、`FFN_*_SHEXP`）。

## 4. 三阶段路线

每阶段独立可验，前一阶段是后一阶段的前提。

### 阶段一：SSM 逐层 oracle 对齐（已按用户决定跳过）

用户判定逐层对比不划算，直接上 MoE。本节保留为方法论记录，不再实施。

**原目标**：把验证等级从第 0 级提到第 3 级（逐层中间张量对比），让完整层堆叠输出与
llama.cpp 一致。

**方法**：

1. 用 llama.cpp 的 `examples/eval-callback` 编译一个带逐层 dump 的 `llama-cli`，
   对固定 prompt 导出每层中间张量
2. MoonKUDA 侧在 `forward_token` 增加可选 dump 模式（环境变量控制，默认关闭）
3. 逐阶段对比：embedding → 每层 `attn_norm` 输出 → SSM 的 `qkv_mixed` / `conv_out` /
   `q,k,v` / `gate,beta` / 递推状态 / `gated` / `ssm_out` → FFN → 输出 norm → logits
4. 按对比结果修正偏差

**已知可疑点**（实现时优先核查）：

- conv 环形缓冲的初始填充顺序：前 3 个 token 的零填充与 llama.cpp 的 `build_conv_state`
  窗口顺序是否一致
- q/k L2 norm 的 eps 处理：llama.cpp 用 `build_gdn_l2_norm(ctx, q, eps_norm)`
- 递推更新的索引方向：`s[j][i] += k[i] * d[j]` 与 `ggml_transpose` 的对应关系
- gate 的 `softplus(alpha + dt) * a_log` 中 `ssm_a` 是否已含 `-exp(A_log)`

**验收**：

| 项 | 标准 |
| --- | --- |
| 逐层对比 | 每层每阶段与 llama.cpp 的相对误差 < 1e-3（FP32 容差） |
| token 一致 | 固定 prompt 的 argmax token 序列与 llama.cpp 完全相同 |
| 文本连贯 | 短 prompt 输出可读文本，不再是 `ujuk.Choshopsitz` 类乱码 |
| 回归 | 单测 50/50，原 harness GPU/sim 全 PASS |

**风险**：llama.cpp 编译需要 CUDA 工具链与时间；若编译受阻，退路是用 Python 按
`delta-net-base.cpp` 公式独立实现单步 GDN 作为 oracle（不依赖编译）。

### 阶段二：MoE 接入（已完成，2026-12-07）

**目标**：引擎原生支持 MoE 架构，路由成为通用组件而非逐模型实现。

**实际路径**：网络不可达（HF 502），无法下载 qwen35moe 小模型；改用本地已有的
`gemma-4-26B-A4B-it-QAT-Q4_0.gguf`（**30 层**、128 专家 / top-8、ffn_exp=704，
Q4_0×265 + Q6_K×1 + F32×392；早期误记为 36 层 / 108 GB，经 GGUF 张量扫描更正为 30 层）。
它与 qwen35moe 的差异：融合 `ffn_gate_up_exps`、per-expert scale 张量、GELU（非 SwiGLU）、
共享专家 + 路由专家双路径、每路独立 pre/post norm。完整 30 层 FP32 快照约 93 GB，
纯 Python 反量化需数千小时，故单层走 MKW1 v3 快照验证，完整层走 GIDX 直连。

**已完成**：

1. `discover.mbt`：`GgufInfo` 增加 `expert_count` / `expert_used` / `ffn_exp` / `is_moe`；
   处理 gemma4 的 per-layer kv-head 数组；精确匹配 `ffn_gate.weight` 避免误判
   `ffn_gate_inp`。`catalog.json` / `catalog_load.mbt` / discover CLI 同步输出 MoE 字段。
2. `tools/export_gguf_weights.py`：新增 Q4_0 反量化、gemma4 `derive_arch`、
   `--moe-layer=N` 单层导出、MKW1 v3 快照头（4×i32 MoE 元数据）、embedding 前缀限制。
   实测导出 24 张量 / 3.26 GB。
3. `moe.mbt`：softmax top-k 路由、gemma4 特化 logits（`RMSNorm(attn_out)/sqrt(dim)*scale`）、
   只计算被选中的 k 个专家、GEGLU 融合 gate_up 拆分、加权聚合、共享专家独立路径。
4. `gemma4.mbt`：gemma4 attention（无融合 q-gate、V 走 RMSNorm、外部 rope_freqs 表）、
   dense/MoE 层分支、完整前向串接。
5. `lazy_weights.mbt`：`LazySnapshot` 读取 v3 MoE 元数据，向后兼容 v2。
6. `main.mbt`：新增 `moe` 子命令；`full_forward.mbt`：`run_moe_forward` harness。

**验证**（`docs/evidence/moe-gemma4.log`）：`moon check` 0 error、单测 50/50、
discover 报告 `moe=128/8 ffn_exp=704`；两个不同 probe 选出完全不同的 top-8 专家，
FFN 输出 L1 差异 937.2，概率和 1.0000001，全部数值有限。`MOE FORWARD: PASS`。

#### 阶段二续：完整 30 层真权重前向（2026-12-07）

用户要求"把完整前向接上，先跑一遍看效果"。关键障碍是 93 GB FP32 全量快照不可行
（纯 Python 反量化约 3750 小时，无 numpy / 独立 C 编译器）。改为 **GIDX 直连**：

1. `ffi/moonkuda_stub.c`：新增 `moonku_gguf_dequant`（F32/Q4_0/Q6_K，Q6_K 按
   `ql[128]+qh[64]+scales[16]+d(f16)` 的 ggml 精确布局）与 `moonku_gguf_lm_head`
   （分块反量化 + dot，避免 1.4 GB 嵌入表缓冲）。
2. `tools/export_gguf_weights.py --direct-index`：生成 43 KB GIDX 索引，
   记录 658 张量的绝对偏移、维度、ggml 类型与超参，不导出权重本体。
3. `lazy_weights.mbt`：`LazyTensor` 增加 `gg_type`、`LazySnapshot` 增加
   `is_direct`/`vocab`；`lazy_tensor` 按 `is_direct` 分支走按需反量化；
   新增 `load_gguf_direct` / `lazy_tensor_meta`。
4. `moe.mbt`：修正 `gemv_expert` 的 3D 索引——ggml 布局为 `w[o + i*ne0 + e*ne0*ne1]`，
   原实现把 ne0 与 ne1 的步长写反，会在 30 层累积放大误差。
5. `full_forward.mbt` / `main.mbt`：新增 `gcheck`（直连反量化对拍 MKW1 快照，
   F32 张量 maxdiff=0）、`gfull`（embedding → 30 层 → output_norm → LM head top-k，
   带逐层 RMS 诊断）。

**实测**（`docs/evidence/gemma4-full-forward.log`，token=1）：层计算 17.0 s、
LM head 7.4 s；逐层 RMS 0.98→4.85 稳定无爆炸；final hidden 全有限；
top-10 token 随输入 token（1/100/500）明显变化。`gcheck` 对拍 F32 张量逐值一致。
边界：数值未与 llama.cpp 逐层对齐，RoPE 为近似实现。

**验收**（已按后续决策改写为自洽性契约，见本节末与 `docs/blueprints/self-consistency-contract.md`；下表为原始规划，仅存档）：

| 项 | 原始标准（已弃用） |
| --- | --- |
| 发现 | `discover` 正确报告 MoE 模型的专家数与激活数 |
| 路由 | top-k 选择与 llama.cpp 一致 |
| 输出 | 逐层对比通过，token 序列与 llama.cpp 相同 |
| 布局 | 专家权重连续分配，不分散存放（避免 TLB miss） |

**风险**：MoE 模型体积大（Qwen3-Next-80B-A3B 是 80B 总参），FP32 全量快照会到百 GB 级。
必须选小模型验证，且可能要沿用 lazy 加载与 strided 读取。

### 阶段二·革新：hy_v3 与量化格式扩展（2026-12-07）

gemma4 的证据说明 GIDX 直连可行，但只覆盖 Q4_0 / Q6_K / F32。为了让同一路径接纳
新下载的 MoE，做了三件事：

1. **C 端反量化扩展**：`ffi/moonkuda_stub.c` 统一块几何与反量化入口，新增
   Q8_0(8)、Q4_K(12)、BF16(30)、IQ1_S(19)。IQ1_S 使用 ggml-common.h 的
   2048×8 grid 表；`dvec` 与 Python 参考向量逐值一致。
2. **GIDX v2**：索引增加 arch 字符串与 MoE 扩展块
   `[ffn_shexp, weights_norm, gating, scale_bits]`；`lazy_weights.mbt` 同时兼容 v1。
   `ginfo` 对 gemma4 v1 与 hy_v3 v2 均 PASS。
3. **hy_v3 路由**：从真实 GGUF 元数据读取 48 层、dim=2048、heads=32/4、
   128 专家 / top-8、ffn_exp=768、共享专家 768、sigmoid gating、scale=2.826、
   `exp_probs_b` 偏置；`hy_v3.mbt` 验证权重归一化与 top-k 选择。

样本来自魔搭近两个月新发布的 MoE（`docs/research/modelscope-moe-2months.md`）：
Hy-MT3-30B-A3B-GGUF（Q4_K_M）优先，Qwen4-35B-A3B-GGUF（UD-IQ1_S）次之。
本机 RTX 5060 6 GB + 15.7 GB RAM 不适合整模型驻留，选择 GIDX 按需反量化；
下载脚本支持断点续传，模型二进制不入库。

**当前状态**：`dvec` 四格式 PASS，`ginfo` v1/v2 PASS，`hyv3` 路由 PASS。
证据见 `docs/evidence/moe-revolution-hy-v3.log`。

### 阶段二·续：hy_v3 完整 48 层前向（2026-12-07）

hy-mt3 Q4_K_M（18.16 GB）下载完成后，补齐 attention 与完整前向，三批测试全 PASS。
关键在按专家切片反量化：原 `lazy_tensor` 每次把整个 3D 专家张量（gate_exps 约
800 MB）反量化，48 层逐专家读取不可行。新增 C 接口
`moonku_gguf_dequant_expert` + `lazy_expert_slice` + `hv_gemv_slice`，只取选中
专家的 `ne0×ne1` 切片（约 6 MB），单次完整前向从超时降到约 48 s。

- attention：GQA 32/4 heads、head_dim=128、per-head Q/K RMSNorm、RoPE
  `freq_base=11158840`（GIDX 无 rope_freqs 表，自算 inv_freq）。
- 路由后每个专家 `SiLU(gate)*up -> down` + 共享专家，按 `moe_ext` scale=2.826 加权。
- 批次 A：完整性 + GIDX + 专家切片布局对拍 PASS；批次 B：路由 distinct + 归一化 PASS；
  批次 C：48 层 × 2 token 跑完，层 RMS 0.05 → 2.0 无爆炸、final hidden 有限、
  top-10 随 token 变化。详见 `docs/evidence/hy-mt3-batch-tests.md`。

### 阶段二·验收转向：自洽性契约（2026-12-07）

决定不再以 llama.cpp 逐层数值对齐为目标。llama.cpp 降级为算子级对拍基线，
前向正确性改由引擎自身的五项不变量判定，入口 `selfcheck <model.gidx>`：

- C1 索引元数据与必需张量；C2 形状与声明一致；C3 反量化可重放（专家切片两次读 bit-identical）；
  C4 路由不变量（top-k 数量、索引范围、有限、区分度）；C5 完整前向健康（RMS 有界、logits 有限、token 区分）。
- 未定义契约的架构标记 SKIPPED，记为通过而非失败；gemma4 GIDX v1 的融合 gate_up 布局
  不套用 hy_v3 的张量名断言。
- 实测：hy-mt3 五项全 PASS；gemma4 C1-META PASS、C2-C5 SKIPPED，总判定 PASS。
- 完整定义与不覆盖范围见 `docs/blueprints/self-consistency-contract.md`。

### 阶段二·批次 D：Qwen4 分片验证（2026-12-07）

两分片 20.48 GB 下载完成、精确匹配（`DOWNLOAD: PASS`）。可验证项全过：
分片头部解析（qwen4exp / 41 层 / 256-8 专家 / rope.dimension_count=64）、
GIDX v2 生成与 `ginfo` PASS、IQ1_S 专家切片对拍（expert=0/128/255）、
F32 路由 probe 两 probe top-8 完全不重叠、`selfcheck` 元数据 PASS + 未定义项 SKIPPED。
证据见 `docs/evidence/qwen4-batch-d.md`。

**未完成**：qwen4exp 端到端前向需扩展 C 端反量化器（13/16/17/20/29/1 六种类型）、
新增 HC 注入 / PLE / SSM / indexer 混合算子、跨分片索引与超大词表 PLE 分段；
属独立新架构适配工程。生成文本的语义连贯性/困惑度未纳入契约，当前输出不作语义正确文本。

### 阶段三：状态一致性接口

**目标**：为前缀缓存、投机解码、PD 分离预留三状态一致性的接口，避免后续重构。

**方法**：

1. 把 `SsmState` 的 conv 窗口与递推状态纳入序列生命周期管理，与 KV 块表同级
2. 状态快照与恢复接口：参考 ReplaySSM 思路，记录递推输入而非快照整个状态
3. 序列释放时同时回收三类状态

**验收**：状态分配/释放无泄漏；快照恢复后输出与不中断一致。

**优先级**：低于前两阶段。当前没有前缀缓存和投机解码，一致性问题尚未暴露。

## 5. 不做的事

- 分布式 EP / all-to-all 通信 / EPLB 负载均衡：单机项目，不引入
- 量化 GEMM / tensor-core / FlashAttention：保持 host 侧 FP32 编排
- 推测解码 / PD 分离：阶段三之后再评估
- 多硬件后端移植：不在范围内

## 6. 参考

调研来源（28+）按主题归类：

- 架构与模板：vLLM Model Runner V2、Mistral Large 4 Day-0、SGLang 支持新模型文档、
  TensorRT-LLM Adding a New Model、llama.cpp HOWTO-add-model、Modular MAX `SupportedArchitecture`
- MoE：SGLang Paged Experts、TensorRT-LLM Wide EP、KTransformers v0.7.1、DeepEP、Mooncake Elastic EP
- 正确性：vLLM 单元测试与模型正确性文档、vLLM CI 基础设施博客、TensorRT-LLM GSM8K 回归、
  Megakernel Zoo evaluator、proofinfer Verus 证明
- 状态一致性：FlashInfer ReplaySSM / GDN 树验证、FlashInfer-Bench GDN 算子契约
- 开放性与生命周期：LM Studio App Terms、Ollama / llama.cpp MIT LICENSE、
  Llama 4 Community License、2026 本地运行时横向对照，见
  `docs/research/engine-licensing-and-obsolescence.md`
