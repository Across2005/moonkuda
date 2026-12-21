# DSpark 开源实现调研与 MoonKUDA 原生对齐（2026-12-19）

范围：MiniCPM5-15B-A2.5B-DSpark 草稿模型在 MoonKUDA 中的原生投机解码实现。
本文记录公开资料/参考代码结构，以及 MoonKUDA 的逐项对齐位置与剩余边界。

## 1. DSpark 与推理引擎的关系

DSpark 不是某个引擎的私有格式，而是一套“并行主干 + 半自回归 Markov 头 +
置信度头（可选）+ 置信度调度验证”的投机解码框架：

- 官方训练/评估/模型实现：**DeepSpec**（DeepSeek 开源，MIT）
  <https://github.com/deepseek-ai/DeepSpec>
  - DSpark 论文：<https://arxiv.org/abs/2607.05147>
  - 关键实现：
    - `deepspec/modeling/dspark/qwen3/modeling.py`（`Qwen3DSparkModel`、
      `Qwen3DSparkAttention`、`Qwen3DSparkDecoderLayer`）
    - `deepspec/modeling/dspark/common.py`（`AcceptRatePredictor`、
      `extract_context_feature`、`create_noise_embed`、`create_position_ids`、
      `create_dspark_attention_mask`）
    - `deepspec/modeling/dspark/markov_head.py`（`VanillaMarkov` 等）
    - `deepspec/eval/dspark/draft_ops.py`（`forward_dspark_draft_block`、
      `build_dspark_proposal`、confidence 前缀截断）
    - `deepspec/eval/base_evaluator.py`（`verify_draft_tokens`、
      `generate_decoding_sample`）
  - 官方发布草稿 checkpoint：`deepseek-ai/dspark_qwen3_{4b,8b,14b}_block7`、
    `deepseek-ai/dspark_gemma4_12b_block7`；MiniCPM5 的 DSpark 检查点同样按该格式
    导出（`general.architecture=dflash`，`dflash.*` 元数据 + Markov/confidence 张量）。
- **llama.cpp** 已原生支持 DSpark（PR #25173，复用 DFlash drafter）：
  - `src/models/dspark.cpp` / `src/models/dflash.cpp` / `common/speculative.cpp`
  - `--spec-type draft-dspark --spec-draft-n-max 7`；draft GGUF 的 `fc`、
    `markov_w1/w2`、`conf_proj`、`dflash.target_layers`、`dflash.block_size`、
    `dflash.sample_from_anchor` 与 `tokenizer.ggml.mask_token_id`。
- **vLLM** 同样有 `method="dspark"`、`Qwen3DSparkModel`/`DSparkDraftModel`
  路由及 confidence-scheduled verification（vLLM 文档/博客与 PR #52197 等）。
- MiniCPM5 README 给出的 SGLang 命令行也使用 `--speculative-algorithm DSPARK`。
- 因此“像 Llama 一样”的准确说法是：DSpark 有公开的 DeepSpec 参考实现与
  llama.cpp/vLLM/SGLang 等引擎适配；MoonKUDA 需要按同一计算图原生实现，
  不是调用 llama.cpp 二进制，也不能只靠配置加载。

## 2. 参考结构（Qwen3 DSpark draft + MiniCPM5 target）

1. 目标模型（MiniCPM5-15B-A2.5B，28 层）在 `target_layer_ids=[1,7,13,19,25]`
   （0-based decoder layer 输出）处提取 hidden，按顺序拼接为 5×2048=10240 维。
   - draft GGUF 中 `dflash.target_layers=[2,8,14,20,26]` 是“层输入索引”，
     对应输出层索引减 1：`[1,7,13,19,25]`，与 config 一致。
2. Draft encoder：`fc.weight [10240,2048]`（BF16，无 bias）→
   `enc.output_norm.weight` RMSNorm（eps=1e-6）→ 每个已提交 token 一条 2048 维
   上下文特征。
3. Draft 主干：5 层 Qwen3 dense（hidden=2048，32 heads / 2 kv heads，head_dim=128，
   q/k 每头 RMSNorm，full-head NeoX RoPE theta=5e6，SwiGLU ffn=8192）。
   - 上下文 K/V：对每个已提交目标 token 的编码特征做 `k_proj`/`v_proj`；
     K 做每头 RMSNorm + RoPE（位置=该 token 绝对位置），V 不 norm 不 RoPE；
     存入 draft 上下文 KV cache。
   - 噪声块：长度 `block_size=7`，输入 token 为
     `[anchor_token, mask_token_id × 6]`；`mask_token_id=5`（`<|fim_prefix|>`，
     来自 GGUF `tokenizer.ggml.mask_token_id`）；embedding 复用目标模型
     `token_embd`（draft GGUF 无 token_embd / output.weight）。
   - 块内注意力：非因果，同时 attend 已提交上下文 KV 与整个 7-token 块；
     块内位置为 `start .. start+6`（start=锚点 token 的位置），上下文位置为
     `0 .. start-1`，RoPE 使用绝对位置。
   - 输出经 `output_norm.weight` 后，用目标模型 `output.weight` 计算每个块位置
     的 base logits（draft 与 target 共享 LM head）。
4. 半自回归 Markov 头（VanillaMarkov，rank=256）：
   - `markov_w1.weight [256,130560]` 按 token id 取 256 维向量；
   - `markov_w2.weight [256,130560]` 把 256 维投影回词表；
   - 链式：`prev_0=anchor`，`col_i = base_logits_i + markov_w2 @ w1[prev_i]`，
     `prev_{i+1}=argmax/sample(col_i)`；`sample_from_anchor=true` 时位置 0 即
     第一个 draft 预测槽。
5. 置信度头（`enable_confidence_head=true`，`confidence_head_with_markov=true`）：
   - 输入 `[hidden_i (2048); markov_w1[prev_i] (256)]`；
   - `conf_proj.weight [2304,1]` + `conf_proj.bias [1]` → sigmoid；
   - 置信度阈值可前缀截断（llama.cpp `--spec-draft-p-min` / DeepSpec
     `confidence_threshold`）。
6. 目标验证（参考 `verify_draft_tokens`）：
   - `verify_input_ids = [anchor, draft_0, ..., draft_{n-1}]`；
   - 目标一次/顺序验证，比较每个位置目标 argmax 与 draft token，取最长接受前缀；
     接受 k 个 draft 时提交 `draft_0..draft_{k-1}` + 一个 target 修正/奖励 token；
   - 用刚提交 token 的目标层 hidden（经 draft encoder）更新 draft 上下文 KV，
     推进 `start += k+1`；贪心温度下与逐 token 目标生成完全一致。

## 3. MoonKUDA 原生对齐实现

新增 `src/dspark.mbt`（同包特性叶，不调用外部引擎）：

| 参考步骤 | MoonKUDA 实现 |
| --- | --- |
| 目标层 hidden 提取 | `src/minicpm5.mbt::m5_forward_step_capture`：目标 28 层前向在 [1,7,13,19,25] 层后收集 2048 维 hidden，KV 按位置缓存 |
| Draft 编码器 | `src/dspark.mbt::dp_encode_feature`：目标特征 10240 → `fc.weight` → `enc.output_norm` RMSNorm |
| 上下文 KV 注入 | `dp_inject_context`：每层 `attn_k/v.weight`，K 每头 RMSNorm+RoPE，位置=目标 token 绝对位置 |
| Draft 块主干 | `dp_block_hidden`：7-token 块 `[anchor, mask×6]` 复用目标 `token_embd`；5 层 Qwen3 dense；块内非因果 attend 上下文 KV + 块 KV；最终 `output_norm` |
| 共享 LM head | `dp_lm_logits`：完整 130560 词表 logits（目标 `output.weight`） |
| Markov 头 | `dp_tensor_row_f32(markov_w1)` + `m5_gemv(markov_w2)` 链式 bias；支持可选 `markov_w2.bias` |
| 置信度头 | `dp_confidence`：`[hidden; markov_w1[prev]]` → `conf_proj` + bias → sigmoid；`p_min` 前缀截断 |
| Draft 提议 | `dp_propose`：块隐状态 → base logits → Markov 链式 greedy 采样 → 置信度 |
| 目标验证 + KV 更新 | `minicpm5_dspark_generate`：顺序目标验证、最长匹配前缀接受、目标层 hidden 经 encoder 注入 draft KV、修剪到 `max_new_tokens` |
| 元数据解析 | `dspark_load`：从 GGUF 读取 `dflash.block_size`、`dflash.target_layers`、`tokenizer.ggml.mask_token_id`、`sample_from_anchor` 与 `markov_w1` 维度；无架构名字符串分支 |
| CLI | `m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens]` |

Draft GIDX：`docs/evidence/moonkuda/weights/minicpm5-dspark.gidx`（4,113 B，62 张量，
由 `tools/export_gguf_weights.py --gidx-from=<draft.gguf> --gidx-out=...` 生成）。
`ffi/moonkuda_stub.c` 的 `moonku_gguf_gemv_rows` 增加 BF16 快速路径，避免 draft
BF16 矩阵逐元素走通用反量化函数。

## 4. 当前边界

- 仅实现贪心（temperature=0）验证路径；概率采样/拒绝采样与 residual 分布采样
  尚未接入（`dp_propose` 内有完整 logits，后续可直接扩展）。
- `p_min` 置信度前缀截断参数已存在于 API，CLI 暂固定为 0。
- 主机路径：目标与 draft 均为主机 GIDX 流式实现（本机 debug 约 13–14 s/target token，
  Draft 块约 10–15 s）。
- GPU 路径（2026-12-19 新增）：`src/engine/minicpm5_dev.mbt` + `src/engine/dspark_dev.mbt`
  实现 target Tier0 常驻 + WeightPlane 专家流式，draft 5 层/上下文 KV/7-token 块/
  Markov 链设备执行，CLI 为 `m5gpu` / `m5dsparkgpu`；初版 8-token 生成 8.9 s，
  逐 cycle 与主机日志一致。随后加入 early-stop 验证（首个 draft 不匹配即停止验证、
  尾部直接 target 前向、draft 上传后重算 target Tier1 预算以适配 8 GB 显存）与 CLI
  可选 `p_min`；32-token 与纯 target 都是 36 次 target forward、输出逐 token 一致，
  gen 11.70–11.94 s vs 纯 target 11.20–11.33 s（仅慢约 3–5%）。随后实现
  layer-major 批量验证（`m5_target_forward_batch` + `m5_moe_ffn_batch_dev`）：
  B 个验证位置共享一次 router sync，按层取专家并集后每个唯一专家切片从
  NVMe/pinned 只加载到 GPU 一次并复用于选中它的多个 token；同时批量 prompt
  prefill。默认 `p_min=0.7, batch=1` 下 32-token 为 7.67–7.75 s vs 纯 target
  8.84–9.13 s（快约 14%，输出逐 token 一致），12-token prompt+4 token 快约 26%，
  8-token 短生成略慢约 6%。证据见
  `docs/evidence/l44-minicpm5-dspark-gpu-2026-12-19.log`、
  `docs/evidence/l44-minicpm5-dspark-gpu-early-stop-2026-12-19.log` 与
  `docs/evidence/l44-minicpm5-dspark-gpu-batch-2026-12-19.log`。随后加入
  融合多头因果 GQA+门控、融合 SiLU/scale-add、批量 Q4_K/Q6_K/BF16 GEMV
  （≤8 token 权重复用）、draft 块批量投影与融合非因果注意力、槽位前
  置信度早停及 `max_new<=8` 免 draft 快路径；同会话 32-token 为
  4.61–4.72 s vs 纯 target 5.28–5.83 s（快约 11–21%），12+4 为
  2.03–2.17 s vs 2.34–2.45 s，8-token 2.06 s vs 2.44 s，见
  `docs/evidence/l44-minicpm5-dspark-gpu-fused-2026-12-21.log`。随后又做
  存储/缓存与专家融合优化（markov_w1 移出显存、Tier1 5.2 GB 无 eviction、
  reader 256 槽×4 worker 单次 pinned 分配、staging 224/72 MiB、
  `gemv_q4k_dual` / `gemv_q6k_scaled_add`）：同会话 32-token DSpark
  3.36–3.38 s vs 纯 target 4.27–4.39 s（快约 21–24%），12+4 1.44 vs
  2.05 s，8-token 1.48 vs 1.81 s，build 1.64→1.38 s，见
  `docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log`。仍无服务
  接入或置信度调度器。
- `sample_from_anchor=false`（SpecForge 奖励锚点槽）格式尚未处理；MiniCPM5
  检查点为 `sample_from_anchor=true`。
- 数值跨实现（对 llama.cpp/DeepSpec）逐张量对拍尚未做；本轮验证为：
  真实权重下贪心输出与无 draft 的 `m5prompt` 完全一致，且 draft 在真实提示上
  给出语义合理候选（部分被目标接受）。
