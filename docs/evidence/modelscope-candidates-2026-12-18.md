# ModelScope 候选模型调研与下载记录（2026-12-18）

目的：评审 4 个候选模型/仓库的参数、架构、权重格式与 MoonKUDA 兼容性，
从 ModelScope 下载适合当前引擎（8 GB VRAM、Windows、GIDX/MKW1 权重路径）测试的模型并记录。

## 0. 结论速览

| ModelScope ID | 类型/架构 | 精确参数 | 权重格式/大小 | 本地动作 | MoonKUDA 兼容性 |
|---|---|---:|---|---|---|
| `nanbeige/Nanbeige4.3-3B` | Dense decoder-only，`nanbeige`（Looped Transformer） | 4,169,800,704 BF16（非 embedding 3.15B） | safetensors 2 分片 8.34 GB | 仅下载配置/建模代码/tokenizer/索引元数据 | 不支持（需新增 looped arch 前端与权重转换） |
| `Shanghai_AI_Laboratory/Sage-Decision-1.5-2B` | 多模态决策模型，`Qwen3_5ForConditionalGeneration`（文本 `qwen3_5_text`） | 文本 1,881,825,088；总 2,213,241,664（含 vision/projector） | safetensors BF16：language 3.7637 GB + projector 0.0503 GB + vision 0.6125 GB | **下载文本分支语言权重 + config/tokenizer** | 文本架构与现有 `qwen35` 匹配；但有非因果全注意力/决策头/视觉，需转换+适配 |
| `OpenBMB/MiniCPM5-15B-A2.5B-DSpark` | 投机解码草稿模型，`Qwen3DSparkModel`（`model_type=qwen3`） | 428,633,601 BF16（约 0.43B，不含共享 embedding/LM head） | safetensors 单文件 0.857 GB；无 tokenizer | 仅下载 config/README | 不支持（非独立模型，需目标 MiniCPM5-15B-A2.5B + DSpark 头） |
| `strata-engine/Qwen4-35B-A3B-Strata` | 现有 Qwen4-35B-A3B 的 Strata 专有量化包（MoE，35B 总/~3B 活跃） | 基座同 Qwen4-35B-A3B；`PLE-Q4.gguf` 含 20,480,395,008 个 PLE 元素 | Strata 容器 11.49–28.08 GB + PLE GGUF 11.52/21.76 GB | 仅下载 README/SHA256SUMS/configuration | 不兼容：`.strata` 需 Strata 应用；PLE GGUF 仅查找表且行数与本机 qwen4exp 不一致 |

## 1. nanbeige/Nanbeige4.3-3B

- 许可：Apache-2.0。ModelScope：`https://www.modelscope.cn/models/nanbeige/Nanbeige4.3-3B`
- 架构：`NanbeigeForCausalLM` / `NanbeigeModel`，`model_type=nanbeige`，**Looped Transformer**：
  - `num_hidden_layers=22` 物理层，`num_loops=2`（`loop_loss_weights=[]`，`_get_num_loops` 取 `num_loops`）→ 每个 token 顺序执行 22 层 ×2 圈（权重共享、每圈独立 KV cache 层索引）；`skip_loop_final_norm=false`。
  - `hidden_size=3072`，`intermediate_size=10752`，`num_attention_heads=48`，`num_key_value_heads=8`，`head_dim=128`，`vocab_size=166144`，`max_position_embeddings=524288`，`rope_theta=120000000`，`rms_norm_eps=1e-5`，`hidden_act=silu`，无 attention bias，`tie_word_embeddings=false`，BF16。
  - 张量：201 个 tensor；`embed_tokens`/`lm_head` 各 `[166144, 3072]`；`q_proj [6144,3072]`、`k/v_proj [1024,3072]`、`o_proj [3072,6144]`、MLP `gate/up [10752,3072]`、`down [3072,10752]`。
  - 参数：**4,169,800,704**（含 embedding/lm_head 1.021B；非 embedding 3.149B，与卡片“3B non-embedding”一致）；BF16 权重 8.34 GB（两 shard 4,998,795,368 + 3,340,829,360 B）。
- 本地下载：`models/candidates/Nanbeige4.3-3B/` 仅 config/README/`configuration_nanbeige.py`/`modeling_nanbeige.py`/tokenizer（约 22 MB 小文件）；**未下载 8.34 GB 权重**（新架构需先实现 looped 前向与转换；BF16 8.34GB 也超出本机 8GB VRAM）。
- 兼容性结论：MoonKUDA 当前无 `nanbeige` 架构、无 loop 权重复用/每圈 KV 逻辑，不支持直接运行；需新增架构实现 + safetensors→GGUF/MKW1 转换后再评估。

## 2. Shanghai_AI_Laboratory/Sage-Decision-1.5-2B（选中下载文本权重）

- 许可：Apache-2.0（仓库同时附 `LICENSE-QWEN`）；ModelScope：`https://www.modelscope.cn/models/Shanghai_AI_Laboratory/Sage-Decision-1.5-2B`
- 架构：`Qwen3_5ForConditionalGeneration`，`model_type=qwen3_5`；由 `Qwen/Qwen3.5-2B` 微调的**原生结构化决策模型**（输入 state/questions/可选图片，输出每题候选符号概率分布；不做自由生成）。
  - 文本配置 `text_config`（`qwen3_5_text`）：
    - `hidden_size=2048`，`num_hidden_layers=24`，`intermediate_size=6144`，`vocab_size=248320`，`max_position_embeddings=262144`，`rms_norm_eps=1e-6`，`tie_word_embeddings=true`。
    - 层型：`full_attention_interval=4`，`layer_types` 中 layer 3/7/11/15/19/23 为 `full_attention`（6 层），其余 18 层为 `linear_attention`（Gated DeltaNet）。
    - 全注意力：`num_attention_heads=8`，`num_key_value_heads=2`，`head_dim=256`，`attn_output_gate=true`（`q_proj [4096,2048]` = 2*qdim 交错 q+gate，`q_norm/k_norm [256]`，`k/v_proj [512,2048]`，`o_proj [2048,2048]`）。
    - 线性注意力（SSM/GDN）：`linear_num_key_heads=16`、`linear_num_value_heads=16`、`linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_conv_kernel_dim=4`；`in_proj_qkv [6144,2048]`、`in_proj_z [2048,2048]`、`in_proj_b/a [16,2048]`、`conv1d [6144,1,4]`、`A_log/dt_bias [16]`、`norm [128]`、`out_proj [2048,2048]`。
    - RoPE：`rope_theta=1e7`，`partial_rotary_factor=0.25`，`mrope_interleaved=true`，`mrope_section=[11,11,10]`。
  - 自定义 `sage_decision_attention`: `mode="noncausal_full_attention"`、`full_attention_layers=6`、`gated_delta_net_layers=18`（GDN 递推保持因果；6 个全注意力层在推理时改为**双向非因果**），`head="marker"`。
  - 视觉分支：`vision_config`（24 层、hidden 1024、intermediate 4096、16 heads、hidden_act=gelu_pytorch_tanh、patch=16/merge=2/temporal=2、out_hidden_size=2048、num_position_embeddings=2304）+ projector；多模态输入 token 248053–248057。
- 参数与文件：语言分支 **1,881,825,088 BF16**（320 tensor，文件 3,763,692,024 B）；vision 306,258,720 + projector 25,174,332；总计 **2,213,241,664**。文本张量形状/数量与本仓库已有 `qwen2b-full.bin`（Qwen3.5-2B MKW1 快照，320 tensor）**逐一对应**，可映射为 `qwen35` 快照布局。
- 本地下载（`models/candidates/Sage-Decision-1.5-2B/`，`.gitignore` 忽略）：
  - 已下载 config/README/chat_template/tokenizer/vocab/merges/index/inference.py/LICENSE 等 13 个小文件；
  - 已下载 **`model-language-0001-save_rank0.safetensors`（3,763,692,024 B，BF16 文本权重）**；
  - 未下载 vision/projector safetensors（MoonKUDA 目前为纯文本引擎，尺寸/架构已记录）。
- 兼容性与注意：
  - 文本权重可按 Qwen3.5-2B 布局映射到现有 `qwen35` 引擎（`linear_attn.in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/A_log/dt_bias/conv1d/norm/out_proj` → `attn_qkv/attn_gate/ssm_beta/ssm_alpha/ssm_a/ssm_dt.bias/ssm_conv1d/ssm_norm/ssm_out`；`self_attn.*` → `attn_q/k/v/output/q_norm/k_norm`；`mlp.*` → `ffn_gate/up/down`；`embed_tokens/norm` → `token_embd/output_norm`）。
  - **语义警告**：Sage-Decision 的 6 个全注意力层推理时是双向非因果的，MoonKUDA `qwen35` 当前只实现因果注意力；因此转换后只能作为 Qwen3.5-2B 文本骨架的加载/前向兼容性冒烟测试，不能复现其官方决策打分（还需非因果全注意力开关 + marker/decision 头；多模态还需 vision/projector）。

## 3. OpenBMB/MiniCPM5-15B-A2.5B-DSpark

- 许可：Apache-2.0。ModelScope：`https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-DSpark`
- 定位：**投机解码草稿模型**（DSpark），不是独立聊天模型；目标模型为 `MiniCPM5-15B-A2.5B`（MoE 15B-A2.5B），本仓库只提供 draft。
- 架构：`Qwen3DSparkModel`（`model_type=qwen3`）：
  - 5 层 draft DecoderLayer（全部 `full_attention`），`hidden_size=2048`，`intermediate_size=8192`，`num_attention_heads=32`，`num_key_value_heads=2`，`head_dim=128`，`vocab_size=draft_vocab_size=130560`，`max_position_embeddings=524288`，`rope_theta=5e6`，`rms_norm_eps=1e-6`。
  - DSpark 专用：`block_size=7`（一次 draft 7 tokens）、`num_target_layers=28`、`target_layer_ids=[1,7,13,19,25]`、`fc.weight [2048,10240]`（5 个目标 hidden 2048 投影）、`markov_head_type=vanilla`、`markov_rank=256`、`markov_w1/w2 [130560,256]`、`confidence_head`（`proj [1,2304]`，`confidence_head_alpha=1.0`，`with_markov=true`）、`mask_token_id=5`、`projector_type=dspark`。
  - 参数：**428,633,601**（约 0.43B，不含共享目标 token embedding/LM head）；单文件 `model.safetensors` 857,273,722 B（62 tensors，BF16）。
- 本地下载：`models/candidates/MiniCPM5-15B-A2.5B-DSpark/` 仅 config/README-cn/README/configuration（~12 KB）；**未下载 0.857 GB 权重**（草稿模型不能独立生成；需目标 MiniCPM5-15B-A2.5B + 投机解码调度，且 DSpark 头不在 MoonKUDA 支持范围）。
- 备注：README 提及 GGUF 版本在 `MiniCPM5-15B-A2.5B-DSpark-GGUF`；若未来做投机解码再评估下载。

## 4. strata-engine/Qwen4-35B-A3B-Strata

- 许可：基座模型 Apache-2.0；Strata 引擎 MIT。ModelScope：`https://www.modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata`
- 性质：**不是新架构**，是 Qwen4-35B-A3B（35B 总参、约 3B 活跃，MoE）面向 Strata 应用（>=0.2.26）的量化包；`.strata` 为专有容器格式，需要 Strata runtime，不能由 MoonKUDA 直接读取。
- 文件清单（SHA256SUMS 已下载）：
  - `Qwen4-35B-A3B-Compact.strata` 11,489,329,152 B（专家平均 2.13 bits，官方 36 prompt 下一词一致率 89.3%）
  - `Qwen4-35B-A3B-Balanced.strata` 22,636,199,936 B（4.85 bits，96.8%）
  - `Qwen4-35B-A3B-Ultra.strata` 28,078,309,376 B（6.21 bits，97.6%）
  - v3 QAT 变体：Compact-v3 15,262,613,504 B；Balanced-v3 24,869,666,816 B
  - 必需查找表：`Qwen4-35B-A3B-PLE-Q4.gguf` 11,520,226,288 B（单 tensor `per_layer_token_embd.weight` dims `[128, 160003086]`，type 20 = IQ4_NL，`general.architecture=strata-ple`）；`Qwen4-35B-A3B-PLE-Q8_0.gguf` 21,760,423,792 B（同 dims，type 8 = Q8_0）
  - 可选：`MTP.strata`/`MTP-ptq-*.strata` 375,226,368 B、`Vision.strata` 893,190,144 B、`Loop.safetensors` 147,355,424 B
  - 默认 KV 占用 10,560 B/token（约 0.32 GiB/32K）。
- 本地下载：`models/candidates/Qwen4-35B-A3B-Strata/` 仅 README/SHA256SUMS/configuration（约 11 KB）；**未下载 11–28 GB 权重**：MoonKUDA 已在本机 `models/moe/` 拥有可运行的 Qwen4-35B-A3B 两分片 GGUF（IQ1_S + PLE shard2）；Strata 的 `.strata` 无法读取，且其 `PLE-Q4.gguf` 行数 `160003086` 与本机 qwen4exp PLE 的 `(128, 160003584)` 相差 498 行，不能直接替换；若要利用需先实现 Strata 容器读取/导出或修正 PLE 行映射。

## 5. 下载与忽略规则

- 下载根目录：`models/candidates/`（被 `.gitignore` 的 `/models/` 忽略，不进仓库）。
- 大权重只下载选中的 Sage-Decision-1.5-2B 文本分支：
  - `models/candidates/Sage-Decision-1.5-2B/model-language-0001-save_rank0.safetensors`（3,763,692,024 B）
  - 其 Sha256 按 ModelScope 文件清单：`3b174e2cefa3760f6a432008bfe75b0dcbbcf9804b660c9414b7d6d4e377a860`
  - 小文件（config/tokenizer 等）共 13 个。
- 其余候选只保存元数据；原因如上（架构不支持/草稿非独立/专有容器/重复模型）。

## 6. 下一步建议（“然后”）

1. **Sage-Decision-1.5-2B 文本骨架冒烟测试**：把已下载的 language safetensors 按 Qwen3.5-2B 布局转换为 MKW1 v2 快照 + `.idx`（320 tensors，F32 约 7.53 GB），跑 `full`/`bench` 验证 `qwen35` 非 MoE 路径可加载、输出有限且 token 区分；明确注明这是**因果 qwen35 兼容性检查**，不等同于官方非因果决策推理。
2. 若要让 Sage-Decision 真正工作：在 qwen35 前向增加 `noncausal_full_attention` 模式（仅 6 个 full-attn 层）+ marker/decision 打分流程 + tokenizer `.mkt1` 导出 + 可选 vision/projector 支持。
3. 若要把 Nanbeige4.3-3B 纳入：实现 `nanbeige` looped 架构（22 层 ×2 loops、每圈 KV 索引）、safetensors 转换，再下载 8.34GB 权重并跑自洽性测试；当前 8GB VRAM 适合作为流式/主机回退目标。
4. MiniCPM DSpark 仅在决定做投机解码（还需 MiniCPM5-15B-A2.5B 目标模型）时再下载 0.86GB。
5. Qwen4 Strata：若关注 6GB VRAM 包或 QAT 质量，需先写 `.strata` 解析/导出；当前不直接可用。

## 7. 已执行的后续验证（Sage-Decision-1.5-2B 文本骨架）

- 语言权重下载完成：`model-language-0001-save_rank0.safetensors` 3,763,692,024 B，
  SHA256=`3b174e2cefa3760f6a432008bfe75b0dcbbcf9804b660c9414b7d6d4e377a860`（与 ModelScope 清单一致）。
- 转换：按 Qwen3.5-2B 布局映射生成 MKW1 v2 快照 + `.idx`（320 tensors，F32 7,527,319,262 B，
  位于 `models/candidates/Sage-Decision-1.5-2B/sage-decision-1.5-2b-full.bin`，被 `.gitignore` 忽略）。
  脚本：`tools/export_safetensors_snapshot.py`；张量维度/顺序与现有 `qwen2b-full.bin` 一致（idx 18,837 B）。
- 引擎冒烟：`src.exe full models/candidates/Sage-Decision-1.5-2B/sage-decision-1.5-2b-full.bin`
  输出 `SNAPSHOT: key=sage15-2b tensors=320 layers=24 ssm=128/16/16`
  与 `FULL FORWARD: tokens=[32, 32]`，说明 `qwen35` 非 MoE 路径可加载并完成 24 层前向；
  同命令跑原 `qwen2b-full.bin` 得到 `tokens=[16, 15]`，确认 Sage 权重不是原始 Qwen3.5-2B 的重复映射。
- **限制**：Sage-Decision 的 6 个全注意力层官方推理为非因果双向注意力，当前引擎是因果
  `qwen35` 路径，上述结果仅证明权重映射/加载/前向兼容，不等价于官方决策打分结果。
