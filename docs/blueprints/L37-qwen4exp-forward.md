# L37 — qwen4exp（Qwen4-35B-A3B）MoE 端到端前向蓝图

> 日期：2026-12-17
> 上游：L11（qwen4 兼容性 Phase 1/2 已完成 P2-01/P2-02/P2-03/P2-04 的部分构件）、
> L28–L36（块层/快照体系，与本次数值前向无关但共享门禁）
> 方法：`moonbit-engine-dev` skill — spec → 判据先于实现 → tracer ticket → 分层验证。

## 0. Problem Statement（用户视角）

当前 qwen4 只能验证到「模型数据/索引/量化块/切片/元数据契约」：
- `ginfo qwen4-exp.gidx` PASS；
- `selfcheck qwen4-exp.gidx` 的 C1-META / C1-HCPLE / C2-DIMS PASS；
- 真实 qwen4 量化块 7 类单测、IQ1_S 专家切片对拍、HC/PLE/RoPE 组件单测 PASS；
- 但 `selfcheck` 的 C3-REPLAY / C5-FORWARD 对 qwen4 仍是 SKIPPED，CLI 没有 qwen4 完整前向，
  无法产出真实 hidden/logits/token，也无法用自洽契约 C3–C5 验收。

用户希望用真实 qwen4-35B-A3B（IQ1_S 两分片，GIDX v3 `qwen4-exp.gidx`）跑通端到端前向，
得到可重复、有限、有区分度的 logits，并让 selfcheck 对 qwen4 不再跳过 C3/C5。

## 1. Solution（用户视角）

新增 qwen4exp 的 host FP32 前向基线：
- 输入 token 与位置，输出完整 wide residual → 最终 HC mixer → output.weight 的 logits / top-k；
- 维护 10 个全注意力层 KV、30 个 SSM 层 conv/delta 状态、layer 1 的 PLE conv 状态与 token 历史；
- 支持 `q4full <gidx> <token>` CLI 与 selfcheck 的 qwen4 分支；
- 对真实 qwen4 权重逐层可观察（每层 RMS、有限性、输出 top-k）；
- 先做正确性基线，速度不设目标；GPU 流水优化沿用 L11 Phase 4/5 后续立项。

## 2. 已核实架构事实（来自 GGUF 探针与源码，2026-12-17）

| 项 | 事实 |
|---|---|
| 模型 | `Qwen4-35B-A3B`，`arch=qwen4exp`，`block_count=41`，`nextn_predict_layers=1` → **trunk 40 层（0..39），blk.40 为 MTP 草稿块不参与主前向** |
| 层型 | `recurrent_layers`：30 个 SSM 层 + 10 个全注意力层（索引 3,7,11,…,39，`full_attention_interval=4`）；全注意力层 `compress_ratio=4`（QSA k-pool） |
| 维度 | `dim=2048`，`n_heads=16`，`n_kv=2`，`head_dim=256`，`vocab=248320`，`eps=1e-6` |
| HC | `hyper_connection.count=4`，`low_rank=256`；每层两条：`hc_attn_*` / `hc_ffn_*`；宽残差 `[hc*dim=8192]`；最终 `output_hc_norm/down/up`（无独立 output_norm） |
| HC 张量 | 层内 `hc_*_down_inject.weight [8192,260]`（前 256 行 down + 尾 4 行 inject 合并存储）；`hc_*_up.weight [256,8192]`；最终 `output_hc_down.weight [8192,256]`（仅 down，无 inject 尾） |
| PLE | 仅 layer 1；`ple_ngram=3`，`heads_per_ngram=8` → 16 heads；`ple_dim=128`；`ple_conv_kernel=4`，dilation=ngram=3，conv history `(4-1)*3=9` 行；大表 `per_layer_token_embd.weight [128,160003584]` type 20 IQ4_NL 在 shard2 |
| PLE 张量 | layer 1：`ple_key [2048,8192]` BF16、`ple_value [2048,2048]` BF16、`ple_norm_key/query/conv [8192]`、`ple_conv1d [4,8192]` F16 |
| SSM | `conv=4,state=128,group=16,dt_rank=32,inner=4096`；`attn_qkv_gate [2048,12288]` = conv 8192 + z 4096；`ssm_beta_alpha [2048,64]` = beta 32 + alpha 32；`ssm_conv1d [4,8192]`、`ssm_out [4096,2048]`；唯一与 qwen35 GDN 数值差异：输出门是 `sigmoid(z)` 而非 silu |
| 全注意力 | `attn_q.weight [2048,8192]`（每 head 输出 `[Q 256 | gate 256]` 交错）；`attn_q_norm/attn_k_norm [256]`；`attn_k/v [2048,512]`；`attn_output [4096,2048]`；RoPE `dim_count=64`，`sections=[11,11,10,0]`，`freq_base=1e7`（文本下等价标准 NeoX-64）；QSA indexer 张量 `indexer.q_proj/k_proj/q_norm/k_norm`（heads=4, dim=128） |
| MoE | 每层：`ffn_gate_inp [2048,256]` F32 router；`ffn_gate_exps/up_exps [2048,512,256]`、`ffn_down_exps [512,2048,256]`（types 13/16/17/19/29 混合）；shared expert `ffn_gate/up/down_shexp [2048,512]` + 1D gate `ffn_gate_inp_shexp [2048]`；fork `build_moe_ffn` 语义：softmax over 256 → top-8 → **norm_w=true 归一化 top-8 权重**（clamp 6.1e-5）→ w_scale=1.0；shared=`sigmoid(dot(gate_vec, cur)) × FFN_shexp(cur)` |
| 分片 | shard1 含 GIDX 索引的 911 张量（含 token_embd/output/LM head/全部层权重）；shard2 仅 `per_layer_token_embd.weight`，data_off 需从 shard2 GGUF 头解析或由 GIDX 旁路元数据给出 |
| 现有可复用 | `LazySnapshot/lazy_tensor/lazy_expert_slice`、`q4_hc_mix_core/q4_hc_combine_core`、`q4_ple_rows/q4_ple_step_core`、`rope_sectioned_apply`、`ssm_step_core`（需拆出 qwen4 gate 模式并去掉 qwen35 FFN 尾部）、`hv_lm_head`/`moonku_gguf_lm_head`、C 端 13 种量化反量化器 |

## 3. Implementation Decisions

### 3.1 权重访问（host FP32 基线）
- 不物化整模型 FP32；逐层读取、层结束释放。
- 小型/中型张量走 `lazy_tensor(snap, name)`；
- 3D 专家张量走 `lazy_expert_slice(snap, name, expert)`（每切片约 0.2–0.4 MiB 量化 → 4 MiB FP32）；
- token embedding 与 PLE 大表走**按行反量化**：新增 C 原子 `moonku_gguf_dequant_row(path, len, data_off, ggml_type, row_elems, row_idx, out, n)`，按 `row_idx * (row_elems/be) * bs` 定位，禁止整表/整 tensor 解压；
- PLE shard2 路径：从 shard1 GGUF 文件名推导同目录 `-00002-of-00002.gguf`（可由调用方覆盖）；用 `@engine.read_gguf_meta`（或等价轻量 GGUF 头解析）取 `per_layer_token_embd.weight` 的绝对 data offset 与 type；缺失 shard2 时显式失败，不静默跳过 PLE；
- 最终 LM head 用 `moonku_gguf_lm_head` 分块对 `output.weight` 做 dequant+dot（不整表解压）。

### 3.2 配置推导
- `Q4Config` 从 `LazySnapshot` 推导：
  - `dim/eps/vocab/expert_count/expert_used/ffn_exp/ssm_* /rope_sections/hc_count/hc_low_rank/ple_*` 直接来自 `LazySnapshot`；
  - `trunk_layers`：扫描存在 `blk.<i>.hc_attn_norm.weight` 的最大层 + 1（本例 40；不把 blk.40 的 `nextn.*` 算入）；
  - 层型：`blk.i.attn_qkv_gate.weight` 存在 → recurrent；否则 `blk.i.attn_q.weight` + `blk.i.ssm*` 不存在 → full attention；层 40 的 `nextn` 张量不参与；
  - `ssm_conv_dim = 2*ssm_group*ssm_state + ssm_dt_rank*ssm_state = 8192`，`inner = ssm_inner = 4096`；
  - `head_dim = 256`（从 `blk.3.attn_q_norm.weight` dims[0] 钉死），`q_dim = n_heads*head_dim*2 = 8192`，`kv_dim = n_kv*head_dim = 512`；
  - 校验各张量 dims 与声明一致，不一致返回错误（自洽契约 C2 已覆盖部分，前向再做运行时检查）。

### 3.3 前向组件
1. **Embedding**：`token_embd` 行反量化（type 20 IQ4_NL, 2048 elems）→ `res_hc` = 复制 `hc=4` 份。
2. **PLE（layer 1）**：
   - 维护 `ple_hist`（9×8192 conv 历史）与 `prev_tokens`（最近 2 个 token，oldest-first，缺失 -1）；
   - `q4_ple_rows` 得到 16 个 row id；按行反量化 shard2 表得到 16×128=2048 的 `ple_emb`；
   - 读取 layer 1 `ple_key/ple_value/ple_norm_*/ple_conv1d`；调用 `q4_ple_step_core(emb, res_hc, ..., state=ple_hist, hc, dim, eps, kern, dil)`；
   - 输出为新的 `res_hc`，状态滚动。
3. **HC mix/combine**：
   - 层内 `q4_hc_mix_core`（`stem=blk.i.hc_attn`/`hc_ffn`）：输入 `res_hc [8192]` → `(mixed [2048], inject [4])`；`down_inject [8192,260]` 前 256 行 down、尾 4 行 inject；
   - `cur = ...` 经过 token mixer/FFN 后，`q4_hc_combine_core(res_hc, cur, inject, hc, dim)`；
   - 最终 mixer：`output_hc_norm/down/up`（无 inject 尾）→ `compact [2048]`；实现 `q4_hc_final_core`（或扩展 core 接受 `comb_len = hc_dim*low_rank`，inject 视为 0/忽略）。
4. **SSM（30 层）**：
   - 重构 `ssm.mbt`：抽出 `ssm_linear_attn_core(snap, layer, x, st, out_gate : Bool)` 返回 `proj [dim]`；
   - qwen4 调用：输入 `x = mixed`（已由 HC 归一化，不再做 attn_norm），`conv_dim=8192`，`inner=4096`，fused `attn_qkv_gate` 拆 conv 8192 + z 4096，`ssm_beta_alpha` 拆 beta/alpha，输出门 `sigmoid(z)`；`wo` 投影得到 `proj`；
   - qwen35 原 `ssm_step_core` 保留：先 `norm_w`（若有）→ linear core → residual/post_attn_norm/dense FFN，行为与既有测试逐位不变；
   - 每层 `SsmState`（conv ring 4×8192 + delta 32×128×128，约 2.1 MB/层 ×30 ≈ 64 MB host）。
5. **全注意力（10 层）**：
   - Q 投影 `[2048,8192]` 输出每 head 256 Q + 256 gate 交错；取 Q 与 gate 分开；
   - K/V 投影 `[2048,512]`；Q/K per-head RMSNorm（weight [256]），再应用 sectioned RoPE（positions `[pos,pos,pos,0]`，sections，freq=1e7）；
   - 维护每层 KV cache：`K/V` 各 `[ctx_cap, n_kv=2, head_dim=256]`；当前 token 写入 cache[pos]；
   - **首版垂直切片（T4）**：`pos < kpool(=4)` 时 QSA 选择退化为所有已有 tail tokens（≤3），实现 dense causal GQA attention（16 Q heads / 2 KV heads，scale=1/16，softmax）→ 与 `v` 加权；attention 输出乘 `sigmoid(gate)` → `attn_output` 投影 `[4096,2048]` → `proj`；
   - **QSA 长上下文（后续 T6）**：实现 indexer q/k 投影、pooled keys、top-k 池选择与 tail 拼接；未实现前 `pos >= kpool` 的 forward 显式返回不支持错误（不静默给错值）。
6. **MoE FFN（40 层）**：
   - router logits = `ffn_gate_inp [2048,256]` F32 · `cur`；softmax 256；top-8 按概率值选（稳定 tie-break 按索引）；top-8 权重归一化（sum clamp 6.1e-5）；w_scale=1；
   - 每选中专家 e：`gate = slice(gate_exps,e) [512×2048]`、`up = slice(up_exps,e)`、`down = slice(down_exps,e)`；`h = silu(gate·cur) * (up·cur)`；`out += w_e * (down·h)`；
   - shared expert：`gate_s=gate_shexp·cur`、`up_s=up_shexp·cur`、`h_s=silu(gate_s)*up_s`、`down_s=down_shexp·h_s`；`shared_gate = sigmoid(dot(ffn_gate_inp_shexp, cur))`；`cur = out + shared_gate * down_s`；
   - 层结束释放所有临时权重。
7. **输出**：`compact = final_hc_mix(res_hc)`；`logits = output.weight`（`[2048,248320]`, type 12）· `compact`；取 top-k。
8. **状态与 API**：
   - `Q4State`：10 层 attention KV（`ctx_cap` 可配置，默认 8）、30 层 `SsmState`、PLE conv 状态、prev tokens、pos；
   - `Q4Forward`：`snap` 配置 + `ple_path`/PLE data offset/type；
   - `q4_forward_build(gidx_path, ctx_cap) -> Result<Q4Forward,...>`、`q4_forward_token(f, st, token) -> Result<Q4StepResult,...>`、`q4_forward_reset`；
   - CLI `q4full <gidx> <token>`（可选 `--ple <shard2.gguf>`），打印每层 RMS/有限性、最终 top-10、耗时；
   - `selfcheck` qwen4 分支：C3-REPLAY（两次 expert slice bit-identical + finite nonzero）、C4-ROUTE（两个 probe 的 top-8 不同且合法）、C5-FORWARD（token 1/2 forward：finite、RMS 有界、logits 有界且 top-10 不同）。

### 3.4 契约与边界
- 沿用 C1-C5 语义；qwen4 未覆盖项必须显式 SKIPPED 或明确 FAIL，不伪装 PASS。
- 正确性判定：自洽契约 + 确定性（同 token 两次逐位一致），不以 llama.cpp 逐层数值对齐为前置条件。
- MTP blk.40 明确排除主前向；`layers=41` 元数据不改。
- PLE 大表不得出现 >1 GB 整表解压分配。
- 速度只记录，不设门槛（host FP32 基线预期慢）。

## 4. Testing Decisions

| 判据 | 测试/通道 | 预期 |
|---|---|---|
| T1 配置/分片 | 单测：`q4_config` 对 qwen4-exp.gidx 推导 trunk=40、10 full attn、30 SSM、PLE=1、shard2 路径解析；缺失 shard2 返回错误 | PASS |
| T2 行反量化 | 单测：真实 shard2 PLE 表 row 0/1 反量化 128 elems 有限、两次一致；真实 token_embd row 有限 | PASS |
| T3 HC/PLE/SSM 组件 | 既有 HC/PLE/RoPE 单测保持；新增 qwen4 SSM sigmoid gate 与 silu 对照（合成权重手算）；qwen35 既有 ssm 回归不破 | PASS |
| T4 MoE | 单测：router top-8 数量/索引范围/权重归一化和≈1；真实 layer 0 expert slice 两次读 bit-identical 有限非零；shared gate 有限 | PASS |
| T5 单 token 前向（首片） | `q4full qwen4-exp.gidx 1` 与 `2`：每层 RMS 有限、最终 hidden/logits 有限、top-10 两 token 不同；重复运行 top-10 逐位一致 | PASS |
| T6 selfcheck qwen4 | `selfcheck qwen4-exp.gidx` 输出 C1-META/C1-HCPLE/C2-DIMS/C3-REPLAY/C4-ROUTE/C5-FORWARD PASS（不再全 SKIP） | PASS |
| 门禁 | `moon check --deny-warn` exit 0、`moon test --target native` 全过（新增测试计入）、`moon build` exit 0 | PASS |
| 回归 | hy-mt3 selfcheck C1-C5、qwen35 0.8B/2B 既有锚、L22 位级一致、L28–L36 测试全保持 | PASS |

## 5. Out of Scope（首版）

- GPU 流水优化（L11 Phase 4/5）：首版 host FP32 基线，后续单独立项。
- QSA 长上下文 indexer/top-k 池选择（超过 kpool=4 的序列）：首版在前向入口显式拒绝（返回错误并写入证据）；作为下一片 T6 单独实现。
- MTP blk.40 草稿前向 / 投机解码。
- 多模态 PLE image token、跨会话快照/session catalog 接线、HTTP 服务 qwen4 路由。
- llama.cpp oracle 逐层对齐（fork 命名不匹配，保持尽力项）。

## 6. Tracer Tickets

### T1: Q4 配置/分片解析与行反量化原子（Blocked by: None）
- [x] `Q4Config` 从 GIDX 推导 trunk=40/layer kind(10 attn+30 ssm)/PLE shard2 路径；缺失 shard2 明确失败。
- [x] 行反量化：复用 `moonku_gguf_dequant` 按行偏移；C `moonku_gguf_gemv_rows/expert` 直读量化权重。
- [x] `moon check --deny-warn` exit 0。

### T2: 组件函数补齐（Blocked by: T1）
- [x] `q4_hc_final`（output_hc 无 inject）与边界检查。
- [x] qwen4 SSM sigmoid gate 路径（独立 `q4_ssm_step`；qwen35 既有路径不动）。
- [x] 全注意力 dense 短上下文（pos<kpool）与 KV cache；MoE softmax top-8+shared。
- [x] 轻量单测：config 推导 + MoE 路由（HC/PLE/RoPE 既有单测保持）。

### T3: 单 token 前向与 CLI（Blocked by: T2）
- [x] `Q4Forward/Q4State` 40 层循环 + final HC + LM head；`q4full` CLI。
- [x] 真实权重 token 1/2 前向有限、RMS 有界、top-10 有区分、重复结果一致。
- [x] 证据日志 `docs/evidence/l37-qwen4-forward-2026-12-17.log`。

### T4: selfcheck 契约升级（Blocked by: T3）
- [x] qwen4 C3-REPLAY / C4-ROUTE / C5-FORWARD 分支落地并通过；hy-mt3/其他架构不回归。
- [x] 全量测试与 build 绿。

### T5: 后续（本片不做，记录阻塞条件）
- [ ] QSA 长上下文 indexer/pooled keys/top-k 选择（解除 pos>=kpool 限制）。
- [x] GPU 流水化首版（P1 F32 GEMV + P2 Q4_K/Q8_0 融合内核，见 §9；IQ/Q5_K 等其他类型待续）。
- [ ] 服务面 /v1/completions qwen4 与 session 接线。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l37-qwen4-forward-2026-12-17.log）
- [x] 配置：trunk=40（排除 blk.40 nextn）、10 全注意力 + 30 SSM、PLE shard2 表可用。
- [x] `q4full` token 1/2：hidden/logits finite，rms=1.8035547 / 1.8552368，
      top10 有区分；两次 token1 逐项一致（ms≈34.2–34.4s/token，host FP32 基线）。
- [x] selfcheck qwen4exp：C1-META / C1-HCPLE / C2-DIMS / C3-REPLAY /
      C4-ROUTE / C5-FORWARD 全 PASS，`SELF-CONTRACT: PASS`。
- [x] `moon check --deny-warn` exit 0、`moon test --target native` 146/146、
      `moon build --target native` exit 0；既有 hy_v3/qwen35/L28–L36 回归保持。
- 未完成/后续：QSA 长上下文 indexer/pooled-key 选择（`pos>=4` 显式拒绝）、
  剩余 IQ/Q5_K 融合内核与服务面接线（T5/T6）；GPU 首版进展见 §9 与
  `docs/evidence/l37-qwen4-gpu-2026-12-17.log`。

## 8. 回滚

所有新增代码在独立 qwen4 前向文件与 selfcheck 分支，不改既有 dense/SSM/MoE 数值路径；
回滚仅移除新增文件/分支即可，既有 hy_v3/qwen35/L28–L36 不受影响。

## 9. P1/P2 GPU 化进展（2026-12-17，证据 `docs/evidence/l37-qwen4-gpu-2026-12-17.log`）

- **P1 GPU F32 GEMV**：`Q4Forward.gpu`（PTX_GEMV_F32 + pinned staging + pinned y 回读），
  `q4_gemv`/`q4_gemv_expert`/`q4_lm_head` 走设备路径；无驱动/无设备时回退 host C。
- **CPU 反量化批处理**：`moonku_gguf_dequant_rows_ptr` / `_expert_ptr` / `moonku_gguf_dequant`
  改为整段 fread + 持久 worker pool 并行行/块反量化（`MOONKUDA_Q4_THREADS` 可覆盖），
  按 ggml type 外提 dispatch；PLE BF16 大表加载同步受益。
- **P2 融合内核首版**：复用 `PTX_GEMV_Q4K` / `PTX_GEMV_Q8_0`，新增
  `moonku_gguf_raw_rows_ptr` 上传原始量化行（不再上传 F32）；覆盖 Q4_K(type 12)
  与 Q8_0(type 8) 的 353 次 GEMV（含 LM head 分块）。
- **结果**：token 1 34,172 ms → **3,922 ms**，token 2 34,360 ms → **3,969 ms**（约 8.7×）；
  每层 RMS/最终 RMS/top-10 与 host 基线逐项一致；qwen4 selfcheck C1–C5 与 hy-mt3
  selfcheck 全 PASS；`moon test --target native` 146/146。
- **后续**：IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M/Q5_K 融合内核已在 **L38**
  （`docs/blueprints/L38-qwen4-fused-kernels.md`，`ms_dequant→≈42 ms`，`q4full`
  token 1/2 ≈3.34/3.89 s/token）完成；剩余 host 侧 PLE/SSM 编排（≈2 s）、
  P3 QSA 长上下文；P4 服务/session 接线。
