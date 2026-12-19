# Nanbeige4.3-3B 架构研究与 MoonKUDA 接入记录（2026-12-18）

目标：在 `nanbeige/Nanbeige4.3-3B`（ModelScope，Apache-2.0）上完成架构调研、权重
获取、MKW1 快照转换与 MoonBit 原生前向实现，验证 Looped Transformer 语义与数值。

## 0. 结论速览

| 项 | 结论 |
|---|---|
| 架构 | 纯 dense decoder-only **Looped Transformer**（`model_type=nanbeige`，`NanbeigeForCausalLM`） |
| 参数 | **4,169,800,704** BF16（非嵌入 3.149B；`embed_tokens` + `lm_head` 各 `[166144, 3072]` 非 tied） |
| 权重文件 | 2 个 safetensors 分片：4,998,795,368 B + 3,340,829,360 B = 8.34 GB |
| 张量数 | 201 个（3 全局 + 22 物理层 × 9） |
| 逻辑深度 | 22 物理层 × `num_loops=2` = 44 层计算；权重共享，每圈独立 KV cache |
| 与现有路径关系 | 不同于 qwen35（无 SSM/GDN、无 q/k norm、无融合 gate、全 128 维 RoPE、独立 lm_head），需要独立 `nanbeige` 前向；MKW1 v2 快照仅存 22 物理层一次 |
| MoonKUDA 状态 | 已新增 `src/nanbeige.mbt`（looped 前向 + CLI）、`src/tokenizer_sp.mbt`（SentencePiece BPE/byte fallback/解码）、`tools/export_nanbeige_snapshot.py`、`tools/export_hf_tokenizer.py`、`tools/reference_nanbeige.py`、`tools/gen_nanbeige_tiny_fixture.py`、`tools/download_modelscope_parallel.py`；tiny fixture 与官方 PyTorch 前向一致（见 §5），真实权重 `nbfull`/文本入口与独立 Python F32 参考对拍通过（见 §6）；测试总数 150/150 |

## 1. 配置（`config.json`）

| 字段 | 值 | 说明 |
|---|---:|---|
| `vocab_size` | 166144 | tokenizer.json `vocab` 166100 + added_tokens 至 166106，其余 id 保留 |
| `hidden_size` | 3072 | |
| `intermediate_size` | 10752 | SwiGLU |
| `num_hidden_layers` | 22 | **物理层**，权重只存一份 |
| `num_loops` | 2 | `loop_loss_weights=[]`，`_get_num_loops()` 取 `num_loops` |
| `num_attention_heads` / `num_key_value_heads` | 48 / 8 | GQA group=6，qdim=6144，kvdim=1024 |
| `head_dim` | 128 | full-head RoPE（无 partial rotary） |
| `max_position_embeddings` | 524288 | RoPE 无 scaling（`rope_scaling=null`） |
| `rope_theta` | 120000000 | 1.2e8 |
| `rms_norm_eps` | 1e-5 | RMSNorm 在 float32 计算 |
| `hidden_act` | silu | SwiGLU：`down(silu(gate(x)) * up(x))` |
| `attention_bias` | false | 所有线性层无 bias |
| `tie_word_embeddings` | false | `lm_head` 独立张量 |
| `skip_loop_final_norm` | false | **每圈结束后**应用共享 `model.norm` RMSNorm |
| `pretraining_tp` | 1 | 无分片前向特殊路径 |
| `bos_token_id` / `eos_token_id` | 166100 / 166101 | `<|im_start|>` / `<|im_end|>` |

## 2. 前向语义（对照 `modeling_nanbeige.py`）

每个 token 位置 `pos`：

1. `h = embed_tokens[token]`（`[3072]`）
2. 对 `loop_idx in 0..<2`：
   - 对 `layer_idx in 0..<22`（共享同一组物理层权重）：
     - `residual = h`
     - `x = RMSNorm(h, input_layernorm)`（float32）
     - `q = Wq x`（`[6144]`），`k = Wk x`（`[1024]`），`v = Wv x`（`[1024]`）
     - full-head NeoX RoPE（`head_dim=128`，pair `(p, p+64)`，`theta=120000000`）
     - KV cache 索引：`logical = loop_idx * 22 + layer_idx`（**每圈独立 KV**）
     - 因果注意力 `softmax(q·k / sqrt(128))`，GQA：query head `h` 使用 kv head `h/6`
     - `h = residual + Wo(attn)`
     - `residual = h`
     - `hn = RMSNorm(h, post_attention_layernorm)`
     - `h = residual + Wdown(silu(Wgate hn) * Wup hn)`
   - 若 `!skip_loop_final_norm`（本模型）：`h = RMSNorm(h, model.norm)`
3. 最终输出取**最后一圈**、已做 `model.norm` 的 hidden；`logits = lm_head(h)`（float32）

实现时 `src/nanbeige.mbt` 把 prefill 组织为「layer 外层、prompt token 内层」：一层权重
只读一次即可处理整个 prompt，且层内因果顺序写入/读取该层 KV；decode 每次 step 逐层读权重。
`NbLayerWeights` 复用一组 F32 缓冲（3B 维度约 573 MB），避免每层/每圈重新分配。

## 3. 张量映射（safetensors → MKW1 v2）

201 个张量：

| 快照名 | HF 名 | 形状/维度（快照 dims） |
|---|---|---|
| `token_embd.weight` | `model.embed_tokens.weight` | HF `[166144,3072]` → dims `(3072,166144)` |
| `lm_head.weight` | `lm_head.weight` | HF `[166144,3072]` → dims `(3072,166144)` |
| `output_norm.weight` | `model.norm.weight` | `[3072]` |
| `blk.N.attn_norm.weight` | `model.layers.N.input_layernorm.weight` | `[3072]` |
| `blk.N.attn_q.weight` | `model.layers.N.self_attn.q_proj.weight` | `[6144,3072]` → dims `(3072,6144)` |
| `blk.N.attn_k.weight` | `...self_attn.k_proj.weight` | `[1024,3072]` → `(3072,1024)` |
| `blk.N.attn_v.weight` | `...self_attn.v_proj.weight` | `[1024,3072]` → `(3072,1024)` |
| `blk.N.attn_output.weight` | `...self_attn.o_proj.weight` | `[3072,6144]` → `(6144,3072)` |
| `blk.N.post_attention_norm.weight` | `model.layers.N.post_attention_layernorm.weight` | `[3072]` |
| `blk.N.ffn_gate.weight` | `model.layers.N.mlp.gate_proj.weight` | `[10752,3072]` → `(3072,10752)` |
| `blk.N.ffn_up.weight` | `model.layers.N.mlp.up_proj.weight` | `[10752,3072]` → `(3072,10752)` |
| `blk.N.ffn_down.weight` | `model.layers.N.mlp.down_proj.weight` | `[3072,10752]` → `(10752,3072)` |

转换脚本 `tools/export_nanbeige_snapshot.py` 读取 `config.json` 与 index，校验 201 个 key
完全一致后按固定顺序写 MKW1 v2 头 + idx（F32 payload，约 16.68 GB）。配置中的
`num_loops=2`、`rope_theta=1.2e8`、`skip_loop_final_norm=false` 由 MoonBit 侧
`nb_config_for()` 按模型 key 前缀 `nanbeige` 解析（当前仅 4.3-3B 家族）。

- 快照路径（本地、被 `.gitignore` 忽略）：`models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin`
- tokenizer MKT1：`models/candidates/Nanbeige4.3-3B/tokenizer.mkt1`（5.8 MB，166144 tokens、296888 merges、bos=166100、eos=166101、add_bos=1、add_eos=0）
  - 由 `tools/export_hf_tokenizer.py` 从 HF `tokenizer.json` 导出。该 tokenizer 是
    SentencePiece 风格（Metaspace 空格标记 U+2581、`<0xXX>` byte fallback、`add_bos_token=true`），
    不是 GPT-2 byte-unicode；因此新增 `src/tokenizer_sp.mbt` 的 `encode_sp`/`decode_sp`
    （仅 Nanbeige 文本入口使用，不改动既有 `encode`/`decode`），并在 `Tokenizer` 中读取 MKT1
    末尾 `add_bos/add_eos` 标志位。对 `Hi`、`The capital of France is Paris.`、`你好`、`a\nb`
    的 token id 与 HF `AutoTokenizer.encode(..., add_special_tokens=True)` 完全一致。

## 4. 与 qwen35 路径的关键差异

- qwen35：混合 GDN(SSM)+全注意力层、`attn_q` 融合 q+gate 交错、q/k RMSNorm、n_rot=64 部分
  RoPE（base 1e7）、FFN 前对 attention+residual 做 post norm、输出端一次 `output_norm`。
- Nanbeige：**所有层都是标准 causal GQA + SwiGLU MLP**，q/k/v/o 独立无 norm，全 128 维
  RoPE（base 1.2e8），post_attention norm 作用于 attention residual sum 之后（位置与 qwen35
  的 post norm 相同，但层数和语义简单），**每圈结束做一次共享 `model.norm`**，logits 用独立
  `lm_head.weight`（不能用 `token_embd.weight`）。因此新增 `src/nanbeige.mbt`，不修改既有
  `stack.mbt`/qwen4/hy 路径；`full <snapshot>` 依据 model_key 自动路由到 Nanbeige。

## 5. 数值验证（tiny fixture，官方 PyTorch 对拍）

`tools/gen_nanbeige_tiny_fixture.py` 用官方 `modeling_nanbeige.py` 构造
`vocab=64, hidden=32, ffn=64, layers=2, heads=4/2, hd=8, loops=2, eps=1e-5, theta=1.2e8`
（torch seed 0，权重先转 BF16 再存 F32 快照），生成
`tests/fixtures/nanbeige_tiny.bin`（92 KB，已入库）并打印 F32 参考前向：

- prompt `[1,2,3]` 最后位置：`hidden_rms=0.999994874`，`logits_rms=0.126471683`，
  top8 ids `[20, 36, 31, 61, 45, 17, 40, 9]`
- MoonBit `moon test --target native -f "*nanbeige*"` 输出：
  `hidden_rms=0.99999493`，`logits_rms=0.12647168`，top8 ids/val 与参考一致；
  `prefill([1,2,3])` 与逐 token `step(1/2/3)` 的 logits 最大差 `0`。
- `tools/reference_nanbeige.py`（流式加载 safetensors 的独立 F32 参考）在 tiny 上也与官方
  输出一致（`pos0` ids `[17,27,14,57,40,35,19,22,20,63]` 等，供真实模型对拍复用）。

## 6. 真实权重验证（Nanbeige4.3-3B）

- 下载（ModelScope，`download_parallel.log`）：两分片大小与清单一致：
  `model-00001-of-00002.safetensors` = 4,998,795,368 B、
  `model-00002-of-00002.safetensors` = 3,340,829,360 B（合计 8,339,624,728 B）。
- 转换（`tools/export_nanbeige_snapshot.py`，29.3 s）：
  `models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin` = 16,679,215,042 B +
  `nanbeige43-3b-full.bin.idx`，201 个张量；`tokenizer.mkt1` 5.8 MB（166144 tokens /
  296888 merges / bos=166100 / eos=166101、add_bos=1）。
- `nbfull nanbeige43-3b-full.bin 1 2`（native debug，主机 F32 流式，证据
  `docs/evidence/nanbeige43-3b-full-2026-12-18.log`）：
  - `SNAPSHOT: key=nanbeige43-3b tensors=201 layers=22 loops=2 dim=3072 ffn=10752 heads=48/8 hd=128 eps=0.00001 rope_theta=120000000`
  - `STEP pos=0 hidden_rms=4.1788077 logits_rms=7.582572 finite=true top10_ids=[13, 152608, 7255, 7617, 2950, 454, 1495, 152343, 19577, 152367]`
  - `STEP pos=1 hidden_rms=3.9909914 logits_rms=6.761503 finite=true top10_ids=[13, 152608, 7255, 454, 152383, 152396, 7617, 150345, 152422, 259]`
  - `NANBEIGE FORWARD: tokens=[13, 13] ms=84328`（两次单 token 前向各约 40 s，lm_head 约 2.7 s/次；
    每次前向读取约 27 GB F32 层权重，且 debug native 标量 GEMV 较慢）。
- 独立 Python 流式 F32 参考（`tools/reference_nanbeige.py ... 1 2`，逐张量从 BF16 safetensors
  转 F32，不缓存 2D 权重）：
  - `STEP pos=0 hidden_rms=4.17880821 logits_rms=7.58266592`，
    top10 ids/val 与 MoonBit 一致（值差约 1e-5）；
  - `STEP pos=1 hidden_rms=3.99099350 logits_rms=6.76161909`，top10 ids 完全一致；
  - `GENERATED [13, 13]`，与 MoonBit 输出一致。
- 文本入口 `full nanbeige43-3b-full.bin "Hi" tokenizer.mkt1`（SentencePiece tokenizer）：
  `PROMPT: tokens=[166100, 15050]`（与 HF `add_special_tokens=true` 一致；
  `The capital of France is Paris.` 为 `[166100, 363, 5463, 290, 7914, 322, 9965, 152361]`）、
  `TOP5 ids=[165999, 118645, 143984, 36083, 50898]`、
  `FULL TEXT: tokens=[165999, 152350, 13, 143984] text=Einzelnachs\\n Män`、
  `NANBEIGE TEXT: ms=199359`（2 token prompt 预填 + 3 次 decode，主机 F32 debug）。
- 单元测试：`moon test --target native -f "*nanbeige*"` 2/2（tiny fixture 对官方 PyTorch、
  prefill vs token-step 一致性）；`-f "*sentencepiece*"` 1/1（Metaspace/byte fallback/BOS/解码）。

## 7. 资源与性能口径

- 本机 8 GB VRAM / 15.7 GB RAM。Nanbeige4.3-3B BF16 权重 8.34 GB，F32 快照 16.68 GB（磁盘 E: 633 GB 空闲），
  主机侧逐层流式读取：每个 decode token 需读 layer 权重 `3.149B × 4 B × 2 loops ≈ 25.2 GB`
  + `lm_head` `2.04 GB` ≈ **27.2 GB**；E: NVMe 约 2.4–3.0 GB/s 时理论至少约 9–11 s/token，
  另加主机 FP32 标量 GEMV 约 12.6 GFLOP/token 的算力开销（当前为 debug native 构建）。
  这是「无 GPU 加速、无量化」的 smoke 口径，不代表模型或硬件上限。
- 内存占用：`NbLayerWeights` 常驻缓冲约 573 MB + KV（44 逻辑层，短序列 <5 MB）+ hidden，
  可在 16 GB 内存内运行，不需要 GPU。
- 后续若需实用吞吐：可按 qwen4 的路径把 dense GEMV 上 GPU（F32/BF16 PTX），或增加 BF16
  直接加载/量化快照；当前阶段先把 looped 语义、权重转换与数值正确性打通。

## 8. 复现命令

```powershell
# 1) 下载两分片（models/candidates/Nanbeige4.3-3B/，被 gitignore）
python tools/download_modelscope.py --manifest models/candidates/Nanbeige4.3-3B/download_manifest.json
#    或并行 ranged 下载（分块 .parts 可续传；本次实测受网络限速约 1.4–1.7 MB/s）
python tools/download_modelscope_parallel.py --manifest models/candidates/Nanbeige4.3-3B/download_manifest.json --workers 8
# 2) 转为 MKW1 v2 F32 快照 + idx
python tools/export_nanbeige_snapshot.py models/candidates/Nanbeige4.3-3B models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin
# 3) tokenizer -> MKT1
python tools/export_hf_tokenizer.py models/candidates/Nanbeige4.3-3B models/candidates/Nanbeige4.3-3B/tokenizer.mkt1
# 4) 前向（token 1，2 步）与文本（需要 tokenizer.mkt1）
./_build/native/debug/build/src/src.exe nbfull models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin 1 2
./_build/native/debug/build/src/src.exe full models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin "The capital of France is Paris." models/candidates/Nanbeige4.3-3B/tokenizer.mkt1
# 5) 独立 Python F32 参考（流式读取 safetensors）
python tools/reference_nanbeige.py models/candidates/Nanbeige4.3-3B 1 2
# 6) 单测
moon test --target native -f "*nanbeige*"
moon test --target native -f "*sentencepiece*"
```
