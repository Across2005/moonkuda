# 推理时模型实际尺寸与 Nanbeige 层常驻 / NVMe 预取账本

日期：2026-12-19（2026-12-24 更新 Muse / MiniCPM5 GPU 与 L45 数据）
范围：仓库当前验证/跟踪的权重索引、本地真实权重文件，以及 Nanbeige4.3-3B 的
「大部分层常驻 VRAM + 少量层从 NVMe 预取」尺寸规划。

> 说明：这份文档是**实际尺寸账本与设计基线**。仓库跟踪的
> `docs/evidence/moonkuda/weights/*.gidx` 只有几十 KB，是索引，不是权重本身；
> 真实 GGUF / MKW1 快照被 `.gitignore` 忽略，需按 `docs/evidence/nanbeige-research-2026-12-18.md`
> 或索引内记录的本地路径准备。Nanbeige 的量化 GGUF/GIDX 与 GPU 层常驻/预取已在
> L44 实现，见第 6/7 节与 `docs/evidence/l44-nanbeige-*.log`；第 2–5 节保留尺寸推导与
> 设计口径。

---

## 0. 先区分四种“尺寸”

| 口径 | 含义 | 本仓库例子 |
|---|---|---|
| 索引大小 | GIDX / `.idx` 只存元数据、偏移与维度 | `qwen4-exp.gidx` 62,506 B、`hy-mt3.gidx` 51,293 B、`gemma4moe.gidx` 43,108 B |
| 权重文件大小 | 本地 GGUF / MKW1 F32 快照字节数 | `hy-mt3` GGUF 19,502,694,048 B |
| 量化 raw 字节 | 张量有效载荷按 ggml 块大小求和（不含头部/对齐 padding） | `hy-mt3` GIDX 记录求和 19,497,565,696 B |
| 推理工作集 | 推理时实际占用的 VRAM、host pinned/RAM、KV/状态，以及每 token 从 NVMe 读取的字节 | `hy-mt3` Tier0 2.33 GB + 每 token 专家 ≈1.064 GB |

---

## 1. 当前验证模型的本地实际尺寸

> 字节数为本地实际文件大小；GB 按 10^9 字节，GiB 按 2^30 字节；模型
> 参数与量化权重来自 GIDX 张量记录统计。

| 模型 | 本地权重文件 | 文件大小（精确字节） | 格式 / 量化 |
|---|---|---:|---|
| Hy-MT3-30B-A3B | `models/moe/hy-mt3-30b-a3b-q4km.gguf` | 19,502,694,048 B（19.50 GB / 18.16 GiB） | GGUF，Q4_K_M 混合：Q4_K 13.36 GB、Q6_K 4.46 GB、BF16 1.52 GB、Q8_0 0.11 GB、F32 0.05 GB |
| Qwen4-35B-A3B | `models/moe/qwen4-35b-a3b-iq1s-00001-of-00002.gguf` + `...-00002-of-00002.gguf` | 9,752,076,384 B + 11,520,258,240 B = 21,272,334,624 B（约 21.27 GB / 19.81 GiB；文档旧口径约 20.5 GB） | GGUF，unsloth UD-IQ1_S 动态混合：IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / Q4_K / Q5_K / Q8_0 / IQ4_NL / BF16 等 |
| Gemma-4-26B-A4B-it-QAT | `E:/model/bionic/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf` | 14,439,363,264 B（14.44 GB / 13.45 GiB） | GGUF，QAT Q4_0：Q4_0 13.77 GB、Q6_K 0.61 GB、F32 0.05 GB |
| MedGemma-2-26B-A4B-it Q4_K_M | `E:/A3.8/model_downloads/medgemma-2-26B-A4B-it-Q4_K_M.gguf` | 16,392,451,136 B（16.39 GB / 15.27 GiB） | GGUF，混合精度：Q8_0 206 张量、Q4_K 30（expert gate_up）、Q5_0 30（expert down）、F32 392 |
| Muse-Glimmer 1.5 30B Coder393 EfficientThink | `E:/A3.8/model_downloads/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/GGUF/Muse-Glimmer-1.5-30B-Coder393-EfficientThink-Q4_LynnStyle.gguf` | 17,896,096,224 B（17.90 GB / 16.67 GiB） | GGUF，Q4_LynnStyle 混合：Q4_K 176 / Q5_K 73 / Q6_K 65 / Q8_0 104 / F32 313 张量（共 731 = 52 层 × 14 + token_embd/output_norm/output） |
| Nanbeige4.3-3B | `models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin` | 16,679,202,816 B（16.68 GB / 15.53 GiB） | MKW1 v2 **F32 快照**（不量化） |
| Qwen3.8-0.8B 快照 | `docs/evidence/moonkuda/weights/qwen08b-full.bin` | 3,009,588,950 B（3.01 GB） | MKW1 F32 快照 |
| Qwen3.5-2B 快照 | `docs/evidence/moonkuda/weights/qwen2b-full.bin` | 7,527,319,259 B（7.53 GB） | MKW1 F32 快照 |
| Sage-Decision-1.5-2B 快照 | `models/candidates/Sage-Decision-1.5-2B/sage-decision-1.5-2b-full.bin` | 7,527,319,262 B（7.53 GB） | MKW1 F32 快照 |

### 1.1 当前大 MoE 模型的推理工作集（现有实现）

| 模型 | VRAM 常驻 / 状态 | 每 token 活跃权重流量 | 备注 |
|---|---|---|---|
| `hy_v3` Hy-MT3-30B-A3B | Tier0 常驻 ≈2.33 GB（显存） | top-8 专家 ≈1.064 GB raw；活跃总流量 ≈3.4 GB/token | GIDX 按专家切片读 NVMe；实测约 2.9 tok/s（受 E: 读链限制） |
| `qwen4exp` Qwen4-35B-A3B | Tier0 1.464 GB（token 无关 raw ≈1.71 GB）；SSM delta 状态 30 层 × 2 MiB = 60 MiB | 活跃专家 ≈0.25 GB/token raw | token 无关切片常驻后，每 token 只流式取专家；算力等价 F32 计算量不是真实显存流量 |
| `gemma4` 26B-A4B | Tier0 静态 1,577,172,088 B（≈1.47 GiB：token_embd Q6_K 605,552,640 B + 其余常驻 971,619,448 B）；KV F32 450,560 B/position（kv_cap=64 约 27.5 MiB）；`g4gpu` 专家 Tier1 上限 5.2 GB（本机实际 4.71 GB） | 每 token 活跃专家 30×8×(2,230,272+1,115,136) = 802,897,920 B（≈766 MiB）；Tier1 命中率决定 NVMe 流量 | 权重文件 14.44 GB；QAT Q4_0；25 SWA + 5 full 层；debug 约 270–310 ms/forward；`G4GPU MODEL: gemma4-qat-q4_0` |
| `gemma4` MedGemma 2 26B-A4B Q4_K_M | Tier0 静态 2,578,676,856 B（≈2.40 GiB：token_embd Q8_0 784,334,848 B + 其余 1,794,342,008 B）；KV F32 450,560 B/position（kv_cap=64 约 27.5 MiB）；Tier1 实测 3,727,687,680 B；reader 64 槽×2,293,760 B | 每 token 活跃专家 30×8×(2,230,272+1,362,944) = 862,371,840 B（≈822 MiB）；32-token 运行 hits1=14254 / misses=3506 / evictions=1431 | 权重文件 16.39 GB；Q8_0/Q4_K/Q5_0 混合；32-token 7.63 s（37 forward，约 206 ms/forward，4.2 tok/s）；前缀与 llama.cpp oracle 一致；`G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m` |
| Muse-Glimmer 1.5 30B（`muse-glimmer`） | 8 GB 自动规划 16/52 层常驻 VRAM + Q6_K LM head 常驻 + scratch，alloc 6,376,535,044 B（含 chunk=32 token-major batch scratch 17,498,112 B；layer span 329,366,528 B；reader 2 槽 × 329 MiB pinned）；KV F32 [52][2][seq_cap][128]×2 ≈ 6.8 MB @ seq_cap=64 | 36 层流式读取约 10.94 GB/forward；batch prompt prefill（chunk=32）按层共享权重：13-token prompt `gen_ms` 136,328→10,641（12.8×），9-token 52,547→39,469；`resident=0` 全 52 层流式输出一致 | native debug ≈10 s/forward（decode 单 token）；prompt prefill 每 32 token 一次层 pass；`The capital of France is` → ` Paris. The capital`；独立 GGUF 参考首 token argmax 一致 |

---

## 2. Nanbeige4.3-3B 的精确尺寸

来源：`models/candidates/Nanbeige4.3-3B/nanbeige43-3b-full.bin.idx`（201 张量）
与 `nanbeige43-3b-full.bin.spec.json`；结构为 22 物理层 × 2 圈 looped dense
GQA + SwiGLU，dim=3072、ffn=10752、heads=48/8、head_dim=128、vocab=166144、
`token_embd` 与 `lm_head` 不共享（tie=false）。

### 2.1 F32 快照组成

| 组成 | 张量数 | 字节数 | 说明 |
|---|---:|---:|---|
| `token_embd.weight` | 1 | 2,041,577,472 B（2.042 GB） | [3072, 166144] F32；推理只需按 token 读一行（12,288 B） |
| `lm_head.weight` | 1 | 2,041,577,472 B（2.042 GB） | 每个生成 token 都要做全词表投影 |
| `output_norm.weight` | 1 | 12,288 B | [3072] |
| 22 个物理层 | 198 | 22 × 572,547,072 B = 12,596,035,584 B（12.596 GB） | 每层 9 个张量，22 层完全等大 |
| **合计** | **201** | **16,679,202,816 B（16.679 GB）** | 与 F32 文件 16.68 GB 一致 |

单层 572,547,072 B 的构成：

| 层内张量 | 每层字节 | 占比 |
|---|---:|---:|
| `attn_q.weight` | 75,497,472 B | 13.2% |
| `attn_k.weight` / `attn_v.weight` | 各 12,582,912 B | 各 2.2% |
| `attn_output.weight` | 75,497,472 B | 13.2% |
| `ffn_gate.weight` / `ffn_up.weight` / `ffn_down.weight` | 各 132,120,576 B | 各 23.1% |
| `attn_norm.weight` / `post_attention_norm.weight` | 各 12,288 B | 可忽略 |

每物理层参数量 143,136,768；`token_embd + lm_head` 合计 1,020,788,736 参数。

### 2.2 量化后尺寸估算（不含 GGUF 头部/对齐 padding，实际文件会多约 <1%）

| 格式 | 字节/元素 或 每 256 元素块 | 每层字节 | 22 层合计 | `token_embd + lm_head` 合计 | 整模型合计 |
|---|---:|---:|---:|---:|---:|
| F32（当前快照） | 4 B/elem | 572.55 MB | 12.596 GB | 4.083 GB | 16.679 GB |
| BF16 | 2 B/elem | 286.27 MB | 6.298 GB | 2.042 GB | 8.340 GB |
| Q8_0 | 34 B / 32 elem = 1.0625 B/elem | 152.08 MB | 3.346 GB | 1.085 GB | 4.430 GB |
| Q6_K | 210 B / 256 elem = 0.8203 B/elem | 117.42 MB | 2.583 GB | 0.837 GB | 3.421 GB |
| Q5_K | 176 B / 256 elem = 0.6875 B/elem | 98.41 MB | 2.165 GB | 0.702 GB | 2.867 GB |
| Q4_K | 144 B / 256 elem = 0.5625 B/elem | 80.51 MB | 1.771 GB | 0.574 GB | 2.346 GB |

注意：`token_embd` 在 decode 时每 token 只读一行（F32 12 KB；BF16 6 KB；
Q8_0 约 3.3 KB；Q4_K 约 1.7 KB），不需要把 1–2 GB 的 embedding 表放进
VRAM；`lm_head` 每 token 都要用，建议常驻（量化后 0.287–1.021 GB），否则每
token 还要读整张表。

### 2.3 KV cache（当前 `NbRunner` 每 `(loop, layer)` 一份）

每个 token 的 KV 字节数：

```
2 loops × 22 layers × 2 (K,V) × 8 kv_heads × 128 head_dim × bytes_per_element
```

| KV 精度 | 每 token | 512 上下文 | 4K 上下文 | 32K 上下文 |
|---|---:|---:|---:|---:|
| F32（当前主机实现） | 360,448 B（352 KiB） | 0.185 GB | 1.476 GB | 11.81 GB |
| F16 | 180,224 B（176 KiB） | 0.092 GB | 0.738 GB | 5.90 GB |

4K 上下文的 KV 已占 0.74–1.48 GB，必须纳入 8 GB 显存的预算；长上下文（该
模型配置 `max_position_embeddings=524288`）不能全量常驻 8 GB。

### 2.4 当前主机 F32 实现的每 token 读取量

当前 `NbRunner` 每 token 执行两圈，每圈顺序经过 22 个物理层，因此：

```
每 token 层权重读取 = 2 × 12,596,035,584 B = 25.192 GB
每 token lm_head 读取 = 2,041,577,472 B
每 token embedding 行 = 12,288 B
合计约 27.23 GB/token（与 README 的约 27 GB 口径一致）
```

---

## 3. 「大部分层常驻 + 少量层 NVMe 预取」尺寸公式

设 `B_budget` 为模型加载时实际可用的 VRAM 预算（从 `mem_get_info` 读取，
扣除当前其他进程占用并保留安全余量；本机 8.518 GB 卡实测空闲约
4.4–4.6 GB，不能写死为 8 GB）。

固定开销：

```
B_fixed = KV(seq_cap, precision)
        + resident_lm_head(quantized)
        + output_norm / scratch / streams / activations
        // token_embd 不入 VRAM，按行从 NVMe 读
```

可驻留物理层数（向上取整前先按最小配置估算；实际可再留安全余量）：

```
resident_layers = clamp(floor((B_budget - B_fixed) / per_layer_bytes), 0, 22)
streamed_layers = 22 - resident_layers

每 token NVMe 读取量 = loops × streamed_layers × per_layer_bytes
                        (loops=2；每层两圈都要经过)
                      + 按行读取的 token_embd row
                      (+ 若 lm_head 未常驻，则加每 token lm_head 字节)
```

### 3.1 本机 8 GB 卡（空闲预算约 4.4 GB，4K 上下文，KV 用 F16 0.738 GB，scratch 0.5 GB）

| 格式 | 固定开销（KV + lm_head + scratch） | 可给 Layer 的预算 | 常驻层数 | 流式层数 | 每 token NVMe 读取 |
|---|---:|---:|---:|---:|---:|
| Q4_K | 0.738 + 0.287 + 0.5 = 1.525 GB | 2.875 GB | **22 / 22** | 0 | ≈0（仅 embedding 行 ≈1.7 KB） |
| Q6_K | 0.738 + 0.419 + 0.5 = 1.657 GB | 2.743 GB | **22 / 22** | 0 | ≈0（仅 embedding 行 ≈2.4 KB） |
| Q8_0 | 0.738 + 0.542 + 0.5 = 1.780 GB | 2.620 GB | 17 / 22 | 5 | 2 × 5 × 152.08 MB = **1.521 GB** |
| BF16 | 0.738 + 1.021 + 0.5 = 2.259 GB | 2.141 GB | 7 / 22 | 15 | 2 × 15 × 286.27 MB = **8.588 GB** |
| F32 | 0.738 + 2.042 + 0.5 = 3.280 GB | 1.120 GB | 1 / 22 | 21 | 2 × 21 × 572.55 MB = **24.05 GB** |

若 GPU 空闲预算更充足（例如 6.5 GB）：

- Q8_0：可给 Layer 预算 6.5 − 1.780 = 4.720 GB → **22 / 22 全常驻**
  （22 层需 3.346 GB，余量约 0.87 GB）；
- BF16：可给 Layer 预算 6.5 − 2.259 = 4.241 GB → 14 层常驻、8 层流式，
  每 token NVMe ≈ 2 × 8 × 286.27 MB = **4.58 GB**；若预算 7.0 GB 则 16 层常驻、
  6 层流式 ≈ **3.43 GB/token**。

结论：**在本机 8 GB（实测空闲约 4.4 GB）上，BF16/F32 无法做到“大部分层常驻”；
Q4_K/Q6_K 可以 22 层全常驻，Q8_0 可以 17/22 层常驻 + 5 层 NVMe 预取。**
若坚持 BF16，则需要更高显存预算或更多层流式（同时接受每 token GB 级 NVMe
读取）；若要 F32，则只是把当前主机读盘搬到 GPU，不解决容量瓶颈。

### 3.2 pinned staging 与预取缓冲（主机 RAM 侧）

流式层通过 pinned host ring 异步读入并 H2D：

| 格式 | 单层字节 | 双缓冲 ring 约占用 |
|---|---:|---:|
| Q4_K | 80.51 MB | 161 MB |
| Q8_0 | 152.08 MB | 304 MB |
| BF16 | 286.27 MB | 573 MB |
| F32 | 572.55 MB | 1.145 GB |

本机 host RAM 15.7 GB（当前空闲约 4 GB），双缓冲 Q8_0/BF16 可行；F32 ring
会挤压 host 内存。建议 ring 深度 2–3，不把全部 22 层 pin 在 host。

---

## 4. 层常驻 + NVMe 预取的执行顺序（looped schedule）

Nanbeige 的执行顺序是固定的：

```
loop 0: layer 0 → layer 1 → ... → layer 21  → 每圈后 RMSNorm
loop 1: layer 0 → layer 1 → ... → layer 21  → 每圈后 RMSNorm
```

由于 loop 1 要再次经过所有物理层，**任意非常驻层每个 token 都会被读 2 次**
（除非 host LRU/OS cache 命中）。因此：

1. **常驻层**放在 VRAM 固定地址，两圈直接复用，不产生 NVMe 读取；
2. **流式层**放入 pinned ring，按上面的顺序提前 1 层预取：
   - 计算 layer `i` 时，同时从 NVMe 异步读 layer `i+1` 并做 pinned H2D；
   - loop 0 最后一层计算时，预取 loop 1 的第一个流式层；
   - 计算与 I/O 在不同 stream / 线程上重叠，GPU 只等“下一层已就绪”。
3. **prefill 的摊销**：当前 `NbRunner::prefill` 是 layer-outer——每层权重
   读一次后处理整段 prompt 的所有 token。GPU 版保持同样顺序：每圈每层只
   读一次，prompt 越长摊销越好；decode 单 token 才按上表的
   `2 × streamed_layers × layer_bytes` 计。
4. **host RAM 可选缓存**：4 层左右的 Q8_0/BF16 流式层（约 0.6–1.1 GB）
   可以放普通页缓存供 loop 1 命中；但不要把它当作显存预算的一部分，命中率
   需单独统计（当前引擎只有 qwen4 的专家预取经验，没有 Nanbeige LRU）。

---

## 5. 换算例（固定本机 8 GB、4K F16 KV、4.4 GB 可用预算）

| 方案 | 常驻 VRAM | host pinned | 每 token NVMe | 说明 |
|---|---:|---:|---:|---|
| Q4_K 全 22 层 + lm_head + F16 KV | 2.346 + 0.287 + 0.738 + scratch 0.5 ≈ **3.87 GB** | 0 | ≈0（仅 emb 行） | 推荐首选；8 GB 卡无需层流式 |
| Q8_0 17 层 + 5 层流式 + lm_head + F16 KV | 17×0.152 + 0.542 + 0.738 + 0.5 ≈ **4.36 GB** | 2×0.152 ≈ 0.304 GB | **1.521 GB/token** | 预算宽松到 6.5 GB 时改为 22 层全常驻 |
| BF16 7 层 + 15 层流式 + lm_head + F16 KV | 7×0.286 + 1.021 + 0.738 + 0.5 ≈ **4.26 GB** | 2×0.286 ≈ 0.573 GB | **8.588 GB/token** | 仅作备选，NVMe 成为瓶颈 |
| F32 1 层 + 21 层流式 | 0.573 + 2.042 + 0.738 + 0.5 ≈ **3.85 GB** | 2×0.573 ≈ 1.145 GB | **24.05 GB/token** | 不推荐；应至少先量化到 Q8/Q4 |

以上未计 CUDA context/驱动占用（`mem_get_info` 已体现）、激活工作区
（prefill 长度 × dim × 4 B 等）以及临时张量；实际实现必须以
`mem_get_info` 结果动态裁剪常驻层数，并在预算不足时回退到更少常驻层或
纯主机路径。

---

## 6. L44 已实现结果（2026-12-19，第一轮）

| 项目 | 当前状态 |
|---|---|
| Nanbeige 量化导出 | 已新增 `tools/export_nanbeige_gguf.py`（支持 Q8_0/BF16/F32；Q4_K 待补）：从 HF safetensors 逐行分块量化，写 GGUF v3 + GIDX v2 + `.spec.json` 边车。本机已导出 Q8_0：`nanbeige43-3b-q8_0.gguf` **4,430,832,320 B**（与 Q8_0 估算 4.430 GB 一致），GIDX 13,102 B |
| 主机路径 | `nanbeige.mbt` 的 `nb_read_into` / `nb_emb_token` / `nb_lm_head` 支持 GIDX 直接反量化；`nbfull` / ModelRunner HostDecoder 对 Q8_0 GIDX 可运行。真实 Q8_0 `nbfull ... 1 2`：`tokens=[13,13]`（与 F32 锚点一致，2 步 110.7 s，含逐层反量化开销）；tiny Q8_0 fixture 输出 `[17,31]` 与 F32 tiny 锚点一致 |
| GPU looped runner | 新增 `src/engine/nanbeige_dev.mbt` + `src/nanbeige_gpu.mbt` + CLI `nbgpu <model.gidx> [token] [steps] [resident_layers]`：Q8_0 权重常驻/流式、plain GQA（无 gate、无 QK norm、full-head RoPE）、`ffn_dev` SwiGLU/残差、`lmhead_argmax_dev` 最终 RMSNorm + GEMV + argmax |
| 层驻留 + NVMe 预取 | 按 `mem_get_info` 动态规划常驻层数；流式层使用 `SliceReader`（2 个 pinned 槽）提前 1 层异步读 + H2D 到单个复用 device slot；`resident_override` 参数可强制部分常驻。真实 Q8_0 本机（seq_cap=8）：auto 选择 **22/22 层全常驻**（alloc 3,893,874,692 B，free_after_fixed 6.84 GB），`tokens=[13,13]`；强制 `resident=17` → **17/22 常驻 + 5 层流式**，`streamed_reads=20`、`bytes_read=3,042,017,280 B`（2 token × 2 圈 × 5 层 × 152.10 MB），`tokens=[13,13]` |
| 测试与证据 | tiny Q8_0 fixture（GGUF/GIDX/spec）+ `L44 nanbeige GIDX Q8_0` / `L44 nanbeige GPU Q8_0` 测试；证据 `docs/evidence/l44-nanbeige-q8-gpu-2026-12-19.log` |

**尚未完成/限制**

- `tools/export_nanbeige_gguf.py` 目前只支持 Q8_0/BF16/F32；Q4_K 量化尚未实装（gguf-py 的
  `quantize` 仅实现 Q8_0/BF16 等，Q4_K 需补 ggml 量化算法）。
- GPU runner 只接受 Q8_0 矩阵 + F32 norm；KV cache 仍是 F32（4K 上下文约 1.48 GB），
  尚未做 F16 KV；GPU 端 prefill 目前按 token 顺序执行（未做批量 prefill 优化）。
- Nanbeige 的 `nbgpu` GPU runner 仍未接入 HTTP 服务与 workbench catalog；单 token 变快但仍是单流 smoke 口径。

**结论**：第一轮已落通“Q8_0 量化导出 → GIDX/spec → 主机与 GPU looped 前向 →
层常驻 / NVMe 预取”，本机真实 3B 权重在 8 GB 卡上 auto 22/22 常驻、强制 17/22
时验证了 5 层 NVMe 预取路径，所有模式 token 与 F32 锚点一致。下一步是补 Q4_K
导出、F16 KV 与批量 prefill，再接服务面。

---

## 7. 实测参数与速度（2026-12-19，Nanbeige4.3-3B Q8_0）

环境：Windows / i7-14650HX / RAM 15.7 GB / RTX 5060 Laptop 8 GB
（8,518,369,280 B）/ E: NVMe；`nbgpu` native debug 与 release；单流短序列
smoke（`prompt_len=1`，`seq_cap=8` 或 11，KV F32），重复运行时 GGUF 可能已进入
Windows 页缓存，以下为实测值而非冷盘承诺。完整输出见
`docs/evidence/l44-nanbeige-q8-bench-2026-12-19.log`（融合前）与
`docs/evidence/l44-nanbeige-attn-fusion-2026-12-19.log`（融合后）。

| 模式 | 常驻 / 流式 | VRAM alloc | tokens | build_ms | gen_ms | ms/token | tok/s | NVMe 读取/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPU auto（debug，融合前） | 22 / 0 | 3,894,959,492 B | 8 | 1406–1453 | 891–938 | 111.4–117.3（中位 113.4） | 8.53–8.98 | 0（仅 emb 行 3,264 B） |
| GPU auto（debug，融合后） | 22 / 0 | 3,894,959,492 B | 8 | 1641–1688 | 375–391 | **46.9–48.9（中位 48.75）** | **20.46–21.33** | 0（仅 emb 行 3,264 B） |
| GPU auto（release，融合后） | 22 / 0 | 3,894,959,492 B | 8 | 1469–1516 | 375–390 | 46.9–48.75 | 20.51–21.33 | 0（仅 emb 行） |
| GPU `resident=17`（debug，融合后） | 17 / 5 | 3,286,556,036 B | 8 | 1344–1421 | 3312–3625 | 414–453 | 2.21–2.42 | 1,521,008,640 B |
| GPU `resident=17`（release，融合后） | 17 / 5 | 3,286,556,036 B | 8 | 1422 | 3625–3656 | 453–457 | 2.19–2.21 | 1,521,008,640 B |
| GPU auto anchor（2 token） | 22 / 0 | 3,893,874,692 B | 2 | 2437 | 219 | 109.5 | 9.13 | 0 |
| GPU `resident=17`（2 token） | 17 / 5 | 3,285,471,236 B | 2 | 1329 | 937 | 468.5 | 2.13 | 1,521,008,640 B |
| 主机 Q8_0 GIDX `nbfull` | host | — | 2 | — | 110,656 ms 总 | ~55.3 s | 0.018 | 4.43 GB×44 层反量化 |
| 主机 F32 MKW1 `nbfull` | host | — | 2 | — | 84,328 ms 总 | ~42.2 s | 0.024 | 约 27 GB/token |

关键实测参数：

- Q8_0 GGUF 4,430,832,320 B；层 span 152,100,864 B × 22 = 3,346,219,008 B；
  `lm_head` 542,294,016 B 常驻；`token_embd` 不入 VRAM（每 token 读/反量化一行
  3,264 B → 12,288 B F32）。
- KV（F32，44 个 `(loop,layer)` 槽）：360,448 B/token；seq_cap=8 总 2,883,584 B，
  seq_cap=11 总 3,964,928 B；自动规划前固定开销后 free_after_fixed=6,833,569,792 B。
- `resident=17`：VRAM 常驻 17 层 + `lm_head` + 1 个复用流式槽（152,100,864 B）+
  2 个 SliceReader pinned 槽（共 304,201,728 B host pinned）；8 token 共
  `streamed_reads=80`（8×2 圈×5 层）、`bytes_read=12,168,069,120 B`。
- 注意力融合（`src/engine/nanbeige_attn_ptx.mbt`：`nb_scores_softmax` 与
  `nb_weighted_sum`，每层 2 次 launch 取代每头 48×4=192 次；总 launch 约
  9.2k → ~840/token）后，auto 22/22 常驻 8 token 实测中位
  **48.75 ms/token（~20.5 tok/s）**，比融合前 113.4 ms/token 提升 **2.33×**；
  相对主机 Q8_0 ~55 s/token 约 **1,130×**、相对主机 F32 ~42 s/token 约 **865×**
  （同一短序列 smoke 口径）。
- 全常驻每 token 读取约 **7.23 GB** 设备权重（22 层 × 2 圈 × 152.10 MB +
  lm_head 542 MB），48.9 ms 对应约 **148 GB/s**，已贴近实测 D2D 峰值
  （145–149 GB/s）；下一步要靠 Q4_K 减少字节或批量 prefill 摊销读量。
- `resident=17` 仍是 IO bound：每 token 1.521 GB 流式读取，414–457 ms/token
  （~3.2–3.7 GB/s 有效，页面缓存偏暖口径）。

## 8. MiniCPM5-15B-A2.5B（minicpm5_moe，2026-12-19）

来源：`models/candidates/MiniCPM5-15B-A2.5B/MiniCPM5-15B-A2.5B-Q4_K_M.gguf`
（9,115,883,936 B；418 张量；Q4_K 265 / Q6_K 42 / F32 111；GGUF 头部
5,150,240 B）。配置：28 层，hidden=2048，layer 0 dense（ffn=8192），
layers 1..27 MoE（160 专家 / top-16，expert_ffn=512，1 共享专家，
sigmoid router + `exp_probs_b.bias`，weights_norm，scale=3.66），
GQA 32/2×128，attention gate，FullNeoX RoPE theta=5e6，vocab=130560，
未共享 lm_head。

完整张量载荷 9,110,733,696 B（总参数 15,002,556,640）。构成：

| 部分 | 字节 |
| --- | ---: |
| `token_embd.weight`（Q4_K，[2048,130560]） | 150,405,120 |
| `output.weight`（Q6_K，[2048,130560]） | 219,340,800 |
| 28 层注意力（q/k/v/o/gate + norm） | 414,998,528 |
| layer 0 dense FFN（gate/up/down + norm） | 32,645,120 |
| 27 层 MoE 静态 FFN（router/bias/共享专家） | 86,696,832 |
| 27 层全部路由专家（160/层，Q4_K gate/up + Q6_K down） | 8,206,639,104 |

每 token 活跃读取量（当前主机 GIDX 流式，全量 28 层注意力 + layer 0 dense
+ MoE 静态 FFN + 每层 top-16 专家切片 + 一行 embedding + lm_head + output_norm）
= **1,634,887,680 B（≈1.63 GB）**。其中每个专家切片 gate 589,824 B +
up 589,824 B + down 860,160 B = 2,039,808 B，top-16/层 32,636,928 B，
27 层合计 881,197,056 B。

实测（native debug，单流 smoke）：`m5full` token 0 为 28 层 12,796 ms
+ LM head 1,704 ms；`m5prompt` 5 token prompt + 4 生成步共 121,829 ms
（≈13.5 s/forward）。`selfcheck` C1–C5 全 PASS；`The capital of France is`
贪心生成 ` Paris.\n\nThe`。DSpark 草稿 GGUF `MiniCPM5-15B-A2.5B-DSpark.gguf`
为 862,445,472 B（62 张量，5 层 Qwen3 骨架 + fc[10240,2048] +
markov_w1/w2[256,130560] + conf_proj[2304,1]），不含 token_embd/output；
MoonKUDA 已原生实现 `m5dspark`（目标层 hidden [1,7,13,19,25] 提取 →
fc+enc norm → draft 上下文 KV 注入 → 7-token 非因果块 → Markov 链式 bias →
置信度头 → 目标贪心验证）。实测 “The capital of France is” 4 token：
3 proposals / 1 accepted draft / 14 target forwards，232.7 s，
输出 [8181,350,220,608] 与无 draft 的 `m5prompt` 完全一致。
GPU 原生路径 `m5gpu` / `m5dsparkgpu`（RTX 5060 Laptop 8 GB）：target
Tier0 常驻 + WeightPlane 专家流式，draft 5 层/上下文 KV/Markov 链设备执行；
`m5gpu` 4-token 首测 build 859 ms + gen 2,875 ms（复测 1,515 + 5,594 ms，随机器热态波动）；初版 `m5dsparkgpu` 8-token
`" Paris.\n\nThe capital of Japan is"`，4 proposals / 4 accepted draft /
28 target forwards，build 1,594 ms + gen 8,906 ms，逐 cycle draft 候选与主机
日志完全一致。early-stop 验证 + 尾部优化 + draft 上传后重算 target Tier1 预算后，
32-token 纯 target 与 DSpark 都是 36 次 target forward、输出完全一致，
gen 11.20–11.33 s vs 11.70–11.94 s（DSpark 仅慢约 3–5%）。进一步加入
layer-major 批量验证 + 批量 prompt prefill + 并集专家切片共享加载（默认
`p_min=0.7, batch=1`）后：32-token 重复 A/B 为 DSpark 7.67–7.75 s vs
纯 target 8.84–9.13 s（快约 14%，输出逐 token 一致）；12-token prompt +
4 新 token 快约 26%；8-token 短生成略慢约 6%。随后加入融合多头因果
GQA+门控 kernel（1 launch/layer）、融合 SiLU/scale-add、批量
Q4_K/Q6_K/BF16 GEMV（≤8 token 权重跨 token 复用，`M5_BATCH_MAX=8`）、
draft 块批量 BF16 投影与融合非因果注意力、槽位前置信度早停（省去被截断
槽位的 LM head/argmax），并为 `max_new<=8` 短生成加入批量 prompt prefill
+ 纯 target 贪心快路径（跳过 draft）；自适应验证（尾部切顺序 early-stop）
实测更慢已移除。随后做存储/缓存审计与优化：draft `markov_w1`（66.8 MB）
移出显存，改为每槽位 host 反量化后上传 512 B 行到 `mvec`；expert Tier1
预算由 4.2 GB 上限改为保留 768 MiB 后上限 5.2 GB（32-token DSpark 实测
tier1=4.85 GB、evictions 1218→0）；后台 reader 由 64 槽/2 worker/64 次
pinned 分配改为 256 槽/4 worker/单次 216 MiB pinned 分配（覆盖最大同层
专家并集，避免层内 sync）；target/draft staging 256+128→224+72 MiB；
MoE expert 新增 `gemv_q4k_dual`（gate+up 1 launch）与
`gemv_q6k_scaled_add`（down+scale+accumulate 1 launch）。同会话 A/B
（native debug）：32-token DSpark 3.36–3.38 s vs 纯 target 4.27–4.39 s
（快约 21–24%，输出逐 token 一致）；12-token prompt + 4 新 token 1.44 s
vs 2.05 s；8-token 1.48 s vs 1.81 s；build 1.64→1.38 s。当前仍仅贪心验证
（无概率拒绝采样/置信度调度器/服务接入）。详见
`docs/evidence/l44-minicpm5-dspark-deploy-2026-12-19.log`、
`docs/evidence/l44-minicpm5-dspark-spec-2026-12-19.log`、
`docs/evidence/l44-minicpm5-dspark-gpu-2026-12-19.log`、
`docs/evidence/l44-minicpm5-dspark-gpu-early-stop-2026-12-19.log`、
`docs/evidence/l44-minicpm5-dspark-gpu-batch-2026-12-19.log` 与
`docs/evidence/l44-minicpm5-dspark-gpu-fused-2026-12-21.log` 与
`docs/evidence/l44-minicpm5-gpu-storage-reader-2026-12-21.log`；
研究对齐记录见 `docs/evidence/minicpm5-dspark-research-2026-12-19.md`。
