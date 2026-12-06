# L5 蓝图：真实 GGUF 量化权重加载与真实权重前向

日期：2026-12-06
状态：**已交付** —— 把 L4 §5 的"真实量化权重加载"从边界项转为交付项，
双模型 × 双后端真实权重前向与真嵌入/输出头均验证通过。
关联：`L4-full-engine-blueprint.md`（引擎 13 要素）、`L3-moonkuda-design.md`（ku* 契约）、
`2026-12-06-moonkuda-delivery.md`（现状）

## 1. 目标与验收定义

"量化权重加载"在本蓝图中的精确定义（不扩大、不缩小）：

1. 从本地两个真实 GGUF 文件读取**真实量化张量字节**，不经过 llama.dll 或
   ggml 库的推理图；读取器为纯 Python 标准库。
2. 支持这两个文件实际出现的全部量化类型：F32(type 0)、Q8_0(type 8)、
   Q4_K(type 12)、Q5_K(type 13)、Q6_K(type 14)。反量化公式逐行对齐
   `src/llama.cpp-fork/ggml/src/ggml-quants.c`。
3. 反量化结果用 `ggml.dll` 的 `ggml_quantize_chunk` 做 round-trip 交叉验证：
   已知 FP32 → 量化 → 本实现反量化，误差在类型标称容差内。
4. MoonKUDA 引擎能加载导出的 FP32 权重快照，并在**真实权重**下跑完 decoder
   block 前向；GPU/sim 双后端与独立标量参考三方对齐。
5. embedding 与 LM head 也走真实 GGUF 张量（token_embd / output_norm /
   output），不再用合成代理。

不做（仍为明确边界）：把 6 个纯注意力层 + SSM 层叠成完整模型、复现 llama.dll
的 token 输出、量化 GEMM/tensor-core kernel（权重以 FP32 上 device，
matvec 仍走既有 FP32 gemv PTX）。

## 2. 现场事实（决定方案的关键约束）

| 事实 | 证据 | 影响 |
|---|---|---|
| 两个模型各 6 个纯全注意力层：blk.3/7/11/15/19/23（每 4 层 1 个） | GGUF 张量扫描：这些块无 `ssm_*`，其余块有 | 之前 `export_model_configs.py` 按 `.attn_qkv` 子串计成 `full_attn=18`，把线性层的 `attn_qkv_gate` 误计入。需在配置导出器修正为 6 |
| 纯注意力层的 Q/K/V 是**分离**张量：`attn_q` / `attn_k` / `attn_v` / `attn_q_norm` / `attn_k_norm` / `attn_output` | blk.3 张量清单 | 无融合 QKV，映射简单：直接对应引擎的 wq/wk/wv/wo + 新增 q/k norm |
| `head_dim` 真实值 = `attn_q_norm` 维度 = 256（0.8B 与 2B 均如此），不是 `dim/n_heads`（1024/8=128） | blk.3.attn_q_norm dims=(256,) / (256,) | 配置导出器的 `head_dim` 计算错误；注意力按 256 维重算会改变中间量，但引擎是配置驱动的，修正后自动生效 |
| `attn_q` 输出维度 4096 = 2 × 8 heads × 256 → **Q 与 gate 融合**，另有 `attn_q_norm` 作用在每个 256 维子段 | qwen35.cpp:72 `n_embd_head_k * n_head * 2` | 真实注意力带 QK-norm 与输出 gate，与 MoonKUDA 当前简化 block 不同构；本蓝图按"加载真实权重 + 等价前向"处理，gate/norm 的语义差异写入 §6 边界，不伪装成完整层 |
| 0.8B(Q8_0) 纯注意力层全为 F32 norm + Q8_0 矩阵（type 0/8） | blk.3 张量 type | 反量化只需 F32 + Q8_0 |
| 2B(Q4_K_M) 是混合量化：Q4_K(12)/Q5_K(13)/Q6_K(14)/F32(0) | blk.3 张量 type | 必须实现 4 种 K-quant 反量化，不能用单一 Q4_K 近似 |
| `ggml-base.dll` 导出 `ggml_quantize_chunk` / `ggml_fp16_to_fp32` | DLL 字符串扫描 | 作为反量化正确性的权威交叉验证 oracle |

## 3. 数据流

```
GGUF 文件（真实字节）
  │ tools/export_gguf_weights.py：纯标准库解析 header
  │   → tensor{name, dims, type, offset, size}
  │   → data[offset : offset+size]（原始量化字节）
  ▼
反量化器（Python，逐行对齐 ggml-quants.c）
  │ F32 / Q8_0 / Q4_K / Q5_K / Q6_K → FixedArray[Float] 等价物
  │ round-trip 校验（ggml.dll ggml_quantize_chunk）
  ▼
权重快照文件（二进制，driver 无关）
  │ docs/evidence/moonkuda/weights/{qwen08b,qwen2b}.bin
  │ header: magic/model/dim/ffn/head_dim/n_heads/n_kv/eps + tensor 表
  │ payload: 各张量 FP32小端字节 + FNV-1a checksum
  ▼
MoonBit 加载器 weights.mbt
  │ 读二进制 → 张量字典（按名字/槽位索引）
  │ checksum 校验（防截断/损坏）
  ▼
block.mbt 真实权重前向
  │ wq/wk/wv/wo/norm1/norm2/ffn_gate/up/down ← 快照
  │ q_norm/k_norm：按兼容语义接入或显式标注为边界
  ▼
engine_forward(real) / ref_forward(real) → 逐阶段比对 → GPU/sim 双后端
```

## 4. 反量化类型矩阵（公式来源 ggml-quants.c）

| type | 名称 | 块大小 | 关键公式 |
|---|---|---|---|
| 0 | F32 | 1 | 直接 `<f` 读取 |
| 8 | Q8_0 | 32 | `d`(fp16) × `qs[i]`(int8)；块 34 字节 |
| 12 | Q4_K | 256 | `d,dmin`(fp16) + `scales[12]`(6bit scale/min) + `qs[128]`(nibble)；`y=d*sc*(q&0xF)-min*m` |
| 13 | Q5_K | 256 | Q4_K 基础上 `qh[32]` 提供第 5 位；`y=d*sc*((ql&0xF)+hi)-min*m` |
| 14 | Q6_K | 256 | `d`(fp16) + `scales[16]`(int8,偏置32) + `ql[128]/qh[64]`；`y=d*sc*(q6-32)` |

`ggml_fp16_to_fp32` 位级实现：符号/指数/尾数展开，与 ggml 参考一致。

## 5. 张量映射表（GGUF → 引擎）

以 blk.3 为源层；`q_dim = n_heads × head_dim = 2048`，`kv_dim = n_kv × head_dim = 512`。

| GGUF 张量 | dims | → 引擎槽位 | 引擎期望形状 | 处理 |
|---|---|---|---|---|
| `attn_norm.weight` | (dim,) | w_norm1 | (dim,) | F32 直读 |
| `post_attention_norm.weight` | (dim,) | w_norm2 | (dim,) | F32 直读 |
| `attn_q.weight` | (dim, 4096) | wq | (q_dim, dim) | 取前 q_dim×dim 个连续值（Q 段；gate 段见 §6） |
| `attn_k.weight` | (dim, 512) | wk | (kv_dim, dim) | 连续切片 |
| `attn_v.weight` | (dim, 512) | wv | (kv_dim, dim) | 连续切片 |
| `attn_output.weight` | (q_dim, dim) | wo | (dim, q_dim) | 注意力输出投影，已接入残差前 |
| `ffn_gate.weight` | (dim, ffn) | wg | (ffn, dim) | 连续切片 |
| `ffn_up.weight` | (dim, ffn) | wu | (ffn, dim) | 连续切片 |
| `ffn_down.weight` | (ffn, dim) | wd | (dim, ffn) | 连续切片 |
| `token_embd.weight` | (dim, vocab) | embedding 表 | (dim,) 取 1 个 token 列 | 导出器按 token 截取完整向量 |
| `output_norm.weight` | (dim,) | final norm | (dim,) | F32 直读，用于 tied LM head |
| `output.weight` | 缺失 | lm_head | — | qwen35 tied embedding，回退 token_embd |
| `attn_q_norm/k_norm.weight` | (256,) | q_norm/k_norm | (head_dim,) | 每 head 乘法接入 RoPE 前 |

张量形状约定：GGUF dims 是 [in, out]，`in` 为最快变化维；引擎 GEMV 用
`y = A x`，A 为 [out, in] row-major，二者**扁平布局相同**。因此映射是按
`out_count × in_dim` 连续切片，不需要转置。原蓝图中"需转置"的表述已修正。

## 6. 诚实边界（本蓝图不伪装成已支持）

1. **不是完整 qwen35 层前向**：真实 qwen35 注意力含 QK-norm、gate 门控、
   RoPE 分段与 partial rotary；MoonKUDA 的 block 是简化 pre-norm GQA。
   加载真实权重能证明"数值来自真实文件、前向链路正确"，**不能**证明
   token 输出与 llama.dll 一致。
2. **SSM 子层仍不做**：18 个线性层的 SSM 算子不在本蓝图范围。
3. **不做量化 GEMM**：权重反量化为 FP32 后上 device，matvec 走既有 FP32
   gemv PTX；量化域计算是后续独立课题。
4. **attn_q 的 gate 半段**：qwen35 的 `attn_q` 输出 4096 = Q(2048)+gate(2048)，
   本蓝图只取 Q 半段驱动标准 GQA；gate 半段被加载但不参与当前前向，
   在证据日志里明确打印"gate half loaded, unused"。
5. **head_dim 修正的配置影响**：`head_dim=256`、`full_attn=6` 已在
   `export_model_configs.py` 修正并重新生成配置；标准与真实权重四组 e2e 均
   基于修正后的值重跑，旧 `head_dim=128 / full_attn=18` 的日志不再作为验收依据。

## 7. 验收标准

1. `tools/export_gguf_weights.py` 在两个模型上均成功导出快照，每张量
   checksum 与 ggml round-trip 校验通过（Q8_0 max abs err < 1e-3，
   Q4_K/Q5_K/Q6_K < 0.05 相对误差）。
2. `export_model_configs.py` 修正 `full_attn=6`、`head_dim=256`，重新生成
   `model_configs.mbt` 并说明对旧 e2e 的影响。
3. MoonBit `moon test --target native -p moonkuda` 全绿（新增加载器单测）。
4. 双模型 × 双后端（GPU/sim）跑真实权重前向：`BLOCK OVERALL: PASS`，
   逐阶段 maxdiff 在容差内。
5. `embed_token` / `lm_head` 在真实权重模式下生成确定 token，GPU/sim 一致。
6. 证据固化到 `docs/evidence/moonkuda/weights/`，报告与 L4/L5 蓝图同步。

## 8. 验收结果与复现方式

### 8.1 结果

- 导出：`qwen08b.bin` 73,677,606 bytes / 13 tensors；`qwen2b.bin` 210,266,917 bytes / 13 tensors。
- 反量化 round-trip：Q8_0 worst_rel=0；Q4_K worst_rel=0；Q6_K worst_rel=0.00052；Q5_K 独立测试 PASS。
- 单测：`moon test --target native -p moonkuda` **50/50**，含 MKW1 小夹具解析单测。
- 四组真实权重 e2e（`docs/evidence/moonkuda/weights/e2e-real-*.log`）：
  `OVERALL`、`BLOCK OVERALL`、`REAL WEIGHTS BLOCK OVERALL`、`REAL LM HEAD deterministic`、
  `generate: deterministic`、`batch: deterministic` 全 PASS。
- GPU/sim token 一致：0.8B 真实权重 `[3,3,3,3,3,3]`，LM head token 6；
  2B 真实权重 `[3,3,3,3,3,3]`，LM head token 1。标准基线四组同步重跑全 PASS。

### 8.2 复现

```bash
cd E:/A3.8
python tools/export_gguf_weights.py                       # 导出两模型权重快照
python tools/export_model_configs.py tir-moon/moonkuda/model_configs.mbt
cd tir-moon
moon test --target native -p moonkuda                     # 50/50
moon build --target native moonkuda
B=./_build/native/debug/build/moonkuda/moonkuda.exe
W=../docs/evidence/moonkuda/weights
MOONKUDA_MODEL=qwen08b MOONKUDA_WEIGHTS=$W/qwen08b.bin $B \
  | grep -E "WEIGHTS|REAL WEIGHTS|REAL LM HEAD|generate:|batch:"
MOONKUDA_MODEL=qwen2b MOONKUDA_WEIGHTS=$W/qwen2b.bin MOONKUDA_FORCE_SIM=1 $B \
  | grep -E "WEIGHTS|REAL WEIGHTS|REAL LM HEAD|generate:|batch:"
```
