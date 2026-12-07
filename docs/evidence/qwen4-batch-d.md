# 批次 D：Qwen4-35B-A3B IQ1_S 分片验证

日期：2026-12-07
模型：unsloth/Qwen4-35B-A3B-GGUF（UD-IQ1_S，两分片共 20.48 GB）

## 结果：可验证项 PASS，端到端前向未实施

### D1 下载完整性 PASS

| 文件 | 实际字节 | 清单字节 | 结论 |
| --- | --- | --- | --- |
| hy-mt3 Q4_K_M | 19,502,694,048 | 19,502,694,048 | 精确匹配 |
| Qwen4 分片1 | 9,752,076,384 | 9,752,076,384 | 精确匹配 |
| Qwen4 分片2 | 11,520,258,240 | 11,520,258,240 | 精确匹配 |

下载进程 exit=0，日志 `DOWNLOAD: PASS`（`docs/evidence/download-moe.log`）。

### D2 分片头部与 GIDX PASS

- 分片1：911 张量，data_off=11,006,560；分片2：1 张量
  （`per_layer_token_embd.weight`），data_off=192。两片合计 912 张量。
- 架构元数据（qwen4exp）：41 层、dim=2048、16 heads / 2 KV heads、
  256 专家 top-8、ffn_exp=512、共享专家 512、rope.dimension_count=64、
  rope.freq_base=1e7、key_length=256、value_length=256、eps=1e-6。
- `derive_arch` 把 head_dim 推为 256（取自 attention.key_length），
  实际 RoPE 维为 `rope.dimension_count=64`。此差异已记录，未影响本批次验证。
- 生成 GIDX v2：`docs/evidence/moonkuda/weights/qwen4-exp.gidx`，
  `ginfo` PASS（arch=qwen4exp / layers=41 / experts=256/8 / ffn_exp=512 / vocab=248320）。

### D3 IQ1_S 专家切片对拍 PASS

`tools/check_expert_slice.py` 对 `blk.0.ffn_gate_exps.weight`（dims=[2048,512,256]，
type=19 IQ1_S，块几何 256 elems / 50 bytes）在 expert=0 / 128 / 255 三处：
切片字节偏移与 ggml 布局 `element(i,o)=w[i+o*ne0]` 一致，数值有限、非退化，全 PASS。

### D4 路由 probe 探查 PASS

`blk.0.ffn_gate_inp.weight` 为 F32 [2048,256]，无 `exp_probs_b`、
无 `ffn_gate_inp.scale`，与 hy_v3 / gemma4 路由语义均不同。
用两个独立 probe 直接做 F32 matvec + top-8：

- probe A top-8：[253, 196, 34, 54, 153, 76, 28, 186]
- probe B top-8：[234, 105, 171, 96, 60, 98, 144, 244]
- 全有限、两组完全不重叠（overlap=0）、区分度 PASS。

### D5 自洽契约行为 PASS

`selfcheck qwen4-exp.gidx`：C1-META PASS（41 层 / 256-8 专家 / vocab=248320）；
C1-TENSORS / C2-DIMS / C3-REPLAY / C5-FORWARD 按契约标记 SKIPPED
（qwen4exp 未定义张量名与形状契约），总判定 PASS。这是契约对新架构的预期行为。

## 端到端前向：未实施，且非简单适配

qwen4exp 是混合架构，与已跑通的 gemma4 / hy_v3 差异是结构性的：

1. **量化类型超出 C 端反量化器范围**：两分片共 11 种张量类型，其中
   13(Q5_K)×160、16(IQ2_XXS)×48、17(IQ2_XS)×8、20×2、29(IQ4_XS)×16、1(F16)×1
   均不在 `ku_block_geom` 支持集（0/2/8/12/14/19/30）内。要跑通须先扩展这些反量化器。
2. **全新算子**：`hc_*_down_inject` / `hc_*_norm` / `hc_ffn_up` 超连接注入、
   `ple_*` 投影/卷积、`ssm_*` 状态层、`indexer.q/k_proj` 稀疏索引注意力、
   混合 attention（部分层有 attn_q/k_norm，部分层无）。当前引擎无这些算子。
3. **多分片张量**：`per_layer_token_embd.weight` 位于分片2，GIDX 当前只指向单一
   GGUF 路径。需要跨分片索引或合并视图。
4. **超大词表**：output/token_embd [2048, 248320]，PLE heads 将词表切成 16 段。
5. **head_dim 推导**：`derive_arch` 取 attention.key_length=256 作为 head_dim，
   但 RoPE 实际用 dimension_count=64；需按 qwen4exp 语义分别处理投影维与 RoPE 维。

结论：批次 D 的下载、索引、反量化、路由、契约验证全部完成；
端到端前向属于新架构适配工程，需新增反量化格式 + 混合算子 + 多分片索引，
不在本轮范围。按用户决定，正确性判定走自洽性契约，llama.cpp 逐层对齐不再作为前置条件。
