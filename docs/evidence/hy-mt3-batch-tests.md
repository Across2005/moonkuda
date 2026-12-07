# Hy-MT3-30B-A3B 分批测试报告

日期：2026-12-07
模型：`Tencent-Hunyuan/Hy-MT3-30B-A3B-GGUF`，Q4_K_M，18.16 GB（19,502,694,048 字节）
索引：`docs/evidence/moonkuda/weights/hy-mt3.gidx`（GIDX v2）
原始日志：`docs/evidence/batch-hy-mt3.log`

## 批次 A：权重完整性与索引

- 文件大小：19,502,694,048 字节，与清单精确匹配，PASS。
- GIDX v2：`arch=hy_v3 layers=48 dim=2048 experts=128/8 ffn_exp=768 vocab=120832 tensors=766`，
  `moe_ext=[768, 1, 2, 1077206319]`（shared=768、weights_norm=1、gating=2 sigmoid、scale=2.826）。
- 专家切片对拍（Python 参考 ggml 布局 `element(i,o)=w[i+o*ne0]`）：
  - `blk.1.ffn_gate_exps.weight` [2048,768,128] Q4_K：expert 0 偏移 1,280,232,096，值有限且各行非退化，PASS。
  - `blk.1.ffn_down_exps.weight` [768,2048,128] Q6_K：expert 0 偏移 1,111,935,648，PASS。

## 批次 B：路由与专家 FFN

- 两个不同 probe 选出完全不同的 top-8 专家：
  - A = [29, 93, 8, 40, 18, 109, 89, 55]
  - B = [69, 114, 31, 76, 68, 107, 108, 111]
- sigmoid 路由权重和（去 scale）= 0.99999994，全有限，distinct=true，PASS。
- 注意力权重 scale=2.826 由 `moe_ext[3]` 位模式还原。

## 批次 C：完整 48 层前向（本次首次跑通）

两次不同 token 的完整前向均跑完，GIDX 直连真实权重、按需反量化。

| 项 | token=1 | token=2 |
| --- | --- | --- |
| 层 RMS（每 6 层） | 0.051 → 2.036 | 0.053 → 1.929 |
| 层数耗时 | 48 层 / 48,250 ms | 48 层 / 48,859 ms |
| final hidden | min −5.54 / max 6.01 / finite | min −7.88 / max 5.20 / finite |
| LM head 耗时 | 8,812 ms | 9,016 ms |
| top-10 tokens | 27978, 7832, 10461, … | 580, 65983, 105043, … |

结论：层 RMS 平滑增长无爆炸（0.05 → 2.0），final hidden 全有限，两次输入的 top-10 完全不同（有区分度），PASS。

## 关键工程修复

GIDX 直连下 `lazy_tensor` 每次反量化整个 3D 专家张量（gate_exps ≈ 800 MB），
48 层逐专家读取不可行（内存与时间双瓶颈，早期 `hyfull` 在此超时）。
本次新增 C 接口 `moonku_gguf_dequant_expert`：按专家索引只反量化一个
`ne0×ne1` 切片（gate 切片 6 MB，down 切片 6 MB），配合 `lazy_expert_slice`
与 `hv_gemv_slice`（ggml 布局 `w[i+o*ne0]`）。修复后单次完整前向约 48 s。

## 边界

- 数值尚未与 llama.cpp 逐层对齐。RoPE 因 GIDX 无 `rope_freqs` 表，按
  `hy_v3.rope.freq_base=11158840` 自算 inv_freq；attention 残差与 MoE 双 norm
  分支按 llama.cpp 语义复刻但未经 oracle 校验。当前输出不应当作正确的模型文本。
- 本轮只验证数值有限性、拓扑正确性与输入区分度，不验证生成文本的语义正确性。
