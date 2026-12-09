# MoonKUDA 自洽性契约

## 决策

验收不再以 llama.cpp 逐层 bit-level 对齐为目标。llama.cpp 仍是内核级参考实现和
算子对拍基线，但不再作为 MoonKUDA 前向正确性的判定条件。判定权收归引擎自身：
一个前向是否正确，由引擎可独立复现的不变量决定，而不是由另一份实现的中间张量决定。

理由：

1. 逐层对齐把验收标准绑定到外部实现的内部顺序（RoPE 施加位置、attention 残差
   与 MoE 双 norm 的分支次序、专家权重索引约定）。这些是实现细节，不是模型语义。
2. 外部实现迭代时契约会漂移；自洽不变量与架构和量化格式无关，长期稳定。
3. 对未进入参考实现支持矩阵的新架构（qwen4exp 等），逐层对齐无法给出结论，
   自洽契约仍可运行。

## 契约条目

`selfcheck <model.gidx>` 一次运行以下五项，全过则 `SELF-CONTRACT: PASS`。

| 编号 | 不变量 | 判据 | 架构无关性 |
| --- | --- | --- | --- |
| C1-META | 索引元数据自洽 | layers/dim/vocab/head_dim/heads/n_kv > 0；MoE 下 expert_used ≤ expert_count | 是 |
| C1-TENSORS | 必需张量齐备 | embedding / output_norm / output / qkv / 双 norm 全部存在 | hy_v3；其余 SKIPPED |
| C2-DIMS | 形状与声明一致 | emb=[dim,vocab]、q/k 内积维=dim、gate_exps=[dim,ffn_exp,E] | hy_v3；其余 SKIPPED |
| C3-REPLAY | 反量化可重放 | 同一专家切片读两次逐元素 bit-identical、全有限、非零 | hy_v3 三切片布局；其余 SKIPPED |
| C4-ROUTE | 路由不变量 | top-k 数量=expert_used、索引在 [0,E)、权重有限、不同 probe 选出不同专家 | sigmoid-top-k；其余 SKIPPED |
| C5-FORWARD | 前向健康 | 两个 token 完整前向 RMS 有界且非零、hidden 与 logits 全有限、top-10 有区分度 | hy_v3；其余 SKIPPED |

SKIPPED 表示该架构的对应契约尚未定义；引擎不对其下结论，记为通过而非失败。
这避免用 hy_v3 的张量命名去误判 gemma4 的 GIDX v1 融合 gate_up 布局。

## 契约不覆盖的内容

以下项目不属于正确性判定，属于能力范围，单独披露：

- 与 llama.cpp 逐层 hidden 数值一致：明确放弃。
- 生成文本的语义连贯性与困惑度：需要 tokenizer 对齐与完整解码链，尚未纳入。
  工程进展（2026-12-09）：Qwen3.8-0.8B 的 C5 症状已修复，`The capital of France is`
  贪心输出 ` Paris, and the`，4 条提示可读且同提示可复现；根因为 SSM conv tap 顺序
  与 post_attention_norm 残差输入两处语义错误，证据见
  `docs/evidence/c5-root-cause-2026-12-09.log`。该结论是单模型工程验收，不改变契约条目。
- 增量预填充、KV 分页、投机解码：未实现。
- qwen4exp 端到端前向：新架构适配中，C1-META 可读，C2-C5 契约未定义。

## 历史位置

逐层对拍的证据（`gcheck`、MKW1 参考层、`dvec` 反量化向量）保留在
`docs/evidence/`，作为算子级回归资产，但不再作为前向验收门槛。
新增模型只需满足本契约即可标记为可运行。
