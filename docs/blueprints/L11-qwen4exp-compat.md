# L11 蓝图：qwen4-35b-a3b-iq1s 兼容性提升（量化核 + qwen4exp 前向 + 服务面）

日期：2026-12-10｜上一轮：L10（C5 可读性 + 警告门禁，已交付 7424986）
触发：用户要求「处理 qwen4-35b-a3b-iq1s，进一步拉高兼容性」。

## 0. 现状事实（已取证，2026-12-10）

| 事实 | 证据 |
| --- | --- |
| 引擎门禁全绿：deny-warn=0、61/61、verify_all PASS、提交 7424986 | 本会话实测 |
| qwen4 状态 forward-pending，卡在「unsupported ggml types in 234 tensor entries」 | docs/evidence/workbench-and-moe.log |
| shard1 类型分布：F32 335 / Q8_0 112 / Q4_K 158 / IQ1_S 48 / BF16 24 为已支持；不支持 234 = **Q5_K(13) 160 + IQ2_XXS(16) 48 + IQ2_XS(17) 8 + IQ1_M(29) 16 + F16(1) 1 + IQ4_NL(20) 1** | gguf 库探针实测，类型名对照 fork ggml.h 权威枚举 |
| shard2 仅 1 条不支持：per_layer_token_embd.weight（IQ4_NL，PLE 大表） | 同上 |
| 架构元数据：qwen4exp，41 层，dim2048，头 16/2，**rope_sections=[11,11,10,0]**，indexer 头 4，PLE（ple_conv1d F16 + per_layer_token_embd + head_vocab_sizes 16 项约 1.6 亿），embedding_length_per_layer_input=128，SSM（conv4/state128/group16/dt32/inner4096，张量名与 qwen35 同族），MoE 256 专家 top-8 + shared expert，41 层中混合量化（不同层不同 quant） | inspect_gguf.py 输出 |
| tokenizer 在 shard1（tokenizer.ggml.merges 等 11 个字段） | gguf 库探针 |
| **fork 自带完整参考实现 `src/models/qwen4exp.cpp`（1199 行）**：delta-net SSM 基座 + build_inp_ple/build_ple + build_hc_mix/build_hc_combine（per-layer input embedding 注入）+ build_layer_attn_linear + build_layer_attn（kpool）+ build_layer_ffn，含 rope_sections 加载 | 只读源码 |
| 引擎类型白名单在 `src/workbench.mbt:490 wb_type_supported` + C 例程在 `ffi/moonkuda_stub.c`（现有 F32/Q4_0/Q8_0/Q4_K/Q6_K/BF16/IQ1_S 七种） | 源码 |

## 1. 不做什么（Non-goals）

- 不做性能优化（host FP32 慢是已知口径，本任务只求正确性与兼容性）。
- 不做 gemma4-26B 的前向（另一 forward-pending，独立任务）。
- 不 vendor fork 源码进本仓库；fork 仅只读参考。
- 不改 dense/SSM 既有路径的数值语义（0.8B/2B 已交付的可读性不许回归）。
- 不做 IQ 系列之外的其他量化（如 Q3_K/TQ/MXFP4）——除非实际遇到。

## 2. 分阶段与断言表

### Phase 1：六种量化核补齐（有界，先交付）

| 编号 | 断言 | 判据/通道 |
| --- | --- | --- |
| P1-01 | C stub 新增 Q5_K/IQ2_XXS/IQ2_XS/IQ1_M/F16/IQ4_NL 的 elems/bytes 表与反量化例程 | moon check --deny-warn exit=0 |
| P1-02 | 每类型真实块 round-trip：从 qwen4 GGUF 读真实量化块，Python 独立反量化 vs C 输出**逐位相等**（整数解码是确定性运算） | 新增 ≥6 条单测，moon test 全过 |
| P1-03 | wb_type_supported 白名单扩至 13 种；qwen4 的 connect generate 从「unsupported ggml types」推进到下一门（no forward path） | 证据日志输出变化 |
| P1-04 | shard1+shard2 合计 235 条张量全部过类型门（bad=0） | python 探针或引擎输出 |
| P1-05 | 既有回归不破：test 全过、hy_v3 selfcheck C1–C5 PASS、0.8B bench first_token_ids 不变 | verify_all PASS + bench 对照 |

### Phase 2：qwen4exp 前向（大件，可跨会话）

| 编号 | 断言 | 判据/通道 |
| --- | --- | --- |
| P2-01 | 架构参数解析：41 层/rope_sections/indexer/PLE/per-layer embd/256 专家进 LazySnapshot | selfcheck C1-META、C2-DIMS 对 qwen4exp PASS |
| P2-02 | SSM 路径复用评估：张量名同 qwen35，与 fork delta-net 语义逐项对照，输出差异表（有差异才改） | 差异表落证据；无差异则复用 ssm_step |
| P2-03 | sectioned rope [11,11,10,0] 实现 | 手算单测对照 fork rope 代码用例 |
| P2-04 | PLE + hc_mix/hc_combine（per-layer input embedding 注入与残差合成）实现 | 单测 + 层 RMS 有限 |
| P2-05 | attn_linear（indexer）+ full attention（kpool）实现 | 单测；对照 fork build_layer_attn 语义 |
| P2-06 | MoE FFN：shared expert + 256 专家 top-8 路由 | selfcheck C4-ROUTE PASS |
| P2-07 | 端到端单 token 前向：hidden 有限、top-k 非空、同 token 两次逐位一致 | selfcheck C3-REPLAY/C5-FORWARD PASS + 证据日志 |
| P2-08 | oracle 对照（尽力项）：fork llama-cli 若能加载该 GGUF，同 token top-1 比对 | 能加载→比对落证据；不能→如实记未验证 |

### Phase 3：服务面与文档

| 编号 | 断言 | 判据/通道 |
| --- | --- | --- |
| P3-01 | catalog/workbench 状态 forward-pending → ready，connect generate PASS | 证据日志 |
| P3-02 | 服务 /v1/completions qwen4 走 gidx-multi-token：≥2 token、同请求两次逐位一致 | HTTP 实测 + 证据 |
| P3-03 | 申报书/README 的 qwen4 状态行按实测更新（只在 P2/P3 通过后改） | grep 断言 |
| P3-04 | 全量回归：verify_all PASS、双端推送 | 命令退出码 + gh api SHA |

## 3. L2 人工项

- 前向语义与 fork 参考的逐层合理性（层 RMS 形态、top-k 分布）由人过目。
- 速度不设目标，但实测值须如实记录（预期与 hy-mt3 同量级的 host FP32 慢）。
- 申报书行文连贯性。

## 4. 开放问题（不阻塞开工，交付时上报）

- fork llama-cli 能否加载 21.3 GB IQ1S qwen4（内存与加载时间）未验证，P2-08 依赖它，失败则降级为「未验证」。
- PLE 大表（约 10 GB IQ4_NL）按需切片读取预计复用现有 moonku_gguf_dequant 按 offset 路径，若需新 FFI 形态在实现时单独立项。
- Phase 2 需精读 qwen4exp.cpp 1199 行，预计跨多个会话；每完成一个 P2 断言即提交一次，避免大爆炸合并。

## 5. 工程纪律（沿用 L10）

- 按字节读写保混合行尾；构建前停服务；一次一个变量；每阶段 verify_all 门禁；证据日期命名落 docs/evidence/。

## 6. 确认方式

蓝图由我拟定，交付物形态与范围需用户确认后开工。
---

## 7. v2 修订（2026-12-10，用户确认采纳）

触发：资讯顾问「256 专家分层 + 单次激活参数 + 有序通过 GPU 循环」意见，经独立逐层探针核对后修订。

探针核对结论：30 SSM 层 + 11 attention 层（attn_q 在 3/7/11/…/40）、41/41 层全 MoE、每层 9/256 激活（top-8 + shared 恒算）、每专家 3,145,728 参数 = 12.58 MB FP32、每 token 全流式 4.64 GB、整库 132 GB——方案数字全部复算通过。

变更行：

1. Phase 1 定位升级：它是 Phase 4（GPU 流水）的硬前提（expert 切片反量化依赖新类型门），必须先收尾。
2. Phase 2 新增断言：
   - P2-09：layer40 的 nextn.* / output_hc_* MTP 头归属裁决（对照 fork qwen4exp.cpp 图构建；先例 qwen35 blk.24 为 no-op），前向层数与输出头按裁决落地。
   - P2-10：PLE 按行切片反量化（per_layer_token_embd 10 GB IQ4_NL 大表），断言不出现整表 >1 GB 的解压分配。
3. 非目标删除「不做性能优化」，改为 Phase 4/5 的目标。
4. 新增 Phase 4（方案 B）：host 路由 + 双缓冲 H2D + GPU 批处理 gemv_batched + 专家 ID 升序固定累加（单 stream、无 atomics），与 Phase 2 host 基线做 token 级 A/B 对拍（容差判据，不追位级）。
5. 新增 Phase 5（方案 C）：FP32 热缓存 + LRU；容量口径修正为「上限 ≈550 实例（8 GB 扣 KV/激活后），每 token 工作集 9×41=369」；命中率与每 token 延迟实测落证据。
6. Phase D（下一层预取）列为可选，不进承诺范围。
7. 质量门（顾问方案，已核可）：FP32 全程无精度降级、固定专家序确定性、C3/C4/C5 契约门禁、4 条可读提示集与 hy-mt3 selfcheck 不回归。

顺序约束不变：Phase 1 → 2（A，host oracle）→ 3 → 4（B）→ 5（C）。没有 host oracle 无法证明 GPU 流水质量。
---

## 8. v3 修订（2026-12-10，用户确认「两个都要处理」）

回查发现规划缺口：hy-mt3 的 C5（MoE 路径可读性）不在任何蓝图断言中，只在
moe-status-2026-12-10.log 记为未验证。新增 Phase M，与 qwen4 Phase 2 并行：

| 编号 | 断言 | 判据/通道 |
| --- | --- | --- |
| M-1 | 复现与定位：用 hy-mt3 自身 tokenizer 编码代表性提示（禁止借用他模型 token id），
  贪心生成重复/不可读时逐层 RMS 对照可读路径，列出首个可疑层 | 证据日志含逐层数值对比 |
| M-2 | 若根因属引擎缺陷：单变量修复，selfcheck C1–C5 与全量测试不回归 | verify_all PASS + 前后对照证据 |
| M-3 | 服务 gidx-multi-token 路径 4 条代表性提示输出可读，同提示两次逐位一致 | 服务实测日志 hymt3-c5-*.log 含可读文本 |
| M-4 | 若根因在权重/架构而非引擎：如实改判「已排除引擎侧」并给对照证据；M-3 降级为记录项，不硬凑可读 | 证据日志含对照结论 |

边界修正（M-1 的已知事实）：此前 [22835,22835] 观测用的是 0.8B tokenizer 的借用 id
（[760,6511,314,9338,369]），对 hy-mt3（vocab 120832）语义未定义——重复现象必须在
正确分词后重新判定，旧观测不作为缺陷证据。

L1 新增 4 条（M-1..M-4）；L2 新增 2 条（M 可读性人工评审、行文体例）。
qwen4 Phase 2（P2-04..P2-10）不变。
