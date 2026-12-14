# L18 — P2 hy-mt3 30B 分层驻留供给链 蓝图

## 0. 目标与不做什么

目标：在 8 GB 显存上跑 hy-mt3 30B（19.5 GB 权重），用**分层驻留 + 有序调度 + 跨层预取**
把每 token 的 PCIe 流量从 2.49 GB 降到 ≤1.15 GB、磁盘读降到 ≤0.2 GB，并让
稳态 TPOT 进入 PCIe 口径 ≤120 ms；同时逐 token id 与既有实现一致（L0-03）。

不做：qwen4-35B（IQ1_S、双分片）——它是 ArchSpec 的第二架构，接入统一层循环属 P2 之后；
采样与服务面接入（P3）；KV cache 落盘（P3 的长上下文能力）。

## 1. P2-1 对账结果（本轮实测，2026-12-15）

模型：models/moe/hy-mt3-30b-a3b-q4km.gguf（19,502,694,048 B，766 张量，arch=hy_v3）

| 项 | 实测值 |
|---|---|
| 层数 / dim / ffn | 48 / 2048 / 6912 |
| 注意力 | 32 头 / 4 KV 头 / head_dim 128 / rope base 11158840 |
| 专家 | expert_count=128，top_k=8，expert_ffn=768，共享专家 ffn=768，gating=sigmoid，exp_probs_b=[128] |
| 张量类型分布 | F32 287 / BF16 146 / Q6_K 119 / Q4_K 118 / Q8_0 96 |
| 每专家权重 | gate(Q4_K)+up(Q4_K)+down(Q6_K) ≈ 2.83 MiB |
| 第 0 层 | **dense**（ffn_gate/up/down，无专家） |
| MoE 层 | blk.1..47（47 层） |
| 注意力总字节 | 48 层 × 15.2 MiB = **732 MiB**（与 L14 一致） |
| LM head / embedding | 各 472 MiB |
| 共享专家（token 无关） | 3 MiB × 3 × 47 = 423 MiB |
| 路由 ffn_gate_inp（token 无关） | 1 MiB × 47 = 47 MiB |
| 每 token 专家流量 | 8 × 2.83 MiB × 47 = **1.064 GB**（与 L14 的 1.15 GB 一致） |

**Tier 0 修正**：token 无关权重 = 注意力 732 MiB + LM head 472 MiB + embedding 472 MiB
+ **共享专家 423 MiB** + **路由 47 MiB** = **2.13 GiB**（L14 的 1.64 GiB 漏了共享专家与路由）。

**设备侧能力盘点（好消息）**：专家张量是 3D（[2048,768,128] 等），取第 e 个专家
只是 base + e × slice_bytes 的偏移 → **现有 Q4_K / Q6_K 融合 GEMV 核直接可用**，
无需新 GEMV 核；共享专家用已有 BF16 GEMV；路由用已有 gemv_f32；专家加权和累加用
已有 vec_mul + vec_add。P2 的缺口集中在**供给链**而非算子。

## 2. 架构与端到端流

### 2.1 权重平面（Tier）
- Tier 0（常驻显存，2.13 GiB）：注意力 + LM head + embedding + 共享专家 + 路由。
- Tier 1（显存 LRU，约 5 GB ≈ 1800 个专家槽）：热专家原始量化字节。
- Tier 2（主机 RAM LRU，≤12 GB）：原始量化字节（避免重复磁盘读）。
- Tier 3：NVMe（GGUF 文件）。

### 2.2 槽位环（slot ring）
- 单次设备端权重分配 ≤256 MiB；K × slot ≤256 MiB（R3-04）。
- 每个 slot = 若干专家的原始字节缓冲；pinned staging 负责 H2D。

### 2.3 设备端 MoE 层（L14 §1.3 允许 host 做 top-k 选择与升序去重）
1. attn_norm → q/k/v（Q6_K）→ rope → KV → attention → attn_output → 残差
2. ffn_norm → 路由 GEMV（F32, M=128）→ sigmoid → + exp_probs_b → 读回 128 个
   标量 → **host 选 top-8 并按 ID 升序**（纯控制逻辑，无算子）
3. 共享专家（BF16）+ 8 个路由专家（Q4_K/Q6_K），**按专家 ID 升序**上传/计算/累加
   （R3-02：上传序 == 计算序 == 累加序，单 stream 无 atomics）
4. 累加：out = shared + Σ w_e × expert_e（vec_mul + vec_add 顺序累加）

### 2.4 跨层预取（R3-03）
层 L 计算期间，层 L+1 的专家权重已进入 staging（时间戳交错）。
由于专家集合依赖路由结果（top-8 在层 L 计算后才确定），预取必须**提前一层**：
用上一层的路由结果或「预测的热门专家集合」预取候选集 → 采用后者：按历史命中率
对每层维护 top-N 热门专家集合（预取池），层 L 计算时预取层 L+1 的池内专家。

## 3. 断言表

### L0 全局硬约束（沿用 L14）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-01 | 生产路径无驱动/初始化失败时非零码退出并打印原因，禁止回退 CPU | cmd | 用户拍板 |
| L0-02 | 生产路径零 CPU 等价算子 | read | 用户拍板 |
| L0-03 | 数值不回归：新引擎与既有实现逐 token id 相同 | cmd | 既有 hy-mt3 口径 |
| L0-04 | 分层驻留：峰值显存 ≤ 空闲 − 512 MiB | cmd | 用户拍板 |
| L0-05 | 每断言完成即提交；证据落 docs/evidence/ 带日期 | read | 既有纪律 |
| L0-06 | 门禁全绿：check --deny-warn / test / build / verify_all | cmd | 既有纪律 |

### L1 子项与判据
| # | 子项 | 断言 | 判据 |
|---|---|---|---|
| P2-1 | 资产对账 | 拓扑/字节/流量与本蓝图 §1 一致 | 证据日志 |
| P2-2 | 权重平面 | Tier 0 占用 = 2.13 GiB ±1%；Tier 1 LRU 命中 ≥90%；Tier 2 ≤12 GB | 埋点 |
| P2-3 | staging + 槽位环 | 单次设备分配 ≤256 MiB；K×slot ≤256 MiB | 埋点 |
| P2-4 | 设备端 MoE | 单层专家 FFN 设备结果 vs host 权威反量化 ≤1e-5；路由 top-8 一致 | 对拍 |
| P2-5 | 有序调度 | 上传序 == 计算序 == 累加序（事件日志单调） | 埋点 |
| P2-6 | 跨层预取 | 层 L 计算期间层 L+1 权重已进 staging（时间戳交错） | 埋点 |
| P2-7 | 传输与吞吐 | 稳态 H2D ≥22 GB/s；显存侧 ≥125 GB/s | 埋点 |
| P2-8 | 端到端 | 稳态 TPOT ≤120 ms；磁盘读 ≤0.2 GB/token；token id 与既有实现一致 | 3 轮中位 |

## 4. 步骤
- [ ] 步骤 1（P2-1）：对账 —— 完成（本蓝图 §1 即结果）
      Pass：证据落 docs/evidence/p2-1-reconcile-2026-12-15.log
- [ ] 步骤 2（P2-2）：权重平面（Tier 0 常驻 + Tier 1 显存 LRU + Tier 2 RAM LRU）
      Pass：Tier 0 = 2.13 GiB；LRU 命中 ≥90% 的埋点输出
- [ ] 步骤 3（P2-3）：pinned staging + 槽位环
      Pass：单次设备分配 ≤256 MiB；H2D 有效带宽 ≥22 GB/s（预热后 3 轮中位）
- [ ] 步骤 4（P2-4）：设备端 MoE 层（路由 GEMV → top-8 → 专家 FFN → 加权累加）
      Pass：单层对拍 ≤1e-5；路由 top-8 与 host 一致
- [ ] 步骤 5（P2-5 + P2-6）：有序调度 + 跨层预取
      Pass：事件序单调；预取时间戳交错
- [ ] 步骤 6（P2-7 + P2-8）：吞吐与端到端验收
      Pass：TPOT ≤120 ms；磁盘读 ≤0.2 GB/token；token id 逐个一致
- [ ] 步骤 7（恒有）Verify：check → test → build → verify_all → 提交 → 双仓推送
      Pass：提交存在且推送成功（失败保留本地）

## 5. 风险与缓解
- **显存吃紧**：Tier 0 2.13 GiB + Tier 1 5 GB + slot 256 MiB + 预留 512 MiB ≈ 7.9 GB，
  逼近 8 GB 上限 → Tier 1 预算按「空闲 − 512 MiB − slot − KV」动态计算，不写死。
- **专家命中率**：预取池命中率若 <90% → PCIe 流量上升 → 先降 top_k 预取池大小，
  再评估「同 token 内去重」（R3-02 要求升序去重，同一 token 命中同一专家只传一次）。
- **专家去重**：同一层 top-8 可能跨层重复命中 → 跨层去重可显著降低流量（R3-01 的
  「Tier 0/1 未命中部分」口径）→ 在 P2-5 实现。
- **BF16 共享专家**：已有 BF16 GEMV 核（P1 阶段验证过）→ 直接复用。
- **路由读回**：每层读回 128 个 F32（512 B）→ 与「每 token 4 字节」不冲突（这是 P2
  的新口径，P1 的 4 字节约束是 0.8B 路径的）。

## 6. Open Questions（不阻塞，交付时上报）
- 「GPU 算完写盘」在 P2 的落点：按 L14 §2.8 决策 3，decode 不落盘；30B 的 KV cache
  落盘属 P3 长上下文能力 → P2 不做。
