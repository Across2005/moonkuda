# L17 — P1-8 prefill 批量化（一次权重 pass 算 N token）蓝图

## 0. 目标与不做什么

目标：prefill 阶段把 N 个 prompt token 一次算完（一次权重 pass 算 N token），
注意力层的投影改为批量 GEMV，GPU 利用率随 N 上升；decode 路径完全不变
（仍是逐 token），「GPU 算完写盘」的落点保持在本阶段（prefill 的结果落盘），
decode 不落盘（L14 §2.8 决策 3）。

不做：温度/top-p 采样（留 P1-9/P3 决策）；recurrent 层的批量化（数学上不可能：
SSM 状态按 token 递归，token t 的输入依赖 t-1 的输出，必须串行）；
KV cache 落盘（属 P3 的长上下文能力）；P2 的 30B 供给链。

## 1. 已核实事实

- 混合架构：24 层 = 6 全注意力 + 18 recurrent（ArchSpec，P1-1 验证）。
  批量化的收益只来自 6 个注意力层；18 个 recurrent 层仍逐 token（每 token 一次
  conv/l2norm/delta 递推 + 其自身投影 GEMV 也只能逐 token，因为输入是上一 token 的输出）。
- 现有融合 Q8_0 GEMV 核（PTX_GEMV_Q8_0）：p_A / p_x / p_y / p_k，grid.x = m，
  block = 32，y[m] = sum_k dequant(A[m,k]) * x[k]；A 为 ggml 布局 [K, M]（K 最快）。
- launch 接口 moonku_cu_launch 支持 gx/gy/gz 三维 grid ✓。
- 注意力层的设备路径（P1-4）：q/k/v 投影 → 交错 q/gate 拆分 → 逐头 RMS-norm →
  rope → KV 写入 → 逐头 scores/softmax/加权和 → sigmoid 门控 → 输出投影 → 残差。
- prefill 现状：逐 token，5.3 ms/token（与 decode 同量级，因为每 token 都是
  m=1 的小 GEMV，GPU 处于低利用率）。

## 2. 设计

### 2.1 批量 GEMV 核（新增）
新增 PTX_GEMV_Q8_0_BATCH：p_A / p_X / p_Y / p_k / p_n
  Y[n][m] = sum_k dequant(A[m,k]) * X[n][k]，X 按 [n][k] 行主序、Y 按 [n][m] 行主序。
grid = (m, n)：grid.x 是输出行、grid.y 是 token；block = 32（沿 k 维 stride 32）。
同一输出行的 n 个 block 读同一段权重 → 由 L2 复用（0.8B 的 FFN 行 3.5 KB、
attn 投影行 1.1–4.4 KB，命中率极高）→ 权重从显存读一次、算 n 次。

### 2.2 注意力层的多 token 路径
- 投影：批量 GEMV（attn_q / attn_k / attn_v 三个，各 m=2*q_dim 或 kv_dim），
  输出 [n][out] 行主序。
- 逐头 RMS-norm 与 rope：按 token 逐行调用现有核（rmsnorm_rows 一次一行、
  rope_heads 按 head 逐 token）→ 需要新参数或循环调用；保持语义不变。
- KV 写入：现有 kv_write 核按 pos 写单个 token → 多 token 时对每个 token 调用一次
  （或扩为写 n 个 token 的核；先循环调用，保持实现简单）。
- scores/softmax/加权：对每个 token t、每个头 h 用现有 gemv_f32 + softmax_rows +
  gemv_f32 逐头逐 token 计算（因果掩码：只算 0..t）→ 复用已验证核 ✓。
- 门控与输出投影：sigmoid + 批量 GEMV（attn_output）+ 残差（vec_add 逐行或批量）。
  → 逐 token 循环调用现有核的部分保持不变，只替换 GEMV 为批量版。

### 2.3 编排
- 新增 attn_forward_dev_batch(… seq, …)：一次处理 seq 个 token，产出 seq 个输出
  hidden（写入 [seq][dim] 行主序缓冲）。
- 层循环新增 prefill 模式：对每个注意力层调用 batch 路径；对每个 recurrent 层仍
  逐 token 调用 ssm_step_dev（其输入是上一个 token 的输出）。
  → 混合编排：注意 recurrent 层的输出要按 token 顺序喂给下一层，而注意力层的
  batch 输入需要该层的输入 hidden 序列 → 实现上按「层」推进：
  层内先算注意力层的 batch（用该层输入序列），再逐 token 跑 SSM 层。
  由于 qwen35 的层序是交错的（full_attention_interval 决定哪些层是注意力层），
  逐 token 推进时每层只处理自己的那一个 token → 「batch 收益」只在能并行的
  同一层内成立 → 实际收益 = 6 个注意力层的 GEMV 批量化。
  → 若层序完全交错（每层一 attn 一 ssm），则 batch 无法跨层合并 → 收益仅来自
    单层内 N 个 token 的 GEMV 批量化 ✓ 仍是「一次权重 pass 算 N token」✓

### 2.4 写盘
prefill 阶段结束后把生成的 hidden 序列（以及需要的中间量）写盘一次；
decode 路径不落盘（L14 决策 3）。落盘格式与位置：与 P3 服务面对齐，本步只提供
函数接口与一次写盘调用（写到引擎约定的缓存文件），具体格式在 P3 定稿。

## 3. 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-1 | 四门禁全绿，测试数 ≥112 | check/test/build/verify_all 输出 | cmd |
| L0-2 | decode 路径数值不变（逐 token 与批量 prefill 产出同一个下一 token） | 测试断言 | cmd |
| L0-3 | 批量路径只使用已验证的构造（新增核限 grid.y，无共享内存、无缓存 u64 基址） | 代码审查 | read |
| L0-4 | prefill 批量化不改变 recurrent 层的递归语义（逐 token） | 代码审查 + 测试 | read |

### L1 对象规格
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L1-1 | 批量 GEMV：Y[n][m] 与 host oracle 逐元素一致（maxrel ≤1e-5，n=4、m=64、k=1024） | 测试断言 | cmd |
| L1-2 | 批量注意力层：seq=4 的输出与逐 token 路径逐元素一致（maxrel ≤1e-5） | 测试断言 | cmd |
| L1-3 | 批量 prefill 后取最后一个 token 的 hidden 与逐 token prefill 一致 | 测试断言 | cmd |
| L1-4 | prefill 吞吐：seq=4 的 prefill 时间 ≤ 逐 token prefill 时间（打印实测值） | 测试输出 | cmd |
| L1-5 | 测试总数 ≥112 | moon test 尾行 | cmd |

## 4. 步骤
- [ ] 步骤 1：新增批量 GEMV 核（PTX_GEMV_Q8_0_BATCH）+ 发射器
      Pass：L1-1 通过
- [ ] 步骤 2：注意力层多 token 路径（批量投影 + 逐 token 复用现有核）
      Pass：L1-2 通过
- [ ] 步骤 3：prefill 编排（层循环的批量/串行混合）与写盘接口
      Pass：L1-3、L1-4 通过
- [ ] 步骤 4：证据 docs/evidence/p1-8-prefill-batch-2026-12-14.log
      Pass：含四门禁输出与对拍数据
- [ ] 步骤 5（恒有）Verify：check → test → build → verify_all → 提交 → 双仓推送
      Pass：提交存在且推送成功（失败保留本地）

## 5. 风险与缓解
- 批量 GEMV 的 L2 复用效果依赖 seq 大小；seq=4 的收益有限，收益曲线在证据里记录。
- 注意力层批量后，逐 token 的 KV 写入顺序必须与 token 序一致（否则 KV 缓存错位）。
- recurrent 层无法批量 → 整体 prefill 加速上限约为注意力层占比（6/24 层）。

## 6. Open Questions
- prefill 写盘的文件格式与保留策略留 P3 与服务面对齐；本步只保证接口存在且被调用。
