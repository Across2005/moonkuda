# L20 — P2-7 hy-mt3 设备 LM head + 贪心生成回路（蓝图）

> 前提修正（用户 2026-12-15 拍板）：46-85 s/token 属 CPU 标量参考路径
> （hy_v3.mbt 无 GPU 算子），不是 hy-mt3 的 GPU 能力。GPU 目标吞吐 20-40 tok/s。
> 本切片把 P2-5 的设备前向接通到「生成 token」，为 P2-8 吞吐实测铺路。

## 0. 目标与不做什么
目标：
- 设备 LM head：output_norm（rms）→ output.weight BF16 GEMV（m=vocab=120832,
  k=2048，全部 logits 留在设备）→ 三级归约 argmax（复用 P1-6 核，tie 取最小
  下标，与 host hv_lm_head 一致）→ 只回传 4 字节 token id。
- 贪心生成回路 hy_generate_dev：prompt 逐 token prefill（pos 递增、共享 KV、
  kv_cap=8 内）→ decode 回灌。每步 = embed_row + 48 层 + output_norm。
- host 锚：与测试内 host 端口（hy_host_layer_any 链 + output_norm +
  FFI moonku_gguf_lm_head top-1）逐 token 一致。
不做：吞吐优化与预算调参（P2-8）；跨层预取（P2-6）；批量 prefill（沿用单流）。

## 1. 已核实事实
- host：fin = rmsnorm(h_last, output_norm)（hy_v3.mbt hyv3_forward），LM head
  用 untied output.weight BF16；top-1 = argmax（严格大于才换，tie 留小下标）。
- output.weight 472 MiB 已随 P2-5 上传 Tier0；**output_norm.weight 未上传**（需补）。
- lmhead_argmax_dev 的三级归约核 vocab 通用、tie 语义已验证（P1-6 平局取最小）。
- HyForward.hA/hB 为局部 ping-pong；多步生成需把 cur/other 移入结构体（mut 字段）。
- rope 表已按 kv_cap=8 位置上传；测试用 prompt 2 + new 2 ≤ 8。

## 2. 断言表
### L0
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-1 | 四门禁全绿，测试数 ≥123（+G） | 命令输出 | cmd |
| L0-2 | 生成 token dev==host 逐位一致 | 测试断言 | cmd |
| L0-3 | 设备路径不新增 host 等价算子（LM head 全设备，只回传 4B） | 代码审查 | read |
| L0-4 | 证据+提交+推送 | git log + 证据文件 | read |

### L1 对象 F：设备 LM head
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| F-1 | 单步：hidden=fin(E锚) 时 dev top-1 == host FFI top-1 | 测试断言 | cmd |
| F-2 | logits 不跨 host（仅 4B id 回传） | 代码审查 | read |
| F-3 | tie 语义 == host（最小下标） | 复用已验证核 + 审查 | read |

### L1 对象 G：生成回路
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| G-1 | prompt=[9419,2000] 贪心 2 token，dev == host 端口锚逐位一致 | 测试断言 | cmd |
| G-2 | pos 递增 KV 不串位（第 2 token attend 第 1 个） | 同 G-1 host 含跨位注意力 | cmd |
| G-3 | 8 位置上限内工作（kv_cap=8） | 代码审查 + 断言 pos<kv_cap | read |

## 3. 步骤（每步 Pass）
- [x] 步骤 1：HyForward 增 output_norm/hl scratch/argmax 核 + mut cur/other；
      重构 hy_forward_dev 为 step 版（保持 E 测试通过）。Pass：check exit0 + E 仍过
- [x] 步骤 2：hy_generate_dev + host 端口锚函数（测试文件内）。Pass：编译
- [x] 步骤 3：G 通过（dev=120029,120030==host；全套件 123/123）。测试 G（prompt 2 + new 2，dev vs host）。Pass：G-1/G-2
- [ ] 步骤 4：四门禁 + 证据 docs/evidence/p2-7-lmhead-gen-2026-12-15.log + 提交推送。
      Pass：122→≥123 全过；VERIFY-ALL PASS；双仓推送或失败保留本地

## 4. 风险
- fbf16 GEMV m=120832（此前最大 m=12288）：grid.x 上限远未到，先小 m 冒烟再全量。
- 三级归约 a2 单块 1024 线程处理 ceil(vocab/256)=472 ≤1024 ✓。
- host 端口锚在测试里跑 4 步 48 层（磁盘 oracle），时长与 E 同量级，可接受。
- 多步 KV ping-pong 改动触及 hy_forward_dev 行为：以 E 测试为回归锚。
