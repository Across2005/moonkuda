# L40 — 下一步开发规划与移动硬盘存储评估（2026-12-17）

> 基线：HEAD `9c68076`（L39 已推送 `origin` / `gitlink`）
> 现状：qwen4exp `q4full` token 1 968–1390 ms、token 2 985 ms（top10 与 host 基线一致，RMS 相对差 ≤3e-7）；hy-mt3 纯 GPU decode 2.91 tok/s（344 ms/token）；`moon test --target native` 147/147，`selfcheck` qwen4exp / hy-mt3 C1–C5 PASS。
> 目标：先固定测量口径，回答原 F: 移动硬盘是否提速，再按 ROI 排下一阶段开发。

## 0. 当前瓶颈画像（qwen4exp token 1，delta on，968 ms 那次）

- `Q4 PHASES: embed=0 ple=20 hc=194 attn=37 ssm=153 moe=490 lm=77`（单位 ms）。
- `Q4 PROFILE: calls=1515 fused=1475 bytes=13234077696 ms_fused=449 ms_raw=11 ms_dequant=23 ms_copy=59 ms_launch=15 ms_read=9 ms_sync=352 ms_unpack=16 pref_hits=513 pref_misses=2 exp_hits=960 exp_misses=0 ms_wait=0`。
- 结论：
  1. GPU 单算子已不是最大项，`ssm` 已从 1073 ms 压到 127–153 ms；
  2. 最大项是 MoE（≈490 ms，40 层 × 8 专家 × gate/up/down 共 960 次 GEMV）与 HC（≈194 ms，240 次 GEMV + host 混合）；
  3. 1515 次独立 GEMV / stream sync 带来 `ms_sync≈352 ms`，且每次仍从 pinned 槽/主机向设备 H2D 权重；
  4. 预取已把 I/O 等待压到 0–8 ms（warm token2 为 2 ms；冷 token2 曾 702 ms），当前主要矛盾不在 NVMe。

## 1. 原 F: 移动硬盘重新接入会更快吗？

### 1.1 已知实测（L28 / L33 / L34）

| 项目 | F: 外置移动硬盘（EAGET PHDD，USB，非 NVMe） | E: 内部 NVMe |
|---|---:|---:|
| 顺序读 | 77–88 MB/s | 1 线程切片 ≈700 MB/s；8–16 线程 256 KiB–1 MiB ≈2.4–3.0 GB/s |
| 顺序写 | 54–81 MB/s | — |
| 随机 4K | 最高约 261 IOPS（8.4–8.5 ms/页）；读 33.6 MB/s、写 18–21 MB/s | — |
| BlockStore 1 MiB 顺序 | 读约 77 MB/s、写约 54 MB/s | — |

E: 多线程切片吞吐约为 F: 的 **30–37 倍**；F: 单通道上限只有 E: 实测吞吐的约 3%。

### 1.2 对两个 MoE 的影响

- **qwen4exp**：当前 `ms_wait=0–8 ms`，预取已隐藏 E: 读取；把 token 无关权重（≈1.7 GB raw）或专家切片放到 F: 会重新暴露慢 I/O，不会降低主机编排与 `ms_sync`（≈352 ms），因此不会提速。
- **hy-mt3**：纯 GPU decode 2.91 tok/s 的瓶颈是每 token 1.064 GB 专家流量与 E: 读链。若热权重放 F:，`1.064 GB ÷ 88 MB/s ≈ 12.1 s/token`（约 0.083 tok/s），比现状慢约 35 倍。
- **并行条带化也不划算**：即使把部分权重放 E:、部分放 F: 并完美并行，聚合理论上限约 2.4–3.0 + 0.088 GB/s，仅约 +3%，实际还会被 HDD 寻道、4K 261 IOPS 与两处文件元数据小读拖累，可能是负收益。
- **F: 的合理定位**：容量层——冷 KV / 会话前缀快照 / 暂停恢复 / 模型归档与备份；使用 1 MiB 合并块顺序读写（BlockStore v2 已有路径）。decode 热路径绝不按需读 F:。

**结论**：重新挂上原 F: 移动硬盘**不会让当前 decode 更快**；只在需要更多冷存储容量（例如大量冷 KV 快照、归档非活跃模型）时有价值。若未来实现稀疏注意力/离线预填充，可把 F: 上的冷页预先搬到 E:/RAM，但仍需实测后才启用。

## 2. 下一步开发规划（按 ROI 排序）

### P0 — 固定基线与测量（前置）

- 建立 release 构建基线与 debug 对照；每次改动固定跑 `q4full token 1/2`、`selfcheck`、147 测试与 hy-mt3 基准；记录 PHASES/PROFILE 与 top10/RMS。
- 增加按角色聚合的调用计数（HC/SSM/attention/MoE/shared/LM）与 host 段细分计时；判据：能够解释 968 ms 的 >90%，改动前后可比较。
- 回退开关保持：`MOONKUDA_Q4_PREFETCH=0`（关闭预取）、`MOONKUDA_Q4_DELTA_GPU=0`（关闭 GPU delta）。

### P1 — MoE 批处理与同步压缩（最大项 moe≈490 ms）

- gate/up 使用同一个 x：只上传一次 x，两个 kernel 在同一 stream 连续发射、一次 sync 后一起回传；视收益把 SwiGLU 放 device kernel，使 down 的输入留在 device，不再 host 计算后重新 H2D。
- 每层 top-8 的 24 个专家切片已批量 post；继续合并 H2D/launch 并用 event 汇合；shared expert 的 gate/up/down 合并启动或 device 激活。
- 可选：router softmax/top-8/权重归一放 device 小 kernel，减少 D2H 与 host 工作。
- 判据：GEMV/stream 调用数从 1515 降到 <400；`moe` 490→<200 ms；token 1 目标 <0.7 s；top10 一致、RMS 容差内、selfcheck/147 测试保持。

### P2 — VRAM Tier0 常驻 + 专家 LRU（消除重复 H2D 与冷 token）

- 本机空闲显存约 4.4–4.6 GB；qwen4 token 无关 raw≈1.7 GB 可常驻 VRAM（同时消除 `pref_misses=2` 的 PLE 两个大切片）。分配 device raw buffer，让融合 GEMV 直接读 device 原始权重指针，旁路 pinned staging/H2D。
- 按 `mem_get_info` 动态预算：Tier0 常驻后，剩余显存做专家 raw LRU（跨 token 热点命中）；未命中才从 E: 预取。hy-mt3 复用 plane_dev/Tier0 思路。
- 判据：token1 权重 H2D 字节显著下降；token2 冷 `ms_wait` 下降且显存不越界；`q4_forward_free`/`q4_state_free` 无泄漏。

### P3 — SSM / HC / LM 其余 host 段下沉

- **SSM（153 ms）**：conv1d+SiLU、q/k l2norm、gated norm 上 GPU，或与 delta kernel 合并成层内连续序列，减少 host 中间数组与 H2D；目标 <50 ms。
- **HC（194 ms）**：`down_inject` 的 rows 0..lr 与 lr..lr+hc 合并为一次 GEMV（省 80 次调用）；grouped_norm/mix/sigmoid 上 device 或融合进 GEMV；目标 <80 ms。
- **LM（77 ms）**：device 侧 top-k/argmax，只回传 10 个 id/值；21 个 chunk 合并或异步；目标 <30 ms。
- 判据：总体目标 token1 ≤0.5 s（L39 目标），拉伸 0.25 s；每个算子先用 host oracle 对拍。

### P4 — T5 功能面与服务化

- QSA `pos>=4` indexer / pooled-key / top-k；E: 冷 KV 4 KiB 块层；prefill 批处理与 session/prefix cache；qwen4exp 接入 HTTP 服务路径。
- CUDA Graph 在 P1/P3 减少动态主机编排后再评估；设备侧 PagedAttention/抢占换出延后。

### P5 — hy-mt3（与 qwen4 并行可做的 I/O 优化）

- 把 L39 T1 多线程异步 slice reader 泛化到 hy-mt3 权重 plane（当前 2.91 tok/s；本机 warm-disk 硬顶约 4.7 tok/s）；提高 E: 读链深度/合并读、扩大 host cache；目标 3→4+ tok/s（受本机物理上限约束，不承诺 20–40）。
- 存储扩展决策按 §1：F: 只做冷容量层，继续不参与热路径。

## 3. 执行进展（2026-12-17，本工作树已实现 P1/P2 的 MoE/HC 批处理与 Tier0）

- [x] **P1 MoE/HC 批处理**：`q4_moe_experts_batch`（gate/up 共享一次 x 上传 + 16 核单 sync；down 按 max_y/dim=6 分 6+2 两批）、`q4_gpu_pair_rows`（shared gate/up 双核单 sync，Tier0/pref 两路）、`q4_hc_mix_layer` 合并 down_inject rows 0..lr+hc（row 切片 513→433，少 80 次调用）；`syncs` 计数器与 `MOONKUDA_Q4_BATCH=0` 开关落地。A/B（batch off/on，token1）：828/829 → **750/750 ms**，`moe` 388/389 → **304/306 ms**，syncs 1465 → **585**，top10/RMS 完全一致。
- [x] **P2 Tier0 VRAM 常驻**：`q4_tier0_attach` 在 build 时把 435 个 fused 2-D 切片（含 PLE key/value）按 256B 对齐上传到 1 个连续 device 缓冲（`tier0_mb=1384`），`q4_gpu_fused_devptr` 让融合 GEMV 直接读 device raw 指针；Tier0 就绪时跳过 row 预取（`pref_hits=0/0`、`t0_hits=435`、`exp_hits=960/0`）；`MOONKUDA_Q4_TIER0=0` 可回退 L39 预取路径。A/B（Tier0 off/on，token1）：1141 → **563 ms**，`ms_fused` 335→162，`ms_sync` 152→59；token1 **563–594 ms**、token2 **625 ms**。
- 正确性与门禁：147/147 测试、`selfcheck qwen4-exp.gidx` C1–C5、`selfcheck hy-mt3.gidx` C1–C5 全 PASS；`token1 rms=1.8035545 top10=[1,220,13,63,332,487,83,294,2,510]`、`token2 rms=1.8552363 top10=[12,198,6,2,11668,504,19,24,41982,46701]` 与 host 基线一致。证据：`docs/evidence/l40-p1-p2-2026-12-17.log`。
- [x] **P2b/P3 小算子与 router Tier0**：`q4_t0_add_f32` 把 40 层 F32 router 纳入 Tier0（`tier0_mb` 1464、`t0_hits=475`、`ms_dequant 44→0 ms`）；`ptx_q4_small.mbt` 新增 `q4_hc_mix`/`q4_ssm_conv`/`q4_ssm_gnorm`（`MOONKUDA_Q4_AUX=0` 回退）。同机 A/B（AUX off/on，token1）：407→**297 ms**，hc 78→60、ssm 94→62，`ms_fused` 179→136；token1 稳定 **297–359 ms**、token2 **468 ms**（冷专家 `ms_wait` 波动时 token1 可到 484–703 ms）；top10 一致，RMS 相对差 ≤2e-7。`q4_forward_build` 的 GPU/Tier0 改为惰性初始化（`q4_forward_ensure_gpu`），修复 `moon test` 并行跑测试时 src Tier0 与 engine 6.4 GB 显存叠加的崩溃，147/147 与双模型 selfcheck 全过。证据：`docs/evidence/l40-p3-2026-12-17.log`。
- [ ] 剩余项：MoE device SwiGLU/累加与专家预取波动；HC `grouped_norm`、SSM l2norm/copy、LM top-k 设备化；P2 余量（热点专家 LRU、Tier0 并行加载）；P4 QSA pos>=4/服务接线；P5 hy-mt3 读链优化。

## 4. 风险与回退

- 所有新优化均以环境变量/配置开关保留回退；不改变既有 dense/SSM/qwen35/hy-mt3 数值路径。
- 每阶段验收：`moon check --target native --deny-warn`、`moon test --target native` 147/147、`selfcheck qwen4-exp.gidx` 与 `hy-mt3.gidx` C1–C5、`q4full` top10 与 RMS 容差。
- 不把 F: 移动硬盘加回热路径；若 E: 容量紧张，仅迁移冷快照/归档数据到 F:。
