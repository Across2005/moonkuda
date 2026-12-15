蓝图 L21 — P2-7 收口 · 引擎精简 · P2-8 吞吐实测
> 落盘自会话 plan.md（2026-12-15 用户批准）。基线提交：12b6ec9（P2-7）。

# P2-7 收口 · 引擎精简 · P2-8 吞吐实测（蓝图 L21）

## Summary

**目标**：①收口 P2-7（设备 LM head + 贪心生成，全套件已 123/123，待 verify_all 结果回填后提交推送）；②按用户指令对 hy 引擎做**行为不变的精简**（删死字段、缓存每 token 重复加载的内核、合并 LRU 扫描与 read_f32 重复、抽 E/G 公共层循环）；③以固定方法实测 hy-mt3 纯 GPU decode 吞吐（用户口径 20-40 tok/s），不足则做一轮预取优化，最终给 roofline 如实报告。

**范围**：src/engine/{hy_forward,hy_layer,plane_dev,moe_dev}.mbt 及新增 perf 测试；不改 PTX 内核、不改数值路径、不动 0.8B（qwen35）路径、不动测试内 host 端口（锚的独立性优先）；qwen4-35B 不在本计划。

**关键设计决策**：精简只做「行为保持 + 全锚逐位不变可判」的机械改写；guard 样板不动（每处错误串是诊断锚）；吞吐判据以实测基线定标，不预设可过阈值；40 tok/s 若被 roofline 判不可达，如实报告交用户裁决，不硬凑。

**Plan Mode 工具约束**：本计划制定期间只读（含后台任务结果读取）；实现阶段遵守仓库纪律：构建前 `moonkuda-ctl.sh stop`、全套件为门禁口径（`-f` 单跑重型 GPU 测试会崩，已证与代码无关）、证据落 `docs/evidence/`、每片一提交、双仓推送（GitHub 失败保留本地）、不删只归档。

## 现状（证据锚点）

- 工作树（未提交，即 P2-7 主体）：`hy_forward.mbt` +138/-6（LM head 字段/构建、hy_lmhead_dev、hy_generate_dev、build 末 pinned_release(staging)）、`hy_layer.mbt` +8（hy_upload_tensor 幂等：已驻留直接返回，修多上下文 Tier0 重复上传/孤儿缓冲）、`hy_forward_test.mbt` 2 行（E 失败分支补 free）、新文件 `hy_gen_test.mbt`（G：dev=120029,120030 == host，逐 token 一致，4 步 device 4.1 s）、L20 蓝图、p2-7 证据（`__VA__` 占位待回填）。HEAD=b3eb58e（P2-5）。
- 门禁：check exit 0；test 123/122→123 全过（E rel_l2 3.71e-6 逐位不变）；build exit 0；verify_all 后台运行中（bg_ec088802，stage1 已过）。
- 已排除：P2-7 改动无罪（stash 回 b3eb58e 后 `-f` 单跑 E 同样 0xc0000005；全套模式干净代码 122/122）。
- 环境：RTX 5060 Laptop 8 GB（H2D pinned 实测 21-26 GB/s，d2d ~150 GB/s）；**RAM 15.7 GB，free 仅 3.1 GB**（RAM 缓存扩容空间有限）；服务 OFFLINE。
- 前提修正留档：12-10 快照 46-85 s/token 属 CPU 标量参考路径（0.6 GB/s 有效带宽、GPU 利用率 ~1% 佐证），非 GPU 能力。

## 拟改架构与端到端流

不新增模块。生成流：`embed_row → [hy_attn_dev → (dense|moe_ffn_dev) → 残差2] × 48 → output_norm → fbf16 LM head(m=120832) → 三级 argmax → 4B id 回灌`。专家供给：plane Tier1=VRAM 槽位环 256 MiB（R3-04 上限）→ Tier2=pinned RAM 256 MiB → OS 文件缓存/磁盘。

**Roofline（实测口径入证据）**：专家流量 1.064 GB/token；链路 24 GB/s → **22.7 tok/s 物理天花板**（完美重叠、全 miss 走链路）；命中结构（VRAM 环 128 槽 + RAM 256 MB）决定有效流量。40 tok/s 需 ≤0.6 GB/token 走链路（≥45% 驻留命中）+ 完美重叠——本卡预期不可达，按实测报告。L18 旧判据 TPOT≤120 ms（8.3 tok/s）与新口径 20-40 冲突：两口径都报，主判据取用户口径。

## 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 | 来源 |
|---|---|---|---|---|
| L0-1 | 精简行为不变 | 全套件 123/123 且 E rel_l2、A/B/D maxrel、G tokens **逐位等于**提交 b3eb58e 后的复测值 | cmd | 用户「精简」指令 |
| L0-2 | 四门禁全绿（每提交） | check/test/build/verify_all 输出 | cmd | 会话纪律 |
| L0-3 | 不动 PTX/数值路径/host 端口/qwen35 路径 | git diff 文件白名单（不含 *_ptx.mbt、attn_*、ssm_*、*_test.mbt 中 host 端口函数） | read | 本计划 §范围 |
| L0-4 | 每步证据+提交+推送 | git log + docs/evidence/ | read | 会话纪律 |
| L0-5 | 吞吐数字=实测中位数，无预设凑数 | perf 测试原始 println + 3 轮方法 | cmd | skill 闭环 C |

### L1 对象 S：引擎精简
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| S-1 | HyForward.staging 死字段删除 | grep `staging: 0UL` 0 命中；struct 无该字段 | cmd |
| S-2 | embed 内核句柄 build 期一次加载 | hy_embed_dev 不再调 load_kernel（grep 0 命中）；每步生成无模块加载 | cmd |
| S-3 | E/G 层循环合一 | hy_forward_dev 与 hy_generate_dev 共用 run_layers；两处不再有重复 48 层体（read） |
| S-4 | plane_dev 三处 LRU 扫描合一 | plane_lru_victim 唯一；evict_tier1/tier2/环分支调用它（grep victim 扫描体 1 处） | cmd |
| S-5 | read_f32 双实现合一 | engine 内 `fn read_f32_dev` 仅 1 定义，moe_dev 复用 | cmd |
| S-6 | guard 样板**保留**（不精简项） | 各 launch 错误串原样存在 | read |
| S-7 | 净减行数 | 精简提交 diffstat：插入 < 删除 或 ≤3 文件净减 ≥60 行 | cmd |

### L1 对象 H：P2-8 吞吐实测
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| H-1 | 确定性 | 同一 prompt 两轮 generate token 序列逐位一致，且与 G 锚前缀一致 | cmd |
| H-2 | 基线数字 | `P2-8 PERF: per_step_ms=[...] median=... tok_per_s=...`（8 位置：prefill 2 + decode 6，中位取稳态段） | cmd |
| H-3 | 流量口径 | 同轮打印 plane_stats 差分（misses×slice_bytes≈磁盘/链路字节） | cmd |
| H-4 | 优化轮判据（条件步） | 若基线中位 tok_per_s <20：预取改动后中位改善 ≥30% 且锚不变；无改善即回退上报 | cmd |
| H-5 | 报告诚实性 | 证据含 roofline 表（22.7 上界、命中结构、40 不可达判定）与两口径（新 20-40 / L18 旧 120 ms） | read |

## 步骤（每步一句 + Pass）

- [x] **步骤 0**（完成：提交 12b6ec9，双仓推送 b3eb58e..12b6ec9，VERIFY-ALL PASS 已入 p2-7 证据）：读 bg_ec088802（verify_all）→ 若 PASS：回填 p2-7 证据 `__VA__`；白名单提交（hy_forward.mbt, hy_layer.mbt, hy_forward_test.mbt, hy_gen_test.mbt, L20, 证据）→ 推送双仓。
      Pass：提交存在，test 123/123，VERIFY-ALL: PASS 已入证据
- [x] **步骤 1**：把本 plan.md 落为 `docs/blueprints/L21-slim-throughput.md`（实施首个提交附带）。
      Pass：蓝图文件存在且与 plan.md 内容一致
- [x] **步骤 2（精简 C1 提交）**：S-1 死字段 + S-3 run_layers 抽取（hy_forward.mbt）+ S-5 read_f32 合一（moe_dev.mbt→复用 engine 版）。
      Pass：check exit0；全套件 123/123 且 L0-1 锚逐位一致；净减行数达标
- [x] **步骤 3（精简 C2 提交）**：S-4 plane_lru_victim（plane_dev.mbt）+ S-2 embed 句柄缓存（hy_layer.mbt 签名 + hy_forward.mbt 字段 + D-1 测试跟改）。
      Pass：同上，plane 相关测试（P2-2/P2-3b/P2-4）行为不变
- [x] **步骤 4（H 基线提交）**：新建 `hy_perf_test.mbt`（H-1..H-3，kv_cap=8：prompt 2 + decode 6，逐 ms 打印）。
      Pass：P2-8 PERF 行入全套件输出；tokens==G 锚前缀
- [x] **步骤 5（条件步，实测改道）**：以两个单变量实验替代盲目预取——5a 热池(1.9GB VRAM, +31% 吞吐, hits1=7101, 附修两处真实泄漏); 5b Tier2 扩容(无效, 已回退)。ATTR 归因 head_ms=0, H2D 已与主机读重叠, 预取收益封顶 <30% 且破不了 warm 顶 4.7 → 按"收益边际低于阈值即停"止步(闭环 C.6)。
      Pass：锚逐位不变 + 中位改善 ≥30%，或如实回退并记录无效结论
- [x] **步骤 6（恒有）Verify**：四门禁 + 证据 `docs/evidence/p2-8-throughput-2026-12-15.log`（含 roofline 表、两口径对照、3 轮中位）+ 提交推送。
      Pass：证据文件含全部原始 println；推送成功或失败保留本地；工作树只剩归档/状态目录

## 状态/所有权/并发/失败语义

- HyForward 每测试自 build 自 free；失败分支已补 free（P2-7）。并发口径：moon 测试在同 exe 内顺序跑，重型上下文串行共存，staging build 末已释放 → VRAM 峰值 ≈ 单上下文 2.6 GiB + 环/RAM。精简不改所有权语义（plane_free_tier0 仍唯一释放点）。
- 失败恢复：任一精简步骤锚变 → 回退该提交（git revert），不回跑全量。

## 测试与验收

- 全部门禁以**全套件**为口径（`-f` 单跑会崩，已记录）。每提交：check → test → （末次）build + verify_all。
- L0-1 的「逐位一致」判据：比对本轮与步骤 0 基线提交（b3eb58e 后首跑全套件的原始输出行），不用阈值。

## 未决 / 风险

| # | 事项 | 处理 |
|---|---|---|
| Q1 | 40 tok/s 疑超本卡物理界（链路顶 22.7） | 实测后随 roofline 表上报用户裁决目标带 |
| Q2 | L18 旧 TPOT≤120 ms 与新口径 20-40 冲突 | 两口径并报，主判据取用户新口径；改 L18 需用户点头 |
| Q3 | 预取需破 R3-04 环 256 MiB 上限时 | 不自破，停下上报 |
| R1 | RAM free 3.1 GB：预取 pinned 池加深可能触发分配失败 | 预取用现有环 + Tier2 预算不变；分配失败走 Err 路径上报 |
| R2 | 精简触及 hy_layer.mbt 幂等+embed 签名 → D-1/B 测试跟改 | 测试改动仅限调用点，锚逻辑不动 |
| U1 | verify_all（bg_ec088802）结果未读 | 步骤 0 第一件事 |
