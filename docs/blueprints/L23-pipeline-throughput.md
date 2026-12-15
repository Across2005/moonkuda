# L23 — 流式供给链吞吐三部曲（退出路径 / 读取线程 / 热集保热）

## 0. 目标与不做什么

目标（用户三原则落地）：把 hy-mt3 纯 GPU decode 从 2.0 tok/s 向本机物理域上限推进。
上限声明：warm 磁盘重放实测 5 GB/s × 每 token 1.06 GB = **5.0 tok/s 硬顶**；
配合热集保热压掉 miss 字节，现实目标带 3-8 tok/s 视命中率。
**本蓝图不承诺 20-40**（Q1 裁决维持，roofline 见 p2-8 证据）。

不做：不改位宽 / 量化档；不动 R3-04 环上限；不做逐头批量 gemv Phase B
（L22 softmax_z 实测降幅 <10% 才另立片评估）；不走 RAM 扩容路线
（L21 5b 已证无效：1.45 GB 池仅 +69 命中）；服务面切换（P3）不在本片。

衔接：L22（执行中：stale-probs 判别测试 / softmax_z / memset shim / plane 守卫）
是前置——softmax_z 的尾清零保证 X/Y 改动后 hidden 位级确定性可断言。

## 1. 已核实事实（全部实测，出处 docs/evidence/）

- H 基线 median 564-656 ms/token；ATTR head_ms=0 ⇒ 时间全在 48 层前向供给链。
- 每步 ~1370 misses；miss 链 = 单线程 file 读（~0.6 ms/片）→ pinned_write → H2D(async)。
  H2D 已与后续读重叠；**读是唯一不可重叠级**（有效 1.6 GB/s vs 磁盘 warm 5 GB/s vs 链路 21-26 GB/s）。
- 驱逐同步代价：pinned_release=cuMemFreeHost 隐式同步；H 实测 19643 次驱逐/14 步 ≈ 1400 次/步
  × 10-50 µs ≈ **15-70 ms/步**。
- 命中率 39%（hits1=7101/18048）；池 1.9 GB ≈ 670 条目 vs 每步请求 ~1128 条目；
  **跨步同层重放率未测**——Z 的参数必须来自实测。
- MoonBit native 无线程 ⇒ 读工作放 C stub 线程，**线程体零 CUDA 调用**（仅 fread+pinned 写），
  H2D 仍由主线程发起 ⇒ 无 CUDA context 跨线程问题。

## 2. 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 | 来源 |
|---|---|---|---|---|
| L0-1 | 全锚逐位不变 | E/G/H tokens、A/B/D maxrel、L22 T 测试、P1-7d/9c 逐位等于 L22 终局基线 | cmd | L21/L22 纪律 |
| L0-2 | 四门禁全绿（每提交）+ 全量套件口径（禁 -f 单跑） | check/test/build/verify_all | cmd | 会话纪律 |
| L0-3 | 吞吐只报实测中位（3 轮取中位），无预设阈值凑数 | P2-8 PERF 原始行 | cmd | 闭环 C |
| L0-4 | 线程化改动零 CUDA 跨线程调用 | 线程函数体审查引文 | read | 设计决策 |
| L0-5 | 每步证据+提交+推送 | git log + docs/evidence/ | read | 会话纪律 |
| L0-6 | 枢纽零带货（用户 2026-12-15 分层原则）：MoonBit 不碰 GPU 算力、热路径托管堆分配=0（只传 {key,file_off,len} 描述符）、给批令不给微令 | Y 后 grep plane_fetch_expert/moe 热循环无 FixedArray::make(≥64KB)；H 测增 hub_bytes_per_step 计数改前后对比 | read+cmd | 用户原则 |

### L1 对象 X：退出路径（及时退）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| X-1 | 驱逐改入 deferred 队列，pinned_release 统一在既有层末同步点批量执行 | plane_dev.mbt diff + 引文 | read+cmd |
| X-2 | pinned 分配-释放计数平衡断言入测试（差值=存活条目数） | 新断言通过 | cmd |
| X-3 | H median 相对 L22 终局下降 ≥15 ms，或如实记录无收益 | P2-8 PERF 对比 | cmd |
| X-4 | 全锚逐位 | L0-1 | cmd |

### L1 对象 Y：读取流水线（有序进）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| Y-1 | C 侧 2 线程读取器 + **预 pin 静态环形缓冲**（16-32 槽 × 2.5 MB，一次性 pinned_alloc，杜绝逐片 alloc/release 及其同步 stall——X 的释放路径并入此处实现），线程体无 CUDA | stub.c diff + 审查引文 | read |
| Y-2 | 层批量预取：路由确定后本层 24 片一次性入队；fetch 消费队列，队空回退同步读 | 代码审查 + Y-4 | read+cmd |
| Y-3 | H median ≤430 ms（=656×0.65；依据=读链 460/656 占比与读并行 3× 的理论乘积；不达则按闭环 C.6 止步上报，不调参硬凑） | P2-8 PERF 行 | cmd |
| Y-4 | 两轮 token 逐位一致 + L22 T hidden 位级确定 | 套件输出 | cmd |
| Y-5 | 队列满/空边界行为明确（满=阻塞生产降级同步读；空=消费方同步读）| 代码引文 + 边界测试 | read+cmd |

### L1 对象 Z：热集保热（良性循环）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| Z-1 | 先测后优：H 测试新增每层跨步重放率输出（同层同 expert 相邻步复用 %，均值+min/max） | P2-8 REPLAY 行入证据 | cmd |
| Z-2 | 每层保护集实现：protected 条目不参与 LRU 驱逐；N 取值附 Z-1 数据出处 | diff + 参数出处引文 | read |
| Z-3 | hits1 ≥ Z-1 重放率均值 -10pp（**阈值待 Z-1 实测回填；回填前此条记 UNVERIFIABLE**） | P2-8 PLANE 差分 | cmd |
| Z-4 | H median 复测 + roofline 表更新（标注距 5.0 硬顶差距） | P2-8 PERF + 证据表 | cmd |
| Z-5 | 全锚逐位 | L0-1 | cmd |
| Z-6 | 保热集只来自激活历史（用户 2026-12-15 原则：只引导被激活的专家）：保护集入池条件=该 key 曾在任一步被 top-k 选中；投机字节计数 ≤ 当步激活字节的 25% | 代码审查引文 + H 测新增 spec_bytes/act_bytes 计数行 | read+cmd |
| Z-7 | 读取队列任务源锁死在 top-k 之后：stub 队列入队调用点仅存在于 moe 层路由 readback 完成后的循环内，无整层/整表预读路径 | stub+plane diff 审查 | read |

### L1 对象 W：三原则判据入技能（skill-refiner 流程）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| W-1 | operators.md 增「流式推理三原则判定式」：①驻留字节×每token使用率；②min(各级速率)+资源占用时长；③池容量≥稳态热集则收敛，否则降流量 | 文件 diff | read |
| W-2 | 每条判据附本引擎实测数字出处，无通用格言式条目 | 引文核对 | read |

## 3. 步骤（每步一句 + Pass）

- [ ] **步骤 0（衔接）**：完成 L22 步骤 2-5（先红证据已在跑）。Pass：L22 自身判据全绿。
- [ ] **步骤 1（X）**：plane_dev.mbt deferred 释放队列 + 计数断言测试；全量套件。Pass：X-1..X-4。提交。
- [ ] **步骤 2（Z 测量）**：H 测试加 REPLAY 行跑一轮，取重放率入证据。Pass：Z-1 数据落盘。
- [ ] **步骤 3（Y）**：stub.c 读取线程+队列、plane 消费改造、层批量预取；全量套件。Pass：Y-1..Y-5。提交（Y-3 不达也实现入库、结论如实止步）。
- [ ] **步骤 4（Z 实施）**：按 Z-1 数据实现保护集并回填 Z-3 阈值；全量套件。Pass：Z-2..Z-5。提交。
- [ ] **步骤 5（W）**：三原则判定式按 skill-refiner 补 operators.md。Pass：W-1/W-2。
- [ ] **步骤 6（恒有）Verify**：build+verify_all；证据 docs/evidence/p2-9-pipeline-2026-12-15.log（X/Y/Z 前后 median 对照表 + REPLAY 数据 + roofline 更新 + 未达成项）；双仓推送。Pass：证据含全部原始输出；工作树仅剩 archive/state。

## 4. 顺序论证

- X 先于 Y：并发读放大驱逐频率，不先消同步 stall，Y 收益被 X 缺口吃掉。
- Z 测前置于 Z 施：保护集 N 无先验，Z-1 即闭环 C 的热点定位。
- Y 与 Z 正交（搬得快 vs 搬得少），终态 median ≈ max(读并行下限, 池命中下限)，故两条都要、缺一不可。

## 5. 风险
| # | 风险 | 缓解 |
|---|---|---|
| T1 | C 线程与 MoonBit 侧 pinned 缓冲归属混乱 | 队列槽全 C 侧静态持有，MoonBit 仅传偏移；Y-1/Y-5 审查判据卡死 |
| T2 | 重放率过低（专家选择近均匀）使 Z 无意义 | Z-2 自动退化小 N；数据入 roofline 供后续决策 |
| T3 | Y 收益不达 | 单变量回退提交；实测数据入证据防后人重走 |
| T4 | L22 终局基线未出，X 的对照基准暂缺 | 步骤 0 强制先行，基线=L22 终局提交输出 |

## 5.4 v3 修订（用户 MoE 供给原则：只识别并引导被激活的专家，不扒全表）
- 现状对账（实测）：核心循环本已符合——每 token fetch 376/6016 专家（6.3%），
  回传面 1 KB/层，枢纽只见描述符；Tier0 常驻清单内无任何未激活专家字节。
- 护栏新增：Z-6 保热⊆激活历史+投机≤25%字节；Z-7 队列任务源锁死 top-k 之后。
  目的：L23 的保热/预取不得异化为变相全量驻留，违背 MoE 的激活稀疏前提。

## 5.5 v2 修订（2026-12-15 用户分层原则：MoonBit=轻快枢纽，引导数据进出 GPU，不占算力）
- 审计结论：判据A现网已符合（全部计算在PTX，argmax/LM head 均设备侧，回传4B）；
  判据B违例坐实（miss 路径每步 ~3.4GB 字节流经 MoonBit 托管堆：FixedArray 分配+文件读入托管
  缓冲+pinned 再拷贝——1.6 GB/s 有效读速的一半是枢纽带货，非磁盘极限）；判据C半违例
  （~15k 微令/token，softmax_z/批预取/Graph 递减）。
- 变更：新增 L0-6；Y-1 改预 pin 静态环（X 释放路径并入 Y，X 保留 deferred 语义给非环对象）。

## 6. Open questions（回答会改蓝图）

- Z-3 阈值必须等 Z-1 实测——在此之前该条 UNVERIFIABLE，不许预填数字。
- 若要换量化档（IQ3 流量减半冲更高）：本蓝图不覆盖，需用户另立。
