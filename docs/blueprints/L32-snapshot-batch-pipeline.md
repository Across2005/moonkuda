# L32 — 冷 KV 快照批量异步流水线（baseline → 优化闭环）

> 日期：2026-12-17
> 上游：L29（Windows 4KiB 块层 + VRAM 热池）、L30（快照协议 + qwen35 0.8B 续跑）、
> L31（hy_v3 续跑）
> 方法：`moonbit-engine-dev` skill 闭环 C（定预算 → 测基线 → 定位热点 → 一次一个变量 →
> 验效果 + 数值回归）。

## 0. Problem Statement

L30/L31 的功能已正确，但快照保存/恢复吞吐偏低：
- 基线（已入证据）qwen35 0.8B：20,852,736 B，`save_ms=500` / `restore_ms=422`
  （有效约 40–50 MB/s）；
- hy-mt3：1,593,344 B，`save_ms=47` / `restore_ms=31`。

热点在 `kv_snapshot.mbt` 的 `snap_save_payload` / `snap_restore_payload`：
每个 4 KiB 块都走完整 `claim → D2H/read → submit → wait → release`，任一时刻只有
**1 个块在飞**；块层已有的槽池（4 槽）与 2 个 worker 没有被并发利用。每块一次
设备同步/H2D 同步，块间延迟无法被 I/O 掩盖。

## 1. 预算与目标

- 目标指标：qwen0.8B 20.85 MB 快照 `save_ms` 与 `restore_ms` 都 ≤ 250 ms
  （相对基线约 2× 提速，有效 ≥ 83 MB/s），且 hy H3 不退化。
- 精度/正确性：S1/S2/H3 全部 byte-exact / token 逐位一致；既有 137 项全过。
- 只改一个变量：快照载荷传输改为**批量在飞**（块层 C ABI、worker 数、协议格式、
  模型前向均不改）。

## 2. 方案（Implementation Decisions）

- 常量 `SNAP_IO_BATCH = 8`；快照 BlockStore 打开槽数从 4 提升到 8（`nslots=8`，
  workers 仍为 2），每批最多 8 块同时在飞。
- 保存载荷（device → cold）：
  1. 每批依次 `claim` 槽，`D2H` 到槽指针，`submit_write`；
  2. 8 块提交完后统一 `wait` 全部，再统一 `release`；
  3. 任一块失败：仍等待/释放本批已提交槽后返回首个错误（不泄漏槽、不留悬挂 DMa）。
- 恢复载荷（cold → device）：
  1. 每批 `claim` 槽并 `submit_read` 全部块；
  2. 统一 `wait` 全部成功后，把本批所有 chunk 一次性 `pinned_h2d_async` 入队，
     最后只做一次 `stream_sync`；
  3. 统一 `release` 槽；错误路径同样清理本批。
- 段边界不跨段混批（每段内部循环）；段表/头块仍用同步便捷写。
- 不改快照文件格式 v1，旧快照仍可读。

## 3. Testing Decisions（判据）

- 既有 **S1**（合成 3 段/非整页 100 B/错指纹/删除）、**S2**（qwen0.8B 43 段续跑）、
  **H3**（hy-mt3 97 段续跑）全部 PASS，token 逐位一致；
- 证据记录前后对比表（L30/L31 基线 vs 本轮 after）：
  - S2 `save_ms / restore_ms` 均 ≤ 250 ms；
  - H3 不退化（允许测量抖动 ≤ ±30%）；
- `moon check --deny-warn` / `moon test --target native`（137/137）/ `moon build` 全绿；
- 工作区与 F: 无 `_l30*` / `_l31*` 残留。

## 4. Tracer tickets
### T1: 快照载荷批量在飞（Blocked by: None）
- [ ] `snap_save_payload` 批量 8 槽提交/统一等待释放。
- [ ] `snap_restore_payload` 批量 8 槽读 + 批量 H2D + 单次 stream sync。
- [ ] 错误路径释放本批槽；快照 store nslots=8。
### T2: 全套件 + 前后对比 + 证据（Blocked by: T1）
- [ ] 137/137、check/build 绿；记录 S2/H3 after 数字与前后对比；
      `docs/evidence/l32-snapshot-batch-2026-12-17.log`；更新 L30/L31/L32 状态。

## 5. Out of Scope
- 不改块层 C ABI/worker 数、不改协议格式、不做压缩/增量、不做 paged KV/注意力改造。
- 不优化 F: 上的随机 4K 写阈值（另立片按实测 261 IOPS 容量层定位处理）。

## 6. 回滚
- 仅改 `kv_snapshot.mbt` 两个私有载荷函数与 store nslots；回滚恢复单块循环即可，
  不影响协议与既有测试。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l32-snapshot-batch-2026-12-17.log）
- [x] T1 批量在飞落地：`SNAP_IO_BATCH=16`（先试 8，再单变量试 16），
      保存/恢复载荷均批量提交/等待/释放，错误路径排空本批槽；store nslots=16。
- [x] T2 全套件 137/137 PASS（check --deny-warn exit 0、build exit 0）；前后对比：
      | 指标 | L30/L31 基线 | batch=8 | batch=16（最终） | 提速 |
      | S2 save_ms | 500 | 297 | 281 | 1.78× |
      | S2 restore_ms | 422 | 219 | 188 | 2.24× |
      | H3 save_ms | 47 | 31 | 32 | 1.47× |
      | H3 restore_ms | 31 | 31 | 16 | 1.94× |
      - restore_ms 达标（≤250）；save_ms=281 未达 250（差 31ms），batch 8→16 边际仅
        16ms，按 skill 闭环 C 停止调参、如实记录，不继续堆参数。
      - S1/S2/H3 数值/逐位断言全部保持，既有锚不变。
- 观察：一次全套件在 P1-9b 偶发 0xc0000005（未执行到 kv_snapshot 测试），随后两次
  均 137/137；按既有 L27-S0 记录为大型 GPU 测试偶发问题，独立排查、不混入本片结论。
