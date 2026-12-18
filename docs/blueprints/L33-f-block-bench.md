# L33 — F:\ 移动硬盘块层实测矩阵与冷 KV 读取参数

> 日期：2026-12-17
> 上游：L28（F: 实测与定位：仅冷 KV/容量层）、L29（Windows 4KiB 块层）、
> L32（快照批量流水线）
> 方法：`moonbit-engine-dev` skill 闭环 C（预算/基线/热点/单变量/效果验证）+
> 实测证据（区分观察/推断/未验证）。

## 0. Problem Statement

L28 只测过 OS 级裸盘参数（`ssd-f-probe-2026-12-17.log`）：顺序约 84–88 MB/s、
随机 4K QD1 约 118 IOPS/8.5ms、QD16/32 封顶约 261 IOPS；L29 B3 只跑了 1 MiB
4KiB 块层烟雾（写 375–516ms、读 15–32ms）。需要回答：
1. **引擎自己的 Windows BlockStore 在 F: 上实际能跑多少**（不是 OS 原生 API 数字）；
2. 冷 KV 应使用多大的块/批次/worker（4 KiB 页格式受 F: 小 I/O 延迟拖累多少）；
3. 更新一份可复跑的 F: 运行速度报告给用户。

## 1. 预算与判据（先定口径）

- 只测 F: 冷 KV 相关访问模式：
  - 顺序写/顺序读：块大小 4 KiB / 64 KiB / 1 MiB（均为 4 KiB 整数倍），
    总数据量 4 MiB（1 MiB 配置 8 MiB）；批量在飞=槽数（8/16）；
  - 随机 4 KiB 读：在 4 MiB 区间内 200 次，QD1（同步块读），记录 IOPS/ms；
  - worker 数固定 2（与 L29/L32 生产口径一致，避免一次改多个变量）。
- 期望（待实测验证，不是凑数）：
  - 4 KiB 块路径应明显低于裸盘顺序 85 MB/s；64 KiB / 1 MiB 块应接近裸盘顺序上限；
  - 随机 4K 读应与裸盘 QD1 ~118 IOPS / 8.5ms 同量级；
  - 所有配置 byte-exact，测试结束删除 `F:/_moonkuda_block_bench.tmp`。
- 结论用于决定后续冷 KV 页写回是否需要**合并大块**（coalescing）或 snapshot
  复制的块大小策略；本片先测量，不改变 snapshot v1 的 4 KiB 页格式。

## 2. Testing Decisions

新增 `src/engine/block_store_bench_test.mbt`（F: 不存在时 SKIP）：
- 测试名 `L33 F: block layer throughput matrix`；
- 每种配置：open truncate → 批量写（n 块在飞）→ flush → 批量读 → 抽样/全量
  byte-exact 校验 → 打印 `L33 BLOCK BENCH: kind=...` 行；
- 随机 4K 读：200 次 `block_read_block`，校验首字节/总和，打印 IOPS 与平均 ms；
- 结束 `block_close(remove=true)`；若 F: 不可用则打印 SKIP 并 PASS；
- 断言：所有配置 diff==0；耗时/吞吐 >0；不设硬吞吐阈值（F: 实测波动如实记录）。

## 3. Tracer tickets
### T1: 块层 F: 吞吐矩阵测试（Blocked by: L29 BlockStore）
- [ ] 4 KiB/64 KiB/1 MiB 顺序读写 byte-exact 与吞吐输出。
- [ ] 随机 4K 读 200 次 QD1 IOPS/延迟输出。
- [ ] 清理临时文件；全套件新增 1 测试（137→138）。
### T2: 裸盘复测 + 证据报告（Blocked by: None）
- [ ] 复跑 `bench_f.ps1`（裸盘 512MiB 顺序 + 随机 4K QD1/4/16/32），写入
      `docs/evidence/l33-f-block-bench-2026-12-17.log`。
- [ ] 报告区分「裸盘层」与「引擎 BlockStore 层」实测值，以及建议的 F: 冷 KV 参数。
### T3: 门禁与蓝图回填（Blocked by: T1–T2）
- [ ] `moon check --deny-warn` / `moon test --target native`（138/138）/
      `moon build` 全绿；无 `_l33*` 残留；更新 L32/L33 状态。

## 4. Out of Scope
- 不改 snapshot 文件格式、不改 BlockStore C ABI/worker 数、不改模型前向。
- 不做 F: 随机写/并发压测（已知 261 IOPS 容量层定位）；不承诺 SSD/NVMe 级延迟。

## 5. 回滚
- 仅新增一个 F: 基准测试文件；移除即可回滚，不影响既有 137 项。

## 6. 验证结果（2026-12-17，证据 docs/evidence/l33-f-block-bench-2026-12-17.log）
- [x] T1 新增 `block_store_bench_test.mbt`（F: 不存在自动 SKIP）：
      | 配置（BlockStore，workers=2） | 写 | 读 |
      |---|---|---|
      | 4 KiB 块，4 MiB，16 槽/批 | 18–21 MB/s | 33.6 MB/s |
      | 64 KiB 块，4 MiB，16 槽/批 | 44.6–53.8 MB/s | 66.6–67.7 MB/s |
      | 1 MiB 块，8 MiB，8 槽/批 | 53.4–53.8 MB/s | 77.0 MB/s |
      | 随机 4K QD1（4 MiB 小工作集） | — | 491–493 IOPS / 2.03 ms |
      所有配置 byte-exact；结束时删除 `F:/_moonkuda_block_bench.tmp`。
- [x] T2 裸盘复测（512MiB，NO_BUFFERING）：顺序读 70–88 MB/s、写 76–81 MB/s；
      随机 4K QD1 108–120 IOPS / 8.3–9.2 ms；QD16/32 封顶 260–266 IOPS 但延迟
      61–122 ms；随机 4K 写 265–277 IOPS / 3.6–3.8 ms。
      结论：F: 为 USB HDD 容量层；4 KiB 单块必须合并大块（≥64 KiB/1 MiB）才接近
      顺序上限；随机 4K 按约 120 IOPS/8.3ms 保守规划。
- [x] T3 全套件 138/138 PASS；`moon check --deny-warn` / `moon build` exit 0；
      工作区与 F: 无临时文件残留；既有锚全部保持。
      观察：开发中两次全套件在既有大型 GPU 测试处偶发 0xc0000005（单独过滤
      L33/fused/L30/L31 均过，随后全套件 138/138），按 L27-S0 记录为偶发问题，
      未混入本片结论。
