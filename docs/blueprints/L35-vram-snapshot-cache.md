# L35 — 冷快照的 VRAM 热块缓存（KvTier ↔ 快照 v2 恢复联动）

> 日期：2026-12-17
> 上游：L29（Windows 块层 + KvTier VRAM 热页/LRU/写回）、L30/L31（快照与双模型续跑）、
> L32（批量在飞）、L33（F: 实测）、L34（v2 物理大块合并快照）
> 方法：`moonbit-engine-dev` skill 闭环 A（判据 → 垂直切片 → 分层验证）。

## 0. Problem Statement

L34 的 v2 快照已经能在 F: 上以 1 MiB 物理块达到约 60 MB/s 写、89 MB/s 读，
但**每次恢复都重新从 HDD 读全部 payload 块**。多会话/多轮 Agent 场景中同一前缀
快照会被反复恢复（或同一会话多次唤醒），热数据已经具备驻留 VRAM 的条件。
现有 L29 `KvTier` 已实现：VRAM 连续页池 + 全局 exact-LRU + 从冷 BlockStore 读入
页（`kv_load_cold`） + 脏页写回；但它目前只被测试使用，尚未接入真实快照恢复路径。

## 1. Solution（联动点）

把 v2 快照文件的**物理载荷块**直接当作 KvTier 的页（`page_bytes = phys_bytes`，
`page_id = 物理块号`：元数据块 0 不缓存，payload 从块 1 起）：
1. 打开一个 KvTier 作为**只读穿透热块缓存**：冷 BlockStore 指向同一 v2 快照文件，
   page_bytes = 快照 phys_bytes（64 KiB 或 1 MiB），VRAM 容量 = hot_pages * phys。
2. 新增 `kv_tier_acquire_dev(page_id) -> 设备地址`：
   - 命中：touch LRU，返回槽的设备指针（hits+1），零 HDD I/O；
   - 未命中：按 exact-LRU 选槽（必要时驱逐干净页/脏页写回），调用已有
     `kv_load_cold`（block 读 → pinned 槽 → H2D）装入 VRAM，返回设备指针。
3. 新增 `snapshot_restore_v2_cached(path, fp, segments, out_pos, out_ring, cache, stream)`：
   - 复用 v2 头/指纹/段名校验；
   - 校验 cache 路径与 page_bytes 匹配快照；
   - 对每个 payload 物理块 b：`kv_tier_acquire_dev(cache, 1+b)` 得到热块设备地址，
     再对块内所有重叠段用 `d2d_async`（VRAM→VRAM）拷贝到目标状态段；
   - 每块 D2D 后 stream_sync（保证该块在下次 acquire 驱逐前已完成）；
   - 命中时完全跳过文件 I/O；快照文件/格式/v1/v2 普通恢复均不改。

## 2. Implementation Decisions
- `KvTier` 记录 `path : String` 并在 `kv_tier_new` 写入；新增只读 getter
  `kv_tier_path` 供恢复前路径匹配校验。
- `transport.mbt` 增加 `d2d_async(dst, src, bytes, stream)` 包装已有
  `moonku_cu_memcpy_d2d_async`。
- 快照缓存块是只读干净页（dirty=false），不会触发写回；若同一 KvTier 被其它路径
  写入脏页，驱逐逻辑仍按 L29 语义写回。
- 现有 `snapshot_restore_v2`（无缓存）与 `KvTier` 的 host API 保持不变。

## 3. Testing Decisions（判据）
新增 `src/engine/kv_snapshot_v2_cache_test.mbt`，测试 `L35 C1`：
- 合成 4 MiB 设备段（phys=1 MiB → 4 个 payload 块），`snapshot_save_v2` 落盘；
- **热容量足够（hot_pages=4）**：
  1. 首次 `snapshot_restore_v2_cached`：4 块全部 miss → 冷读 4 块；
     目标字节逐字节一致；pos/ring 恢复；计数 hits=0 misses=4 loads=4 evictions=0；
  2. 第二次恢复到另一设备缓冲：4 块全部 hit（hits=4），**loads 仍为 4（零新冷读）**，
     字节逐字节一致；打印 first_ms/second_ms 对比（第二次应显著更快，仅测实测值，
     不设硬阈值）；
- **热容量不足（hot_pages=2）**：顺序扫描 4 块触发 LRU 驱逐（evictions=2，
  writebacks=0，因为干净页），恢复到新目标仍逐字节一致；
- 错指纹调用 cached restore 返回 Err 且 out_pos 不变（沿用 v2 校验）；
- 结束释放设备/关闭 tier/删除快照文件；工作区无 `_l35*` 残留；
- 既有 140 项全部保持；全套件 141/141；check/build 全绿。

## 4. Tracer tickets
### T1: KvTier acquire_dev + 路径 getter + d2d 包装（Blocked by: None）
- [x] `KvTier.path` / `kv_tier_path` / `kv_tier_acquire_dev`（LRU 与冷读复用）。
- [x] `transport.d2d_async` 包装。
### T2: snapshot_restore_v2_cached（Blocked by: T1）
- [x] 校验指纹/段/缓存路径/page_bytes/文件块数；逐块 acquire+D2D；成功回填 pos/ring。
### T3: L35 C1 测试 + 证据 + 门禁（Blocked by: T1–T2）
- [x] 热命中/冷 miss/容量不足驱逐/错指纹 全 PASS；
- [x] 全套件 141/141、check/build exit 0、证据
      `docs/evidence/l35-snapshot-cache-2026-12-17.log`（含偶发崩溃如实记录）。

## 5. Out of Scope / 后续
- 不做跨会话 prefix 目录/增量快照（下一片）；不做异步块预取/多块并行 D2D；
  不改模型前向/量化层；不接 paged attention。
- 不缓存元数据块 0（每次恢复读一次 4KiB 头）。

## 6. 回滚
- 仅新增 `snapshot_restore_v2_cached`/`kv_tier_acquire_dev`/`d2d_async` 与测试；
  移除新增符号即可回滚，v1/v2 普通恢复与既有 140 项不受影响。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l35-snapshot-cache-2026-12-17.log）
- [x] T1/T2 实现完成；`moon check --deny-warn` 0 error/0 warning。
- [x] T3 L35 C1 PASS（solo 与全套件）：
  - 首次冷恢复 4MiB：hits=0 misses=4 loads=4 evictions=0，byte-exact，pos=5/ring=2；
  - 第二次恢复：hits=4，misses/loads 仍 4（零新冷读），byte-exact；
    first_ms≈15–16 / second_ms=0（ms 粒度粗，计数为主证据）；
  - hot_pages=2：evictions=2 writebacks=0（干净页），byte-exact；
  - 错指纹 Err 且 out_pos 不变；清理后无残留。
- [x] 全套件最终 141/141 PASS；check/build exit 0；既有锚保持。
- 观察：L35 开发期间多次全套件在既有大型 GPU 测试附近偶发 0xc0000005
  （位置不固定）；单独过滤 L35 / L3* / *5 ?* 均通过；最终全套件 141/141。
  该偶发问题在 L32/L33 期间已出现，保留独立排查项，不归因于本片；如实记录。
