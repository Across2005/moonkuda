# L34 — GPU+HDD 联动下一步：冷 KV 物理大块合并快照 v2（coalesced snapshot）

> 日期：2026-12-17
> 上游：L28（架构/角色）、L29（块层+热池）、L30/L31（快照+双模型续跑）、
> L32（批量在飞）、L33（F: 实测矩阵）
> 方法：`moonbit-engine-dev` skill 闭环 A/C：先判据 → 垂直切片 → 分层验证。

## 0. 深度思考：GPU + 移动硬盘联动引擎下一步怎么开发

### 0.1 先把物理约束钉死（L33 实测）
- F: 是 USB 移动硬盘（EAGET PHDD，非 NVMe）：
  - 顺序大块：写 54–81 MB/s、读 77–88 MB/s；
  - 4 KiB 单发：BlockStore 写 18–21 MB/s、读 33.6 MB/s；
  - 全盘随机 4K QD1 约 120 IOPS / 8.3 ms，QD16/32 封顶约 260 IOPS 但延迟
    61–122 ms（CommandQueueing=0）。
- 结论 1：**冷 KV 的逻辑单位可以是 4 KiB，但物理 I/O 必须合并成 64 KiB–1 MiB
  的大块顺序读写**，否则吞吐只有大块路径的 1/3–1/2。
- 结论 2：**同步随机 4K 读不能进入 decode 稳态路径**（8.3ms/页会直接杀死 TPOT）；
  F: 只能承担冷会话/前缀快照、暂停恢复、预填充前装填与未来稀疏注意力的冷页。

### 0.2 当前引擎的分层与下一步主线
| 层 | 现状（L29–L33） | 下一步 |
|---|---|---|
| GPU 计算 | 0.8B 纯 GPU 93 tok/s；hy-mt3 纯 GPU 1.7–2.9 tok/s 流式权重 | 保持不动（本片不改数值） |
| VRAM 热数据 | Tier0 权重常驻 + KvTier 通用热页池（LRU/写回） | 未来接入 paged KV/prefix 热页 |
| 主机冷 KV 数据面 | BlockStore 4 KiB 页 + v1 快照（4 KiB 块） | **v2 物理大块合并（本片）** |
| 模型运行态快照 | v1 已支持 qwen35 0.8B / hy-mt3 续跑（43/97 段） | v2 同段协议可直接复用 |
| 语义 | 完整快照文件，无前缀目录/增量 | 下一步：prefix/session catalog + 增量页 |
| 稀疏注意力 | 无（dense/SSM 模型） | 未来：paged KV kernel + GPU LRU + 预取 |

### 0.3 为什么下一步是 v2 合并块快照，而不是直接上 paged attention
1. 现有 dense 模型每 token 需要全部历史 KV；VRAM 放不下时，HDD 8.3ms/页无法服务
   decode，因此必须先让「暂停/恢复、前缀复用、会话冷存」这条链路达到 HDD 物理上限，
   这是当前模型可用的 GPU+HDD 联动价值。
2. paged attention 需要重写 qwen35/hy 的 KV 布局与 kernel，改动面大且需要解决多 token
   KV 布局语义；先把通用数据面（大块合并、段协议、指纹）做对，后续 paged KV 可以
   直接按 4 KiB 逻辑页映射到 v2 数据面，不返工。
3. v2 不改变段适配器（qwen35 43 段 / hy 97 段）与块层 C ABI，只改文件物理打包与
   I/O 粒度，属于单变量、可判定的垂直切片。

## 1. Problem Statement
v1 快照（L30/L31）以 4 KiB 块为单位写 F:，受 L33 的 4K 小 I/O 限制：
- 20.85MB qwen 快照在 E: NVMe 上 L32 后 save/restore 为 281/188ms；
- 换到 F: HDD，按 4K 块（写 18–21MB/s、读 33.6MB/s）估算会退化到 ~1s/0.6s 级，
  且无法触达 F: 1MiB 块 54/77MB/s 的顺序能力。
需要 v2 快照：保留 4 KiB 逻辑段对齐与指纹语义，但**物理读写改为 64 KiB / 1 MiB
大块顺序打包**，直接 device ↔ pinned slot ↔ 大块文件。

## 2. Solution（v2 文件格式与 API）

### 2.1 文件布局（phys_bytes = 64 KiB 或 1 MiB，4096 的倍数，上限 4 MiB）
- 物理块 0（`phys_bytes` 字节）：元数据块
  - `0..8` magic = `"MKVSP002"`
  - `8` version u32 = 2
  - `12` logical_page_bytes u32 = 4096
  - `16` phys_bytes u32
  - `20` reserved u32
  - `24` fingerprint i64（同 v1 FNV-1a）
  - `32` pos u32
  - `36` ring_count u32（≤512）
  - `40` segment_count u32（≤1024 且受元数据块容量限制）
  - `44` reserved u32
  - `48` payload_bytes i64
  - `56` payload_phys_blocks i64
  - `64..` ring_pos[ring_count] u32
  - `4096..` 段表：每条 48 B（name[24] / bytes i64 / offset i64 相对 payload 起点 /
    reserved 8 B）；段数上限 = min(1024, (phys_bytes-4096)/48)。
- 载荷：物理块 1 起连续存放。每个段起点按 4096 字节对齐：
  `offset[0]=0; offset[i+1]=align4096(offset[i]+bytes[i])`，
  `payload_bytes=align4096(last_end)`；`payload_phys_blocks=ceil(payload_bytes/phys_bytes)`。
- 文件大小 = `(1 + payload_phys_blocks) * phys_bytes`；末块尾部补零/填充无意义，
  恢复只按段 bytes 拷贝。
- 旧 v1 文件格式/`snapshot_*` API 原样保留；v2 新增 `snapshot_save_v2 /
  snapshot_header_v2 / snapshot_restore_v2`，删除复用 `snapshot_delete`。

### 2.2 数据搬运（延续 L32/L29 纪律）
- 保存：
  1. 构造 `phys_bytes` 元数据块（host 数组一次）→ `block_write_block(0)`；
  2. 逐个物理载荷块 b：claim 一个 pinned 槽 → 对与 [b*phys, (b+1)*phys) 重叠的
     每个段做 D2H 到槽内偏移（`moonku_cu_memcpy_d2h_ptr`）→ submit_write(1+b)
     → wait → release；
  3. flush；托管堆只持有最多一个 phys_bytes 元数据块，载荷不落托管堆。
- 恢复：
  1. 读 4 KiB 首部解析 phys_bytes → 读完整元数据块校验 magic/version/指纹/段名与
     bytes/偏移连续性/payload 块数；
  2. 逐物理载荷块 b：claim 槽 → submit_read(1+b) → wait → 块内每个重叠段
     `pinned_h2d_async(槽偏移 → 设备偏移)` 批量入队 → 一次 stream_sync → release；
  3. 校验失败在任何设备写前返回。

## 3. Testing Decisions（判据先于实现）
新增 `src/engine/kv_snapshot_v2_test.mbt`：
- **V2-A 合成多段（workspace，phys=64 KiB）**：
  - 4 段字节数 `[70000, 100, 150000, 4096]`（跨物理块、含非 4K 尾部与空余段），
    源设备填模式；save_v2；header_v2 校验 pos/ring/phys/段名/大小/偏移/payload 块数；
  - 错指纹 restore 返回 Err 且目标设备保持 poison；
  - 正确指纹 restore 后段逐字节一致、pos/ring 恢复；delete 后 header_v2 返回 Err。
- **V2-B 真实 GPU↔F: 联动（F: 可用时）**：
  - 8 MiB 设备段（phys=1 MiB）→ save_v2 到 `F:/_moonkuda_v2_f.tmp` →
    header 校验 → restore_v2 到新设备段 → 逐字节一致；
  - 打印 save_ms/restore_ms/MBps，期望接近 L33 1 MiB 块层能力（写 ≥40 MB/s、
    读 ≥55 MB/s，实际如实记录，不硬凑）；
  - 结束删除，F: 无残留。
- 既有 138 项（含 v1 S1/S2/H3）全部保持；全套件 → 140 项。
- 门禁：`moon check --deny-warn`、`moon test --target native`、`moon build` 全绿。

## 4. Tracer tickets
### T1: v2 格式 + save/header/restore 实现（Blocked by: None）
- [ ] 元数据块/段表/载荷偏移连续性校验；错误路径清理槽与 stream sync。
- [ ] 复用 `StateSegment`/指纹/`snapshot_delete`；不改 v1。
### T2: V2-A/V2-B 测试（Blocked by: T1）
- [ ] V2-A workspace 多段/错指纹/poison/删除全 PASS。
- [ ] V2-B F: 8 MiB GPU↔HDD 往返 byte-exact，输出吞吐，F: 清理。
### T3: 全套件 + 证据 + 蓝图回填（Blocked by: T1–T2）
- [ ] 140/140、check/build exit 0；证据 `docs/evidence/l34-v2-snapshot-2026-12-17.log`；
      更新 L33/L34 状态；记录 v1 vs v2 对比。

## 5. Out of Scope / 后续
- 不改模型前向/量化层；不接 paged attention；不做 prefix 目录/增量快照
  （下一片：session/prefix catalog + 增量页 + hot VRAM cache 联动）。
- 不改 BlockStore C ABI/worker 数；同步逐物理块顺序写/读（物理块已足够大，
  后续可再加 2–4 块流水线）。

## 6. 回滚
- 仅新增 `kv_snapshot_v2.mbt` + 测试文件；v1 与块层不动，移除新增文件即可回滚。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l34-v2-snapshot-2026-12-17.log）
- [x] T1 v2 格式 + `snapshot_save_v2 / snapshot_header_v2 / snapshot_restore_v2` 实现；
      元数据块/段表/偏移连续性/payload 几何校验；错误路径释放槽；
      v1 API 与 C ABI 未改。
- [x] T2 V2-A（workspace 4 段跨 64KiB 块/非 4K 尾/错指纹 poison/删除）PASS；
      V2-B（F: 8MiB 设备段，phys=1MiB，8 块）：
      `save_ms=140 save_MBps=59.92 restore_ms=94 restore_MBps=89.24`（全套件口径；
      solo 141/59.49、93/90.20），byte-exact，F: 无残留。达到并超过判据
      save ≥40 / restore ≥55 MB/s。
- [x] T3 全套件 140/140 PASS；`moon check --deny-warn` / `moon build` exit 0；
      工作区与 F: 无临时文件；全部既有锚保持。
- 备注：本轮之前 L32/L33 期间观察到的全套件偶发 0xc0000005（既有大型 GPU 测试处）
  在本轮全套件运行中未复现；保留独立排查项，不混入 L34 结论。
