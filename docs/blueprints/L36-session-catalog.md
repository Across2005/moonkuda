# L36 — 会话/前缀快照目录（Session Catalog）与快照生命周期管理

> 日期：2026-12-17
> 上游：L34（v2 大块合并快照）、L35（VRAM 热块缓存恢复）、L30/L31（双模型续跑）
> 方法：已加载 `moonbit-engine-dev` skill 的 `planning.md / workflow.md / architecture.md` 与
> `quality-gates.md`；按 spec → tracer ticket → 判据先于实现 → 分层验证。

## 0. Problem Statement（用户视角）
L34/L35 已让单个快照文件可以在 HDD 上大块写入、在 VRAM 热块缓存上重复恢复，
但引擎还缺少「多会话/多前缀」的管理层：
- 调用者必须自己记住每个快照文件路径、指纹、物理块大小；
- 无法列出磁盘上已有的会话快照、按 id 查找、覆盖更新或删除；
- 服务/前台（未来 session pause/resume）无法把 session id 映射到快照文件并稳定恢复。

## 1. Solution（用户视角）
提供持久化的**会话快照目录**（一个小的二进制 catalog 文件）+ 会话级 API：
- `session_save(root_dir, catalog_path, id, phys_bytes, fingerprint, pos, ring_pos, segments)`
  把运行态写成 `<root_dir>/<id>.mkv2`（v2 大块合并格式），并在目录中登记/更新一行元数据；
- `session_list / session_find` 按 id 查询目录，进程重启后可重新加载；
- `session_restore`（普通 v2）与 `session_restore_cached`（L35 VRAM 热块缓存）按 id 恢复；
- `session_delete` 删除目录项并删除对应快照文件；
- 覆盖保存同一 id 不会产生重复目录项；未知 id / 指纹不匹配 / 损坏目录明确报错。

## 2. User Stories
1. 作为会话管理器，我希望按 `session_id` 保存暂停的会话，以便之后按 id 恢复。
2. 作为会话管理器，我希望覆盖保存同一会话只更新目录项，以便长期运行不积累重复条目。
3. 作为推理服务，我希望在进程重启后重新加载目录，以便恢复之前的冷会话。
4. 作为存储维护者，我希望删除会话时同时删掉目录项与快照文件，以便回收 HDD 空间。
5. 作为验收者，我希望目录/指纹不匹配时在写设备前明确失败，不静默恢复错模型。
6. 作为性能路径，我希望恢复可以走 L35 的 VRAM 热块缓存（重复恢复零新冷读）。

## 3. Implementation Decisions
- 新 module：`kv_session.mbt`（复用 `StateSegment`、`snapshot_save_v2 /
  snapshot_header_v2 / snapshot_restore_v2 / snapshot_restore_v2_cached /
  snapshot_delete`、`KvTier`；不修改 v1/v2 格式与块层 C ABI）。
- Catalog v1 二进制格式（ASCII 字段，小端）：
  - 头 16 B：magic `"MKSSC001"`（8） / version u32=1 / count u32 / reserved u32；
  - 每条 entry 320 B：`id[32]`（ASCII NUL 填充）/ `fingerprint i64`(40) /
    `pos i32`(44) / `phys_bytes i32`(48) / `segment_count i32`(52) /
    `reserved i32`(56) / `payload_bytes i64`(64) / `file_path[256]`(64..319)；
  - 最多 4096 条；加载时校验 magic/version/字节长度/ASCII/重复 id；缺失文件视为空目录；
  - 写入用既有原子 FFI `moonku_file_size / moonku_read_file / moonku_write_file`；
    不新增 C ABI。
- id 规则：1..31 个 ASCII 字符，`[A-Za-z0-9_.-]`，禁止路径分隔符/穿越；
  `file_path = <root_dir>[/]<id>.mkv2`，长度 ≤255 且可打印 ASCII。
- entry 字段以 `snapshot_header_v2` 的 canonical 结果为准（segment_count/payload_bytes）。
- `session_save`：先写 v2 快照（truncate 覆盖）→ 读 header 构造 entry → 加载目录
  upsert（按 id 替换或追加）→ 写目录。
- `session_restore`：加载目录找 id → 校验 expected_fingerprint 与目录一致 →
  调用 v2 普通恢复；`session_restore_cached` 同前校验后调用 `snapshot_restore_v2_cached`
  （cache 路径/page_bytes 由 L35 函数再次校验）。
- `session_delete`：找 id → 删除快照文件（缺失不报错）→ 写回移除后的目录；
  未知 id 返回 `NotFound`。
- 并发/原子替换：本片单进程顺序使用；目录写入为直接覆盖（原子 tmp+rename 留后续）。

## 4. Testing Decisions（判据先于实现）
新增 `kv_session_test.mbt`，一条端到端测试 `L36 S1`（合成设备段 + workspace 文件，
GPU 不可用时 SKIP）：
- **保存/列表/持久化**：保存 `_l36_a`（2 段 [70000,4096] B，phys=64KiB，pos=3，
  ring=[1,2]，fpA）与 `_l36_b`（1 段 8192 B，phys=64KiB，pos=7，fpB）；
  `session_list` 返回 2 项且字段/路径正确；重新 `session_catalog_load` 也一致；
- **恢复（普通）**：`session_restore` 恢复 `_l36_a` 到全新设备段，逐字节一致，
  pos=3/ring=[1,2]；错指纹与未知 id 返回 Err 且 out_pos 不变；
- **恢复（热缓存）**：用 `_l36_a` 的 entry.file_path 建 `KvTier`（page_bytes=64KiB，
  hot_pages=2，覆盖 2 个 payload 块）；两次 `session_restore_cached`：
  首次 misses=2 loads=2，第二次 hits=2 且 loads 仍=2（零新冷读），均逐字节一致；
- **覆盖保存**：同 id 再次 `session_save`（新内容/pos=4/ring=[3]）；
  `session_list` 仍为 2 项且 pos=4；恢复得到新内容；
- **删除**：`session_delete("_l36_b")` 后目录剩 1 项，且 `snapshot_header_v2(b_file)`
  返回 Err（文件已删）；删除不存在 id 返回 Err；`_l36_a` 仍可恢复；
- **清理**：删除 `_l36_a` 与目录文件，工作区无 `_l36*` 残留；
- 既有 141 项保持；全套件目标 142 项；`moon check --deny-warn` / `build` 全绿。

## 5. Out of Scope
- 不做增量页/base+delta 快照（下一片）；不做跨进程锁/并发写保护/原子 rename；
  不做服务面 session API 接线；不改模型前向/量化层/块层 C ABI。

## 6. Tracer Tickets
### T1: Session catalog 模块（Blocked by: None）
- [x] catalog 二进制 load/save（缺失=空、损坏=Err、校验字段/重复 id）。
- [x] session_file_path/id 校验；session_save/list/find/restore/restore_cached/delete
  （restore/delete 要求 root_dir 与 id 重算路径并与 catalog 条目核对）。
### T2: L36 S1 端到端测试（Blocked by: T1）
- [x] 保存/重启加载/普通恢复/热缓存恢复/覆盖/删除/错误路径全 PASS；无残留
  （含缓存恢复两段逐字节校验、root_dir 不匹配拒绝）。
### T3: 门禁与证据（Blocked by: T1–T2）
- [x] 全套件 144/144、check/build exit 0；
- [x] 证据 `docs/evidence/l36-session-catalog-2026-12-17.log`；更新 L35/L36 状态。

## 7. 后续架构思考（本片之后）
1. **增量页快照**：以本目录的 entry 为 base，记录 base 指纹 + 变更 4KiB 页列表，
   暂停时只写新增 token/变更页；恢复走 L35 热块缓存 + delta 覆盖。
2. **服务面 session API**：/v1/sessions 暂停/恢复/删除，目录即索引；空闲策略与
   热块缓存预算挂到会话管理器。
3. **paged KV/sparse 预取**：目录/热缓存就绪后，再进入每 token 页表与预取窗口。
