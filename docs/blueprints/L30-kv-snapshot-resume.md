# L30 — 模型运行态快照/恢复（冷 KV 块层上的第一片模型适配）

> 日期：2026-12-17
> 上游：L28（GPU + SSD 架构）、L29（Windows 块层 + VRAM 热池，已 134/134）
> 方法：`moonbit-engine-dev` skill — spec → tracer ticket → 判据先于实现 → 分层验证。
> 用户决策沿用：F: 仅冷 KV/容量层；Windows 主机异步块层；通用框架主流模型适配；不改量化层、先功能。

## 0. Problem Statement

L29 交付了通用冷块层（BlockStore）和 VRAM 热页池（KvTier），但模型运行态（KV、
SSM 状态、当前 hidden、位置/环形指针）仍无法跨进程/跨会话落盘复用。需要：
1. 定义一个**模型无关的运行态快照协议**（段描述 + 冷块文件布局 + 指纹校验）；
2. 以 qwen35 0.8B 为第一条端到端切片：prefill 后落盘，恢复进全新 DeviceStates +
   GenScratch，继续贪心生成必须与未中断会话逐 token 一致；
3. 协议必须能直接适配后续 hy_v3 等主流模型（只换 adapter，不改格式/块层）。

## 1. Solution（用户视角）

- 会话暂停/恢复：prefill 完成后把运行态写入冷 KV arena；之后从快照恢复，继续生成，
  结果与不中断运行完全一致。
- 快照文件自带模型/形状指纹；模型或形状不匹配时明确拒绝，不静默错读。
- 通用层不写死模型形状：模型只提供「段列表 `{name, device_ptr, bytes}`」，
  快照层负责块格式、元数据、校验、设备↔pinned↔块层的数据搬运。
- `F:/` 仍只做冷容量层；恢复走宿主块层，不改变 decode 热路径与量化层。

## 2. Implementation Decisions

### 2.1 通用快照协议 v1（文件格式）
- 块大小固定 **4096 B**（沿用 L28 页单位）；文件为 BlockStore 扁平块文件。
- 块 0 为固定头（little-endian）：
  - `0..8` magic = `"MKVSP001"`
  - `8` version u32 = 1
  - `12` page_bytes u32 = 4096
  - `16` fingerprint i64（FNV-1a 64）
  - `24` pos i32（会话 token 位置）
  - `28` ring_count i32（<=512）
  - `32` segment_count i32
  - `36` table_blocks i32
  - `40` data_start i64
  - `48` payload_blocks i64
  - `56` reserved i64
  - `64..` ring_pos 数组（每个 i32）
- 段表：块 `1 .. table_blocks`，每条 48 B：
  `name[24]`（ASCII，NUL 填充）/ `bytes i64` / `block_start i64` / reserved 8 B。
- 载荷：块 `data_start` 起按段顺序连续存放，每段占 `ceil(bytes/4096)` 块；
  末块尾部补零无意义，恢复时只拷 `bytes`。
- 指纹：`snapshot_fingerprint(model_key, arch, kv_stride, kv_capacity, layer_count)`
  用 FNV-1a 64 混合，不引入加密依赖；不匹配在写设备前拒绝。

### 2.2 通用模块接口
- `StateSegment { name, dev, bytes }`（设备地址 + 字节数）。
- `snapshot_save(path, fingerprint, pos, ring_pos, segments, truncate)`：
  经 pinned 槽 D2H 直写块层（不把运行态搬进托管堆）；写完 flush。
- `snapshot_header(path) -> SnapshotHeader`：只读头/段表（pinned=false，无 GPU 可测）。
- `snapshot_restore(path, fingerprint, segments, out_pos, out_ring_pos, stream)`：
  校验 magic/version/指纹/段名与字节形状完全匹配后，块读槽 → pinned H2D 直写设备。
- `snapshot_delete(path)`：原子删除快照文件（新增 C `moonku_file_delete`）。
- 模型 adapter：`device_state_segments(st : DeviceStates, hidden_dev, dim)`
  导出 `kv.<lid>` / `conv.<lid>` / `delta.<lid>` / `hidden` 段，供任何基于
  `DeviceStates` 的模型（qwen35 及后续同构模型）复用；hy_v3 另加 adapter
  不改协议（后续片实现/实测）。

### 2.3 控制状态恢复
- `GenScratch` 增加公开控制接口 `gen_set_pos(sc, pos)` 与
  `gen_set_ring_pos(sc, ring)`；恢复后设置位置与各层环形指针。
- hidden 段直接恢复到 `sc.layer.ffn.out`（`layer_exec_dev` 返回的当前 hidden）。

### 2.4 C 侧小改
- `moonku_block_wait` 增加短自旋（`SwitchToThread` / `Sleep(1)` 退化），避免
  逐 4K 块等待被 1 ms 睡眠放大（快照 20 MB 级 = 5000+ 块）。
- 新增 `moonku_file_delete(path, len)` 原子文件删除。
- 其余块层 ABI 不改（L29 状态机保持）。

## 3. Testing Decisions（判据先于实现）

### L0 全局
- 既有 134 项测试全过，既有锚逐位不变（P1-7d/E/G/H/L22T 等）。
- `moon check --target native --deny-warn` / `moon build --target native` exit 0。
- 测试结束工作区与 F: 无 `_l30*` 残留。

### S1 通用协议（合成设备段，快）
- 分配 3 个设备段（4096 / 100 / 8192 字节，非整页长度覆盖末块截断），填入可区分模式；
- `snapshot_save` 到工作区文件；`snapshot_header` 校验 pos/ring/段名/字节/总块数；
- 错误指纹 `snapshot_restore` 必须返回 Err 且不写目标设备；
- 正确指纹恢复到新设备段，三段逐字节一致；`snapshot_delete` 后文件不存在/无法再读头。

### S2 qwen35 0.8B 端到端续跑
- 用真实 qwen08B GGUF 建完整权重/状态/scratch（seq_cap=8）；
- 手工 prefill `[1,2,3]`（3 个 token 逐层执行）→ 当前 hidden 在 `sc.layer.ffn.out`，pos=3；
- `snapshot_save`（含 6 KV + 18 conv + 18 delta + hidden = 43 段，pos 与 24 个 ring_pos）；
- 原会话继续贪心生成 2 token，记录结果（锚 `[15, 1]`）；
- 新建 `DeviceStates` + `GenScratch`、清零、上传 rope 表，`snapshot_restore` 到新对象；
  恢复 pos/ring_pos 后继续相同贪心步骤，2 个 token 必须与原会话逐位一致 `[15,1]`；
- 错指纹恢复必须 Err 且不改写目标状态；
- 结束后释放两套状态/scratch/权重与临时快照文件。

### S3 分层门禁
```
moon check --target native --deny-warn
moon test --target native            # 全套件（134 + 新增 ≥2 = ≥136）
moon build --target native
```
（本机 `-p ... -f ...` 选择器输出 no test entry found，仍以全套件为权威口径。）

## 4. Tracer tickets

### T1: C 块层等待自旋 + 文件删除（Blocked by: None）
- [ ] `moonku_block_wait` 在快路径用 `SwitchToThread` 自旋，超时后才 `Sleep(1)`；
      B1/B3/H1 仍通过，F: 行为不回归。
- [ ] `moonku_file_delete` + FFI 声明；删除不存在文件不崩溃；测试清理可用。

### T2: 通用快照模块 + qwen35 状态 adapter + 控制接口（Blocked by: T1）
- [ ] `src/engine/kv_snapshot.mbt` 实现头/段表/载荷序列化与恢复、指纹、删除。
- [ ] `device_state_segments` 导出 DeviceStates 段（含 hidden）；不写死模型形状常量。
- [ ] `gen_set_pos` / `gen_set_ring_pos` 公开接口。
- [ ] 所有错误路径返回 `StorageError`；校验失败前不写设备。

### T3: S1/S2 测试（Blocked by: T2）
- [ ] S1 合成段往返/指纹拒绝/删除清理 PASS。
- [ ] S2 0.8B 续跑 `[15,1]` 逐位一致；错指纹 Err；文件清理。
- [ ] 记录 S2 快照大小/耗时到证据日志。

### T4: 全套件 + 证据 + 蓝图回填（Blocked by: T1–T3）
- [ ] 全套件 ≥136/136；check/build 全绿；证据 `docs/evidence/l30-kv-snapshot-2026-12-17.log`。
- [ ] 更新 L29/L30 状态；保留 L28 hy adapter 后续计划。

## 5. Out of Scope
- 不改量化层（KV/SSM 仍 F32 原始字节）。
- 不接 paged attention / 4KiB 页表改造（现有设备 KV 布局原样快照）。
- 不做 hy_v3 端到端快照测试（协议已支持段列表，adapter 下一片验证）。
- 不做快照压缩、增量快照、异步预取流水线。

## 6. 回滚与风险
- 仅新增模块/函数/FFI 符号 + `gen_dev` 两个 setter；移除新增文件即可回滚，不影响
  既有 134 项与数值路径。
- 大状态（qwen0.8b seq_cap=8 约 20.8 MB）逐 4K 块写入/恢复依赖块层 worker；
  T1 自旋避免 1 ms 睡眠放大；若 I/O 慢只影响快照耗时，不影响正确性。
- 快照格式 v1 若后续扩展字段：version 字段拒绝未知版本，旧 v1 继续可读。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l30-kv-snapshot-2026-12-17.log）
- [x] T1 `moonku_block_wait` 快路径修复：最终采用完成条件变量 `done_cv`
      （worker 持 CS 改状态并 WakeAll，wait 持 CS 等待）；B1/B3/H1 通过，
      B3 F: 读 94ms→15ms。新增 `moonku_file_delete` / `block_delete_file` /
      `block_open_existing`（读路径不创建空文件）。
- [x] T2 `kv_snapshot.mbt` v1 协议 + `device_state_segments` + `hy_state_segments`
      + `gen_set_pos/gen_set_ring_pos`；`moon check --deny-warn` 0 warning。
- [x] T3 S1（合成 3 段/错误指纹/删除）与 S2（qwen35 0.8B 43 段、prefill [1,2,3]、
      原会话 [15,1] vs 恢复会话 [15,1]）PASS。
      S2 实测：snap_bytes=20,852,736，save_ms=515，restore_ms=421
      （初版 Sleep(1) 受 15.6ms 时钟粒度拖到 49,969/76,484ms，已由 done_cv 修复）。
- [x] T4 全套件 136/136 PASS；check --deny-warn exit 0；build exit 0；
      工作区与 F: 无 `_l30*` 残留；既有锚逐位不变。
