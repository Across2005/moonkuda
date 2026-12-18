# L29 — Windows 冷 KV 块层 + VRAM 热池（L28 决策落地蓝图）

> 日期：2026-12-17
> 上游：L28（GPU 推理 + SSD 承载数据调研）；用户四项拍板见 §0.1
> 方法：按 `moonbit-engine-dev` skill 的「判据先于实现 / 垂直切片 / 分层验证 / 一次一个变量」执行。

## 0. Problem Statement 与边界

### 0.1 用户拍板（2026-12-17）
1. `F:\` **只做冷 KV / 容量层**，不承载热权重或稳态 decode 热数据。
2. 先做 **Windows 主机异步块层**（不追 Linux 内核模块 / GPU 直驱 NVMe 的 MFlashKV 本体）。
3. MoonKUDA 目标是 **通用框架**，主流模型都要能适配；本层必须与模型形状解耦，不能写死 hy/qwen 常量。
4. **先不改量化层**，先做功能层面；同时把 **Windows 底层块层测试** 与 **热数据在显存中的处理** 做扎实。

### 0.2 问题陈述
当前引擎 KV 仅存在于设备 F32 数组，无冷存/恢复；长会话 KV 无法跨会话复用，
而 `F:\` 实测顺序约 85 MB/s、随机 4K 4K 页约 8.4–8.5 ms / 最高约 261 IOPS（见
`docs/evidence/ssd-f-probe-2026-12-17.log`）。因此需要一条**页为单位、异步、可测试**
的冷 KV 数据层，以及 VRAM 内可信的热池替换/回写机制，先打通功能正确性。

### 0.3 不做（Out of Scope）
- 不改 KV 量化格式（继续 F32；页大小按 4 KiB 的倍数，F32 下单 token 单层 K+V=4 KiB）。
- 不改现有 `hy_forward` / `qwen35` 注意力 kernel 与数值路径（本切片不接模型前向）。
- 不实现 MFlashKV 的 Linux target / GPU 驱动 NVMe 队列 / MSA2 稀疏选块。
- 不做异步流水线预取优化（先同步等待功能闭环；接口留出异步槽位状态机）。

## 1. 方案（Solution）

两层深 module，接口小而行为密度高；测试只穿过这两个 interface：

```
模型/会话层（后续接入）
        │  page_id (Int64) + 4 KiB 对齐字节
        ▼
KvTier（热池：VRAM 连续池 + 全局 exact-LRU + dirty/writeback）
        │  page_id = 冷区块号；H2D/D2H 走 pinned slot
        ▼
BlockStore（Windows 主机异步块层：4 KiB 对齐裸文件 + 预置槽 + worker 线程）
        │  FILE_FLAG_NO_BUFFERING；写/读按块号
        ▼
F:\moonkuda\kv\arena.mkv（冷 KV 容量层；测试可换工作区临时文件）
```

### 1.1 数据格式与不变量
- 冷区是扁平块文件：块大小 `block_bytes` 为 4 KiB 倍数（默认 4096，上限 4 MiB）；
  文件大小必须是块大小整数倍。`page_id` 即块号（非负 Int64），由上层分配。
- 热池：`capacity * page_bytes` 连续显存缓冲，按槽索引；每个槽记录
  `{page_id, tick, dirty}`，`index: page_id -> slot`。
- 替换策略：exact-LRU（最小 tick）；空槽优先；驱逐 dirty 页前必须先写回冷区。
- 写回：D2H 到 pinned block slot -> `block_submit_write` -> 等待 -> 释放槽；
  写完成更新冷区块数。
- 恢复缺失页：`block_submit_read` 失败映射为 `StorageError::NotFound`，
  不污染热池索引，不产生半有效槽。
- 错误语义：`StorageError::{Open, Invalid, Io, NotFound}`；C 侧返回负 rc 由
  MoonBit 包装层转换为可读字符串；不静默降级。

### 1.2 BlockStore（interface 要点）
- `block_open(path, n_slots, block_bytes, n_workers, pinned, truncate)`：
  `pinned=1` 用 CUDA pinned 槽（可直接 H2D）；`pinned=0` 用 VirtualAlloc（无 GPU 可测）；
  `n_slots <= 256`，`n_workers <= 4`，`PATH` 用 UTF-8 字节传 C。
- 槽状态机：`0 free -> 4 claimed -> 1 pending -> 2 ready / -1 error -> 0 free`；
  `block_wait` 仅对已提交槽返回 2/-1，超时 -3，非法 -2。
- 异步能力：`block_submit_read/write` 只入队；worker 线程做
  `CreateFileA(FILE_FLAG_NO_BUFFERING)` + `SetFilePointerEx` + `ReadFile/WriteFile`；
  线程体不做任何 CUDA 调用。
- 辅助：`block_copy_in/out`、`block_slot_ptr`、`block_count`、`block_flush`、
  `block_close(remove_file)`、同步便捷 `block_write_block/block_read_block`。

### 1.3 KvTier（interface 要点）
- `kv_tier_new(path, hot_pages, page_bytes, io_slots, io_workers, truncate, stream)`：
  先 `transport_init`，再开 pinned BlockStore，再 `dev_alloc` 热池。
- `kv_tier_put_host(page_id, data)`：写入 VRAM 热页并标 dirty；新页满时驱逐 LRU
  （dirty 自动写回冷区）；`kv_tier_get_host(page_id)`：命中直接读 VRAM，缺失从冷区
  加载到 VRAM 后读回；`kv_tier_flush()`：写回全部 dirty 页并 FlushFileBuffers。
- 诊断：`kv_tier_is_hot`、`kv_tier_hot_dev_ptr`（证明数据确实在 VRAM，可供未来
  paged attention kernel 使用）、`kv_tier_cold_blocks`（证明 dirty 未提前落盘）、
  `kv_tier_counters`、`kv_tier_stats`。
- `kv_tier_close(remove_file)`：尽力 flush -> 释放 VRAM -> 关块层（可删文件）。

## 2. 判据先于实现（Testing Decisions）

在 `engine` 包黑盒测试 seam 上测试，断言可观察行为（不读内部字段）：
- **B1（必跑，无 GPU）**：工作区块文件 4 槽 × 4 KiB，参数非法拒绝；槽指针 4K 对齐；
  4 个不同块号异步写→flush→重开→批量异步读逐字节一致；越界块读失败且槽回到 free；
  同步便捷读一致；关闭并删除文件。
- **B2（GPU 可用时）**：pinned 槽仍 4K 对齐，经 `block_write_block/read_block` 往返一致。
- **B3（F: 存在时）**：`F:/_moonkuda_block_test.tmp` 256×4 KiB 异步批写
  （8 槽在飞）→flush→抽样读回一致；输出耗时证据；关闭即删除，F: 不残留。
- **H1（GPU 可用时）**：2 页 4 KiB 热池 + 4 槽冷块层：
  1. put 0/1 后 `is_hot` 为真、`hot_dev_ptr` 非零、`cold_blocks==0`（dirty 仅在 VRAM）；
  2. get 0 命中（计数 hits=1）；
  3. put 2 触发 LRU 驱逐 1：cold_blocks>0，写回计数 +1；
  4. get 1 从冷区加载，字节一致，loads=1；
  5. flush 后 cold_blocks==3；
  6. 关闭重开新 tier（truncate=false）三页逐字节恢复；
  7. 不存在页返回 Err 且不污染池，随后页 0 仍可读。
- **H2（GPU 可用时）**：8 KiB 页大小同样工作（证明非 4 KiB 写死，模型无关）。

### 2.1 分层验证命令（判据）
```
moon check --target native --deny-warn
moon test --target native -p across2005/moonkuda/src/engine -f block_store_test.mbt
moon test --target native -p across2005/moonkuda/src/engine -f kv_tier_test.mbt
moon test --target native            # 全套件（基线 129 + 新增 5 = 134）
moon build --target native
```
**完成判据**：上述命令全部退出 0；B3/H1 输出记录进证据日志；测试结束后
`_l28_*` 与 `F:/_moonkuda_block_test.tmp` 无残留；既有 129 项全锚逐位不变。

## 3. Tracer tickets（执行切片）

### T1: C 侧 Windows 4 KiB 块层 ABI（Blocked by: None）
**What to build:** `ffi/moonkuda_stub.c` 增加块层原子操作与 D2H-to-ptr 适配；
不包含策略逻辑。**状态：代码已写，待按本蓝图复验。**
- [ ] `moonku_block_open/claim/submit/state/wait/ptr/release/count/copy_in/copy_out/flush/close`
  与 `moonku_cu_memcpy_d2h_ptr` 编译通过。
- [ ] `SleepConditionVariableCS` 必须在持有 CS 时调用（回归教训：初版先 Leave 后 Sleep
  导致槽状态/文件数据腐败，见 §5）。
- [ ] 关店等待 worker 退出后删除文件成功（无残留句柄）。

### T2: MoonBit BlockStore + B1/B2/B3 测试（Blocked by: T1）
**What to build:** `src/engine/block_store.mbt` 包装与 3 条块层测试；状态机与错误映射
在 MoonBit 侧可读。**状态：代码已写，待按本蓝图复验。**
- [ ] B1/B2/B3 全 PASS；B3 在 F: 上实测并输出吞吐。
- [ ] 测试路径清理干净；无 GPU 时 B2/B3 按设计跳过（B1 必跑）。

### T3: VRAM 热池 KvTier + H1/H2 测试（Blocked by: T2）
**What to build:** `src/engine/kv_tier.mbt` 与 2 条热池测试。
**状态：代码已写，待按本蓝图复验。**
- [ ] H1 的 LRU、dirty-only-in-VRAM、回写、恢复、缺失页负向测试全 PASS。
- [ ] H2 8 KiB 页 PASS。
- [ ] 热页 device 指针可查，作为后续 paged attention 接入点。

### T4: 全量门禁 + 证据 + 蓝图回填（Blocked by: T1–T3）
- [ ] `moon check --deny-warn` / 新测试 / 全套件 / `moon build` 全绿。
- [ ] 证据写 `docs/evidence/l29-block-kv-2026-12-17.log`（含首次红→修复→绿记录）。
- [ ] 更新 L28 §6/§7 指向 L29 与已拍板项；不改历史证据。

## 4. 关键架构决策（Implementation Decisions）
- **BlockStore 与 KvTier 分层**：块层只管字节与槽状态机，热池只管页驻留/LRU/回写；
  未来 Linux NVMe / MFlashKV 风格后端可替换块层 adapter 而不改热池计划器。
- **page_id = 冷区块号**：功能阶段不引入额外映射表；上层按会话/层分配连续块号。
- **同步等待优先**：本切片先把正确性闭环；`block_submit_*` 已异步，后续可在其上做
  预取批次与 stream-event 重叠，不需要改数据格式。
- **C 侧只做原子操作**：线程池/槽状态机与既有 reader 风格一致；无模型/策略逻辑；
  错误码由 MoonBit 转 `StorageError`。
- **pinned 可选**：`pinned=0` 使 B1 无需 GPU；`pinned=1` 让 KvTier 直接 H2D/D2H。

## 5. 调试留档（tight loop 示例）
- 现象：B3 首次运行 5 个抽样块中 110/256 块数据为 0，且 `_l28_*` 文件未删除。
- 假设/定位：worker 条件变量用法错误——`SleepConditionVariableCS` 要求调用时持有 CS，
  初版先 `LeaveCriticalSection` 再调用，导致 CS/CV 未定义行为、任务丢失/线程未退出。
- 修复：worker 持 CS 调用 `SleepConditionVariableCS`；submit 在持 CS 时
  `WakeAllConditionVariable`。回归测试：B3（F: 块层烟雾）+ B1（工作区块层）+ H1（热池）。
- 规则：测试失败时不得忽略 `block_wait` 返回；B3 已改为断言 wait/release 成功。

## 6. 回滚与风险
- 本切片只新增文件/新增 FFI 符号，不改既有函数行为；回滚 = 移除新增文件与追加的
  C/FFI 段即可，不影响现有 129 项锚。
- 风险：Windows 上 `FILE_FLAG_NO_BUFFERING` 要求缓冲/偏移/长度扇区对齐（物理 4096，
  已按 4096 约束）；`F:\` 无 NCQ，队列深度取 2 worker/8 slots 足够，后续不做深队列。
- 风险：`kv_tier_put_host` 当前经 pinned slot 拷贝（单次 H2D），后续优化为直接映射
  热页写入或批量 H2D，不改变 byte-exact 契约。

## 7. 验证结果（2026-12-17，证据 docs/evidence/l29-block-kv-2026-12-17.log）
- [x] T1 C 块层 ABI 编译通过；修复 worker CS/CV 误用（红→绿回归留档 §5）。
- [x] T2 BlockStore + B1/B2/B3 PASS；F: 测试 256×4KiB 批写 515ms / 读 94ms，无残留。
- [x] T3 KvTier + H1/H2 PASS：热页仅在 VRAM（cold_blocks=0）、LRU 驱逐回写、
      冷恢复 byte-exact、缺失页 Err 不污染池、8KiB 页通过。
- [x] T4 全套件 134/134 PASS；`moon check --deny-warn` exit 0；`moon build` exit 0；
      既有 0.8B/hy 全锚逐位不变；验证后工作区与 F: 均无 `_l28*` 残留。
- 备注：本机 `moon test -p ... -f ...` 选择器输出 no test entry found（0 tests），
  定向测试不可判，故以全套件为唯一执行口径（同 L27-S0 记录）。
