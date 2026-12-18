# L28（草案）— GPU 推理 + SSD 承载数据：MFlashKV 调研与 MoonKUDA 落点

> 日期：2026-12-17 · 基线：HEAD `e91c1ed`（工作树含未提交的 L27-S0 改动）
> 外部参考：`E:/A3.8/reference/MFlashKV`（`MiniMax-AI/MFlashKV`，commit `839b452`，MIT）
> 实测证据：`docs/evidence/ssd-f-probe-2026-12-17.log`
> 决策已拍板（2026-12-17）：F: 仅冷 KV/容量层；先做 Windows 主机异步块层；
> 通用模型框架；不改量化层、先功能与测试。执行蓝图见 `L29-windows-block-kv-tier.md`。

## 0. 目标与边界

目标：把 MoonKUDA 从「纯 GPU 推理（权重/状态在 VRAM，权重供给链流式读盘）」推进到
「GPU 执行 + SSD 承载数据」的新架构，并明确 MFlashKV 哪些能借、哪些不能直接接：

1. 盘点工作区现状（P1 0.8B 纯 GPU、P2 hy-mt3 分层驻留、L25/L27 供给链）。
2. 拉取并读懂 MiniMax MFlashKV（代码结构、IoLink/IoBatch 语义、NVMe 页/队列参数、
   论文的 2-layer lookahead + cache planner + GPU-driven I/O）。
3. 实测指定盘 `F:\` 的读取参数，判定它适合/不适合承载什么。
4. 定义 MoonKUDA SSD 数据层蓝图（KV 页格式、Windows 异步 I/O、GPU 热池/LRU、
   预取、验收断言、分期步骤）；本蓝图只做准备，不改数值路径。

不做：不直接把 Linux 内核模块塞进 Windows 引擎；不把 MFlashKV 的稀疏注意力假设
强加到没有 MSA2 索引器的现有模型；不在未拍板前改动 `hy_forward`/`qwen35` 数值路径。

## 1. 工作区现状（来自代码与证据，非推测）

| 维度 | 现状 |
|---|---|
| 唯一活跃仓库 | `E:/A3.8/release/moonkuda`（HEAD `e91c1ed`，工作树有 L27-S0 未提交改动） |
| 0.8B 纯 GPU | 24 层（6 全注意力 + 18 recurrent），权重 763.8 MiB 全驻 VRAM；P1-9b 实测 **93.02 tok/s**；KV 现为 F32 设备驻留，**24 KiB/token**（6 层） |
| hy-mt3 30B | 48 层（1 dense + 47 MoE），19.5 GB 权重；Tier0≈2.13 GiB 常驻；L25-P2/Y 后 H 中位 344–360 ms/token ≈ **2.78–2.91 tok/s**；每 token 专家流量 1.064 GB；warm 盘重放 5.0 GB/s 给出现有硬顶约 4.7 tok/s |
| 权重平面 | `src/engine/plane_dev.mbt`：Tier0 VRAM 常驻（token 无关）/ Tier1 VRAM LRU / Tier2 host RAM LRU / Tier3 GGUF 文件；C 侧 2 线程 reader + 48 槽预 pin 环（`ffi/moonkuda_stub.c`，线程体零 CUDA）；L25-Y 实测 hub_bytes=0 |
| KV 状态 | `src/engine/state_dev.mbt`、`hy_forward.mbt`：KV/conv/delta 全在设备，F32，按 `kv_cap` 预分配；**尚无 KV 落盘/恢复**；L14 决策 3 只允许 prefill 批量化写盘与 KV 落盘，decode 不落盘 |
| GPU/内存 | RTX 5060 Laptop 8 GB（H2D pinned 25.8–26.4 GB/s，D2D 138–147 GB/s）；主机 RAM 15.7 GB，空闲约 3.1 GB；动态 Tier1 池约 1.9→4.1 GB 可调 |
| 服务面 | 完整层生成已在服务路径（README 记 `engine_scope=full-stack`）；新引擎切换/旧路径归档仍按 L14 P3 待做 |
| 门禁 | `moon check --target native` / `moon test --target native`（最近证据 129/129）/ `moon build` / `verify_all` |

**关键事实**：当前瓶颈在「权重供给链 + 主机侧数据搬运」，不在 GPU 算力；KV 还没有
磁盘层。新架构的增量应落在「KV/数据的 SSD 层 + GPU 热池 + 异步预取」，而不是改名现有
权重 reader。

## 2. MFlashKV 事实（本地克隆 `reference/MFlashKV`，commit `839b452`）

### 2.1 它是什么
- MiniMax M4（约 3T 参数级）生产推理依赖的 NVMe 访问引擎；MIT 许可；35 页论文
  `docs/MFlashKV-MiniMax.pdf`（README、`API_IOLINK.md`、`DESIGN.md`、`target/README.md` 可读）。
- 论文核心：**训练好的 2-layer lookahead**（MSA2）让第 ℓ 层提前两层拿到精确 Top-k
  选块结果，不靠猜测/纠错读；压缩索引常驻 HBM；每 16 个 token 的 FP8 KV（16×256 B）
  映射为一个对齐的 **4 KiB 页**，每个 miss 恰好一次 4 KiB SSD 读；GPU 内一张全局
  exact-LRU 池跨层/跨请求共享并用 prefill 预热；GPU 驱动 NVMe 队列/RDMA，无逐 I/O CPU。
- 论文口径结果：M4 768 会话回放，SSD 方案与全 HBM 的 TPOT 中位 14.2 ms 持平；
  高并发吞吐更高；SSD 成本约为 HBM 的 1/176（$1.25/GB vs $220/GB）。

### 2.2 公开 API / 读取参数（代码事实）
- 共享头 `include/mflashkv/batch.hpp`：`kBlockBytes = 4096`；`IoRequest` 24 B
  `{block_id, address, lkey}`；`IoStatus` 64 B（align 64）五态
  `Pending/Success/NvmeError/TransportError/NotCompleted`；`IoBatch{link, RequestView, results}`，
  `count` 在设备侧，同一 CUDA Graph 可换请求重放。
- `submit_batches` 每个 link 最多发 `depth-1` 条（wave），`finish_batches` 完成首 wave
  再发剩余 wave；每个 `IoLink` 独占一对 NVMe I/O 队列；支持 depth 256/512/1024/2048
  （默认 target 256，单 wave 上限 depth-1）。
- Linux 目标模块 `mflashkv_target.ko`：**独占接管 NVMe 控制器**（按 BDF/serial 选择，
  NSID=1，要求 `getconf PAGESIZE`=4096；卸载 native nvme 驱动，文件系统不可访问），
  DRAM staging 按 1 MiB chunk 分配（256×4 KiB slot），可选 HBM；最多 8 控制器/160 QP。
- 传输后端：CUDA 本地 NVMe 队列（需 Ampere+ GPU、CUDA 12.2+、GPU 可映射 SSD doorbell；
  默认 PTX 目标 compute90，Hopper+ 用 TMA/原生 DMA 写序，Ampere/Ada HBM staging 需额外
  ordering read）或 RoCEv2（DOCA 3.4 + mlx5）；另有 HIP/MUSA/Ascend 后端。
- 论文观察：2 KiB 与 4 KiB 读耗时几乎相同，所以对齐页就是 4 KiB；本地 4 KiB 读中位
  约 32.3 µs、RoCE 约 65.6 µs；4 KiB 队列深度 128 的 MIOPS 很高，靠深度掩盖延迟。
- 独立组件 `PureLRU`（`lru/cuda/`）：GPU 端精确 LRU 池，键=整数，应用自己搬数据。

### 2.3 与 MoonKUDA 的硬冲突（不能照搬）
1. **OS/驱动**：MFlashKV 是 Linux 内核模块 + 裸 NVMe 控制器 + 设备 doorbell 直驱；
   MoonKUDA 现在 Windows + `nvcuda.dll` PTX JIT + C stub。Windows 没有对应 target，
   且 `F:\` 是 USB 大容量存储（见 §3），根本不暴露 NVMe SQ/CQ/doorbell。
2. **介质**：`F:\` 实测顺序 84–88 MB/s、随机 4K 最高约 261 IOPS（8.4–8.5 ms/页），
   与 MFlashKV 假设的 NVMe（约 32 µs、百万级 4K IOPS）差 200 倍以上延迟；且
   `CommandQueueing=0`，加深队列不提吞吐。它不是 NVMe SSD。
3. **文件系统**：MFlashKV target 接管后绕开文件系统，写入会覆盖块；`F:\` 是 NTFS
   （MBR、4K 簇、512B 逻辑扇区/4096B 物理扇区），不能直接拿去当裸盘，除非清空并
   接受离线专用盘；这与当前「移动硬盘 F:\ 上可放文件」的用法冲突。
4. **模型结构**：MFlashKV 的省流量来自 MSA2 稀疏注意力 + 训练好的 2 层前瞻选块；
   MoonKUDA 的 qwen35（6 attn + 18 SSM）与 hy-mt3（48 层全注意力 + MoE）没有该
   indexer/FP8 共享 KV 布局，不能直接获得「只读选中的 4 KiB 页」的稀疏性；全注意力
   decode 若要读完整历史，带宽账算不过来（见 §4.4）。
5. **依赖**：本地 CUDA 路径要 CUDA Toolkit 12.2+ 重新编译调用方；当前引擎只有
   PTX JIT + 少量 C ABI，没有 CUDA runtime/DOCA 依赖。

**结论**：MFlashKV 在本次任务中的定位是**架构/接口参考**（4 KiB 页单位、IoBatch 两阶段
submit/finish、全局 exact-LRU 热池、预填预热、按层提前量、GPU 侧页表/预取），不是可直接
加载的二进制/内核模块。若将来必须跑真 MFlashKV，需要单独准备 Linux + 独立 NVMe（非 USB）
+ 支持 GPU/toolkit，并接受裸盘接管；另立蓝图与硬件决策，不混入本轮 Windows 实现。

## 3. `F:\` 实测读取参数（2026-12-17，详见证据日志）

| 项 | 值 |
|---|---|
| 设备 | `EAGET PHDD`，序列号 1905310179241，USB（BusType=7），容量 320,072,933,376 B / 卷 320,069,271,552 B（约 298.1 GiB） |
| 分区/文件系统 | MBR，NTFS（卷标 EAGET），簇 4096 B，可用 319,961,362,432 B |
| 扇区 | 逻辑 512 B，物理 4096 B；TRIM 关闭；CommandQueueing=0；Removable=0 |
| 顺序写（NO_BUFFERING，含 Flush） | 81.1–82.6 MiB/s（85.0–86.6 MB/s） |
| 顺序读（NO_BUFFERING，4 MiB/64 KiB 块） | 83.8–84.4 MiB/s（87.9–88.5 MB/s） |
| 4 KiB 顺序读单线程 QD1 | 5221–5381 IOPS，仅 20.4–21.0 MiB/s（受每请求开销限制） |
| 随机 4K 读 QD1 | 117.5–119.3 IOPS，平均 8.38–8.51 ms/op |
| 随机 4K 读 QD4 | 190.4–190.9 IOPS，平均队列延迟 20.95–21.00 ms |
| 随机 4K 读 QD16 | 258.9–260.4 IOPS，平均队列延迟 61.44–61.79 ms |
| 随机 4K 读 QD32 | 261.2–261.5 IOPS，平均队列延迟 122.37–122.50 ms（无吞吐增益） |
| 随机 4K 写 QD1（无逐次 FUA） | 268.0–273.5 IOPS，3.66–3.73 ms/op（有写缓存） |

结论（读参数口径）：
- 顺序上限约 **85 MB/s**；大块 64 KiB 与 4 MiB 基本一致；单发 4 KiB 只能拿约 **21 MiB/s**，
  必须把 I/O 合并成 ≥64 KiB（优选 1 MiB）批量。
- 随机 4K 延迟 **8.4 ms** 起，QD4/16/32 吞吐封顶 **约 261 IOPS**；有效队列深度取 2–4，
  再深只加延迟。
- 与内部盘对比：本机还有 SKHynix 1TB NVMe（DeviceId 1）和 UMIS 512GB NVMe（DeviceId 0）；
  `F:\` 是外置 USB 盘（型号 PHDD，特性与机械盘一致），**不是 NVMe SSD**。若目的是
  MFlashKV 式 4 KiB 低延迟页，F:\ 不达标。

## 4. 目标架构（MoonKUDA GPU 推理 + SSD 数据层）

### 4.1 分层与职责
```
GPU 执行层（不变）：统一层循环 / PTX kernels / decode / prefill
   │
KV 热池（新增）：VRAM paged KV arena + 全局 exact-LRU 块表（跨层/跨请求）
   │  命中：设备内 gather/attention；未命中：从异步 I/O 引擎取页
异步数据层（新增/扩展）：MoonKUDA 自己的块文件 + Windows NO_BUFFERING 读/写
   │  4 KiB 对齐页、批量合并到 1 MiB、预 pin ring、读/写队列、落盘/恢复
SSD 数据区：F:\moonkuda\kv\arena.mkv（冷 KV / 会话前缀 / 长上下文快照）
权重仍在现有 Tier0–Tier3（内盘 NVMe/GGUF）；不要把热权重搬到 F:\（§4.4 账）
```

### 4.2 数据格式（KV 页 / 块表）
- 单位与 MFlashKV 对齐：**页 = 4 KiB**，块号 = 页号；文件按 4 KiB 对齐，读写缓冲
  使用 `FILE_FLAG_NO_BUFFERING` + 4 KiB（代码内建议 1 MiB 槽）对齐的 pinned 内存。
- 页载荷：按 `(prefix_fingerprint, layer, token_block)` 定位，一块保存该层一段 token
  的 K/V 切片（hy F32 为 4 KiB/token/层 → 1 token/页；FP16 为 2 KiB/token → 2 token/页；
  qwen35 更小）。载荷布局由 profile 导出，不在代码写死模型常量。
- 元数据：独立 append-only 索引日志或页头外层表，记录 `{fingerprint, layer, token_start,
  n_tokens, dtype, page_id, crc, epoch}`；前缀指纹沿用 `sha256(GGUF)+ctx+kv_type+arch`，
  不匹配直接拒绝恢复（沿用既有前缀契约）。
- 写入：prefill/checkpoint 批量 **顺序追加**（不要随机 4K 写）；按 1 MiB（256 页）
  合并写入，`FlushFileBuffers` 做 checkpoint 边界；双层 superblock/epoch 防撕裂；
  会话关闭或显式 checkpoint 才同步，decode 默认不落盘（L14 决策 3 延续）。
- 恢复：启动/会话唤醒时按块表顺序大块读回（≥64 KiB/1 MiB）；恢复前后必须逐位相等。

### 4.3 IO 引擎（Windows 优先，接口对齐 MFlashKV 语义）
- 复用并扩展 `ffi/moonkuda_stub.c` 的 reader：从「只读权重切片」扩为「块读/块写」，
  保留 2 线程 worker + 预 pin 槽环（当前 48 槽）；槽字节按 KV 页/1 MiB chunk 配。
- 线程体仍零 CUDA 调用（L23 纪律）；主线程只发 H2D/D2H/launch；引脚内存生命周期由
  slot 状态机管理（free/pending/filled/sent/reclaim）。
- F:\ 参数落地：有效队列深度 2–4（不要 32）；请求合并到 1 MiB；顺序 append 写；
  读恢复用顺序扫描；每个 4 KiB 读都要 4K 对齐；错误/短读显式返回 Err。
- 接口层提供与 MFlashKV `IoRequest/IoStatus` 同构的抽象（block_id、buffer、status），
  使将来 Linux/NVMe 后端可替换 I/O 实现而不改上层 KV 计划器（不复制其内核代码）。

### 4.4 Roofline（用 F:\ 实测值算，先说结论）
KV 字节（F32 现状）：hy-mt3 `2×4×128×4×48 = 192 KiB/token`；qwen0.8b `2×2×256×4×6 = 24 KiB/token`。

| 场景 | 容量/耗时（F:\ 实测 88.5 MB/s 顺序、261 IOPS 随机 4K） |
|---|---|
| hy-mt3 KV 128Ki tokens | 24 GiB；顺序恢复约 280 s（4.7 min） |
| hy-mt3 KV 512Ki tokens | 96 GiB；顺序恢复约 1118 s（18.6 min）；若 decode 每 token 全读需约 96421 s/token（不可行） |
| qwen0.8b KV 512Ki tokens | 12 GiB；顺序恢复约 140 s；全读 12053 s/token（不可行） |
| hy-mt3 每 token KV 追加写回 | 48 页；顺序追加约 2.1 ms/token；随机 4K 写约 179 ms/token |
| hy-mt3 每 token 热权重若走 F:\ | 1.064 GB ÷ 88 MB/s ≈ 12.1 s/token（0.083 tok/s），比当前 2.9 tok/s 慢约 35 倍 |
| F:\ 320 GB 纯 KV 容量 | hy F32 约 162.8 万 token（不含元数据；FP16 翻倍），qwen0.8b 约 1302 万 token |

推论：
- **decode 路径不能按需从 F:\ 读全量 KV**（全注意力没有 MFlashKV 的稀疏选块时，每 token
  要读全部历史）。F:\ 只能承载「冷 KV / 会话前缀 / 快照恢复」，以及未来若实现块稀疏
  注意力后的冷块；热 decode KV 必须留 VRAM（8 GB 显存扣掉 Tier0 后只够约 2 万 token
  量级的 hy F32，具体以动态预算实测）。
- **热权重也不能搬到 F:\**：现有 Tier3 权重流依赖内盘 NVMe/缓存（warm 5 GB/s 级），
  F:\ 顺序 88 MB/s 会让 hy-mt3 掉到 0.08 tok/s。F:\ 的定位是容量层，不是带宽层。
- 因此新架构的收益路径是：①长会话/前缀 KV 跨请求复用（省 prefill，冷恢复可接受分钟级）；
  ②在 VRAM 内做 paged KV + LRU + 预填充预热；③若将来上 MSA2 类稀疏模型，再接
  MFlashKV 式「每 miss 一页、提前两层、GPU 驱动队列」的真稀疏路径。

### 4.5 预取与选块（借 MFlashKV 思路，不假装有 MSA2）
- Phase A（现有 dense/SSM 模型）：按层确定性预取——层 L 计算时，异步把 L+1/L+2 的
  KV/权重页列入 staging（现有 L23 跨层预取延续）；dense attention 无选块，SSD 只做
  恢复/回写，不参与稳态 decode。
- Phase B（可选）：KV 页表 + GPU paged attention kernel；先在 VRAM 做全局 exact-LRU
  热池（参考 `PureLRU` / MFlashKV §6 共享池、prefill 预热），对「可稀疏/可滑窗」的
  长上下文做块选择必须走质量门（否则模型效果不可判）。
- 若未来要做真 MFlashKV：另立 Linux/NVMe 决策，要求模型具备 MSA2 2-layer lookahead
  或重新训练/适配，且硬件不是 USB F:\。

## 5. 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-1 | 四门禁全绿（check/test/build/verify_all），每步证据落 `docs/evidence/` | 命令输出 | cmd |
| L0-2 | 数值不回归：0.8B/hy-mt3 既有锚逐位不变（E/G/H/L22T） | 全套件输出 | cmd |
| L0-3 | 无 GPU 仍显式失败，不回退 CPU；线程体零 CUDA | 代码审查 + 运行 | read/cmd |
| L0-4 | 旧代码先归档再下线（`docs/archive/<日期>/`），不删除 | git diff | read |
| L0-5 | MFlashKV 仅作参考/外部克隆；不把其 Linux 内核代码编译进 Windows 引擎，MIT 许可保留 | 仓库检查 | read |

### L1 对象 D：F:\ 读取参数与块设备探测
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| D-1 | 设备/文件系统/扇区/队列参数写入证据（BusType=USB、4K簇、512逻辑/4096物理、CQ=0） | `ssd-f-probe-2026-12-17.log` | read |
| D-2 | 顺序读写 ≥80 MiB/s、随机 4K QD1 8–9 ms、QD16 峰值约 260 IOPS 可复现（3 轮中位） | 探测脚本输出 | cmd |
| D-3 | 4 KiB 单发顺序读与 ≥64 KiB 批量读差距被记录；I/O 设计必须批量 ≥64 KiB | 证据 + 代码常量审查 | read |
| D-4 | 探测文件清理干净（exists=False），不破坏 F:\ 现有数据 | 探测日志 | cmd |

### L1 对象 K：KV 页存储与恢复
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| K-1 | 页单位=4 KiB，文件/缓冲 4 KiB 对齐，块号=页号；元数据带前缀指纹 | 单测 + 审查 | cmd/read |
| K-2 | 写入/恢复逐字节一致（至少覆盖 0.8B 与 hy 一个 KV 切片、跨页边界） | 单测/证据 | cmd |
| K-3 | 前缀指纹不匹配时拒绝恢复并报错，不静默混用 | 负向单测 | cmd |
| K-4 | 顺序 append 写回吞吐 ≥70 MiB/s（1 MiB 批量，F:\ 实测 85 MB/s 的 80%），decode 默认零落盘 | microbench + 埋点 | cmd |
| K-5 | 恢复 512Ki token 级 KV 的实测耗时与 §4.4 同量级，允许报告“仅冷恢复可用” | 证据日志 | cmd |
| K-6 | 崩溃/短写/撕裂有显式错误或 epoch 拒绝，不产生可被当作有效恢复的半页 | 单测 | cmd |

### L1 对象 P：GPU paged KV 热池与预取
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| P-1 | VRAM paged KV arena 与现有连续 KV 数值逐位等价（先 0.8B 6 注意力层） | 对拍测试 | cmd |
| P-2 | 全局 LRU 池跨层/跨请求共享，命中/驱逐/写回计数可审计；活跃页不被驱逐 | 单测 + 埋点 | cmd |
| P-3 | prefill 预热后首 decode 的 SSD miss 数可测，且 decode 默认不触发同步盘读 | 埋点 + 证据 | cmd |
| P-4 | 8 GB 预算下 Tier0+paged KV+scratch ≤ 空闲−512 MiB，超限显式失败 | 预算埋点 | cmd |
| P-5 | 可选 I/O 后端接口（Windows 文件 / 未来 Linux NVMe）不改变上层页表语义 | 代码审查 | read |

## 6. 分期步骤（草案，待拍板）

- [ ] S0（已完成准备）：克隆 MFlashKV 到 `reference/MFlashKV`（commit `839b452`）；实测 F:\；
      落本蓝图与证据日志。
- [ ] S1：拍板硬件/存储角色（§7 Q1–Q4）；冻结 F:\ 参数写入 profile/证据。
- [ ] S2：`kv_arena` 文件格式 + Windows 块读写（先单测与 microbench：4 MiB 对齐、1 MiB 批量、
      Flush、短写/撕裂、清理）；Pass：D-1..4、K-1..6 的存储部分。
- [ ] S3：引擎 KV 快照落盘/恢复（先 0.8B，全 KV 逐位恢复 → 同一 prompt token 逐位一致）；
      默认 decode 不读写盘；Pass：K-2/K-3 + 0.8B 锚不变。
- [ ] S4：VRAM paged KV + 全局 LRU + prefill 预热（0.8B 先行，再接 hy-mt3）；Pass：P-1..P-4。
- [ ] S5：服务面接入（会话暂停/唤醒复用前缀 KV），更新申报书口径；Pass：L0-1..5。
- [ ] S6（条件触发）：若决定走真 MFlashKV/Linux+NVMe，另立跨平台蓝图与硬件清单，不复用本轮
      Windows 文件层结论。

## 7. 待用户拍板

1. **Q1 存储角色**：`F:\` 是外置 USB 盘（PHDD，85 MB/s、随机 4K 261 IOPS、非 NVMe）。
   确认它只做冷 KV/会话快照/容量层，还是仍希望把权重/热数据也放上去？（按 §4.4，
   热权重放上去会使 hy-mt3 掉到约 0.08 tok/s。）
2. **Q2 真 MFlashKV 路线**：是否要追求 GPU 直驱 NVMe 的 MFlashKV（需要 Linux、独立 NVMe
   控制器裸盘接管、CUDA Toolkit/DOCA 或国产加速器）？还是本轮只做 Windows 主机异步
   块层 + 4 KiB 页/全局 LRU/预取的设计借鉴？
3. **Q3 模型范围**：新架构面向现有 dense/SSM 模型（qwen35/hy-mt3，无稀疏 indexer，
   SSD 仅冷恢复/容量层），还是引入/训练带 MSA2 2-layer lookahead 的稀疏模型（才能发挥
   MFlashKV 的每 miss 一页 + 提前两层选块）？
4. **Q4 KV 格式**：是否允许把 KV 从 F32 改为 FP16/FP8/量化存储（容量和流量减半/四分之一，
   但需新的数值对拍与质量门）？页大小/每页 token 数随 dtype 变化需在 profile 固定。
