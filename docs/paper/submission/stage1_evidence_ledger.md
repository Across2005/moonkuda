# Gate A — MoonKUDA 证据四元组表、贡献清单与视觉方案

- 审核时点：2026-12-22（Gate A，尚未进入正文写作与文献池闭卷）
- 唯一数值来源：`E:\A3.8\release\moonkuda\docs\paper\MoonKUDA-paper-preparation.md`
- 源文件：65,119 B；SHA256 `CFC870423B4D7A2B7F732728CE7C2BAD216A44EFF748E0D5750920A95A4FBA49`；修改时间 2026-12-22T09:56:40
- 基线提交：`247eb4ee02e7b58a4ae17551e5a77f4304398ea3`（2026-12-22）
- 本件状态：待用户确认。未确认前不写 `main.tex`、不写 References、不建立文献池闭卷结果。

## 0. 读表约定

**类型**：

- `实测`：源文档明确为观测值；未另标 release 时均为 native debug。
- `实测派生`：由实测值经公式计算；必须写公式与输入 ID。
- `外推推算`：由串行退化或带宽上界推算，不是独立实测；正文只能写 projected / estimated / extrapolated。
- `计划未完成`：尚未实现或未测；只进 Limitations / Future Work。
- `修正（非测量）`：仅用于 README 历史残留的 174→176 更正，不参与性能证据。

**置信度**：

- High：有明确命令/提交/日志或公式，口径自洽。
- Medium：源文档汇总值、单次运行、跨版本、四舍五入后反推，或只有一个总表。
- Low：外推、计划项、缺逐次原始行，或同一指标存在冲突数字。

**稿件用法**：给出建议的英文表述或必须附带的限定语；不得绕过。

**本表覆盖边界**：覆盖所有拟入稿数字与所有关键口径冲突。源文档中不进入论文的仓库磁盘占用、README 行数、`docs/index.html` 字节数、tools 目录统计等，不在本表登记；若后续要写入正文，必须先补一行证据。

---

## 1. 代码、测试与工程规模

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| E-DEBUG | 除另标 release 外，性能数据均为 native debug / native-debug measurements unless explicitly marked release | default build type | 实测 | 每个性能表加 Build 列；主文写 “native debug, single machine” | 源文档抬头；§4.1 | High |
| E-176 | 测试套件 176/176 通过；其中 3 项 F: 盘块测试在无 F: 环境打印 SKIP 但计入通过 / 176 of 176 tests pass, with three F:-drive block tests conditionally skipped and counted as passing | 176/176; 30 test files; 6,244 lines | 实测 | “reported 176/176; three conditional F:-drive tests print SKIP and are counted as passing by the harness.” 不可只写 176/176 | §0；§1.1；§8.3；命令 `moon test --target native --no-parallelize` | High |
| E-README | README 的 174/174 是历史残留；以 E-176 的 176/176 为准 / README 174/174 is superseded by 176/176 | 174→176 | 修正（非测量） | 正文与 Data Availability 统一用 176/176；不复述 174/174，除非说明是旧 README | §8.3；README 历史段 | High |
| E-CODE-MB | MoonBit 代码合计 45,229 行 / 144 文件；其中 src 44,909 行 / 143 文件，ffi/ffi.mbt 320 行 / 1 文件 / MoonBit code totals 45,229 lines across 144 files | 45,229 lines; 144 files | 实测 | 说“MoonBit codebase”，不把 45,229 说成纯非测试控制面 | §0；§1.1；§9 | High |
| E-CODE-C | C stub 3,811 行 / 1 文件 / C stub is 3,811 lines in one file | 3,811 lines; 1 file | 实测 | 与 E-CODE-MB 同口径比较；注明含 reader/GGUF 反量化 | §0；§1.1；`ffi/moonkuda_stub.c` | High |
| E-RATIO | C 占 MoonBit+C 总行数 7.8%；非测试口径 8.9% / C accounts for 7.8% of MoonBit+C lines (8.9% non-test) | 7.8%; 8.9% | 实测派生 | 公式：3,811/(45,229+3,811)=7.77%；3,811/(38,665+3,811)=8.97%。正文写 “7.8% of the combined MoonBit and C source” | §0；§1.1 | High |
| E-ABI | `ffi/ffi.mbt` 暴露 99 个 `extern "C"` 原子函数 / 99 atomic extern-C entry points | 99 | 实测 | “99 extern-C entry points”，不说“99 个驱动 API” | §0；§1.1；§2.2；§5.1 | High |
| E-PTX | 引擎含 29 个 PTX 源文件、65 个 PTX 常量/生成器；字面 68 个 `.visible .entry`，含 32-token 生成器展开约 72 个入口 / 29 PTX sources, 65 constants/generators, 68 literal entries, about 72 device-kernel entries after expansion | 29; 65; 68; ~72 | 实测 | “29 PTX sources and 65 constants/generators”; 不把 ~72 当精确计数 | §0；§2.5；§5.4 | Medium |
| E-JIT | 内嵌 PTX 经 nvcuda.dll JIT 加载；`.version 8.0 / .target sm_90` 在 sm_120（RTX 5060 Laptop）上可执行；运行期不调用 nvcc/CUDA Toolkit / embedded PTX is JIT-loaded through nvcuda.dll; sm_90 PTX executes on sm_120 without CUDA Toolkit at run time | PTX 8.0; sm_90→sm_120 | 实测 | 写 “driver-only execution path”; 不说构建期零工具链；不推广到任意架构 | §2.2；§5.4；§7.1 | Medium |
| E-RULES | `moon check --target native --deny-warn` 0 error；`tools/check_l42_rules.py` 扫 113 个源文件 / 38,566 行，0 违规 / architecture-branch lint reports 0 violations over 113 files and 38,566 lines | 0 errors; 0 violations; 113; 38,566 | 实测 | 静态防回归证据；38,566 是 lint 口径，不与 E-CODE-MB 的 38,665 混用 | §0；§5.2；§6.2；§9 | High |
| E-LOGS | 证据日志 140 份 / 11,021 行；蓝图 36 份 / 140 dated logs and 36 blueprints | 140; 11,021; 36 | 实测 | Data Availability；“dated evidence logs” | §0；§1.1；§9 | High |
| E-COMMITS | 基线仓库 141 次提交，跨 13 个提交日（2026-12-06 至 2026-12-22） / 141 commits over 13 dates | 141; 13 | 实测 | 可写进 Data Availability 或省略；不是性能证据 | §1.3 | High |

## 2. 硬件与存储基线

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| E-HW | 测试平台：Windows；i7-14650HX（16C/24T）；RAM 15.7 GB；RTX 5060 Laptop；内部 NVMe E: / single Windows laptop with RTX 5060 Laptop | one machine | 实测 | 实验设置；所有结果限这一平台 | 源文档抬头；§3.1 | High |
| E-GPU | RTX 5060 Laptop 标称 8 GB；报告总显存 8,518,369,280 B（8.52 GB / 8,123 MiB）；启动时可用约 4.4–4.6 GB / 8 GB nominal, 8,518,369,280 B reported, 4.4–4.6 GB free at start | 8 GB; 8,518,369,280 B; 4.4–4.6 GB free | 实测 | 写 “nominal 8 GB”; 区分 total 与 free；不说 8 GB 全可用于权重 | 源文档抬头；§3.1 | High |
| E-RAM | 主机 RAM 15.7 GB；可用约 3–8 GB / 15.7 GB RAM, 3–8 GB available | 15.7 GB; 3–8 GB | 实测 | 支撑“不把整个模型常驻主机内存” | 源文档抬头；§3.1；§3.5 | High |
| E-D2D | D2D 实测：147.4 GB/s（128 MiB）与 137.9 GB/s（512 MiB）；源文档另有 “D2D peak 145–149 GB/s” 摘要 / size-specific D2D is 147.4 and 137.9 GB/s, while the text also reports a 145–149 GB/s interval | 147.4; 137.9; 145–149 | 实测 | 两者并存并加脚注；不静默选一个。用 “reported interval” 指 145–149 | §3.1 对 §4.2 / §4.4 | Low |
| E-H2D | Pinned H2D 26.4 GB/s / pinned host-to-device bandwidth is 26.4 GB/s | 26.4 GB/s | 实测 | 说明主机侧供给远低于设备内带宽 | §3.1 | High |
| E-NVME | E: NVMe：单线程随机切片约 0.7 GB/s；8–16 线程 × 256 KiB–1 MiB 约 2.4–3.0 GB/s；页缓存偏暖约 5 GB/s / single-thread about 0.7 GB/s, 8–16 threads 2.4–3.0 GB/s, warm page cache about 5 GB/s | 0.7; 2.4–3.0; ~5 GB/s | 实测 | 用于 I/O-bound 判定；注明页缓存口径可偏暖 | §3.1；§4.1 | Medium |
| E-HDD | 已退出的 F: USB HDD：顺序读 77–88 MB/s、4K 随机约 261 IOPS，比 E: 多线程切片慢约 30–37× / retired USB HDD is 30–37× slower | 77–88 MB/s; 261 IOPS; 30–37× | 实测 | 仅用于解释为什么退出热路径；主文可省略 | §3.1；§7.1 | Medium |

## 3. 容量、缓存与预算

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| E-RANGE | 在 8 GB 机器上跑通 9.12–21.27 GB 的多个模型族 / models from 9.12 to 21.27 GB run on the 8 GB machine | 9.12–21.27 GB | 实测 | 主贡献的容量范围；来自模型文件大小，不是显存占用 | §0；§3.3；§7.2 | High |
| E-GEMMA | Gemma4 26B-A4B QAT：文件 14,439,363,264 B；Tier0 1,577,172,088 B；Tier1 预算 4,713,349,120 B；每 token 活跃专家 802,897,920 B / Gemma4 file 14.44 GB, Tier0 1.577 GB, Tier1 budget 4.71 GB, active experts 802.9 MB per token | 14.44 GB; 1.577 GB; 4.71 GB; 802.9 MB/token | 实测 | Table 3；区分 file / Tier0 / active bytes | §3.3 | High |
| E-KV | Gemma4/MedGemma KV 为 450,560 B/position；kv_cap=64 时 28,835,840 B；kv_cap=521 时 234,741,760 B / KV costs 450,560 B per position | 450,560 B/pos; 28.8 MB; 234.7 MB | 实测派生 | 公式：25×(2×8×256×4)+5×(2×2×512×4)=450,560 B；写公式 | §3.4 | High |
| E-SCRATCH | Gemma4 家族 prefill scratch：n=64 为 16,539,648 B（15.77 MiB）；n=512 为 125,378,560 B（119.57 MiB）；均登记并释放 / prefill scratch is 15.77 MiB at 64 tokens and 119.57 MiB at 512 | 15.77; 119.57 MiB | 实测派生 | 支撑 512-token 在 8 GB 卡可分配；是公式与分配实测 | §3.4 | High |
| E-MED | MedGemma 2 26B-A4B Q4_K_M：文件 16,392,451,136 B；Tier0 2,578,676,856 B；Tier1 预算 3,727,687,680 B；每 token 活跃专家 862,371,840 B / MedGemma file 16.39 GB, Tier0 2.58 GB, Tier1 3.73 GB, active 862.4 MB/token | 16.39 GB; 2.579 GB; 3.73 GB; 862.4 MB/token | 实测 | Table 3 | §3.3 | High |
| E-MEDKV | MedGemma kv_cap=521 时 KV 234,741,760 B，Tier1 预算 3,398,434,816 B；32-token 运行 Tier1 3,727,527,936 B / at kv_cap 521, KV is 234.7 MB and Tier1 budget drops to 3.40 GB | 234.7 MB; 3.40 GB | 实测 | 展示 KV/专家缓存此消彼长；不把 3.40 与 3.73 当矛盾 | §3.2；§3.3；§3.4 | High |
| E-MINI | MiniCPM5-15B-A2.5B + DSpark：target 9,115,883,936 B；draft 862,445,472 B；target 静态约 754 MB、draft 静态约 796 MB，合计约 1.55 GB / MiniCPM5 target 9.12 GB plus 0.86 GB draft, about 1.55 GB combined static state | 9.12 GB; 0.862 GB; ~1.55 GB static | 实测 | Table 3；合计文件约 9.98 GB（派生）；Tier0 用 1.55 GB | §3.3 | High |
| E-MINIT1 | MiniCPM5 DSpark Tier1 预算 4,876,926,976 B；填充 4,852,580,352 B；evictions=0；target-only 填充 4,601,438,208 B；主机 GIDX 活跃 1,634,887,680 B/token / DSpark fills 4.85 GB of a 4.88 GB Tier1 budget with zero evictions | 4.88 GB; 4.85 GB; 0 evictions; 1.635 GB/token | 实测 | 支撑 LRU 命中与容量；注意 4.88 是预算，不是文件 | §3.3 | High |
| E-HY | Hy-MT3-30B-A3B：文件 19,502,694,048 B；Tier0 约 2.33 GB；top-8 专家约 1.064 GB/token；总活跃流量约 3.4 GB/token / Hy-MT3 file 19.50 GB, Tier0 2.33 GB, about 3.4 GB active traffic per token | 19.50 GB; 2.33 GB; 1.064 GB; 3.4 GB/token | 实测 | 作为 I/O 受限案例；3.4 GB/token 是活跃流量，不是文件 | §3.3；§4.2 | High |
| E-QWEN4 | Qwen4-35B-A3B：两分片共 21,272,334,624 B（21.27 GB）；Tier0 1.464 GB；活跃专家约 0.25 GB/token；SSM 状态 60 MiB / Qwen4 file 21.27 GB, Tier0 1.464 GB, active experts about 0.25 GB/token | 21.27 GB; 1.464 GB; 0.25 GB/token; 60 MiB | 实测 | 最大容量案例；证明 21.27 GB 模型可跑 | §3.3；§4.2 | High |
| E-NAN | Nanbeige Q8_0：导出 4,430,832,320 B；GPU 常驻 alloc 3,893,874,692 B；强制 17/22 时流式读取 1,521,008,640 B/token；KV 360,448 B/token；pinned 槽 304,201,728 B / Nanbeige Q8 uses 3.89 GB of resident allocations and streams 1.52 GB per token when forced to 17 of 22 layers | 4.43 GB; 3.894 GB; 1.521 GB/token; 360,448 B/token | 实测 | 带宽锚点与 A/B | §3.3；§4.2 | High |
| E-QWEN38 | Qwen3.8-0.8B：F32 MKW1 快照 3,009,588,950 B；设备测试 284 张量共 800,881,920 B 原始量化字节驻留，回读 0 差异 / 0.8B F32 snapshot is 3.01 GB; device test keeps 800,881,920 B in 284 tensors with zero read-back differences | 3.01 GB snapshot; 800.88 MB resident; 284 tensors; 0 diff | 实测 | Table 3 用 3.01 GB 文件与 0.80 GB 设备驻留；字节级校验 | §3.3；§6.2；§7.2 | High |
| E-BUDGET | Tier1 预算规则：Gemma4/MedGemma 为 min(free_VRAM−768 MiB, 5.6 GB)；MiniCPM5 cap 5.2 GB；实测预算随 KV 与空闲显存波动 3.4–4.71 GB / Tier1 budget is min(free VRAM minus 768 MiB, cap) | 768 MiB reserve; 5.2/5.6 GB caps; 3.4–4.71 GB observed | 实测 | 写清 reserve 和 cap；不要把预算写成固定值 | §3.2；§3.3；§7.1 | Medium |
| E-TIER2 | Tier2 pinned host LRU 默认预算 300,000,000 B / 300 MB default Tier2 budget | 300 MB | 实测 | 四级缓存的 Tier2 参数 | §3.2；§3.5 | High |
| E-PIN | reader pinned 槽：Gemma4 64×2,293,760 B≈140 MiB；MiniCPM5 256 槽单次 216.0 MiB；构建 staging Gemma4 32 MiB / MiniCPM5 224 MiB target + 72 MiB draft | 140 MiB; 216 MiB; 32/224/72 MiB | 实测 | 说明主机侧峰值管理；可放正文或附录 | §3.2；§3.5 | High |

## 4. 运行效率、消融与诊断

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| E-NAN48 | Nanbeige Q8 22/22 层常驻，注意力融合后 48.75 ms/token（20.5 tok/s）；融合前 113.4 ms/token（8.8 tok/s）；每 token launch 约 9,200→840 / attention fusion reduces Nanbeige decode from 113.4 to 48.75 ms per token | 48.75 ms; 20.5 tok/s; 113.4 ms | 实测 | 主带宽锚点；注明 native debug、单机 | §4.2；§4.4；§6.4 | High |
| E-BW | Nanbeige 每 token 读 7.23 GB 设备权重，48.75 ms 对应约 148 GB/s / the 48.75 ms decode implies about 148 GB/s of effective device bandwidth | ~148 GB/s | 实测派生 | 公式：7.23 GB / 0.04875 s ≈148.3 GB/s；写 “effective bandwidth computed from …”，不写 “measured 148 GB/s D2D” | §4.2；§4.4；§6.5 | Medium |
| E-NAN17 | Nanbeige 强制 resident=17/22，5 层流式：414–457 ms/token（2.2–2.4 tok/s）；有效 3.2–3.7 GB/s / streaming five of 22 layers takes 414–457 ms per token | 414–457 ms; 2.2–2.4 tok/s; 3.2–3.7 GB/s | 实测 | 与全常驻形成 A/B；页缓存偏暖，注明 | §4.2；§4.4 | Medium |
| E-NANHOST | Nanbeige host 对照：Q8 GIDX 约 55.3 s/token；F32 MKW1 约 42.2 s/token / host baselines are about 55.3 s/token for Q8 and 42.2 s/token for F32 | 55.3 s; 42.2 s | 实测 | 只作设备加速对照；构建类型若未标，不能与 debug 精确比较 | §4.2 | Medium |
| E-Q38DEV | Qwen3.8-0.8B 设备路径：prefill 3 token 16 ms + decode 16 token 172 ms，折合 10.75 ms/token、93 tok/s / device path reaches 10.75 ms/token (93 tok/s) | 10.75 ms; 93 tok/s | 实测 | 小模型设备路径上限参考；不是主要卖点 | §4.2 | High |
| E-Q38HOST | Qwen3.8-0.8B host：release 0.319 tok/s；debug 0.145 tok/s；GPU 档与强制 CPU 档曾同为 0.31220 tok/s / host release 0.319 tok/s, debug 0.145 tok/s | 0.319; 0.145; 0.31220 tok/s | 实测 | 分列 build；不能把 0.319 与 debug GPU 数值组 A/B | §4.2 | Medium |
| E-P64 | MedGemma 64-token prefill（max_new=1）：P2 8,063 ms；P3a 3,844 ms；P3b 3,344 ms；P3c 3,063 ms / 64-token prefill drops from 8,063 ms at P2 to 3,063 ms at P3c | 8,063; 3,844; 3,344; 3,063 ms | 实测 | 主消融表；全部 native debug | §4.3；提交 87c8f82、1e4862b、31c7a2b、247eb4e；日志 l45-p2-batch-prefill、l45-p3-batch-gemv、l45-p3-flash-attn、l45-p3-batch32 | High |
| E-P512 | MedGemma 512-token prefill：P3a 16,172 ms；P3b 12,453 ms；P3c 7,437 ms / 512-token prefill drops from 16,172 ms at P3a to 7,437 ms at P3c | 16,172; 12,453; 7,437 ms | 实测 | 主消融表；P0 512 无实测，不得写 14× achieved | §4.3；提交 1e4862b、31c7a2b、247eb4e；日志 l45-p3-* | High |
| E-EXTRA | P0 串行基线为外推：64-token ~13,400 ms（约 206 ms/forward × 65）；512-token ~105,000 ms（512+1） / projected serial baselines are about 13.4 s and 105 s | 13,400; 105,000 ms | 外推推算 | 必须写 projected；给出公式；不参与实测加速比；可用作背景 | §4.1；§4.3；提交 89d14c3/a44c24a | Low |
| E-GEN32 | 生成阶段：MedGemma 32-token P0 10,015 ms → P3c 8,250 ms；8-token P2 3,703 → P3a 3,593 → P3b 3,422 → P3c 3,187 ms / 32-token generation falls from 10,015 to 8,250 ms; 8-token from 3,703 to 3,187 ms | 10,015; 8,250; 3,703; 3,593; 3,422; 3,187 ms | 实测 | 避免把 prefill 收益误写成 decode 大幅提升 | §4.3 | High |
| E-SPEED | 同 build、实测阶段间的加速：64-token P2→P3a 2.10×，P2→P3c 2.63×；512-token P3a→P3b 1.30×，P3a→P3c 2.17×，P3b→P3c 1.67× / measured same-build speedups are 2.63× at 64 tokens and 2.17× at 512 tokens | 2.10×; 2.63×; 1.30×; 2.17×; 1.67× | 实测派生 | 用这些作为主加速比；公式写分子分母 | §4.3；§4.5 | High |
| E-SPEEDEXT | 相对串行外推的 64-token ~4.4× 与 512-token ~14.1× 是外推比值 / the 4.4× and 14.1× ratios are relative to projected baselines | 4.4×; 14.1× | 外推推算 | 只能写 “projected speedup relative to a projected serial baseline”；可整段删除 | §4.3；§4.5 | Low |
| E-MISS64 | MedGemma 64-token：misses=3,306；evictions=1,235；miss_bytes=5,939,586,048 B（5.94 GB）；3,063 ms 对应有效读取约 1.94 GB/s / 64-token prefill moves 5.94 GB of misses and sustains about 1.94 GB/s | 5.94 GB; 1.94 GB/s | 实测派生 | 支撑 I/O-bound；公式 miss_bytes/gen_ms；接近 NVMe 2.4–3.0 GB/s | §4.4；日志 l45-p3-batch32 | High |
| E-MISS512 | MedGemma 512-token P3a：misses=3,790；miss_bytes=6,809,144,320 B（6.81 GB）；16,172 ms 对应有效 0.42 GB/s / at P3a the 512-token case sustains only 0.42 GB/s | 6.81 GB; 0.42 GB/s | 实测派生 | 支撑 compute/launch-bound；不是 I/O 上限 | §4.4 | High |
| E-DECODE | P0 32-token MedGemma：hits1=14,254；misses=3,506；evictions=1,431；hit1=80.3%；first_miss 理论上限 82.0%；replay_miss=308 / Tier1 hit rate is 80.3% against an 82.0% first-miss ceiling | 80.3%; 82.0%; 308 replay | 实测 | 说明缓存策略收益接近上限，转向 prefill；公式 | §4.4 | High |
| E-LFU | LFU 退化：hit 77%、replay_miss 752；pair-aware 与 plain LRU 计数相同（0 收益） / LFU drops to 77% and pair-aware counting gives no gain | 77%; 752; 0 gain | 实测 | 失败案例；不要写成改进 | §4.4；§6.3 | Medium |
| E-GEMMA4 | Gemma4 QAT：4-token 生成 P2→P3c 2,375→2,125→1,984→1,390 ms；64-token P3a→P3c 4,687→4,765→4,625 ms；64-token miss_bytes 6,098,678,784 B / Gemma4 64-token prefill stays near 4.6 s because it reads 6.10 GB of unique experts | 2,375→1,390 ms; 4,625 ms; 6.10 GB | 实测 | 证明“同架构多量化”与 I/O 主导；输出 token 不变 | §4.3；§4.4；日志 gemma4-gpu-2026-12-21 | High |
| E-MINI25 | MiniCPM5 target 32-token 4,266/4,391 ms（7.3–7.5 tok/s）；DSpark 3,375/3,359 ms（约 9.5 tok/s），快 21–24%；8-token 1,484 vs 1,813 ms；12+4 1,438 vs 2,046 ms / DSpark improves 32-token latency by 21–24% | 4,266/4,391; 3,375/3,359; 21–24% | 实测 | 主多模型结果；两值是同会话区间 | §4.2；日志 l44-minicpm5-dspark-gpu-* | High |
| E-MINI25B | MiniCPM5 DSpark build 1,375 ms（原 1,640–1,755 ms）；DSpark Tier1 4.85 GB、evictions=0；构建后 free 5,419 MiB / build time falls to 1,375 ms with zero evictions | 1,375 ms; 5,419 MiB | 实测 | 说明预算/reader 调整收益；可放正文 | §4.2 | Medium |
| E-Q4SPEED | Qwen4exp 35B-A3B：host 34.2 s/token → GPU 0.30–0.47 s/token（2.1–3.4 tok/s）；约 70–110×；syncs 1,465→585；L39 0.97–1.39 s → L40 0.30–0.47 s / Qwen4exp drops from 34.2 s to 0.30–0.47 s per token on this machine | 34.2 s; 0.30–0.47 s; 70–110×; 1,465→585 | 实测 | 写清“single stream, this host/GPU”; 70–110× 是区间推导，注明公式 | §4.2；§7.2；日志 l37/l38/l39/l40-* | Medium |
| E-HYSPEED | Hy-MT3-30B-A3B 在 8 GB 卡上 2.91 tok/s（344 ms/token）；受 E: 读链与 1.064 GB/token 专家流量限制 / Hy-MT3 reaches 2.91 tok/s on the 8 GB machine | 2.91 tok/s; 344 ms | 实测 | 作为 I/O 受限证据；不说 GPU 上限 | §4.2；§3.3 | High |
| E-STRONG | Hy-MT3 在 0.96 TB/s 带宽下的上界约 280 tok/s 是推算值，非实测 / projected bandwidth ceiling of about 280 tok/s at 0.96 TB/s | ~280 tok/s | 外推推算 | 只可写 “an estimated upper bound of about 280 tok/s under an assumed 0.96 TB/s”; 不写 measured；可整段删除 | §4.2 注 | Low |
| E-GEMMA4B | Gemma4 QAT 4-token 生成 1.39–2.38 s（跨版本/热态）；64-token prompt prefill 4.625 s（max_new=1） / Gemma4 4-token generation ranges from 1.39 to 2.38 s | 1.39–2.38 s; 4.625 s | 实测 | 说明热态/页缓存抖动；用区间不写单点 | §4.2；§4.3 | Medium |
| E-JITTER | 同设备/模型多次运行受页缓存、GPU 热态、桌面占用影响，波动约 10–30% / run-to-run variation is about 10–30% | 10–30% | 实测 | Threats to Validity；每个主结果附区间或注明单次 | §4.1；§8.3 | Medium |

## 5. 正确性与验证

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| E-COR-Q5 | Q5_0 真实块三方对拍：oracle vs host 0 差异，device vs oracle 0 差异；`Q5_0REALBLOCK oracle_vs_host=0 device_vs_oracle=0`；`FUSEDREL maxrel=0` / the Q5_0 real-block test has zero host-vs-oracle and device-vs-oracle difference | 0 diff | 实测 | 支撑量化块几何与反量化正确 | §6.2；§6.3 | High |
| E-COR-TOK | 端到端 greedy token 对齐：Gemma4 QAT 4-token [9079,236761,107,100]；64-token [7001]；512-token 模式延续 [5279]；MiniCPM5 [8181,350,220,608]；Nanbeige [13,13]；hy-mt3 与 llama.cpp 逐 token 一致（唯一分歧为 logit 差 0.033 的近附加平局） / greedy outputs match oracle token-for-token, with one near-tie exception for hy-mt3 | listed outputs; 0.033 logit gap | 实测 | Table 5；必须写明“near-tie exception”，不能写全部完全一致 | §6.2；§7.2 | High |
| E-COR-CONTRACT | 自洽性契约 C1–C5 覆盖角色/维度、反量化回放、路由/结构、输出有限性、生成确定性/可读性；未定义项显式 SKIPPED / self-check contract C1–C5 with explicit SKIPPED entries | C1–C5 | 实测 | 正确性方法；说明 SKIPPED 不是 PASS | §2.1；§6.2；§7.2 | High |
| E-COR-BYTE | 权重字节直传并回读逐字节对比：0.8B 284 张量 800,881,920 B 回读 0 差异；KV/SSM 状态分配有回读测试 / byte-level read-back shows zero difference for 800,881,920 B | 0 diff | 实测 | 支撑“raw bytes”路径；与 E-QWEN38 共用 | §6.2；§3.3 | High |
| E-COR-DSPARK | MiniCPM5 + DSpark 32-token：proposals=11、accepted=20、forwards=38；输出与 target-only 逐 token 一致 / 32-token DSpark run reports 11 proposals, 20 accepted tokens and 38 target forwards | 11; 20; 38 | 实测 | 说明投机解码正确性；不把 accepted 20 当 20 个 proposal | §7.2 | Medium |

## 6. 计划未完成与边界（不得写成结果）

| ID | 论断（中文 / 英文稿用表述） | 数值与单位 | 类型 | 稿件用法 | 证据锚点 | 置信度 |
|---|---|---|---|---|---|---|
| U01 | KV 分页（P4）未实现；4K 上下文若 flat KV 需约 1.72 GiB，会挤压专家缓存 / device-side KV paging (P4) is not implemented | 1.845 GB at 4K (calculated) | 计划未完成 | Limitations；4K KV 数字标注计算值，不是已分配结果 | §3.4；§8.3；§8.4 | Low |
| U02 | >1024 token 的 SWA window 边界未用真实长 prompt 实测；当前最长 512 token / SWA behavior beyond 1024 tokens is untested | max 512 tested | 计划未完成 | Threats；不声称长上下文支持 | §4.1；§8.3 | High |
| U03 | Qwen4exp QSA 长上下文 pos≥4 未实现 / QSA long-context positions are not implemented | pos≥4 pending | 计划未完成 | Limitations；Qwen4exp 结果限短上下文 | §7.2；§8.3 | High |
| U04 | Gemma4 PLE 与 shared KV 未支持；当前要求 PLE=0、shared_kv=0 / Gemma4 PLE and shared-KV paths are unsupported | unsupported | 计划未完成 | Limitations；说明 Gemma4 家族结果限该配置 | §7.2；§8.3 | High |
| U05 | 最新 GPU CLI 未接入 HTTP 服务；服务面仍是旧路径 / the newest GPU CLI is not wired into the HTTP service | not covered | 计划未完成 | Limitations；不写“serving at scale” | §7.2；§8.3 | High |
| U06 | 未做全量 release 基线；主表是 native debug / no full release baseline | not measured | 计划未完成 | Threats；不把 debug 数据外推为发布性能 | §4.5；§8.3；§8.4 | High |
| U07 | 强卡 roofline 未实测；所有强卡数值只有推算上界 / no high-end GPU roofline measurements | not measured | 计划未完成 | Future Work；E-STRONG 只作估计 | §8.3；§8.4 | High |
| U08 | 跨模型统一接口（P5）与并发/连续批处理服务未完成 / cross-model P5 unification and concurrent serving are not evaluated | not evaluated | 计划未完成 | Future Work；不声称多租户吞吐 | §8.4 | High |

---

## 7. 第 2 阶段贡献清单

### 7.1 一句主贡献（可直接进 Introduction 末段）

> We present MoonKUDA, an LLM inference engine whose model-aware control plane is written in MoonBit, whose device access is reduced to a 3,811-line C ABI stub, and whose four-tier weight hierarchy makes models of 9.12–21.27 GB executable on a nominal 8 GB consumer GPU.

### 7.2 三条可证伪子贡献

#### C1 — Language and ABI boundary

- **Claim.** MoonBit hosts the model-aware control plane: scheduling, sampling, sequence and KV bookkeeping, weight indexing, execution policy, and HTTP/workbench logic. The C side is a 3,811-line stub exposing 99 atomic `extern "C"` entry points for driver loading, kernel launch, memory operations, pinned reader slots, file I/O, and GGUF dequantization.
- **Support.** E-CODE-MB, E-CODE-C, E-RATIO, E-ABI, E-176, E-RULES.
- **Falsifier.** A model-aware policy (routing, sampling, KV accounting, execution selection) must reside in C, or the C stub must own model state, or the reported 99-entry boundary misstates the implemented interface.
- **Likely reviewer objection.** “LOC ratio is not semantic ownership; 3,811 lines of C is still a big stub.” Response: do not argue from LOC alone; enumerate the boundary functions and point to MoonBit modules and tests (E-ABI, E-176, E-RULES). Concede that C still contains reader threads and GGUF dequantization; do not claim zero C or “C has no control flow.”
- **Do-not-overclaim.** “Zero C,” “all code in MoonBit,” “C is only a syscall shim,” or “language purity guarantees performance.”

#### C2 — Driver-only PTX JIT path

- **Claim.** At run time, device kernels are loaded directly as PTX through `nvcuda.dll`; the execution path does not require CUDA Toolkit or `nvcc`. PTX targeting `sm_90` was JIT-executed on the `sm_120` RTX 5060 Laptop.
- **Support.** E-PTX; source §2.2, §5.4, §7.1; `ffi/ffi.mbt`, `ffi/moonkuda_stub.c` (anchor names; no new numbers).
- **Falsifier.** The tested execution path requires `nvcc`/CUDA Toolkit at run time, or the `sm_120` JIT path cannot be reproduced from the committed PTX path.
- **Likely reviewer objection.** “PTX is still hand-written and target-specific; this is not portability.” Response: agree; the claim is driver-only execution, not portable high-level kernel generation. PTX is partly string-metaprogrammed; C stub still requires a host C compiler and the NVIDIA driver.
- **Do-not-overclaim.** “Zero build toolchain,” “vendor-independent,” “arbitrary GPU portability,” or “MoonBit generates optimal kernels automatically.”

#### C3 — Capacity engineering and bottleneck diagnosis under 8 GB

- **Claim.** Direct GIDX indexing of GGUF plus a four-tier weight hierarchy (Tier0 resident VRAM, Tier1 expert LRU, Tier2 pinned host LRU, Tier3 file) makes models from 9.12 to 21.27 GB executable on a nominal 8 GB GPU; instrumented miss bytes per unit time separate I/O-bound from compute/launch-bound regimes, and token-identical outputs act as an optimization guardrail.
- **Support.** E-RANGE, E-GEMMA, E-MED, E-MINI, E-HY, E-QWEN4, E-NAN, E-P64, E-P512, E-BW, E-MISS64, E-MISS512, E-SPEED, E-COR-TOK.
- **Falsifier.** The 21.27 GB case cannot complete under the reported 8 GB/free-memory envelope, or the measured miss bytes and A/B runs do not discriminate the two regimes (for example, 64-token remains compute-bound at 5.94 GB misses and ~1.94 GB/s).
- **Likely reviewer objection.** “Single machine, debug build, no head-to-head throughput comparison with llama.cpp/Ollama, and no release baseline.” Response: frame the result as feasibility and diagnosis, not throughput leadership; use measured same-build stage factors (2.63× at 64 tokens, 2.17× at 512 tokens), not the projected 4.4×/14.1×; disclose single-machine, single-stream, debug-only scope. Do not claim state-of-the-art.
- **Do-not-overclaim.** “Faster than llama.cpp/Ollama,” “8 GB is sufficient for any 21 GB model,” “14× measured speedup,” or “production serving throughput.”

### 7.3 明确丢弃

- 写作可转化性
- “MoonBit 很优雅”一类无证据语言评价
- 没有同机同口径实测支撑的性能优越性
- 把 13.4 s / 105 s 或 280 tok/s 写成 measured 的任何句子

---

## 8. 视觉方案与 Gate A 小样

见同目录 `visual_plan.md`；两张小样：

- `figures/preview/prefill_sample.png`：高清数据图样张（4,000×2,400，600 dpi 元数据，native debug，P0 外推以独立斜线/空心柱标注）。
- `figures/preview/architecture_concept_white_model.png`：3D 概念架构白模样张（由 build123d 参数化模型生成，STEP/GLB 与生成脚本在 `figures/source/`，图注须写 conceptual / not to scale）。
