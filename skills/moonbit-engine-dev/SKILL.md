---
name: moonbit-engine-dev
description: 在 MoonBit 中开发、调试、验收本地大模型推理引擎：接入新模型架构、补量化反量化与 MoE 路由、定位 FFI 与数值缺陷、做 GPU 与访存优化、开展用户主机硬件上限与代码优化上限探索、建立自洽性验收契约、暴露 HTTP 服务面、做全仓库审查与解析器/资源生命周期加固；也用于长程任务拆分、子 Agent 派工、双远端交付与文档同步，以及查 MoonBit 语言语义与工具链命令（suberror/raise、可见性、#derive、import 规则、moon 子命令）。触发分支：MoonBit 引擎、mbt 前向、GGUF、GIDX、MoE 路由、PTX kernel、量化反量化、selfcheck 契约、推理服务与算子优化、硬件上限、Roofline、访存/带宽/显存/launch 上限、优化天花板、主机环境探测、Agent 拒绝/偷懒校验、全仓库审查、解析器/二进制加固、资源泄漏、长程构建、skill 升级、文档同步、GitLink/GitHub 交付、MoonBit 语法与命令。
agent_created: true
---

# MoonBit 引擎开发

> 一次引擎改动 = 一条可复现、可验证的闭环。方法是通用的（tight loop、tracer bullet、seam、spec/ticket/brief、发布闸门），落点是 MoonBit 特有的（单包布局、GIDX 直连、专家切片反量化、C1-C5 契约、PTX 与 sim 孪生）。

**四条铁律**：
1. 一次只改一个变量。
2. 没有基线不谈优化。
3. 构建通过不等于功能通过。
4. **没有「用户主机实测数据 + 实际代码路径 + 量化上界推导/实验」三者，禁止断言「方向无收益 / 不值得做 / 已到硬件上限 / 无法优化」。**

审查时先自动化扫描全仓、再定向精读；交付以门禁实测、生成文档和远端默认分支全部同步为准。

## 0. 边界

- 本 skill 只管引擎面：MoonBit 源码、C ABI、权重路径、算子、服务与验收，以及面向用户主机环境的硬件/代码优化上限探索。
- 通用工程方法已内联在本 skill 与 references 中，不依赖任何外部插件即可执行。
- 所有结论必须区分：**实测** / **基于代码与主机数据的推导** / **假设或未验证**。不得把假设写成上限。

## 1. 开工探测（每个任务一次）

### 1.1 先探主机（根据用户主机环境开发）

先运行 `scripts/host_probe.py`（或等价命令）把主机档位记入会话 scratch / 证据日志，再决定路径。不要凭记忆假设用户的 GPU/显存/磁盘：

```bash
python3 scripts/host_probe.py            # OS / CPU / RAM / GPU / VRAM / 磁盘 / moon 版本
python3 scripts/host_probe.py --json     # 机器可读，便于脚本计算上限
```

必填主机画像：OS、CPU 核数、RAM 容量/可用、GPU 型号、VRAM 总量/空闲、驱动版本、磁盘类型（NVMe/HDD/外置）、可用空间、MoonBit 工具链版本。若主机无 GPU 或驱动，明确记录并走 CPU sim 路径；若权重不在本机，记录缺失项与最小验证范围。

档位直接影响策略：
- **8 GB 级消费 GPU**：容量是硬约束，优先 Tier0 常驻 + WeightPlane 流式 + 预取/缓存；先算容量账本与每 token 流量，再谈 kernel 微调。
- **16–24 GB**：可扩大常驻层/专家缓存/KV 容量，优先减专家回源与 paged KV/上下文容量。
- **32–48 GB+ / 数据中心**：显存容量可能不再是主瓶颈，瓶颈转向主机编排、kernel launch/sync、tensor-core/WMMA、并发批处理与计算/带宽比。
- **NVMe vs HDD**：流式专家路径的带宽上界差 30× 以上；必须实测顺序/随机读，不能只按接口名猜。
- **CPU-only / sim**：用 CPU sim 验语义与契约；性能结论只能用于该 CPU 环境，不得外推 GPU 上限。

### 1.2 再探工程与工具链

1. `python3 scripts/build_probe.py <project_dir>`：包布局、产物路径、根目录散落源码数、harness 命令、大文件。
2. 读 `moon.mod`、`moon.pkg`、`README.md` 与相关 `.mbt`；读项目自带工作日志与既有证据日志（历史实测优先于记忆）。
3. `git status -sb`、`git log --oneline -3`：用户未提交改动先保留，不顺手整理。
4. 服务若在跑，先停掉再构建（exe 被占用会伪装成构建失败）：用项目自带开关脚本。
5. 确认工具链版本（`moon version`）；跨包接口变动用 `moon info` 刷新 `.mbti`，格式用 `moon fmt --check` 兜门禁。
6. 存在项目自带契约（如 `selfcheck`）时，以它为验收口径，不另立一套。
7. 审查优先用 MoonBit 原生工具：`moon check --target native --deny-warn`、`moon ide analyze [pkg]`、`moon ide outline` / `workspace-symbols` / `peek-def` / `find-references`、`moon test --outline`；再用人工/子 Agent review 补语义与并发问题。
8. 双远端/默认分支先探明：`git ls-remote origin`、`git ls-remote gitlink` 要列出 HEAD 与所有 heads；GitLink 默认分支可能是 `master`，只推 `main` 会出现「代码/README 已推但仓库首页仍是旧版」。推送后同步默认分支并验证远端 raw 内容。
9. 长测试用后台 job 且输出流式可见（`stdout=Inherit`），不要用 `Collect` 把整场测试塞进管道；不要并发跑 `moon check/build/test`（争用 `_build`/exe），旧 job 先停再重跑。
10. 全库审查前先写可复用扫描脚本放会话 scratch（PTX 寄存器审计、边界/资源分配模式、文档陈旧词与路径存在性、环境变量对照）；上下文压缩后脚本仍能复跑，不依赖记忆。

**完成判据**：能用一句话说清「用户主机档位是什么、入口在哪、产物在哪、权重从哪来、契约在哪、谁在调用我改的东西、当前硬件/代码上限大概在哪」。

## 2. 分型路由

| 目标 | 读这份 | 主词 |
| --- | --- | --- |
| 写新功能、接新架构、改权重路径 | `references/workflow.md` | tracer bullet |
| 报错了、数值不对、反复失败 | `references/debugging.md` | tight loop |
| 审改动、定风险级别、决定是否合入 | `references/bug-review.md` | 双轴 review |
| 拆大任务、派子 Agent、写工单 | `references/planning.md` | spec / ticket / brief |
| 定模块边界、决定 seam 放哪 | `references/architecture.md` | seam / depth |
| 提速、降显存、**硬件上限/优化上限探索** | `references/operators.md` + `references/hardware-ceilings.md` | 性能预算 / Roofline / ceiling |
| 用户问「这个方向有没有意义/能不能优化/为什么慢」 | `references/hardware-ceilings.md` + `references/operators.md` | 代码路径 + 主机数据 |
| 写 MoonBit 代码、拿不准语言语义或命令 | `references/moonbit-language.md` | 语言语义 |
| 全库审查、解析器/PTX/资源泄漏专项 | `references/bug-review.md` + `references/quality-gates.md` | 自动扫描 + 定向精读 |
| 长程构建、批量修改、文档与双远端同步 | `references/workflow.md` + `references/planning.md` | 证据日志 / 默认分支 |
| 验收、发布、服务面 | `references/quality-gates.md` | gate |

## 3. 闭环 A：开发与接新架构

1. **继承现场**：定位入口、调用者、权重布局、既有测试与 harness；接口或数据格式变动时同时列出生产者、消费者、缓存与旧数据迁移。
2. **定判据**：先写能区分对错的判据（有限性、RMS 有界、top-k 归一、token 区分度、切片可重放），再写实现。
3. **垂直切片**：一条 slice 从入口穿过全部层到可观测结果，独立可验证；每条 slice 一次只引入一个新行为。
4. **契约先行**：新架构若不满足既有契约，明确写 SKIPPED 并说明原因，不硬套别的架构的张量名断言。
5. **分层验证**：`moon check` → `moon test` → `moon build` → 项目 harness → 真实权重端到端；每层单独记录命令、退出码与结论。

**完成判据**：每一层都有命令与退出码；端到端结果可复现（同一输入两次输出一致）。

## 4. 闭环 B：排错

核心是 **tight loop**：一条能对这个 bug 变红的命令。

1. 先造 loop（单测、单命令 harness、curl、独立对拍脚本、差分或二分），并让它**变红**。
2. 红了再最小化：砍输入、砍调用方，一次砍一个，直到每块都承重。
3. 列出 3–5 条**可证伪**假设并排序，先给用户看再验证。
4. 插桩一次只动一个变量，调试日志带唯一前缀便于清除。
5. 修复前先写回归测试（放在正确的 seam 上）；找不到 seam 本身就是结论。
6. 清理：原 repro 不再复现、回归测试通过、调试插桩清零、临时产物删除。

**完成判据**：一条可复跑的 red→green 命令，且原症状在修复后消失。

## 5. 闭环 C：性能优化与上限探索（强制，不得跳过）

> 用户提出优化/方向性问题时，必须按本节给出**基于实际代码结构 + 用户主机数据**的结论；不得以「可能收益低/太复杂/已经差不多/当前方向没有实际效益」终止。

1. **定预算**：先写下目标指标（TTFT / TPOT / 吞吐 / 显存峰值 / prefill 秒数 / 磁盘读量 / kernel 数 / sync 数）与精度容差；同时记录用户主机档位与基线（固定 prompt、max_new、build 类型、warm/cold、同会话 A/B，多轮中位数，剔除 warmup）。
2. **硬件上限探索**：
   - 用 `scripts/host_probe.py` 的实测数据写出：VRAM 容量/空闲、实测 D2D 带宽、pinned H2D、NVMe/HDD 顺序与随机带宽、CPU 标量/带宽、launch/sync 开销；
   - 对当前工作负载写出 Roofline/容量/磁盘/launch 四类上界公式（至少一条定量上界）；
   - 明确哪些上界是硬件硬顶（带宽、容量、算力），哪些是 OS/驱动/WDDM 开销。
3. **代码优化上限探索**：
   - 从实际实现读/插桩/计数：权重字节、每层调用、kernel launch 数、stream sync 数、H2D/D2H、重复反量化/重复读盘、分配/拷贝、串行 prefill 是否 O(n²)、是否未批量、是否缺预取；
   - 计算「当前代码路径上界」与「消除具体 overhead 后的上界」，差额就是可优化空间；
   - 不能只看硬件上限就下结论：硬件上限低也要检查代码是否还有多余同步/拷贝/重复加载/未缓存/未批处理。
4. **定位热点**：按耗时排序，分计算/访存/调度/通信/磁盘五类；用 Roofline、事件计时或计数验证瓶颈归属。
5. **查配方并做最小实验**：读 `references/operators.md` + `references/hardware-ceilings.md`，一次只上一个改动。大改造不要求一次全做，但必须给出可测的 spike/微基准/单层实验或分解 ticket，并给出预期收益与实测数据；不得只口头判断「不值得」。
6. **验效果**：前后对比表 + 数值容差回归；只看速度不看精度不算完成。
7. **停止条件**：只有在（a）达到/接近已证明的硬件上界，或（b）已证明剩余差距来自明确硬件/系统约束且列出证据，或（c）每个候选改动的实测收益已被证否，才可停止；不得以「大概收益小」停止。收益边际低于阈值的结论必须带实测数字与剩余上界。

**完成判据**：有前后对比表、精度未越界，且有主机上限、代码路径上界、已尝试实验与剩余差距的书面结论。

### 5.1 回答用户想法的强制格式

每当用户提出想法/方向（「能不能更快」「这个方向有没有用」「为什么不再优化」「换某方案值不值」），先读实际代码结构与用户主机数据，再按以下结构回复：

1. **判断**：可行 / 可行但有前提 / 需要某类重构 / 受硬件约束但仍有可测空间（不得只说「不值得/没意义」）。
2. **代码依据**：具体文件/函数/调用路径，当前每 token 字节、launch/sync/拷贝/循环/缓存策略（引用真实符号与数字）。
3. **硬件依据**：用户主机实测或已记录的主机档位、带宽/容量/算力/磁盘数据，及计算上界（写清公式与假设；估算必须标注「估算」）。
4. **上限与收益**：硬件硬顶、当前实现上界、消除 overhead 后的理论上界、最小可验证实验及预期量级。
5. **最小下一步**：一个可执行命令/实验/切片；若当前缺 GPU/权重/驱动，说明阻塞物与最小替代验证。
6. **风险与边界**：精度、容量、兼容、回滚或未验证项。

禁止输出：「这个方向收益不大」「已经到极限了」「没必再做」之类没有上述 2–5 证据的句子。

## 6. 规划与派工

任务大到一次会话装不下时，先写 spec（问题/方案/验收判据/seam），再拆 tracer bullet 工单并标注阻塞边；派子 Agent 时下发 **agent brief**（行为化、含验收判据与范围边界，不写文件路径与行号）。模板见 `references/planning.md`。

brief 必须包含：
- 用户主机档位/已知硬件数据（或要求子 Agent 先运行 `scripts/host_probe.py`）；
- 要求回答「当前代码路径数字 + 硬件上界 + 最小实验」，禁止以「无收益/太复杂」拒绝；
- 若预算不足以完成，必须在耗尽前报告：已读文件、已验证结论、未完成原因与下一步命令。

子 Agent 派工纪律（2026-12 实战）：单个只读审查任务 **≤2–3 个文件**，`max_steps` 12–18，先输出 ≤40 行报告（`file:line`、证据、影响、最小修复、已读清单）；过宽任务会耗尽步数且无报告。缺报告不等于无问题：改用自动扫描 + 自己定向读补齐并记录未覆盖范围。

## 7. 验收与发布闸门

按 `references/quality-gates.md` 逐闸检查：功能、非功能（含上限/拒绝声明验证）、安全、部署就绪、回滚、发布后验证。服务面改动额外看 CORS、健康检查、空闲释放、错误语义（未知模型返回 503 而非连接失败）；专用 GPU 后端必须验证 `ModelRunner` 能力/服务接线与降级路径。

## 8. 交付纪律（含反懒惰条款）

- 只跑过的才写「已验证」；未跑的写「已修改，尚未运行验证」。
- 区分观察 / 推断 / 未验证三类结论。
- 二进制权重不入库；产物路径变更时同步活跃文档与脚本，历史证据日志保持原样。
- 报告给结论与证据（命令 + 输出），不给「应该没问题」。
- **反懒惰/反幻觉硬约束**：
  - 不得因为「任务大/涉及文件多/要改内核/时间不够」而擅自停工、缩减交付或只写文档不碰代码；必须拆分可执行切片并实际推进，或明确列出阻塞物与已做部分，禁止伪装完成。
  - 不得把「论文/比赛/已达最低验收」当作停止优化的理由；用户要求的是工程实践与真实上限。
  - 不得把未测的猜测写成硬件上限；估算必须标注并给出算式与变量来源。
  - 没有任何新实验就宣称「当前方向缺乏实际效益」属于失败回答；必须至少给出代码路径量化分析 + 最小验证命令。
  - 用户提出方案但当前实现不支持时，回答应指出缺哪条代码路径、预计最小实现切口、硬件上界与验证方法，而不是只说不支持。

## 9. 生态对照：MoonInfer 与本 skill 的分工（2026-12）

| 维度 | `moonbit-engine-dev`（本 skill） | `moonbitstack/mooninfer` skill |
| --- | --- | --- |
| 目标 | 自研 / 改造推理引擎：模型前向、权重流式、PTX/C ABI、验收契约、服务面、上限探索 | 直接使用 MoonInfer 库：加载 GGUF/Safetensors、生成/chat、约束采样、扩展 trait |
| 内容 | 方法闭环 + 实战陷阱 + 排错/优化/审查/上限配方（SKILL + references） | 入口 API、CLI、JsonSchemaProcessor 最小示例 |
| 使用时机 | 新架构接入、MoE/GPU kernel、GIDX/Tier0/Tier1、自检契约、性能与崩溃排查、硬件上界分析 | 已有模型通用推理、分页 KV、投机解码、grammar 约束、cpu/wgpu/wnpu 后端 |

可借鉴的 MoonInfer 接口形状：`Engine::from_gguf/from_safetensors` 统一入口、显式 backend、`PagedKvCache`、`GenerateRequest::resolve` 选项合并，以及 `KvCache / Sampler / LogitsProcessor / GrammarMask / ModelRunner` 扩展 trait。MoonKUDA 的 MoE/PTX 直连与自检契约继续留在本 skill 闭环内。

## 10. GPU 原生路径与投机解码（2026-12 实战）

- **显存分层**：Tier0 常驻（attention/dense/MoE 静态/router/shared/LM head）+ WeightPlane 流式路由专家 + Draft 独立常驻。预算从 `mem_get_info` 计算（常量按模型/版本不同：hy_forward 为 free - 512 MiB / cap 4.2 GB，gemma4/minicpm5/dspark 为 768 MiB 预留 / cap 5600000000L）；**改前读当前代码常量**；任何后续常驻权重上传后必须重算 Tier1 预算。
- **共享加载发生在 GPU VRAM，不是 NVMe**：NVMe 只是 miss 时回源。批量验证按层对 B 个 token 的路由取专家并集，每个唯一专家切片只 fetch 到显存一次，再复用于所有选中它的 token。动手前先测 route overlap 与 WeightPlane 命中率（实测 B=8 并集切片/顺序切片≈0.46，命中率≈62%）。
- **投机解码吞吐天花板**：顺序单 token 验证硬上限 = 1 token/forward；early-stop（首个不匹配就停）+ 尾部 reserve 只能回到打平，不能净加速。净加速需要 layer-major 批量验证 / batched GEMM；`p_min` 置信度截断只在批量模式缩短 batch 时才有意义。贪心验证必须与 target-only 逐 token 对拍。
- **性能口径**：固定 prompt/max_new 交替重复 A/B；分开 build/gen；分别记录 target_forwards 与 batch 次数；保留 token 完全一致断言。

## 11. 并发 / 资源生命周期崩溃排查（Windows 实战）

1. 查 Windows Application Event Log（PowerShell，设置 `[Console]::OutputEncoding=[System.Text.Encoding]::UTF8`）：看 faulting module/offset，区分 ntdll/同步问题与 nvcuda/显存问题。
2. stdout 在管道下块缓冲，崩溃会吞掉尾部打印；检查点用 **`eprintln`**（stderr 无缓冲）+ 唯一前缀，收尾 grep 清除。
3. `moon test --outline` 列测试；支持多文件路径、`--filter` glob（`P2-5 D-2*`）、`--no-parallelize`。隔离单测通过而全量挂 → 查前面测试留下的线程/资源状态。
4. 已确认高危模式（细节见 references）：
   - ring-backed tier1 与 `plane_free`：ring 存在时 tier1.dev 指向 ring slot，不能先 `slot_ring_free` 再逐条 `dev_free`，只能释放一次；
   - `SleepConditionVariableCS` 要求调用者持有 CS（函数原子释放并在返回前重新持有）；不要前后手动 Leave/Enter；`reader_free` 必须无限等待 worker 退出后再释放内存（超时后 free = UAF）；
   - 线程/reader/条件变量修复后，连续多轮 `moon test -p .../engine --no-parallelize` 压测，并确认没有残留测试进程占用 GPU；
   - reader 所有等待线程路径（含 CreateThread 失败清理）都用 `WaitForSingleObject(..., INFINITE)` + `CloseHandle`；`hy_forward_free`/`m5_target_free`/`m5_dspark_gpu_free` 与 `slot_ring_free` 做成幂等；批量几何在 build 时校验 `block_size+1 <= max_batch`；Tier0 保持调用方显式 `plane_free_tier0` 所有权。
5. 其他模型同类排查：共享 `WeightPlane`/`slice_reader`/`hy_forward` 的路径随共享修复受益，但仍逐个检查各模型自有 buffer/plane 释放与 C stub 线程生命周期。

## 12. 全引擎审查、资源生命周期与长程交付（2026-12 实战）

全库审查按四步走，不要一上来逐行读 100+ 文件：

1. **机械扫描**：PTX `.reg/.param/.local` 声明 vs `%` 使用、`ignore(`、abort/panic、所有 `dev_alloc/pinned_alloc/stream_create/slice_reader_open/plane_new` 的失败路径、二进制解析器边界、文档陈旧词/路径/环境变量。动态拼 `.entry` 的文件会产生合并作用域误报，必须人工复核。
2. **分层定向读**：核心解析器/服务/runner/KV/WeightPlane/各模型 GPU 构建与入口优先；超大文件按函数表 + 关键构造/入口读，不冒充逐行覆盖。
3. **修确认缺陷**：先修共享根因（如 scratch 分配器部分失败泄漏、所有 builder 的失败清理），再补 API 入口校验。
4. **收尾**：门禁实测 → 写证据日志（范围/修复/残余/gates）→ 更新 README 双语/索引/生成文档 → 提交并同步双远端所有分支。残余项另起 follow-up 证据日志，不悄悄留白。

高频根因与配方（详见 references）：

- **大型 builder 失败清理**：wrapper + `*_BuildTrack { stream, staging, plane, scratch?, devs[] }`；每次分配成功立即登记；Err 时按 scratch → devs/static → plane/reader → pinned → stream 释放；成功路径不清理。`upload_*` 在 `stream_sync` 失败时也要 `dev_free(rt.dev)`。
- **解析器**：`gg_ok` 用 `p <= len && n <= len - p`（防 `p+n` 溢出）；`u64.to_int()` 可能是负数必须先判；`n_elems*4` 等乘法先检查范围/用 Int64；不可信计数在循环前用剩余缓冲区上限约束；区分 `Bad` 与 `NeedMore`，头部窗口自适应增长到文件大小（设上限）；损坏 sidecar 返回错误而非 panic。
- **PTX**：缺寄存器/重复声明往往在未启用的分支里潜伏；静态审计后若机器有 GPU，至少加载每个公开 `ptx_for_*` 入口验证 JIT。
- **HTTP**：一次 `recv` 会截断分片/大请求；循环收到 `\r\n\r\n` + Content-Length，设请求上限并回 413/400；请求体 UTF-8 解码、响应代理对编码与 Content-Length、JSON 控制字符转义一起审。
- **WeightPlane**：ring 驱逐遇到混入的 legacy 条目要 `dev_free` 后继续找 ring-backed victim；legacy 路径切片超 Tier2 预算必须报错，不能拿 0 pinned 指针发 H2D。
- **远端/文档**：GitHub API push 脚本解析 `git diff-tree --name-only` 时要 `-c core.quotepath=false`（中文路径会被引号转义）；GitLink 默认分支若是 `master`，推完 `main` 还要 `git push gitlink main:master` 并核对 `ls-remote`/raw README；README 更新后必须重生成 `docs/index.html` 并扫描陈旧数字/开关/“进行中”。

## 13. 硬件上限与优化上限速查（详细见 references/hardware-ceilings.md）

**必须给出的四类上界**：
1. **容量**：`常驻字节 + KV/状态 + scratch + 预留 <= 可用 VRAM/RAM`；超了就必然流式或失败。
2. **带宽**：Decode 访存型吞吐上界 `tok/s <= 实测带宽 / 每 token 活跃字节`（区分 D2D / HBM / PCIe / NVMe；冷读与热缓存分别记录）。
3. **算力**：Prefill/大 batch 用 `FLOPs / 有效算力`；当算术强度低于 ridge point 时回到带宽上界；没有实测就标估算。
4. **调度/延迟**：`kernel 数 × launch 开销 + sync 数 × sync 延迟 + 拷贝延迟`；CPU 编排重时这是主瓶颈，单看硬件带宽会误判。

**代码路径上界**：从真实代码统计每 token 的字节、kernel/launch、sync、拷贝、反量化、重复读盘、循环轮数、分配次数；区分「硬件硬顶」与「当前实现自带上界」。硬件上界低但代码仍有同步/拷贝/重复加载/串行 prefill 时，必须继续给可优化空间，不能用「带宽到顶」掩盖实现开销。

**典型 MoonKUDA 定量复盘**（详见 `docs/evidence/`、`docs/runtime-model-sizes.md`）：
- hy-mt3 8 GB：Tier0 ≈2.33 GB，每 token 活跃专家 ≈1.064 GB；NVMe 实测 2.4–3.0 GB/s 给出 ≈2.3–2.8 tok/s 流式硬顶，实测 2.91 tok/s（含 warm cache 波动）→ 主要瓶颈是读链，不是 GPU 算力；进一步优化需读链/缓存/批量，而不是盲改 GEMV。
- qwen4exp：每 token 约 725 stream sync / 1395 次 GEMV，主机编排与逐 GEMV 同步是主要成本；`q4full` 0.30–0.47 s/token 与 host 34 s/token 的对比说明收益来自访存/设备化与减少 host 编排；后续上限要按同步数/launch 数计算，而不是只看 D2D 带宽。
- Gemma4/MedGemma prefill：L45 P0→P3c 从 13.4 s（外推）降到 3.06 s（64 token）/ 7.44 s（512 token），每一步都有实测阶段对照；FlashAttention/paged KV/32-token GEMM 的收益均以「同一口径 A/B + 数值一致」确认。
- MiniCPM5 + DSpark：顺序验证硬顶 1 token/forward（early-stop 只能打平），layer-major 批量验证 + 专家并集共享把 32-token 提升约 21–24%；继续提升必须走 batched GEMV/GEMM 与更细的 batch 调度，已验证容量/带宽/接受率约束。
- 8 GB 主机上任何新思路（更多常驻、更大 batch、更大上下文）先写容量账：超过 `free VRAM - reserve` 就必须换流式/量化/分页，不得凭感觉承诺。

## 14. 资源索引

- `references/hardware-ceilings.md`：**硬件上限探索、代码优化上限探索、主机环境分档、Roofline/容量/带宽/launch 公式、host probe 与响应模板、反懒惰检查表**。
- `references/operators.md`：算子优化配方卡、性能预算、投机解码/批量验证与显存预算。
- `references/workflow.md`：开发闭环、垂直切片、契约与交付清单、长程构建/批量修改/双远端同步。
- `references/debugging.md`：tight loop 构造法、Windows 偶发崩溃定位、线程/资源生命周期、回归与清理。
- `references/bug-review.md`：风险分级、四维清单、双轴 review、FFI 高频坑（含 ring/reader 崩溃）、全引擎审查专项清单。
- `references/architecture.md`：四层架构、GGUF/GIDX 与量化块、MoE 路由、GPU 批量验证与 seam 纪律。
- `references/moonbit-language.md`：MoonBit 语言层注意事项、FFI 与 C 后端、测试、moon 命令、mbtx 实战。
- `references/planning.md`：spec / tracer ticket / agent brief 模板、长程任务与子 Agent 派工纪律（含上限/反懒惰验收项）。
- `references/quality-gates.md`：验收与发布闸门、服务面检查表、上限/拒绝声明验证、文档/双远端交付闸门。
- `scripts/build_probe.py`：工程探测（不执行构建）。
- `scripts/host_probe.py`：主机环境探测（OS/CPU/RAM/GPU/VRAM/磁盘/moon；JSON 输出可对接上限计算）。
- `scripts/verify_moonbit_engine.sh`：分层回归（check / test / build / 产物与布局检查）。
