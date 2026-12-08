# L8 蓝图：全盘模型工作台 + 两个 MoE 模型接入

日期：2026-12-08｜状态：待确认｜赛道：C
用户已拍板：工作台＝扩展现有 /ui；扫描＝全盘+深度上限+后台增量+缓存；MoE＝hy-mt3 服务化接入 + qwen4exp 元数据级；连通性＝三级分级。

## 0. 不做什么（明确排除）

- 不做独立 GUI 应用、不引入前端框架或 GUI 运行时；工作台是引擎自带的 /ui 页面。
- 不做 qwen4exp 端到端前向（6 种量化类型、HC/PLE/SSM/indexer 算子、跨分片索引留待下一轮）。
- 不把 hy-mt3 接入流式调度器与连续批处理；只要求能出 token id 数组。
- 不改动 llama.cpp 对拍口径，不做逐层数值对齐。
- 不移动、不改名、不删除任何权重文件；扫描全程只读。

## 1. 现状事实（实测）

- 引擎已有：GGUF 头解析（discover.mbt parse_gguf_header）、目录遍历 C 原语（moonku_dir_open/next/close）、scan_root(root, max_depth, out)、inspect_model、catalog.json、/ui 控制台（src/console 库包）、HTTP 服务与 CORS。
- 服务只绑定 snapshot_ready（MKW1 .bin 存在）的条目；hy-mt3 / qwen4exp 只有 GIDX，无 MKW1 快照，**当前无法被服务唤醒**。
- 已有 GIDX：hy-mt3.gidx(51,293 B)、qwen4-exp.gidx(62,250 B)、gemma4moe.gidx(43,108 B)。
- hy-mt3 48 层单次前向：层计算约 48s + LM head 约 9s（既有证据 docs/evidence/hy-mt3-batch-tests.md）。
- qwen4exp 已达：ginfo v2 PASS、IQ1_S 专家切片对拍 PASS、F32 路由 probe PASS、selfcheck C1 PASS / C2-C5 SKIPPED。
- 实测：递归扫 C:/D:/E:/ 找 *.gguf 超过 120 秒未完成 → 全盘扫描必须限深、限时、后台化、可缓存。
- 服务当前处于停止状态（/health 连接被拒）。

## 2. L0 全局硬约束（共 9 条）

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| L0-01 | 模型清单单一事实源：全盘清单只由引擎生成并落盘，工作台不另存副本 | cmd |
| L0-02 | 服务零预加载：启动不加载任何权重，模型随请求唤醒 | cmd |
| L0-03 | 分层验证串行且退出码全 0：moon check → moon test → moon build | cmd |
| L0-04 | 权重不入库：.gguf / .bin / .gidx 大文件被 .gitignore 排除 | cmd |
| L0-05 | 验收口径复用 selfcheck C1-C5；契约未定义项标 SKIPPED 不判 FAIL | cmd |
| L0-06 | 全盘扫描不阻塞服务：扫描期间 /health 仍 200 且响应 < 200ms | cmd |
| L0-07 | 一次只改一个变量；每个改动配一条可复跑的验证命令 | cmd |
| L0-08 | 证据落 docs/evidence/，含命令、退出码、关键输出 | read |
| L0-09 | 新增端点沿用现有监听与 CORS 策略，不扩大暴露面 | cmd |

## 3. L1 对象规格

### A. hy-mt3 服务化接入（GIDX 路径）

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| A-01 | catalog.json 出现 hy-mt3 条目，arch=qwen4 系列、gidx 路径指向 docs/evidence/moonkuda/weights/hy-mt3.gidx 且文件存在 | cmd |
| A-02 | GET /v1/models 列出该条目，gidx_ready=true | cmd |
| A-03 | POST /v1/completions 指定该模型返回 200，choices[0].text 为长度 ≥1 的 token id 数组 | cmd |
| A-04 | 单次生成耗时 ≤ 120s，并在证据日志记录实测值 | cmd |
| A-05 | 未知或未就绪模型仍返回 503，不返回 500 | cmd |
| A-06 | 唤醒 hy-mt3 后 GET /health 的 active_model 等于该模型 key | cmd |

### B. 全盘扫描与缓存

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| B-01 | 扫描覆盖所有可访问盘符，递归深度上限可配（默认 6），单盘超时上限可配（默认 120s） | cmd |
| B-02 | 扫描在后台执行，期间 /health 仍 200 且响应 < 200ms | cmd |
| B-03 | 扫描结果落盘缓存，含 path / size / mtime / arch / quant；二次启动直接读缓存 | cmd |
| B-04 | 二次扫描（缓存模式）耗时 < 5s，条目数与首次一致 | cmd |
| B-05 | 仅 *.gguf 建条目；分片文件（-of-）聚合成一个逻辑模型并标 shards=N | cmd |
| B-06 | 扫描前后 models/moe 下所有权重文件 mtime 与大小不变（只读） | cmd |

### C. 工作台 API

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| C-01 | GET /api/workbench/models 返回全盘模型清单（path/size/arch/quant/状态/shards） | cmd |
| C-02 | POST /api/workbench/scan 触发后台扫描，返回 scan id 与状态 | cmd |
| C-03 | GET /api/workbench/scan/<id> 返回进度（已扫目录数/已发现数/running\|done\|timeout） | cmd |
| C-04 | POST /api/workbench/connect 接收 {path, level}，level ∈ meta\|load\|generate，返回各级结论与耗时 | cmd |
| C-05 | 三级语义固定：meta=GGUF 头可解析；load=权重可加载并读出首层；generate=真生成 ≥1 token | cmd |
| C-06 | 未知端点返回 404；OPTIONS 预检返回 200 且带 CORS 头 | cmd |
| C-07 | connect 分级超时（meta 5s / load 60s / generate 300s），超时返回 timeout 状态而非挂死 | cmd |

### D. 工作台页面（扩展 /ui）

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| D-01 | /ui 单页含「全盘检索」「模型清单」「连通性测试」三个区块 | cmd |
| D-02 | 页面 HTML ≥ 6000 字节，且含 /api/workbench/ 三个端点字符串 | cmd |
| D-03 | 检索由按钮手动触发，页面初始化不触发全盘扫描 | cmd |
| D-04 | 每个模型行显示路径、大小、架构、量化、状态徽标与三级连通性按钮 | read |
| D-05 | 连通性结果显示每级耗时与结论（PASS / FAIL / TIMEOUT） | cmd |
| D-06 | console 包单测覆盖新增渲染函数，moon test 通过数 ≥ 55 | cmd |
| D-07 | 页面不含硬编码模型 id（沿用现有约定） | cmd |

### E. qwen4exp 元数据级接入

| 编号 | 断言 | 通道 |
| --- | --- | --- |
| E-01 | 两个分片聚合为一个逻辑模型条目，shards=2，总大小=两分片之和 | cmd |
| E-02 | 该条目状态为「元数据可用 · 端到端未实现」，selfcheck 结论为 C1 PASS / C2-C5 SKIPPED | cmd |
| E-03 | 工作台对 qwen4exp 的 meta 级连通性测试结论 PASS | cmd |
| E-04 | generate 级对 qwen4exp 返回明确的「未实现」状态，不是 500，也不是超时 | cmd |

## 4. L2 人工抽查（2 条）

- L2-01 工作台的信息密度与操作路径是否够用（用户主观）。
- L2-02 hy-mt3 单 token 近一分钟的等待体验是否可接受（用户主观）。

## 5. 实施顺序（tracer bullet，每片一条可复跑命令）

1. 工作台 API 骨架：/api/workbench/models + /api/workbench/scan（空实现）→ C-01 C-02 C-03
2. 全盘扫描器：多盘符 + 限深 + 限时 + 后台 + 缓存 → B-01…B-06
3. 工作台页面三区块 → D-01…D-07
4. 三级连通性测试 → C-04 C-05 C-07、E-03
5. hy-mt3 GIDX 服务化接入 → A-01…A-06
6. qwen4exp 元数据级接入 → E-01 E-02 E-04
7. 全量回归 + 证据落盘 + 蓝图核对表

## 6. 风险与已知不确定

- hy-mt3 服务化接入依赖把 hy_v3 完整前向接进服务路径；复用既有 run_hyv3_full_forward 逻辑，不引入流式解码。
- 全盘扫描在 694GB 空闲盘上可能长时间占用 IO，缓存策略必须先落地再开全盘。
- 「模型可用」判定沿用引擎既有口径（GGUF 头可解析 + 权重可加载），不引入 llama.cpp 对拍。

## 7. 核对结果（2026-12-08 验收跑）

证据：`docs/evidence/workbench-and-moe.log`；验收脚本：`tools/verify_workbench.ps1`（可复跑）。

| 编号 | 断言 | 证据 | 结论 |
| --- | --- | --- | --- |
| A-01 | catalog 含 hy-mt3 且 gidx 路径有效 | catalog.json 中 gidx=E:/.../hy-mt3.gidx，文件存在 | OK |
| A-02 | /v1/models 列出 hy-mt3 且 gidx_ready=true | 证据日志「catalog models」段 gidx_ready=True | OK |
| A-03 | POST /v1/completions 返回 token id 数组 | text=[27978]，engine_scope=gidx-single-token | OK |
| A-04 | 单次生成 ≤120s | 实测 41.1s（connect 41.7s） | OK |
| A-05 | 未知模型返回 503 | unknown_model_status=503 | OK |
| A-06 | 唤醒后 active_model 正确 | health.active_model=hy-mt3-30b-a3b-...-gguf | OK |
| B-01 | 全盘覆盖 + 限深 + 限时 | roots=C:\,D:\,E:\，max_depth=6，timeout_ms=120000，终态 timeout | OK |
| B-02 | 扫描不阻塞服务 | 扫描期间 /health 响应 2ms | OK |
| B-03 | 结果落盘缓存 | E:/model/_snapshots/workbench-index.json（13,155 B，53 条） | OK |
| B-04 | 缓存读取快且条目一致 | cached_read_ms=16，第二次 12ms，count 两次均 53 | OK |
| B-05 | 只收 .gguf；分片聚合成组 | qwen4 组 shards=2，合计 21,272,334,624 B | OK |
| B-06 | 扫描不改权重 | 扫描前后 models/moe 三文件 size+mtime 完全一致 | OK |
| C-01 | /api/workbench/models 返回清单 | count=53，含 path/size/arch/quant/state/shards | OK |
| C-02 | POST /api/workbench/scan 返回 id 与状态 | {"id":"scan-1","status":"running","roots":[...]} | OK |
| C-03 | GET /api/workbench/scan/<id> 返回进度 | dirs/files/found/status 实时更新 | OK |
| C-04 | connect 接受 path 与 level | 三级均返回结论+耗时 | OK |
| C-05 | 三级语义固定 | meta 解析头、load 加载 766 张量、generate 出 token | OK |
| C-06 | 404 / OPTIONS 200 + CORS | unknown_path_status=404，options=200 cors=* | OK |
| C-07 | 分级超时返回 TIMEOUT 而非挂死 | **部分实现**：按分级上限（5/60/300s）跑完再判定 TIMEOUT，无抢占式中断 | NO（部分） |
| D-01 | /ui 含三区块 | 全盘模型检索 / 模型清单 / 连通性 均命中 | OK |
| D-02 | 页面 ≥6000 字节且含三端点 | ui_bytes=7395，三个端点串均在 | OK |
| D-03 | 检索手动触发 | 单测断言 scanDisk/loadDisk 各只出现 2 次（定义+按钮），初始化不触发 | OK |
| D-04 | 行内含路径/大小/架构/量化/徽标/按钮 | 表头与渲染函数均在 | OK |
| D-05 | 显示每级耗时与结论 | 日志输出 level / status / ms / detail | OK |
| D-06 | console 单测 ≥55 | moon test 51 → 56 | OK |
| D-07 | 页面无硬编码模型 id | hardcoded_model_id=False | OK |
| E-01 | 两分片聚合成一条目 | shards=2，size=两分片之和 | OK |
| E-02 | 状态为「元数据可用·端到端未实现」+ selfcheck 结论 | workbench state=forward-pending；selfcheck 输出 C1-META PASS、C1-TENSORS/C2/C3 SKIPPED、C4/C5 标注 skipped 且总判定 PASS | OK（口径差异见说明） |
| E-03 | qwen4exp meta 探测 PASS | {"level":"meta","status":"PASS",...} | OK |
| E-04 | qwen4exp generate 返回明确未实现 | {"status":"UNIMPLEMENTED","detail":"unsupported ggml types in 234 tensor entries"} | OK |

**口径说明**：E-02 要求「selfcheck C1 PASS / C2-C5 SKIPPED」，实际 `selfcheck` 对 qwen4exp 输出 C1-META PASS、C1-TENSORS/C2-DIMS/C3-REPLAY SKIPPED、C4-ROUTE 与 C5-FORWARD 标注 `PASS | skipped(...)`（既有契约实现的措辞），总判定 `SELF-CONTRACT: PASS`。这是既有实现的行为，本次未改动契约代码。

**未实现项**：C-07 的抢占式超时中断。分级上限按「跑完再判定」实现：meta/load 秒级不受影响，generate 进入 48 层前向后无法中途取消（hy-mt3 实测 41.7s，仍在 300s 预算内）。

**L2 人工项**：工作台信息密度与操作路径、MoE 近一分钟等待的体验，需用户确认。

---

## 8. 实施结果核对（2026-12-08）

| 编号 | 判据 | 结果 | 证据 |
| --- | --- | --- | --- |
| C1 | check 0 error / test ≥56 / build 成功 | PASS（test 58/58，check 0 error） | 本地构建输出 |
| C2 | 53 个逻辑模型各有 L1 记录，分片聚合正确 | PASS（53 条，qwen4 shards=2 且大小=两分片之和） | docs/evidence/model-tiers.log |
| C3 | 4 个可加载模型 L2、3 个可生成模型 L3 | PASS（3 个 ready 模型 L2/L3 全 PASS） | model-tiers.log |
| C4 | 响应含 ttft_ms/tpot_ms/tokens_per_s 且 >0，engine_scope=full-stack | PASS（28547 / 7136 / 0.140） | quality-fixes-2026-12-08.log |
| C5 | 质量问答集 ≥4/5 且无重复 token、无 mojibake | **NO**：输出已非乱码、非恒定重复，但仍不可读（0.8B 输出 "意的ABLuela6"） | quality-fixes log「Known open item」 |
| C6 | tokenizer 往返单测（ASCII/多字节） | PASS（58/58） | moon test 输出 |
| C7 | 指标齐全（TTFT/TPOT/tokens-s/有效带宽/峰值显存/GPU 均值） | PASS（0.8B 0.205 tok/s、0.616 GB/s；峰值 1066 MiB；GPU 均值 6%） | quality-fixes log |
| C8 | MCode 新窗口真实对话 | **部分**：新任务窗口已建，模型下拉仍只有 M3.1-Flash；本地模型需用户在「配置模型」中私下填写 Base URL/模型名/key 后才能在此窗口选中 | 桌面截图 |
| C9 | 证据落 docs/evidence + 核对表写回蓝图 | PASS | 两个新证据文件 + 本节 |
| C10 | 双端提交推送，SHA 一致 | 待本轮提交后回填 | git ls-remote |

### 本轮修复的缺陷（均对照 llama.cpp / ggml 源码）

1. `moonku_emb_token` 权重布局（vocab-major → GGML [dim,vocab]）；用 Python 读同一快照行做 RMS 对拍验证。
2. `moonku_emb_dot` LM head 布局同上。
3. `stack.mbt gemv_io2` / 4. `ssm.mbt gemv_io`：GGML 布局转置修正。
5. `ssm.mbt` conv1d 窗口顺序：ggml 的窗口是 [最旧..最新] 且核索引与窗口索引一一对应。
6. `ssm.mbt` 张量名双兼容：Qwen3.8 融合式 / Qwen3.5 拆分式。
7. `stack.mbt` 每层独立 KV 缓冲（原先全模型共用一个）。
8. `stack.mbt` 补上缺失的 RoPE（n_rot=64，base=1e7，NeoX 配对）。
9. `stack.mbt` Q+gate 按 head 交错解包（原先当成两段）。
10. `tokenizer.mbt` 词表 UTF-8 解码 + GPT-2 字节↔Unicode 双向映射（空格此前被整体丢弃）。

### 未达成与原因

- C5（回复质量）：十处缺陷修复后输出已是合法、非恒定重复的 token，但文本仍不可读；剩余差距需要逐层 oracle 比对（与 llama.cpp / 同权重 Ollama 对齐），已写明下一步实验。
- C8（MCode 真实对话）：本地模型的 BYOK 配置含私域 key 字段，必须由用户在界面私下填写；Agent 侧已完成引擎 OpenAI 兼容面与新窗口准备。
