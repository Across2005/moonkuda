# 验收与发布闸门

六道闸门逐个过，任何一道没过就写明原因而不是跳过。证据形式统一为：命令 + 实际输出 + 退出码。

## 闸门 1：功能验收

- [ ] 每条改动有对应的可观察行为：一条命令能跑出 PASS，失败信息指向该判据。
- [ ] 分层全绿：check 0 error、test 全过、build 成功、harness PASS、真实权重端到端（如适用）。
- [ ] 契约项 PASS / FAIL / SKIPPED 状态明确，无 FAIL 被解释成「大概没问题」。
- [ ] 服务面：已知模型 200、未知模型 503、OPTIONS 200、CORS 头齐、health 报 active_model、/ui 可打开。
- [ ] 回归：原失败用例与相关用例都跑过。

**证据模板**：

~~~
| 判据 | 命令 | 退出码 | 结论 |
| --- | --- | --- | --- |
| ... | ... | 0 | PASS |
~~~

## 闸门 2：非功能验收

- [ ] 性能：给出前后对比（基线 vs 改动后），指标口径写在 `operators.md` 的性能预算表里。
- [ ] 精度：数值容差未越界；纯优化改动必须证明输出位级一致或容差内一致。
- [ ] 可靠性：长跑、空闲释放、异常输入（未知模型、空 prompt、超长 prompt）行为明确。
- [ ] 可观测：日志有唯一前缀可清理；耗时与状态可从服务输出读到。

## 闸门 3：安全审查

- [ ] 无凭据进入代码、日志、报告、提交信息。
- [ ] 监听地址与端口的暴露面明确（默认只听本机还是全网卡，是有意选择）。
- [ ] 外部输入不参与路径拼接。
- [ ] 大二进制未入库；.gitignore 覆盖 gguf / bin / 快照。
- [ ] HTTP 响应带 CORS 头的场合，头部取值不放大暴露面。

## 闸门 4：部署就绪

- [ ] 配置集中：路径、端口、空闲阈值等有单一来源，不散落在脚本与文档里。
- [ ] 环境变量优先于硬编码；缺失时 fail fast 并给出可读错误。
- [ ] 健康检查可用且语义明确（active_model 为空表示未唤醒模型，属预期）。
- [ ] 优雅退出：空闲可退出，进程可停，退出不残留占用（尤其 exe 占用导致下次构建失败）。
- [ ] 零预加载语义正确：启动不加载权重，模型随请求唤醒，空闲释放权重缓存。

## 闸门 5：回滚

- [ ] 写明回滚触发条件与步骤。
- [ ] 写明回滚耗时估计。
- [ ] 若改动触及数据或缓存文件格式，写明数据恢复或重生成办法（旧格式是否仍可读）。
- [ ] 跨远程同步（GitHub / GitLink）时记录两侧 SHA；推送失败要有备用通道（GitHub API 重建 tree 与 commit）。

## 闸门 6：发布后验证

- [ ] 发布后 30 分钟内：服务健康、一次真实请求成功、模型唤醒与切换正常。
- [ ] 24 小时内：空闲释放生效、未知模型仍返回 503、无残留进程。
- [ ] 发布报告：改了什么、验了什么、没验什么、遗留风险。

## 服务面速查（OpenAI 兼容面）

| 项 | 期望 |
| --- | --- |
| base_url | http://127.0.0.1:8642/v1 |
| 健康 | /health 返回 status、models、ready、backend、active_model |
| 模型清单 | /v1/models 列 id 与 snapshot_ready |
| 生成 | /v1/completions 与 /v1/chat/completions；前者给 token id 数组 |
| 未知模型 | 503（不是连接失败） |
| 预检 | OPTIONS 返回 200 且带 CORS 头 |
| 别名 | /models、/completions、/chat/completions 无前缀别名可用 |

## 上限与拒绝声明验证闸门（强制，2026-12 增补）

只要报告/回复中出现「已到上限 / 收益不大 / 不值得做 / 无法优化 / 这个方向没意义 / 暂不实现」之一，必须补齐并逐项打勾：

- [ ] 用户主机画像已写入（GPU/VRAM free/CPU/RAM/磁盘/驱动/moon 版本；来源是 `host_probe.py` 或用户明确提供，不是猜测）。
- [ ] 容量/带宽/算力/launch/磁盘中至少一条定量上界公式 + 数字，并标注实测 vs 估算。
- [ ] 当前代码路径计数（file:function、每 token 字节、kernel/sync/拷贝/缓存/批次/循环）来自真实代码或日志。
- [ ] 区分硬件硬顶与代码实现上界，给出可优化空间百分比或量级。
- [ ] 已尝试或明确设计一个最小可验证实验/切片；无 GPU/权重时说明阻塞与替代验证命令。
- [ ] 结论以「判断/代码依据/硬件依据/上限与下一步/风险」五段式回复；未跑项标「未验证」。
- [ ] 绝不允许因任务大/涉及文件多/已有验收而擅自停工；未完成部分必须列出剩余清单与复现命令。

## 常见失败模式

- **构建报文件占用**：服务还在跑，exe 被锁。先停服务再构建；不要用后台任务直接跑 serve，它会与开关脚本管理的进程冲突。
- **脚本跨 shell 路径失效**：Git Bash 的 POSIX 路径传给 PowerShell 的 Start-Process 必然失败，先 cygpath -w。
- **控制台模型列表为空**：模型检索是按需触发，页面初始化不加载；这是设计不是故障。
- **远程推送 502 / SSL EOF**：代理问题，走 API 重建 tree 与 commit 并 PATCH ref；以内容对齐两端 SHA。

## 完整审查与文档/双远端交付闸门（2026-12 实战）

### 审查专项

- [ ] 全仓库机械扫描已跑：PTX 寄存器声明/使用、`ignore(`、abort/panic、所有 `dev_alloc/stream_create/slice_reader_open/plane_new` 失败路径、二进制解析器边界、文档陈旧词/路径/环境变量；自动扫描结果经人工剔除动态入口误报。
- [ ] 覆盖口径如实写出：哪些文件/函数逐行或定向读过，哪些只机械扫描；子 Agent 无报告不计覆盖。
- [ ] 确认缺陷按共享根因成批修复（scratch 部分失败释放、builder tracker、parser 边界、HTTP 循环）；未修项进 follow-up 证据日志并说明原因。
- [ ] 解析器负向：损坏/截断的 MKW1/MKT1/GIDX/.idx/GGUF 头返回错误或 `None`，不 panic、不挂起、不越界；头部窗口可自动增长且设上限；`general.alignment` 等元数据按实际处理。
- [ ] PTX：静态寄存器审计通过；若 GPU 可用，加载公开 kernel 入口；未启用分支标 latent。
- [ ] HTTP：分片/大 body、非法 Content-Length、UTF-8 中文/emoji、JSON 控制字符、413/400 语义、CORS/OPTIONS。
- [ ] 设备失败清理：所有 builder 失败路径释放 stream/pinned/reader/plane/scratch/devs；scratch 分配器部分失败清理；释放函数幂等。
- [ ] 新增/修改的公共 GPU API 有 token/pos 边界检查；非法输入返回 Err 而非 GPU OOB。

### 文档与生成物

- [ ] `README.md` 与 `README.en.md` 同步更新（当前功能/限制/CLI/目录/数字/证据索引）。
- [ ] 文档陈旧词、路径存在性、环境变量与代码对照检查通过；测试数与 L42 文件/行数取最新 gate 输出，不沿用旧值。
- [ ] 运行 `python tools/build_i18n_docs.py` 重新生成 `docs/index.html`；`docs/runtime-model-sizes.md`、申报书等被引用文档同步过期事实。
- [ ] 历史证据日志保留；新增证据记录日期、baseline、范围、修复、残余、命令 + 退出码 + 计数。

### 双远端与提交

- [ ] 只 stage 相关文件，不带入未跟踪的用户目录；工作区除既知未跟踪目录外干净。
- [ ] GitHub / GitLink 均推送并记录 SHA；GitLink 默认分支可能是 `master`，要 `git push gitlink main:master` 并确认 `HEAD == main == master`，用 `git ls-remote` 核对所有 refs（不能只看 `main`）。
- [ ] GitHub API 自动 push 脚本解析 `git diff-tree --name-only` 时要 `git -c core.quotepath=false`（中文路径会被八进制引号转义）；核对 API 返回 tree SHA 与本地 `HEAD^{tree}` 一致。
- [ ] 远端内容复核：用 `gh api .../contents/README.md -H "Accept: application/vnd.github.raw"` 或等价方式确认新内容已生效。
