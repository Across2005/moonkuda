# 排错闭环：tight loop 到 red→green

核心不是「读代码找 bug」，而是**造一条能对这个 bug 变红的命令**。有 tight loop，后面的假设与插桩才有落点；没有 loop，猜根因是自欺。

## 阶段 1：造 tight loop

优先级从高到低（选能最快变红的那条）：

1. 单测：能在触发 bug 的 seam 上断言精确症状。
2. 项目 harness 的单命令子集（如只跑一个 expert slice 对拍）。
3. curl 打服务：请求 → 断言响应体里的具体字段。
4. CLI + 固定输入，与已知良好快照做 diff。
5. 独立对拍脚本：从真实 GGUF 反量化一小块，用 Python 参照值比对 C 侧输出。
6. 重放：把一次真实请求 / 日志落盘，离线重放。
7. 属性循环：随机 1000 组输入找失败模式。
8. 二分：把「boot 到状态 X 就检查」脚本化，`git bisect run`。
9. 差分：同一输入走旧版与新版，比输出。
10. 人工环：确实必须人操作时，用脚本驱动人做，仍把输出收回来。

**tight 的四条判据**（全中才算完成）：

- [ ] **能变红**：断言的是用户报告的那个症状，不是「没崩」。
- [ ] **确定**：每次跑同一结论；偶发 bug 就先提高复现率到可调试水平。
- [ ] **快**：秒级，不是分钟级。
- [ ] **Agent 可跑**：能无人值守地跑完。

造完 loop 先在对话里贴出：命令 + 一次实际输出（红）。

**阶段 1 完成判据**：有一条命令，已实跑过至少一次，能红。

## 阶段 2：复现并最小化

- 先确认红的是**用户描述的那个 bug**，不是邻近的另一个故障。
- 一次砍一个要素（输入、调用方、配置、数据、步骤），每次砍完重跑，直到再砍一个就绿。
- 最小 repro 就是后面的回归测试素材。

**完成判据**：每个剩余要素都承重。

## 阶段 3：列假设

- 一次列 3–5 条，**排序**，每条可证伪：「如果 X 是原因，那么改变 Y 会让 bug 消失 / 变严重」。
- 说不清预测的假设是感觉，丢掉或改写。
- 把排序后的列表先给用户看（他们常有领域知识能瞬间重排），不要卡住等回复。

## 阶段 4：插桩

- 一次只动一个变量。
- 优先调试器 / REPL 探查，其次边界处的定点日志；不「打印一切再 grep」。
- 每条调试日志带唯一前缀（如 `[DEBUG-a4f2]`），收尾一次 grep 清干净。
- 性能问题先建基线测量再二分；日志对性能归因无效。

## 阶段 5：修复与回归

1. 先写回归测试（放**正确的 seam**：能复现真实触发链，而不是浅层单点）。
2. 看它失败。
3. 应用修复。
4. 看它通过。
5. 用阶段 1 的原始（未最小化）场景重跑。

找不到正确 seam 就是结论本身：记下来，指出当前架构无法把这个 bug 锁住。

## 阶段 6：清理

- [ ] 原始 repro 不再复现
- [ ] 回归测试通过（或已记录无 seam）
- [ ] `[DEBUG-...]` 插桩清零
- [ ] 临时原型删除或明确移到 debug 区
- [ ] 提交信息写清**最终成立的假设**，让下一个排错的人省一步

## MoonBit 引擎常见根因分布

先怀疑这五类，再怀疑玄学：

1. 维度步长写反（3D 专家张量 `e*ne0*ne1`、ggml 最快维在前）。
2. 量化块几何错误（IQ1_S 块 50 字节不是 38/66；Q4_K/Q6_K 块 256、Q8_0 块 32）。
3. C ABI 签名与 MoonBit 声明不一致（参数顺序、类型宽度）。
4. whole-tensor 反量化导致 OOM / 超时，被误判成死锁。
5. 权重文件短读（下载未完成）得到「看似合理」的错误值。


## Windows 偶发崩溃定位（2026-12 实战）

- 典型症状：全量 `engine.blackbox_test` 偶发 exit `0xc0000005`，单测/单文件隔离却通过。
- 先查 Windows Application Event Log（PowerShell 输出设 UTF-8，否则 MoonBit `@process.run` 读取中文 Windows 输出会报 utf8.Malformed）：
  `powershell -NoProfile -Command "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000} -MaxEvents 4 | ForEach-Object { $_.TimeCreated.ToString() + ' :: ' + $_.Message }"`
  记录 faulting module + offset；多次同 offset（如 ntdll.dll +0x1a12d）说明是同一确定性 bug 路径而非随机玄学。
- **stdout 在管道下块缓冲，崩溃会吞掉尾部打印**；检查点用 `eprintln("[DBG-xxxx] ...")`（stderr 无缓冲）+ 唯一前缀，收尾 grep 清除。本次实战中 `println` 的 D-2 完成行丢失，换成 `eprintln` 后发现 D-2 已完成，崩溃在后续测试/清理。
- 用 `moon test --outline` 拿测试清单；`moon test <file1> <file2> ...` 可只跑选定文件；`-f/--filter` 是 glob（`P2-5 D-2*`，不是子串）；`--no-parallelize` 串行跑；单测隔离通过 + 全量复现 → 优先查前面测试留下的线程/资源状态。
- 修复后连续多轮 `moon test -p across2005/moonkuda/src/engine --no-parallelize` 压测；mbtx 后台任务被杀可能留下 0 线程僵尸进程（Get-Process 可见），测试前确认没有活跃 blackbox_test 进程占 GPU。
- 线程/reader 三查：`SleepConditionVariableCS` 调用者必须持 CS（不要前后手动 Leave/Enter）；`reader_free` 必须无限等待所有 worker 线程退出后再 free；plane/ring 是否对同一设备指针二次 `dev_free`。

## MoonBit 引擎常见根因分布（补充）

6. 资源 double-free：ring-backed tier1 的 `dev` 指向 ring slot，`plane_free` 先 `slot_ring_free` 又遍历 tier1 逐条 `dev_free`。
7. 后台 reader 线程同步/生命周期：`SleepConditionVariableCS` 前后多余 Leave/Enter 破坏 CS；`reader_free` 只等 3 秒超时后 free 内存 → worker UAF，崩溃表现为 ntdll/CS 内部 AV。
8. 前序测试污染 GPU/线程状态，崩溃点漂移但 faulting module/offset 相同。
9. 崩溃检查点用 `println` 被管道块缓冲吞掉，误判崩溃位置。