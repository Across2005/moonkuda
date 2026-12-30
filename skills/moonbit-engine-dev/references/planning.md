# 规划与派工：spec、tracer ticket、agent brief

大任务先定 spec，再拆 tracer ticket，派子 Agent 时下发 agent brief。三者分工：spec 说**要什么**，ticket 说**哪一刀先砍**，brief 说**这一刀怎么算做完**。

## 一、spec 模板

~~~
## Problem Statement
用户视角的问题陈述。

## Solution
用户视角的解决方案，不写实现步骤。

## User Stories
1. 作为 <角色>，我希望 <能力>，以便 <收益>
（穷举到覆盖全部可观察行为，不写实现细节）

## Implementation Decisions
- 要新建/修改哪些 module，interface 怎么变
- 关键架构决策与取舍
- 数据格式、权重路径、契约口径

## Testing Decisions
- 在哪些 seam 上测（优先既有 seam，取最高层）
- 什么算好测试（只测外部行为，不测实现细节）
- 判据与容差

## Out of Scope
明确不做的事。

## Further Notes
边界条件与未验证项。
~~~

**不写具体文件路径与代码片段**：它们很快过期。原型里若某段代码比散文更精确地表达了决策（状态机、schema、类型形状），可以摘录并注明来自原型。

## 二、tracer ticket 模板

每条 ticket 是一个窄而完整的纵切，可独立验证：

~~~
# <NN>: <标题>

**What to build:** 从用户视角描述这条切片让什么端到端行为成立。
**Blocked by:** 阻塞它的 ticket 编号 / 标题；无则写 None（可立即开始）。
**Status:** ready-for-agent

- [ ] 验收判据 1（可独立验证）
- [ ] 验收判据 2
~~~

规则：

- 切片要窄而完整，不是「只做后端」这类横切。
- 每条能塞进一个全新的上下文窗口。
- 阻塞边只写真正 gate 住它的东西；无阻塞的 ticket 可并行开工。
- 宽重构按 expand–contract 拆，见 `workflow.md`。

## 三、agent brief 模板

brief 是子 Agent 唯一的工作契约，issue 正文只是背景。

~~~
## Agent Brief

**Category:** bug / enhancement
**Summary:** 一句话说清要发生什么。

**Current behavior:**
当前行为（bug 即被破坏的行为；enhancement 即现状基线）。

**Desired behavior:**
完成后的行为，写清边界条件与错误情形。

**Key interfaces:**
- TypeName：需要怎么改、为什么
- functionName() 返回类型：现在是什么、应该是什么
- 配置形状：新增哪些选项

**Acceptance criteria:**
- [ ] 具体、可验证的判据 1
- [ ] 判据 2
- [ ] 判据 3

**Out of scope:**
- 本任务不该动的东西
- 看着相关但属于另一件事的事

**Host & ceiling evidence (必填):**
- 用户主机档位/数据（或要求先运行 scripts/host_probe.py）
- 当前代码路径计数与定量上界（容量/带宽/算力/launch）
- 最小可验证实验或切片命令；禁止用「收益小/太复杂」拒绝
- 预算不足时的强制报告：已读文件、已验证结论、未完成项、下一步命令
~~~

写作纪律：

- **耐久优先于精确**：写 interface、类型、行为契约；不写文件路径与行号，它们会随重构失效。
- **行为化而非步骤化**：写「系统应该怎样」，不写「打开某文件某行加某代码」。
- **验收判据齐备**：子 Agent 必须能自己判断做完了没有。
- **范围边界显式**：防它顺手加戏。
- 一条 brief 一个方向；两个方向拆两条。

## 四、决策与知识沉淀

- 架构决策记 ADR：状态、背景、决策、评估、后果、被否方案。
- 被否的需求记 `.out-of-scope/<概念>.md`：决策、理由、此前请求列表；下次遇到相似请求先查这里，避免重复讨论。
- 领域术语记 GLOSSARY/CONTEXT：统一用同一套词（module / interface / seam / adapter / depth），术语漂移会让审查失效。

## 五、长程任务与全库审查（2026-12 实战）

### 阶段化推进

全库审查/长期建设按四阶段走，每阶段产出可复算证据，避免一次会话硬塞全部：

1. **机械扫描**：先写脚本覆盖 PTX 寄存器、`ignore(`、资源分配/释放、二进制解析器边界、文档陈旧词/路径/环境变量。
2. **分区定向审查**：按文件集派只读审查或自己读；核心文件深读，超大文件按函数表 + 关键构造/入口定向读，并如实记录覆盖差异。
3. **修复确认缺陷**：按共享根因合并为窄 slice（如所有 scratch 分配器、四个 builder tracker、HTTP 请求循环、GGUF 自适应头），每个 slice 独立过门禁。
4. **收尾与残余**：写主证据日志 + follow-up 残余日志；更新 README 双语/索引/生成文档；提交并同步双远端所有分支。残余项必须显式列出，不可悄悄留白。

### 子 Agent 派工纪律

- 宽任务（例如 100+ 文件或“审查整个 engine”）会让子 Agent 耗尽步数且没有报告；单任务限制 **1–3 个文件**，`max_steps` 12–18。
- brief 中必须给出输出契约：先读文件，最后输出 **≤40 行** findings（`file:line`、证据、影响、最小修复、`[NEW]/[PRE-EXISTING]`）和 read-list；并要求在预算耗尽前写出报告。
- 收到“ran out of steps without a report”时按**无结论**处理，不当作 clean；用自动扫描脚本 + 自己定向读补齐，并在最终报告说明未覆盖范围。
- 自动扫描 + 脚本化审计优先于堆子 Agent：脚本可重复、可复查、上下文压缩后仍可重跑。

### 上下文与工具管理

- 把可复用脚本放会话 scratch（`lines.mbtx`、`grep.mbtx`、`inventory.mbtx`、`ptx_audit.mbtx`、`push_current_github.py` 等），跨 compaction 仍可用；脚本出问题先修脚本而不是凭记忆。
- 长测试/构建放后台 job，输出用 `stdout=Inherit` 流式观察；job 运行期间继续做独立工作，**不要轮询**；需要结果时才 `job_wait`；旧 job 先停再重跑，并避免并发 `moon` 构建/测试。
- 每完成一个阶段用计划工具更新状态（至多一个 in_progress）；计划完成不等于验收通过，最终必须附实际 gate 输出。
- 压缩前保留：已读文件清单、未决 findings、scratch 路径、远端 SHA/分支状态；压缩后先查 `git status/log` 与文件事实再续做。

### 交付与验收写法

- 报告按「覆盖清单 → 按严重度 findings（file:line/证据/影响/修复）→ 已修与门禁 → 提交/远端状态 → 残留风险/未验证项」组织。
- 没跑过的测试写“未验证”；只做静态审计的路径写“latent/未运行”；不把 `moon check` 通过写成功能通过。
- 文档更新也算交付：双语 README、生成 docs/index、尺寸账本/申报书同步，检查数字取 latest gate 输出。
