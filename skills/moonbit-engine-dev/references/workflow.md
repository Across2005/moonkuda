# 开发闭环：垂直切片、契约与交付

## 一、继承现场

- 先运行 `python3 scripts/host_probe.py`（或等价命令）记录用户主机画像（OS/CPU/RAM/GPU/VRAM free/磁盘类型与/moon 版本），再根据主机档位选择路径；不要假设用户硬件。
- 入口通常是 CLI 分派（`src/main.mbt`），先跑一遍现有 harness 拿到基线输出，再动代码。
- 接口或数据格式变动时，列出四类影响：生产者、消费者、缓存文件、旧数据格式迁移。
- 记下 `moon.mod` 的模块名与版本；`moon.pkg` 的 import 列表决定可见性，跨包访问需要 `pub` 与接口文件。
- 读项目自带的工作日志与证据日志：`docs/evidence/` 下的历史结论优先于你的记忆。

## 二、判据先于实现

按架构无关的方式写判据，避免把「复刻某参考实现」当成正确性本身：

| 类别 | 典型判据 |
| --- | --- |
| 结构 | 必需张量齐备、元数据自洽（层数 / 维数 / 专家数 / 词表） |
| 形状 | GGUF 布局与声明一致（emb=[dim,vocab]、q/k 内积维=dim、gate_exps=[dim,ffn_exp,E]） |
| 反量化 | 同一切片读两次逐元素 bit-identical、有限、非零 |
| 路由 | top-k 数量 / 索引范围 / 权重有限 / 不同 probe 有区分度 |
| 前向 | 两 token 的 RMS 有界非零、hidden 与 logits 全有限、top-10 有区分度 |
| 服务 | 已知模型 200、未知模型 503、OPTIONS 200、CORS 头齐、health 报 active_model |

判据允许「非目标」声明：文本语义连贯性与困惑度若不在契约内，明确写成能力边界，不伪装成失败。

## 三、垂直切片（tracer bullet）

一条 slice 穿过入口到可观测结果的完整窄路径，独立可验证：

1. 先让 slice **可演示或可验证**（一条命令、一个断言），再扩宽。
2. 一条 slice 只引入一个新行为；新行为用新判据覆盖。
3. slice 之间不共用未验证的中间态：每条 slice 结束时代码库是自洽的。
4. 宽重构（重命名、换共享类型）不塞进 slice，按 expand–contract 排：先加新形态并排放，再分批迁移调用方，最后删旧形态。

**完成判据**：每条 slice 有一条独立命令能跑出 PASS，且失败信息指向本 slice 的判据。

## 四、契约与 SKIPPED 语义

契约项按「索引 / 形状 / 重放 / 路由 / 前向」组织，每项输出 PASS | FAIL | SKIPPED：

~~~
C1-INDEX   元数据自洽 + 必需张量齐备
C2-DIMS    维度与声明一致（按 GGUF 最快维在前的约定）
C3-REPLAY  专家切片读两次 bit-identical 且有限非零
C4-ROUTE   top-k 数量 / 范围 / 有限 / 区分度
C5-FORWARD 两 token RMS 有界、hidden 与 logits 有限、top-k 有区分
~~~

**门控原则**：契约未定义的架构标 SKIPPED，不用 A 架构的张量名去误判 B 架构。总判定 = 无 FAIL 即 PASS。

**反例**：把 embedding 断言写成 [vocab,dim] 会让 C2 假阴性——GGUF 最快维在前，实际是 [dim,vocab]。契约断言本身也要按此写。

## 五、分层验证顺序

~~~
moon check --target native     # 类型与借用检查，0 error
moon test --target native      # 单测
moon build --target native     # 构建（需先释放 exe）
<项目 harness>                # ginfor / hyv3 / selfcheck 等
<真实权重端到端>              # 有 GPU 时走 PTX，否则 sim 同语义
~~~

每层单独记录：命令、退出码、关键结论。**test 与 build 不要并发**（并发写 _build 会让 build 假失败）。

## 六、交付清单

- [ ] 改动文件与关键位置明确，未引入无关重构
- [ ] check 0 error、test 通过、build 成功
- [ ] 相关 harness / 契约 PASS；真实权重端到端（若适用）
- [ ] 服务面改动验证过：200 / 503 / CORS / OPTIONS / health
- [ ] 产物路径变更时活跃文档与脚本已同步，历史证据日志保留
- [ ] 无敏感信息、无大二进制入库
- [ ] 观察 / 推断 / 未验证 三类结论分开陈述
- [ ] 任何「已到上限 / 收益不大 / 不值得做」结论附主机数据、代码路径计数与定量上界（见 `hardware-ceilings.md`）；未验证项列入剩余清单

## 七、长程构建、批量修改与双远端交付（2026-12 实战）

### 1. 静态审计与批量修改

- 先写脚本扫描全仓（MoonBit `mbtx` 或仓库既有脚本工具），输出 `file:line` 与统计；把脚本存会话 scratch。常见扫描：PTX `.reg/.param/.local` vs `%` 使用、`ignore(`、`abort/panic`、`dev_alloc/pinned_alloc/stream_create/slice_reader_open/plane_new` 失败路径、文档陈旧词/路径存在性、环境变量对照。
- 大规模机械替换优先生成带 `start_line/old_string/new_string` 的 edits JSON，再交给 `multi_edit(edits_file=...)` 语法检查批量应用；不要整文件重写源码。注意同一行的多个修改合并为一条（相邻/重叠 edits 会被整批拒绝）；`multi_edit` 校验失败会回滚，先读回上下文再重试更小批次。
- 小范围同模式调用可用局部遮蔽/追踪闭包减少 edits（见 `moonbit-language.md`），但必须 `moon check` 确认类型与作用域。
- 修改前读最新文件，不靠旧行号；`edit` 的 `start_line` 用来锚定唯一匹配，大文件优先短唯一片段。

### 2. 后台任务与长门禁

- 长测试/构建用后台 job（工具超过 10 秒自动转后台），子进程输出用 `stdout=Inherit` 以便 `job_output` 流式查看；不要 `Collect` 整场测试到内存/管道。job 运行期间做独立工作（读代码/写文档/准备证据），不要轮询；需要结果才 `job_wait`。
- 一次只跑一个 `moon` 写 `_build` 的命令；测试前后不要并发 check/build/test。旧 job 或服务进程先停，exe 占用会被包装成模糊构建失败。
- 门禁命令（以 MoonKUDA 为例）：`moon check --target native --deny-warn` → `moon build --target native` → `moon test --target native --no-parallelize` → `python tools/check_l42_rules.py`。测试数/文件数/行数每次以实际输出为准并回填文档。
- 仅文档改动不必重跑整套 GPU 测试，但必须重生成 `docs/index.html`、做文档检查并核对远端 content；代码改动必须全量门禁。

### 3. 证据日志与文档收尾

- 每轮修复新增 `docs/evidence/<stage>-<topic>-<date>.log`，内容：日期、baseline commit、host/build、范围与未覆盖项、按严重度修复清单（file:line）、残余问题（仅记录未修）、gates（命令 + exit code + 测试数/行数）。
- 残余项另起 follow-up 日志并单独提交，不把“报告了但没修”混入已完成项。
- 同步更新 `README.md` 与 `README.en.md`（功能/限制/CLI 表/目录/门禁数字/文档索引），检查被引用的尺寸账本、申报书等是否过期；保留历史证据日志原样。
- 文档检查脚本：提取反引号中的 `docs/` 等路径逐条验证存在；grep 陈旧词（`进行中`、旧测试数/行数、`G4_FLASH_ATTN` 这类不存在开关、`single-full-attention-layer` 旧口径）；README 里的环境变量名与 `get_env_var`/C stub 对照。
- 运行 `python tools/build_i18n_docs.py` 重新生成 `docs/index.html`。

### 4. 提交与双远端同步

- `git status --short` 确认只含目标文件；不要把用户未跟踪目录（例如 `docs/paper/submission/`）加入提交。
- 提交用明确作者/日期；commit message 说明阶段与主题。
- 推送 GitHub 与 GitLink 两端并记录 SHA。GitHub 若需 API 重建 tree/commit（无本地凭据/代理阻断）：
  - 枚举文件用 `git -c core.quotepath=false diff-tree --no-commit-id --name-only -r HEAD`，否则中文文件名会带引号转义导致 `cat-file` 找不到；
  - 生成的 tree SHA 应与本地 `HEAD^{tree}` 一致，否则不要 PATCH ref；
  - 脚本输出中文时不要在 MoonBit 里用 `stdout_text()` 解析（可能触发 UTF-8 Malformed），改用 `Inherit` 或只输出 ASCII。
- **默认分支陷阱**：GitLink 的 `HEAD`/默认分支可能是 `master` 而本地分支是 `main`；推完 `main` 后检查 `git ls-remote gitlink`，若 HEAD 仍指向旧 `master`，执行 `git push gitlink main:master` 快进并再次核对 `HEAD == main == master`。
- 最终验证远端真实内容：`git ls-remote origin` / `git ls-remote gitlink`，以及 `gh api repos/<owner>/<repo>/contents/README.md -H "Accept: application/vnd.github.raw"`，确认新文案/门禁数字在远端生效，而不只看本地工作树。
