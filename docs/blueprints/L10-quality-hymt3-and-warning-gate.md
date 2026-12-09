# L10 蓝图：hy-mt3 多 token 生成、C5 回复质量归因、警告清零与 deny-warn 门禁

日期：2026-12-09｜上一轮：L8（工作台与 MoE 接入）
用户拍板范围：S5 + S6 + C5 全部，含逐层 oracle 对拍定位不可读根因。

## 0. 本轮不做什么

- 不做量化 GEMM / FlashAttention / PagedAttention / CUDA Graph。
- 不做 llama.cpp 逐层数值 bit 对齐（项目契约明确不以逐层对齐为验收标准）。
- 不改 qwen4exp 的 234 个未支持张量类型，保持 forward-pending。
- 不改服务绑定地址与鉴权（D8 决策另议）。
- 不引入 llama.cpp 源码到本仓库：oracle 只作外部参照，不 vendor。

## 1. 现状事实（已核实）

| 事实 | 证据 |
| --- | --- |
| moon check --target native = 0 error / 183 warnings | 本地实跑 |
| 警告构成：deprecated 101（unsafe_to_char 33、json obj.get 17、Debug/Show 16、reinterpret_as_uint 11、Map capacity 8、ends_with 5、is Some 4 等）、deprecated_syntax 50（var x = 改为 let mut x =）、unused_value 15、reserved_keyword 9（method / ref 标识符）、unused_field 6、unused_constructor 2 | moon check --output-json 聚合 |
| moon check 支持 -d/--deny-warn | moon check --help |
| hy-mt3 服务路径只喂 prompt[0]、不跨 token 携带 KV | src/server.mbt gidx_single_token、src/hy_v3.mbt hyv3_forward（kv 容量 8 但 pos 恒为 0） |
| hy_v3 attention 已支持 pos>0（scores 0..=pos、逐位置写 K/V） | src/hy_v3.mbt hv_attention_step |
| 0.8B 输出合法但不可读（The capital of France is 续写为 意的ABLuela6） | docs/evidence/quality-fixes-2026-12-08.log |
| llama-cli 二进制不可用：0xC0000135（缺 CUDA runtime DLL），系统无 cudart、无 CMake on PATH | 本地实跑 |
| 但 MSVC cl 14.51 与 VS 内置 CMake 存在；Python 3.14 + torch 2.15 CPU + numpy + gguf 0.19 可用 | 本地实跑 |
| E:/A3.8/src/llama.cpp-fork 为完整 llama.cpp 源码（含 qwen35.cpp） | 目录检查 |

## 2. 蓝图（做到什么程度算完）

### S6 警告清零与门禁

- [ ] **步骤 1**：按警告类别逐类消除 183 条警告，一次一类，每类改完重跑 moon check --target native。
      Pass：moon check --target native --deny-warn 退出码 0，且输出 0 warnings。
- [ ] **步骤 2**：reserved_keyword 的 method / ref 标识符改名，确认无同名符号冲突。
      Pass：改名后 moon test --target native 58/58 通过（无引用断裂）。
- [ ] **步骤 3**：新增 tools/verify_warnings.ps1，封装 check+deny-warn+test 三段并以退出码反映结果。
      Pass：脚本退出码 0；人为注入一条废弃用法后脚本退出码非 0（红→绿可复跑）。
- [ ] **步骤 4**：把该脚本接入回归入口，新增 tools/verify_all.ps1 汇总。
      Pass：汇总脚本一条命令跑完 check/deny-warn/test/bench，输出分节结论。

### S5 hy-mt3 跨 token KV 多 token 生成

- [ ] **步骤 5**：在 src/hy_v3.mbt 增加序列前向：共享 KV 缓冲、pos 随 token 递增、复用既有 hv_attention_step 的 pos>0 路径。
      Pass：新增单测断言「同一 prompt 两次序列前向结果一致」且首 token 的 hidden 与单 token 前向相同。
- [ ] **步骤 6**：贪心生成循环：把上一步生成的 token 回灌序列，产出 >=2 token。
      Pass：/v1/completions（hy-mt3，max_tokens=2）返回 token 数 >=2，engine_scope 由 gidx-single-token 改为 gidx-multi-token。
- [ ] **步骤 7**：确定性：同 prompt 两次请求返回相同 token 序列。
      Pass：两次响应 token 数组逐位相同（证据落 docs/evidence/hymt3-multi-token.log）。
- [ ] **步骤 8**：耗时与容量上限显式化（seq_cap 8 改为可配；超限行为有定义）。
      Pass：超 prompt 长度时返回明确错误而非越界；实测单 token 仍约 41s 量级，记入证据。

### C5 回复质量归因（逐层 oracle 对拍）

- [ ] **步骤 9**：构建外部 oracle：llama.cpp CPU-only（GGML_CUDA=OFF）编译出 llama-cli 与 llama-eval-callback，源码用 E:/A3.8/src/llama.cpp-fork，产物落在 E:/A3.8/llama_oracle/（不入库）。
      Pass：llama-cli --version 退出码 0；eval-callback 可对同一 GGUF 打印逐层张量统计。
- [ ] **步骤 10**：基线确认：oracle 对 Qwen3.8-0.8B-Distill-Q8_0.gguf（同权重快照）生成 The capital of France is 的续写可读。
      Pass：oracle 输出含 Paris（或等价正确答案），证明权重与分词无问题。
- [ ] **步骤 11**：引擎侧新增逐层探针（CLI 子命令 layerdump）：按层打印 hidden RMS 与 lm_head top-k。
      Pass：输出层序完整、层数与模型层数一致。
- [ ] **步骤 12**：逐层对拍：oracle 的 eval-callback 逐层统计与引擎 layerdump 对齐比较，定位首个偏离层。
      Pass：证据日志给出「首个偏离层序号 + 该层 RMS 数值对比」两项具体数字，偏离判据为相对误差 >1%。
- [ ] **步骤 13**：按定位结果修一处根因（单变量），复跑步骤 12。
      Pass：首个偏离层后移，或该层相对误差 <=1%。
- [ ] **步骤 14**：以固定 5 条提示集做贪心解码，引擎与 oracle 的 top-1 token 序列逐条比较。
      Pass：5 条中至少 4 条 token 序列完全一致；不一致条目写入证据。
- [ ] **步骤 15**：把结论回写 docs/blueprints/self-consistency-contract.md 与 README 的 C5 状态行。
      Pass：文档中 C5 结论与步骤 14 实测一致，无空话式表述。

## 3. 核对与证据

| 编号 | 判据 | 证据落点 |
| --- | --- | --- |
| V-01 | deny-warn 退出码 0、0 warnings | 本地命令输出 |
| V-02 | 58/58 测试通过 | moon test --target native |
| V-03 | hy-mt3 多 token 与确定性 | docs/evidence/hymt3-multi-token.log |
| V-04 | oracle 基线可读 | docs/evidence/c5-oracle.log |
| V-05 | 首个偏离层与数值对比 | docs/evidence/c5-layer-diff.log |
| V-06 | 5 提示集一致度 | docs/evidence/c5-prompt-set.log |

## 4. Open questions（不阻塞开工，交付时一并上报）

- C5 根因可能是权重或分词问题而非引擎缺陷；步骤 10 的基线结论决定后续路径。若 oracle 也不可读，本轮 C5 转为「已排除引擎侧原因」并如实记录，不硬凑修复。
- hy-mt3 单 token 约 41s，步骤 6 的多 token 验证单次可能超过 120s，需按长超时跑。

## 5. 确认方式

用户已于 2026-12-09 拍板范围（S5+S6+C5 全部）。本蓝图断言表需用户再确认一次后开工。

## 6. 接续结果（2026-12-09）

C5 根因已定位并修复，完整证据见 `docs/evidence/c5-root-cause-2026-12-09.log`。

- 步骤 9：oracle 二进制存在（llama-cli 0.7.0-dev），但本轮加载同一 GGUF 失败
  （`blk.0.ssm_beta.weight` not found，fork 与 GGUF 命名不一致），eval-callback 未构建。
  标记 BLOCKED，不计通过。
- 步骤 10：oracle 基线未取得；权重/分词基线改由引擎多条提示可读性间接验证。
- 步骤 11：等价逐层探针已存在——`full <snap> <text>` 输出每 token 每层 hidden RMS。
- 步骤 12：首个偏离层 = 0（SSM 层）。两处根因都发生在第 0 层：
  conv tap 反向、post_attention_norm 漏残差。oracle 数值对比未完成。
- 步骤 13：按单变量顺序修复两处根因：
  A) `src/ssm.mbt` conv tap `(pos+t)%4` → `(pos+1+t)%4`；单独修复后仍不可读。
  B) `src/stack.mbt` / `src/ssm.mbt` 的 post_attention_norm 改为对 `hidden+proj` 归一化，
     FFN 输出加回该残差和；修复后 `The capital of France is` → ` Paris, and the`。
- 步骤 14：4 条提示均得到可读 top-1（France / Japan / Germany / 2+2），France 两次逐位一致；
  与 oracle 的 token 序列比较未完成（oracle 加载阻塞）。
- 步骤 15：README 与自洽性契约已回写 C5 状态与证据路径。

回归：`moon check --target native --deny-warn` exit=0；`moon test --target native`
59/59（新增 conv tap 单测 1 条）。

开放项：快照 layers=25 但无 blk.24 张量，layer 24 当前为无操作；直接 GGUF 路径
会把 MTP 层当普通 attention 执行，属另一潜在缺陷，未在本轮改动。