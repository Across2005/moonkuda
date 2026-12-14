# L15 — P1-7 统一层循环 + 生成入口（GPU 必需）蓝图

## 0. 目标与不做什么

目标：把 P1-4 注意力层、P1-5 SSM 层、P1-6 LM head 接成 **24 层纯 GPU 前向 + 贪心生成入口**：
每 token 的 host 可见数据只有 4 字节 token id（embedding 在设备上取行，logits 全程留在设备）。
验收以「设备 vs host 参考」逐层 + 全栈 token 序列一致为准。

不做（本步之外）：
- prefill 批量化（P1-8）；采样（temperature/top-p 需 logits 回传 host，留 P1-9/P3）。
- 30B 分层驻留供给链（P2）；服务面接入（P3）。
- 性能门槛（tok/s ≥ 50）在 P1-9 端到端验收，不在本步立断言。

## 1. 已核实事实（决定设计）

- host 参考层栈是 `src/stack.mbt`（**正确**：交错 q/gate、sigmoid 门控、post_attention_norm
  作用于残差和、SwiGLU FFN）；`src/block.mbt` 的 0.8B 注意力是错的，不作参考。
- host recurrent 层参考是 `src/ssm.mbt`（已与 llama.cpp delta-net 对齐，P1-5 已逐段对拍）。
- 层结构：24 层 = 6 全注意力 + 18 recurrent（ArchSpec），每层 FFN 权重为
  post_attention_norm(F32) + ffn_gate/ffn_up/ffn_down(Q8_0)，全部已在 P1-2 驻留。
- Q8_0 行布局：每 32 权重 34 B（f16 scale + 32 int8），行距 = (1024/32)*34 = 1088 B；
  token t 的 embedding 行 = token_embd 的第 t 行（ggml ne0=1024 最快变化）。
- 设备状态（P1-3）：注意力层 KV cache、recurrent 层 conv ring + delta state，
  按层号分别存放；ring 位置是 host 侧控制值（每 token 前进一格）。
- P1-5/P1-6 已固化的 PTX 纪律：只用 strided scan + 严格大于比较 + 全局寻址重算；
  禁用非 param 派生的 u64 缓存基址；shared 寻址用 mov.u32 基址 + 单 u32 偏移。
- host 全栈黄金锚点（可再生）：`src.exe full <gguf>` → prompt [1,2,3] 贪心 token
  = [83912, 20009]（evidence/full-stack-qwen08b.log，本步需在本会话重新生成确认）。

## 2. 架构与端到端流

```
token id ──(embed_q8_0_row 核, 设备取行)──▶ hidden[1024]
   └─ for layer in 0..24:
        FullAttention: attn_forward_dev(hidden)  ─▶ res = hidden + attn_proj
        Recurrent    : ssm_step_dev(hidden)      ─▶ res = hidden + ssm_proj
        FFN(res): rmsnorm(post_attention_norm) → GEMV(ffn_gate) → GEMV(ffn_up)
                  → sigmoid → mul → GEMV(ffn_down) → hidden_next = res + fo
   └─ lmhead_argmax_dev(hidden) ─▶ 4 字节 token id
```

新增/改动文件：
- 新 `src/engine/embed_ptx.mbt`：`embed_q8_0_row` 核（32 线程/行，线程 b 负责第 b 个
  Q8_0 块：f16 scale + 32 int8 → 32 个 f32）。
- 新 `src/engine/layer_exec.mbt`：FFN 包装器 + 层权重结构 + `layer_exec_dev`（24 层循环）。
- 新 `src/engine/gen_dev.mbt`：`gen_dev_greedy`（embedding → 层循环 → LM head → argmax，
  直到 max_tokens 或 EOS；每 token host 流量 4 字节）。
- 新 `src/engine/layer_exec_test.mbt`：FFN / 注意力层 / recurrent 层 / 全栈 token 四组对拍。
- 改 `src/engine/moon.pkg`：无需新增依赖（复用现有 kernel 与 package 内 helper）。

## 3. 状态、并发与失败语义

- 设备状态所有权：DeviceStates（P1-3）由生成入口持有并按层号取用；ring pos、KV 槽位
  pos 为 host 侧计数，随 token 前进；conv ring 与 delta state 由 ssm_step_dev 原地推进。
- 失败语义：任一 kernel launch 失败 / 设备读回失败 → 立即返回 Err，不产生部分结果；
  生成入口在错误时返回已生成的 token 列表 + 错误串（不静默截断）。
- 并发：单 stream 顺序发射；层与层之间有数据依赖，靠 stream 顺序保证；无并行层。

## 4. 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-1 | 四门禁全绿，测试数 ≥107 | check/test/build/verify_all 输出 | cmd |
| L0-2 | 每 token host 可见数据仅 4 字节 token id | 代码审查：生成路径无 hidden/logits 的 d2h | read |
| L0-3 | 新 PTX 核只用已验证构造（无 shared 树、无 u64 缓存基址） | 代码审查 | read |
| L0-4 | 设备层语义与 src/stack.mbt + src/ssm.mbt 逐段一致 | 代码审查 + 逐层对拍通过 | read |

### L1 对象规格
对象 A：FFN 包装器（src/engine/layer_exec.mbt）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| A-1 | FFN 输出 vs host SwiGLU 参考 maxrel ≤1e-5 | 测试断言 + 打印 | cmd |
| A-2 | FFN 输入不被就地破坏（res 保留） | 测试断言 | cmd |

对象 B：单层（注意力 blk.3 / recurrent blk.1）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| B-1 | 注意力层（含 FFN）输出 vs host 端口 maxrel ≤1e-5 | 测试断言 | cmd |
| B-2 | recurrent 层（含 FFN）输出 vs host 端口 maxrel ≤1e-5 | 测试断言 | cmd |

对象 C：全栈生成
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| C-1 | prompt [1,2,3] 的 GPU 贪心 token 序列 == host 全栈锚点 | 测试断言 + 两侧打印 | cmd |
| C-2 | 24 层后 hidden 有限且 RMS 有界（< 1e4） | 测试断言 | cmd |
| C-3 | 生成入口每步只读回 4 字节 | 代码审查 + 读回字节数断言 | read |

### L2 人工抽查
- 生成文本可读性（跑一个中文提示，观察输出是否成句）——留 P1-9。

## 5. 步骤与 Pass 条件

- [ ] 步骤 1：写 embed_ptx.mbt（embed_q8_0_row 核）
      Pass：moon check exit 0；核可按名加载；单行反量化 vs host 值 maxdiff ≤1e-6
- [ ] 步骤 2：写 layer_exec.mbt 的 FFN 包装器 + 层权重结构
      Pass：FFN 对拍测试通过（A-1/A-2）
- [ ] 步骤 3：写 layer_exec_test.mbt 的注意力层与 recurrent 层对拍
      Pass：B-1/B-2 通过，测试数 ≥108
- [ ] 步骤 4：写 gen_dev.mbt 生成入口 + 全栈 token 对拍
      Pass：C-1/C-2/C-3 通过；host 锚点在本会话重新生成并留档
- [ ] 步骤 5：落证据 docs/evidence/p1-7-layer-loop-2026-12-14.log
      Pass：文件含四门禁原始输出与全部对拍数据
- [ ] 步骤 6（恒有）Verify：停引擎 → check → test → build → verify_all → 白名单 add → 提交 → 双仓推送
      Pass：提交存在且推送成功（失败保留本地）；工作树无计划外改动

## 6. 风险与缓解

- embedding 行反量化写错偏移 → 步骤 1 用单行 host 对拍锁死。
- 层数/顺序错（MTP 层）→ 用 ArchSpec 的 layer_ids（P1-1 已验证 24 层）驱动，不硬编码。
- host 锚点漂移（host 路径本身未与 llama.cpp 对齐）→ 本步只主张「设备 ≡ host」；
  与 oracle 的一致性是 P1-9 的门槛，不在本步下结论。
- 全栈首 token 不一致 → 沿用 P1-5/P1-6 的逐段读回法二分定位到层。

## 7. Open Questions（不阻塞，交付时上报）

- 采样（temperature/top-p）需要 logits 回传 host（248320 f32/token），与「每 token 4 字节」
  目标冲突；本步只做贪心，采样方案留待 P1-9/P3 决策。
