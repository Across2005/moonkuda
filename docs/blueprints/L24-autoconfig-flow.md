# L24（草案）— 自动识别 + 流模式：MoE 无关的供给编排层

## 0. 目标与不做什么
目标（用户 2026-12-15 方向）：引擎从 hy-mt3 特化流水线泛化为
**profile 自动识别 → 流模式决策 → 按速量引导数据过 GPU** 的通用 MoE 供给层，
使 qwen35/hy-mt3/qwen4exp 及后续 MoE 以配置而非改码接入。
不做：qwen4exp 前向实现（P3 独立阶段，L24 只留扩展面）；不改任何数值语义
（切换后全锚逐位是硬门）；不做自动换量化档（只报告建议，改档须用户拍板）。

## 1. 现状盘点（证据）
- 已有自动识别先例：arch_spec.mbt（ArchSpec/LayerKind/arch_layer_count，0.8B 路径
  按 kind 分派层循环）；P1-0/P2-1 reconcile 与 selfcheck C1/C2 全走 GGUF 元数据。
- hy GPU 路径硬编码：hy_forward.mbt:59-122 的 dim=2048/hd=128/half=64/fe=768/
  ff=6912/n_exp=128/vocab=120832（n_layers/kv_cap/scale/eps 已入参或 GGUF）。
- 每层专家 dtype 目前以「读 tensor 再分派」实现（ty()/down_k），属半自动——
  L19 混合精度教训证明 dtype 必须显式入 profile 才可审计。

## 2. 断言表
### L0 全局硬约束
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| L0-1 | 泛化零数值漂移：qwen35 与 hy 全部锚（P1-7d/9c、A/B/D/E/G/H）逐位不变 | 全量套件对照 | cmd |
| L0-2 | 四门禁+全量口径+证据提交推送 | 同 L21/L22 纪律 | cmd |
| L0-3 | profile 是唯一形状来源：hy_forward/moe/attn 设备路径无模型形状字面量 | grep hy_*.mbt/moe_dev.mbt 数字字面量白名单外 0 命中 | cmd |

### L1 对象 O1：EngineProfile 自动识别
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| O1-1 | profile := {arch,dim,nh,nkv,hd,fe,ff,n_exp,topk,vocab,rope_base,eps,scale, kv 几何} 全部由 GgufMeta/GIDX 导出 | derive_profile 单测：三模型输出 == 人工对账表（P1-0/P2-1 已录值）逐字段相等 | cmd |
| O1-2 | 逐层类型序列（Dense/MoE/Attn/Recurrent）与每层张量 dtype 表入 profile | qwen35=[6 attn+18 ssm]、hy=[1 dense+47 moe]、qwen4exp=[30 ssm+10 attn]（41 块，MTP 块剔除）三例断言 | cmd |
| O1-3 | 未知 arch 明确报错（不静默套默认） | 构造假 arch 元数据 → Err 文本断言 | cmd |

### L1 对象 O2：FlowPlan 流模式
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| O2-1 | FlowPlan := profile 导出 {reader 槽字节=max(专家切片), 槽数, 热池预算=VRAM空闲−Tier0(profile)−KV−预留, 每 token 预期流量=n_moe层×topk×均切片, 保热 N 上限} | 单测：hy-mt3 手工值 == 导出值（数字出处 p2-1 证据） | cmd |
| O2-2 | L23-Y/Z 的实现全部接 FlowPlan，无模型常量 | grep 新代码 0 命中形状字面量 | cmd |
| O2-3 | 实测标定项（链路速率/盘重放率/TPOT）运行时采样入 FlowPlan 报告 | H 测输出 plan vs actual 行 | cmd |

### L1 对象 O3：速量控制（数据以一定速度和量过 GPU）
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| O3-1 | 判定式：bytes_token×(1−hits) ≤ min(disk_rate,link_rate)×TPOT_budget；不满足→降级动作表（提保热优先级→缩投机→报告建议），不许静默超支 | 单测构造三档参数断言决策枚举 | cmd |
| O3-2 | 每步实测 plan/actual 字节与速率差入证据（hub/PLANE 计数已具） | H 测新增 PLAN 行 | cmd |

### L1 对象 O4：新模型扩展面
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| O4-1 | RoutingSemantics 枚举（SigmoidTopK(hy)/SoftmaxTopK(gemma4)/其它）+ 每语义一个 probe 断言位，qwen4exp 接入仅增 profile+adapter | 代码审查引文 | read |
| O4-2 | 本蓝图不实现任何新架构前向 | git diff 白名单外 0 命中 | read |

## 3. 步骤（草案，批准后排期）
- [ ] O1（可与 L23 并行，纯元数据零风险）：derive_profile + 三模型对账单测。Pass：O1-1..3。
- [ ] O2：L23-Y/Z 落地后回接 FlowPlan（先实现后泛化，避免空想接口）。Pass：O2-1..3。
- [ ] O3：判定式 + 降级决策表 + PLAN 行。Pass：O3-1..2。
- [ ] O4：路由语义枚举 + probe 位（只留面）。Pass：O4-1..2。提交推送（恒有 Verify）。

## 4. 设计论证（为什么先实现后泛化）
- L23-Y/Z 未定型时抽 FlowPlan 接口 = Speculative Generality（bug-review 启发式）；
  O1 与 L23 正交（元数据层），可先行——qwen35 路径已有同构先例证明该形状可用。
- 「一定的速度和量」的正确形态 = O3 判定式：速度=min(各级带宽)×利用率，量=激活稀疏×
  切片字节——两端都可实测，不存在自由参数玄学。

## 5. Open questions
- O1 是否现在就做（不等 L23）？倾向：是（零风险且 L23 的 Y-1 槽字节可直接取 profile 导出）。
- FlowPlan 的 VRAM 空闲探测：512MiB 分配探针每机一次缓存，还是每次 build 重探？
