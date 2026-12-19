# L42 — 如何新增一个架构（树状兼容流程）

日期：2026-12-18
适用：MoonKUDA 新增模型/架构、新增量化或改造现有特征节点。
约束：架构语义进 `ModelSpec`；执行与驻留策略进 `ExecutionPlan`；不再新增 per-arch 层循环、
公共结构体架构字段、或只在 CLI 存在的配置分支。

---

## 0. 先选树路径（ModelSpec）

先确定新模型在特征树上的节点组合，而不是先写前向循环：

```
decoder/
  uniform | hybrid | looped
  dense | moe
  <arch_id>
```

把差异落到现有 `@engine.ModelSpec` 字段：

- 调度：`ScheduleSpec::{Uniform, Hybrid, Looped}`
- 注意力：`AttentionSpec`（GQA/QSA、QKV layout、RoPE kind/theta/sections、norm/gate）
- 状态：`StateKind::{KvOnly, Gdn, DeltaSsm}`
- FFN：`FfnSpec::{Dense, Moe}`（activation/router/expert 参数/共享专家）
- 残差：`ResidualSpec::{Standard, HyperConnection}`
- 嵌入/头：`EmbeddingSpec`（tied/untied、PLE）
- 额外：`ExtrasSpec`（rope_freqs、indexer、excluded blocks）
- 张量角色：`TensorRole` + `RoleBinding`

纯参数差异（层数、heads、eps、theta、vocab）只改 `ModelSpec` 数据，不写分支。
只有出现新的**计算语义**时，才在 `src/engine/spec.mbt` 新增枚举节点并在特征模块实现。

## 1. 复用或新增特征节点

| 需求 | 复用 | 新语义时新增 |
|---|---|---|
| Uniform/Looped 主机前向 | `src/host_runner.mbt` (`DecoderRunner`) | 新特征节点 adapter |
| Hybrid GDN/Delta | `stack.mbt` / `qwen4_forward.mbt` 特征节点 | 新 state kind 分支 |
| MoE 路由/FFN | `moe.mbt` / `hy_v3.mbt` / `gemma4.mbt` | 新 router/activation 节点 |
| 权重读取 | `WeightStore` (`weight_store.mbt`) | 新 `WeightFormat` |
| 策略/驻留 | `ExecPolicy` / `ExecutionPlan` (`exec_policy.mbt`) | 新 policy 字段（不放 ModelSpec） |
| Tokenizer | `TokenizerKind` + 统一 `encode/decode` | 新 family 节点 |

规则：

- 公共/收敛层（`service`、`server`、`selfcheck`、`catalog`、`workbench`、
  `host_runner`、`spec_capability`、`exec_policy`、`weight_store`）禁止出现
  `arch == "..."`、`arch_id == "..."`、`model_key` 前缀判断。
- 公共结构体禁止新增架构专属字段；执行期差异看 `ModelSpec`/`ExecutionPlan` 枚举，
  不看模型名字符串。
- 旧 `model_spec.mbt` legacy resolver 与既有 feature leaf（如 `qwen4_forward.mbt`）
  是迁移期允许保留的兼容面；新模型必须优先产出 `.spec.json` 边车，不依赖 legacy resolver。

## 2. 转换器产出 ModelSpec + 权重 + fixture

1. 转换器写 `ModelSpec` schema v1 JSON（`MODEL_SPEC_SCHEMA_VERSION`），至少包含：
   `arch_id`、`tree_path`、`common`、`schedule`、`attention`、`state`、`ffn`、
   `residual`、`embedding`、`extras`、`tokenizer`、`tensor_roles`；
2. 输出 `<snapshot>.spec.json` 边车（或后续格式的等价 metadata 段）；
3. 转换器内调用/复用 `tools/export_nanbeige_snapshot.py` 的 spec 生成与
   `validate_model_spec` 等价校验；
4. 生成最小可复现 fixture（放 `tests/fixtures/`），并同时提交 `.spec.json`：
   `tests/fixtures/<name>.bin.spec.json`；缺 sidecar 会被
   `tools/check_l42_rules.py` 拒绝。

## 3. 数值对拍与单测

- 写一个 Python/官方参考的 tiny 前向，记录 hidden RMS / logits RMS / top-k；
- 在 `src/` 增加 fixture 测试：优先跑统一 `DecoderRunner`（`runmodel` /
  `runnercheck`）或对应 feature leaf，不新增重复的公共结构体字段；
- 验证 `moonkuda specdump <fixture-or-model> --json` 输出树路径与
  `SPECDUMP: PASS`；
- 旧模型基线必须保持：
  - `q4full qwen4-exp.gidx 1/2`（qwen4exp top10/RMS）
  - `hyfull hy-mt3.gidx 1`
  - `gfull gemma4moe.gidx 1`
  - `nbfull`/`full` 小快照（nanbeige tiny / qwen08b）
  - `selfcheck qwen4-exp.gidx` / `selfcheck hy-mt3.gidx`

## 4. 自检与工作台能力

- 新模型先跑 `spec_capability_for_path` / `specdump`，确认：
  - `tree_path` 正确；
  - `missing_nodes` 只包含尚未实现的**具体特征节点**（不能是模糊的 arch 名称）；
  - 工作台/`ModelEntry` 的 `capability`、`missing_nodes` 能显示缺失项；
- `selfcheck <model.gidx>` 必须输出 `SC SPEC: PASS`，C1–C5 由 spec 特征判定；
  新架构若 C1/C2 有专属元数据契约，补到特征节点校验函数，不写 `arch ==` 分支；
- 服务侧先让 `spec_forward_missing(spec)` 返回空列表，再接入生成冒烟，
  否则 HTTP/工作台应显示 `forward-pending` 与具体缺失节点。

## 5. Review checklist（合并前）

- [ ] `ModelSpec` schema/字段合法，`validate_model_spec` 0 error；
- [ ] 转换器产出 `<model>.spec.json`，fixture 带 `.spec.json`；
- [ ] 没有新增 per-arch 层循环/公共结构体架构字段/CLI 专属配置分支；
- [ ] 核心/服务/自检没有 `arch ==`、`arch_id ==`、`model_key` 前缀分支；
- [ ] `moon check --target native --deny-warn`、`moon build --target native`、
      `moon test --target native` 全过；
- [ ] `python tools/check_l42_rules.py` 输出 `L42 RULES: PASS`；
- [ ] `specdump`、`selfcheck` 与旧基线回归证据写入 `docs/evidence/`；
- [ ] 需要策略差异时只改 `ExecPolicy`/`ExecutionPlan`，不改模型层枚举。

## 6. 常用命令

```bash
python tools/check_l42_rules.py
moon check --target native --deny-warn
moon build --target native
moon test --target native
./_build/native/debug/build/src/src.exe specdump <snapshot-or-gidx> --json
./_build/native/debug/build/src/src.exe selfcheck <model.gidx>
```
