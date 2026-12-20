# L43 — 统一运行时闭环（Spec 迁移、Runner 抽象、节点化自检）

日期：2026-12-19
前置：L42 Phase 0–5（ModelSpec schema v1、WeightStore、Host Runner、ExecPolicy/ExecutionPlan、
tokenizer 树、capability/workbench/selfcheck 收敛、静态防回归）
状态：**Phase 0–2 已落地**（ModelRunner 接入 hy_v3 device backend；节点化自检完成；Phase 3 待继续）

---

## 0. 为什么需要 L43

L42 完成了“树状兼容骨架”，但从当前代码盘点看，距离“所有真实模型只经统一运行时执行”还有四个具体缺口：

1. **真实模型仍依赖 legacy resolver**
   - 只有 Nanbeige 有可用的 `<snapshot>.spec.json` 边车；
   - qwen4exp / hy_v3 / gemma4 / qwen35 仍由 `src/model_spec.mbt` 的 `build_legacy_spec` 按 arch 字符串推导；
   - `LazySnapshot` 仍是架构字段的存储载体，`WeightStore` 只是访问壳层。
2. **Runner/后端没有统一 facade**
   - `DecoderRunner` 只覆盖 Host Uniform/Looped KvOnly 与 Hybrid GDN；
   - qwen4exp / hy_v3 / gemma4 仍是独立 feature leaf 循环与入口；
   - `service.mbt` 的 GIDX 生成只认 hy_v3 特征组合，其他架构只能报 `forward-pending`。
3. **自检能力还没有完全节点化**
   - `selfcheck.mbt` 的 C1/C2 仍包含 qwen4exp / sigmoid-MoE 的专属检查；
   - 新架构仍需要改 `selfcheck.mbt`，而不是只补 TensorRole/节点校验。
4. **ExecutionPlan 尚未真正驱动执行选择**
   - `ExecutionPlan` 目前主要是声明式投影与日志；
   - qwen4exp 已使用 ExecPolicy，但 Host Runner、hy_v3/gemma4/service 仍未统一从 plan 读取策略。

L43 的目标不是重写内核，而是把“壳层兼容”推进到“执行闭环”：

```text
source path (gidx/gguf/snapshot.bin)
  -> WeightStore (source_path sidecar-aware)
  -> ModelSpec (sidecar priority; legacy resolver only fallback)
  -> ExecutionPlan (ExecPolicy + LayerPlan + StateLayout)
  -> ModelRunner facade
       ├─ HostDecoderBackend  (DecoderRunner)
       ├─ Qwen4GpuBackend     (Q4Forward/Q4State)
       ├─ SigmoidMoeBackend   (hy_v3 feature leaf)
       └─ Unsupported(missing_nodes)
  -> service / workbench / selfcheck / bench
```

---

## 1. 目标与非目标

### 目标

- 所有被仓库跟踪的模型索引（qwen4-exp / hy-mt3 / gemma4moe 等）优先从 `.spec.json`
  边车读取 ModelSpec，不再运行时走 legacy resolver；
- 统一 `ModelRunner` facade，由 ModelSpec 特征选择后端，服务/文本/bench/自检不再各自拼装；
- `ExecutionPlan` 成为 runner/service/selfcheck 的共同输入，而不只是日志；
- C1/C2 由 ModelSpec/TensorRole/能力节点生成，架构专属检查降到节点实现；
- 保留旧 CLI / 数值内核 / 证据基线，逐步降级而非一次性删除。

### 非目标（本蓝图不承诺）

- 不重写现有 PTX 内核、SSM/MoE/attention 数值实现；
- 不改变 qwen4exp 短窗口 `pos<4` 限制的数值语义（长上下文 QSA indexer 另立专项）；
- 不在本蓝图内做 tensor-parallel / multi-GPU / continuous batching 生产改造。

---

## 2. 分阶段计划

### Phase 0 — Sidecar 迁移与源路径感知（本阶段）

- `LazySnapshot` 增加 `source_path`：保存调用方传入的原始路径（GIDX 是 `.gidx`，
  MKW1 是 `.bin`），`path` 仍表示权重读取路径（GGUF 或 snapshot）；
- 新增 `read_spec_sidecar_for_snapshot` / `snapshot_spec_sidecar_path`：
  侧车查找顺序 `source_path.spec.json` → `path.spec.json`；
- `build_model_spec` 优先使用 snapshot 侧车，找不到才走 legacy resolver；
- 新增 MoonBit CLI `specwrite <path> [out_path]`：从已验证的 ModelSpec 写出 schema v1
  `.spec.json` 边车（默认 `<path>.spec.json`），供迁移/回归复现；
- 为仓库跟踪的 GIDX 索引生成并提交 `.gidx.spec.json`：
  `qwen4-exp.gidx`、`hy-mt3.gidx`、`gemma4moe.gidx`；
- `specdump` / `spec_capability_for_path` / `Q4Forward` 都要能识别 `META: source=...spec.json`。

判据：

- `specdump qwen4-exp.gidx`、`hy-mt3.gidx`、`gemma4moe.gidx` 均显示
  `META: source=<...>.spec.json`；
- 同一 ModelSpec 的 legacy 输出与 sidecar 输出 tree/summary 一致；
- `moon check --deny-warn`、`moon build`、`moon test` 全过（只许增加）；
- qwen4exp / hy_v3 / gemma4 基线不变。

### Phase 1 — ModelRunner facade 与后端选择

- 新模块 `src/model_runner.mbt`：
  - `RunnerBackend::{HostDecoder, Qwen4Gpu, SigmoidMoe, Unsupported}`；
  - `ModelRunner` 持有 `spec / store / plan / backend`；
  - 统一 API：`runner_new(store, spec, policy, seq_cap)`、`prefill`、`step`、
    `logits`、`generate_greedy`、`capability`；
- 后端选择只看 ModelSpec 特征（例如 DeltaSsm+HyperConnection/PLE → Qwen4Gpu；
  Sigmoid MoE + Uniform KvOnly → SigmoidMoe；Uniform/Looped/Hybrid GDN → HostDecoder）；
- `service.mbt` 的 `run_completion_timed` / `server.mbt` 只调用 `ModelRunner`，
  删除直接 `hyv3_generate` / `full_generate_ids` 分派；
- `run_unified_forward` / `bench` / `runmodel` 逐步复用同一个 facade。

判据：

- HTTP hy_v3 / snapshot 生成行为不变；
- qwen4exp 至少可通过 `ModelRunner` 完成一次 greedy step（受 `pos<4` 约束）；
- 未支持特征返回具体 missing nodes（而非静默空结果）。

### Phase 2 — 节点化自检

- 从 ModelSpec `tensor_roles` 生成 C1-ROLES / C2-DIMS 基础检查：
  按 `RoleBinding.pattern` 匹配实际张量名并校验关键维度；
- 把 C1-HCPLE / C3-REPLAY / C4-ROUTE 的架构专属逻辑改成节点函数：
  `HyperConnectionNode`、`SigmoidMoeRouterNode`、`DeltaSsmNode`；
- C5-FORWARD 改为调用 `ModelRunner` 通用健康检查；
- `selfcheck.mbt` 中不再出现 `sc_is_qwen4` / `sc_is_hyv3` 之类的模块硬分支。

判据：qwen4exp / hy_v3 / gemma4 / 未知架构都能按 spec 输出节点级缺失信息。

### Phase 3 — 降级与清理 legacy 面

- 所有仓库内模型 fixture/索引具备 sidecar 后，冻结 legacy resolver 的输入范围并在日志中提示；
- 移除 `model_configs.mbt` 固定 qwen08b/qwen2b 配置对服务路径的引用，仅保留 synthetic 测试；
- 将 `main.mbt` 的 per-arch CLI 别名收敛到统一 `runmodel`/`run` 命令；
- 更新 `tools/check_l42_rules.py` 的 allowlist（最终只保留 feature leaf 声明，不留 resolver）。

---

## 3. 接口边界（L43）

| 层 | 输入 | 输出 | 不允许知道 |
|---|---|---|---|
| Spec loader | snapshot + `.spec.json` sidecar | `ModelSpec` / `SpecError[]` | GPU/显存/HTTP |
| Planner | `ModelSpec + ExecPolicy` | `ExecutionPlan` | 具体模型名 |
| Runner | `ModelSpec + WeightStore + ExecutionPlan` | hidden/logits/capability | tokenizer/HTTP |
| Service | `ModelRunner + Tokenizer` | HTTP/SSE | 任何架构字符串 |
| Selfcheck | `ModelSpec + WeightStore + ModelRunner` | 节点化 C1–C5 | 架构硬编码 |

---

## 4. 风险与回退

| 风险 | 对策 |
|---|---|
| sidecar 与 legacy resolver 输出不一致 | `specdump` 同模型双输出 diff，边车生成后逐字段校验 |
| GIDX source_path 改变 `LazySnapshot` 公共结构 | `source_path` 属存储源路径，非架构字段；扫描脚本 field guard 已排除 `lazy_weights.mbt` 历史字段面 |
| service 改走 ModelRunner 影响 hy_v3 HTTP | 保留旧路径开关到 Phase 1 验收；先双跑，再切换默认 |
| qwen4exp 短窗口限制影响服务 | capability 明确暴露 `forward:state/delta_ssm` / context 限制，未支持时返回 missing nodes |
| 节点化自检改变输出文本 | 保留 `SC SPEC` / `C1–C5` 行格式，只把分支来源从模块移到节点 |

---

## 5. 验收基线（L43 全程保持）

- `moon check --target native --deny-warn`
- `moon build --target native`
- `moon test --target native`（当前 161/161，只允许增加）
- `python tools/check_l42_rules.py`
- `runnercheck tests/fixtures/nanbeige_tiny.bin 1`
- `runnercheck docs/evidence/moonkuda/weights/qwen08b-full.bin 1`
- `selfcheck docs/evidence/moonkuda/weights/qwen4-exp.gidx`
- `selfcheck docs/evidence/moonkuda/weights/hy-mt3.gidx`
- `q4full` token1/2、`hyfull`、`gfull` 证据基线不变。

---

## 6. Phase 0 开始项（本轮开发）

1. `LazySnapshot.source_path` + GIDX 源路径记录；
2. sidecar 查找顺序修正与 `build_model_spec` 接入；
3. `specwrite` CLI + MoonBit 写文件实现；
4. 为三个跟踪 GIDX 生成 sidecar 并验证 `specdump` 来源切换；
5. 回归测试与证据日志。

---

## 7. Phase 0 落地记录（2026-12-19）

| 交付 | 位置 |
|---|---|
| `LazySnapshot.source_path`：保存调用方路径（GIDX `.gidx` / MKW1 `.bin`），`path` 仍为权重读取路径 | `src/lazy_weights.mbt` |
| sidecar 查找顺序 `source_path.spec.json` → `path.spec.json`；`build_model_spec` 与 `specdump` 优先 source sidecar | `src/spec_json.mbt`、`src/model_spec.mbt` |
| `specwrite <path> [out]` CLI：写出 schema v1 `.spec.json` 边车（FFI 写文件） | `src/model_spec.mbt`、`src/main.mbt` |
| 跟踪 GIDX 边车：`qwen4-exp.gidx.spec.json` / `hy-mt3.gidx.spec.json` / `gemma4moe.gidx.spec.json` | `docs/evidence/moonkuda/weights/` |
| 测试 `L43 spec sidecar: snapshot source_path lookup and fallback`；证据日志 | `src/spec_json.mbt`、`docs/evidence/l43-phase0-spec-sidecar-2026-12-19.log` |

验收结果：

- 三个跟踪 GIDX 的 `specdump` 均输出 `META: source=<...>.spec.json`，`SPECDUMP: PASS`；
- `moon check --deny-warn` / `moon build` 通过；`moon test --target native --no-parallelize` **162/162**；
- `python tools/check_l42_rules.py` 0 违规；`selfcheck qwen4-exp.gidx` / `hy-mt3.gidx` PASS；
- `q4full qwen4-exp.gidx 1` 保持 `rms=1.8035543 top10=[1,220,13,63,332,487,83,294,2,510]`。

下一阶段（Phase 1）：新增统一 `ModelRunner` facade 与 `RunnerBackend` 特征选择，先把 service 的 GIDX/snapshot 生成路径收敛到同一 runner API。

---

## 8. Phase 1a 落地记录（2026-12-19）

| 交付 | 位置 |
|---|---|
| `ModelRunner` facade：`RunnerBackendKind::{HostDecoder, SigmoidMoe, Qwen4Gpu, Unsupported}`；特征选择、`generate_greedy`、HostDecoder `prefill/step/logits`、`service_ready`、`scope_name`、`missing_nodes` | `src/model_runner.mbt` |
| 特征映射：HostDecoder = Dense + (Hybrid GDN 或 Uniform/Looped KvOnly)；SigmoidMoe = Uniform KvOnly Gqa Separate Standard Moe(router=sigmoid) 无 PLE；Qwen4Gpu = DeltaSsm + HyperConnection + Moe + PLE | `src/model_runner.mbt` |
| service 收敛：`BoundModel` 持有 `ModelRunner`；`bind_model` 通过 `WeightStore + build_model_spec + model_runner_new` 构造；`run_completion_timed` 生成改为 `runner.generate_greedy`，不再直接分派 `full_generate_ids` / `hyv3_generate` | `src/service.mbt` |
| 测试：HostDecoder tiny `[17,31]` + prefill/step/logits；hy_v3/gemma4 后端选择；qwen4exp 一 token greedy `[1]` | `src/model_runner.mbt` |
| 证据日志（165/165、规则扫描、selfcheck/runnercheck 基线） | `docs/evidence/l43-phase1-model-runner-2026-12-19.log` |

验收结果：

- `moon check --deny-warn` / `moon build` 通过；`moon clean && moon test --target native --no-parallelize` **165/165**；
- `python tools/check_l42_rules.py`：93 files / 28839 lines / field-guard 11 / 0 violations；
- `selfcheck qwen4-exp.gidx` / `hy-mt3.gidx` PASS；`runnercheck nanbeige_tiny` / `qwen08b-full.bin` `maxdiff=0`；
- qwen4exp 通过 ModelRunner Qwen4Gpu 后端完成 `[1] -> [1]` 一 token greedy（受 kpool=4 限制，service_ready=false）。

Phase 1b（待继续）：为非 HostDecoder 后端补状态化 session（若需要交互式 prefill/step）、基于请求上下文的 qwen4exp service 准入，以及 bench/workbench 全部改用 ModelRunner。

---

## 9. Phase 1b 落地记录（2026-12-19）

| 交付 | 位置 |
|---|---|
| `ModelRunner::SigmoidMoe` GPU 路径：`ExecTarget::GpuPtx` 下按 hy_v3 几何守卫选择 `@engine.hy_forward_build` + `@engine.hy_generate_dev`，失败回退 host `hyv3_generate` | `src/model_runner.mbt` |
| 设备 context 缓存：`dev_ctx/dev_stream/dev_kv_cap` 挂在 `ModelRunner`；每轮 `hy_kv_reset`；支持 `ModelRunner::free` 释放 HyForward/stream | `src/model_runner.mbt` |
| 服务生命周期：`bound_free(model)` 在 `ensure_bound` 切换模型与 server idle_unload 时释放 runner 设备 context | `src/service.mbt`、`src/server.mbt` |
| 测试：hy_v3 device greedy 锚点 `[9419,2000] -> [120029,120030]`；证据日志 | `src/model_runner.mbt`、`docs/evidence/l43-phase1b-hyv3-gpu-2026-12-19.log` |

验收结果：

- `moon clean && moon test --target native --no-parallelize` **166/166**；`moon check --deny-warn` / `moon build` 通过；
- `L43 RUNNER HYV3 GPU: tokens=[120029, 120030]`（与 engine P2-7/P2-8 设备锚点一致）；
- `selfcheck qwen4-exp.gidx` / `hy-mt3.gidx` PASS；`runnercheck` 双模型 `maxdiff=0`；
- `python tools/check_l42_rules.py` 0 违规。

剩余 Phase 1b：通用状态化 session 对 SigmoidMoe/Qwen4Gpu 的 `prefill/step` 暴露，以及 bench/workbench 改用 ModelRunner。

---

## 10. Phase 2 落地记录（2026-12-19）

| 交付 | 位置 |
|---|---|
| 节点化自检模块：`sc_roles_presence`（required role pattern 解析到实际张量）、`sc_role_dims`（emb/attn 内维、MoE 专家维（含 fused gate_up `[dim,2*ffn_exp,E]` 与转置 down `[ffn_exp,dim,E]`）、sectioned RoPE、indexer/ssm/ple 角色存在性）、`sc_node_hcple`、`sc_node_replay`、`sc_node_route` | `src/selfcheck_nodes.mbt` |
| `selfcheck.mbt` 去模块分支：C1-C4 全部委托节点；C5 按 spec 特征选择 SigmoidMoe host 前向 / Q4Forward / skipped | `src/selfcheck.mbt` |
| legacy resolver 角色修正：HyperConnection 用 `output_hc_norm.weight` 作为 OutputNorm 且不要求独立 `attn_norm`；融合 gate+up 专家用 `blk.*.ffn_gate_up_exps.weight` 且不再要求 `ffn_up_exps` | `src/model_spec.mbt` |
| 重新生成并提交 `qwen4-exp.gidx.spec.json`、`gemma4moe.gidx.spec.json`（`hy-mt3.gidx.spec.json` 不变），三个 `specdump` 仍 `META: source=...spec.json` / PASS | `docs/evidence/moonkuda/weights/` |
| 测试 `L43 selfcheck nodes: dense tiny fixture roles, dims, and node coverage`；证据日志 | `src/selfcheck_nodes.mbt`、`docs/evidence/l43-phase2-selfcheck-nodes-2026-12-19.log` |

验收结果：

- `moon check --target native --deny-warn` / `moon build --target native` 通过；`moon clean && moon test --target native --no-parallelize` **167/167**；
- `selfcheck` 三个跟踪 GIDX 全部 `SELFCHECK: PASS`：qwen4exp `roles=27 missing=0` / `C1-HCPLE PASS` / `C4 delta_ssm` / `C5 split=true`；hy_v3 `roles=13 missing=0` / `C4 sigmoid`；gemma4 `roles=15 missing=0` / `C3 tensor=blk.0.ffn_gate_up_exps.weight`；
- `python tools/check_l42_rules.py`：94 files / 29174 lines / field-guard 12 / 0 violations；
- `selfcheck_nodes.mbt` 加入 field-guard，节点实现中无架构字符串分支。

下一阶段（Phase 3）：冻结 legacy resolver 输入范围并清理 `model_configs.mbt` / per-arch CLI 别名，最终收敛为统一 `runmodel`/`run`。
