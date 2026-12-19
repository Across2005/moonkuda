# L42 — MoonKUDA 树状兼容引擎设计规划

日期：2026-12-18
状态：**Phase 5 已落地**（Part 0/1：ModelSpec schema v1 + sidecar + WeightStore 壳层；
Part 2：统一 Host Runner 覆盖 Uniform/Hybrid/Looped 调度并通过 nanbeige/qwen35 双跑对拍；
Part 3：ExecPolicy/ExecutionPlan 壳层接入 qwen4exp/hy_v3/gemma4，环境开关迁入 policy；
Part 4：tokenizer 统一分派、service/catalog/workbench/selfcheck 收敛到 ModelSpec 能力树；
Part 5：清理剩余 per-arch 分支、加入静态防回归检查与新增架构流程，
旧 per-arch 入口与设备内核保留为兼容路径）
基线：`5556021` → `91cff4b` → `b0ef99f` → `7d91112` → `9906ffc`（接入 → 规划 → Phase 0/1/2）；
Phase 3 记录见 §11，Phase 4 记录见 §12，Phase 5 记录见 §13；当前 161/161 测试

---

## 0. 目标与结论先行

问题：MoonKUDA 现在已经能跑 qwen35、gemma4、hy_v3、qwen4exp、nanbeige，
但每接一个模型都会往公共结构体/CLI/自检里加一组专属字段或分支：

- `LazySnapshot` 同时塞了 SSM、MoE、RoPE sections、PLE、HC、indexer、PLE n-gram 等所有架构字段；
- `ModelEntry` / `GgufInfo` / `ModelConfig` 也是“全架构扁平字段”；
- `main.mbt` 一条架构一个子命令（`full` / `q4full` / `hyfull` / `gfull` / `nbfull`）；
- 前向实现分别是 `stack.mbt`、`gemma4.mbt`、`hy_v3.mbt`、`qwen4_forward.mbt`、`nanbeige.mbt`，
  每套自己实现层循环、KV/状态、LM head 和文本入口；
- tokenizer 也已经出现两族（GPT-2 byte-unicode BPE 与 SentencePiece 风格 BPE），当前按命令选择；
- 新架构配置靠 model_key 前缀/硬编码（例如 `nb_config_for` 用 `has_prefix("nanbeige")` 固定
  `loops=2 / theta=1.2e8 / skip_final_norm=false`）。

这样的问题是：架构能力不是“可组合的树”，而是“在一条主干上不断打补丁”；新模型成本 =
改公共结构体 + 加 CLI + 复制层循环 + 加自检分支，最后配置与模型互相污染。

**目标设计：三层正交 + 一棵特征兼容树**

```
                    ┌──────────────────────────────┐
                    │  Engine Core（与模型无关）      │
                    │  scheduler / KV / sampler /   │
                    │  service / session / metrics  │
                    └──────────────┬───────────────┘
                                   │ ModelSpec（声明式）
             ┌─────────────────────┼─────────────────────┐
             ▼                     ▼                     ▼
   ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
   │ Architecture Tree│  │ WeightStore      │  │ Tokenizer Family │
   │ Feature Nodes    │  │ MKW1 / GIDX /…   │  │ BPE-GPT2 / SP /… │
   └────────┬─────────┘  └──────────────────┘  └──────────────────┘
            │
            ▼
   ┌──────────────────┐
   │ ExecutionPlan    │  target / kernel / residency policy
   └──────────────────┘
```

核心约束：

1. **架构树**只描述计算语义（层调度、注意力、FFN、归一化、位置编码、残差、状态、额外头）；
2. **权重存储**（MKW1 快照 / GIDX 直连 GGUF / 未来 BF16/量化快照）与架构解耦，统一 `WeightStore`；
3. **执行策略**（CPU/GPU、Tier0、逐层流式、预取、专家缓存、量化内核）与架构解耦，统一 `ExecutionPlan`；
4. **tokenizer** 也是独立的小树，不再由模型命令决定；
5. 引擎核心、调度、服务、自检、工作台里**禁止出现 `arch == "..."` 或 model_key 前缀判断**；
   所有差异要么在 `ModelSpec` 数据里，要么在对应特征节点实现里；
6. 新模型 = 在架构树上选/加**特征叶节点** + 转换器产出 `ModelSpec` + 权重 + fixture，
   **不新增一套层循环、不新增公共结构体字段、不新增 CLI 子命令**。

---

## 1. 现状盘点（为什么必须现在重构）

| 维度 | 当前实现 | 问题 |
|---|---|---|
| 架构元数据 | `LazySnapshot` 30+ 字段混合；`ModelEntry`/`GgufInfo` 扁平字段；`model_configs.mbt` 固定两模型 | 每加模型改公共 struct；字段含义靠猜测；旧新格式不一致 |
| 模型身份 | `model_key` 前缀、`arch` 字符串、命令行名三套并行 | 无法统一校验；workbench 只能给 `forward-pending` 模糊结论 |
| 前向 | `stack.mbt`（qwen35）、`gemma4.mbt`、`hy_v3.mbt`、`qwen4_forward.mbt`、`nanbeige.mbt` 各自实现循环 | 层循环/KV/状态/LM head 重复；优化只覆盖单模型 |
| 权重格式 | `load_lazy`（MKW1 v2/v3）与 `load_gguf_direct`（GIDX v1–v3）字段不统一 | 模型前向直接读 `snap.xxx` 形成格式耦合 |
| 执行策略 | `q4_forward_ensure_gpu`、Tier0、epref、prefetch、batch env 开关直接写在 qwen4 前向里 | 策略与架构耦合，换模型/换卡难复用 |
| tokenizer | `tokenizer.mbt`（GPT-2）与 `tokenizer_sp.mbt`（SentencePiece），调用点手选 | 新 tokenizer 类型继续复制函数 |
| 自检 | `selfcheck.mbt` 按 `arch` 写 C1–C5 分支 | 新模型要改自检；未支持架构只能整项 SKIPPED |
| CLI/服务 | `main.mbt` 按子命令走不同入口；`service.mbt` 分 `bind_entry`/`bind_gidx_entry` | 功能面（文本、bench、HTTP）无法统一复用 |

已有的正确基础（要保留而不是推倒）：

- `engine/arch_spec.mbt` 已经验证“架构差异尽量数据化，层循环按 spec 执行”的方向；
- 设备层 kernel / transport / slice_reader / disk cache 已经可复用；
- MKW1 `.idx` 与 GIDX 的按需读/反量化接口清晰；
- 现有 CLI 与 selfcheck 是迁移期的回归锚点。

---

## 2. 架构树：根是 Decoder，节点是可组合特征

### 2.1 树形语义

树不是“每个模型一个叶子类”，而是**共享根 → 能力分支 → 叶节点参数**。
同一条路径上的父节点提供通用执行骨架，子节点只覆盖自己的特征实现。

```
DecoderRoot（所有自回归 decoder 共享：embedding → block stack → final norm → lm_head → sampling）
├── Schedule
│   ├── Uniform          所有层同一种 block
│   ├── Hybrid           按 layer_ids 指定 full-attn / recurrent 层型（qwen35、qwen4exp）
│   └── Looped           物理层复用 N 圈；每圈独立 KV；可配置每圈后 norm（nanbeige）
├── Attention
│   ├── Gqa                causal GQA，标准 separate q/k/v/o
│   ├── GqaFusedQkvGate   融合 q+gate / 融合 qkv（qwen35、gemma）
│   └── GqaQsa            QSA indexer / 稀疏窗口（qwen4exp，后续长上下文）
├── AttentionExtras（正交小节点）
│   ├── qk_norm / q_norm+k_norm / v_norm
│   ├── QKV layout：separate / fused_qkv / fused_qkv_gate / per-head interleave
│   ├── RoPE：full / partial(n_rot) / sectioned(sections) / rope_freqs 表 / none
│   └── attention_gate / bias / softcap
├── State（正交）
│   ├── KvCache          每逻辑层 K/V；Looped 下按 (loop, physical_layer) 分片
│   ├── GdnState         conv1d ring + delta 状态（qwen35）
│   └── DeltaSsmState    delta 状态（qwen4exp，可写回设备）
├── Ffn
│   ├── Dense            SiLU / GELU / GEGLU；gated/non-gated；独立/融合 gate_up
│   └── Moe              router（softmax/sigmoid/grouped） + topk + norm/scale +
│                        routed experts + optional shared expert +
│                        expert 布局与权重格式（由 WeightStore/ExecutionPlan 决定）
├── Residual
│   ├── Standard         x + f(x)
│   └── HyperConnection  HC 宽度/低秩/mix/inject（qwen4exp）
├── EmbeddingHead
│   ├── tied / untied lm_head
│   ├── PLE             per-layer token embedding + n-gram（qwen4exp）
│   └── 特殊 head        decision/marker 等（未来 Sage-Decision）
└── Extras
    ├── rope_freqs 外部表（gemma4）
    ├── LoopNorm        per-loop final norm
    └── block exclusions（如 qwen4exp 排除 blk.40 MTP）
```

现有模型在树上的位置（由 `ModelSpec` 的特征组合表达，不靠名字分支）：

| 模型 | 路径/组合 | 相对父节点的增量 |
|---|---|---|
| `qwen35`（0.8B/2B） | Decoder → Hybrid(GDN+GQA) → Dense(SwiGLU) | 融合 qkv_gate、qk_norm、partial RoPE(64)、GDN 状态、tied head |
| `nanbeige`（4.3-3B） | Decoder → Uniform(GQA) → Dense(SwiGLU) → **Looped(22×2)** | full RoPE(1.2e8)、独立 lm_head、per-loop final norm、每圈 KV 索引 |
| `gemma4` | Decoder → Uniform(GQA+rope_freqs+V norm) → Dense/MoE(shared, GEGLU) | rope_freqs 表、V norm、per-expert scale、共享专家 |
| `hy_v3` | Decoder → Uniform(GQA) → MoE(sigmoid-normalized) | sigmoid 路由、`expert_weights_norm`、scale、qk_norm |
| `qwen4exp` | Decoder → Hybrid(attention/DeltaSSM) → MoE(IQ1_S, shared) + **HC + PLE + QSA** | HC 宽残差、PLE n-gram、QSA indexer、Tier0/epref（后者属于执行策略而非架构） |

### 2.2 节点实现规则

- 每个节点只写自己的算子/状态逻辑，不遍历整个模型；
- 父节点（`DecoderRoot`）统一负责：
  - 层调度（Uniform/Hybrid/Looped 的迭代器）；
  - 残差/归一化顺序；
  - KV/状态槽位分配与释放；
  - LM head / sampling 接口；
- 特征节点通过 `Spec` 参数化（例如 `AttnSpec` / `FfnSpec`），
  同一特征实现可供多个模型复用；
- 只有当某个模型出现**新的计算语义**时才新增特征节点，
  纯参数差异（层数、heads、eps、theta、vocab）只改 `ModelSpec` 数据。

---

## 3. 统一数据模型（MoonBit 侧建议）

> 下面是接口形态规划，不要求一次落地；实现时应继续保持
> `moon check --deny-warn` 与既有数值路径不变。

### 3.1 声明式 `ModelSpec`

把当前分散在 `LazySnapshot` / `ModelEntry` / `GgufInfo` / `nb_config_for` 中的架构差异
集中为一个可序列化、带版本号的 `ModelSpec`：

```moonbit
pub struct ModelSpec {
  schema_version : Int
  arch_id : String            // "qwen4exp" / "nanbeige" / ...
  tree_path : Array[String]   // ["decoder","hybrid","moe","qwen4exp"] 用于日志/能力查询
  common : CommonSpec         // dim/ffn/vocab/layers/head_dim/eps/ctx/tied_lm_head
  attention : AttentionSpec   // layout, qk_norm, gqa, rope, qsa, ...
  schedule : ScheduleSpec     // Uniform | Hybrid(layer_kinds) | Looped{physical,loops,...}
  state : StateSpec           // kv/gdn/delta 参数
  ffn : FfnSpec               // Dense(...) | Moe(...)
  residual : ResidualSpec     // Standard | HyperConnection(...)
  embedding : EmbeddingSpec   // standard / ple / untied head
  extras : ExtrasSpec         // rope_freqs, block_exclusions, ...
  tensor_roles : Array[RoleBinding] // canonical role -> 该模型张量名模式
}
```

`ModelSpec` 的关键规则：

1. **只含语义，不含驻留/后端策略**：
   不包含 `Tier0`、`epref`、`gpu`、`prefetch`、`F32/BF16 快照` 等执行决定；
2. **验证在加载时完成**：
   维度乘积、层型列表与层数一致、MoE expert count/ffn_exp、Looped physical×loops、
   tensor role 完整性都变成可定位错误（`SpecError{path, reason}`）；
3. **可追溯**：
   转换器写入、日志打印、catalog/工作台缓存保存 `tree_path + schema_version`；
4. **旧格式兼容**：
   旧 MKW1/MKW1 v3/GIDX v3 没有完整 `ModelSpec` 时，用**显式 Legacy 解析表**按
   `format + model_key/arch` 构造 spec（保留当前行为），读到新字段格式优先用新字段；
   legacy 表是迁移期兼容层，不再往公共 struct 加字段。

### 3.2 架构节点分派（避免递归类型复杂化）

实现上采用“**扁平 spec + 枚举节点**”即可，不需要递归 AST：

```moonbit
pub enum ScheduleSpec {
  Uniform
  Hybrid(HybridSchedule)
  Looped(LoopSpec)
}
pub enum FfnSpec {
  Dense(DenseFfn)
  Moe(MoeFfn)
}
pub enum ResidualSpec { Standard; HyperConnection(HcSpec) }
```

层执行器按枚举分派到对应特征模块；需要扩展时新增枚举分支和节点实现，
不改层循环骨架。若某节点需要专属 kernel，在 `ExecutionPlan` 的 `OpImpl` 里选择，
而不是在层循环里写 `if arch == ...`。

### 3.3 `TensorRole` 与转换器契约

统一一组 canonical tensor role（与 GGUF/当前 `blk.N.*` 命名接近，但不等于任何单一框架）：

```
token_embd, output_norm, lm_head,
blk.N.attn_norm, blk.N.attn_q/k/v/o, blk.N.post_attn_norm,
blk.N.ffn_gate/up/down, blk.N.ffn_gate_inp, blk.N.ffn_*_exps, ...
blk.N.ssm_in/qkv/gate/out/conv1d/...
```

- 每个模型叶节点提供 `TensorMap`（canonical role → 原权重名/布局/dtype）；
- GIDX/MKW1 的 loader 只负责按名字/偏移/类型提供张量，不认识架构；
- 转换器（`export_nanbeige_snapshot.py`、`export_gguf_weights.py`、GIDX 生成工具等）
  在转换时校验 role 完整性和维度，写出 `ModelSpec`（建议 `<snapshot>.spec.json` 或
  MKW1/MKW1-v4 header 扩展；GIDX 用 v4 metadata 段；二者共用同一 JSON schema）。

### 3.4 `WeightStore` 抽象（与格式解耦）

当前前向直接依赖 `LazySnapshot` 的 `path / is_direct / gg_type / data_off`；
规划为统一存储接口：

```moonbit
pub enum WeightStore {
  Mkw1(Mkw1Store)
  Gidx(GidxStore)
}

fn ws_meta(store, name) -> TensorMeta?
fn ws_read_f32(store, name) -> FixedArray[Float]?
fn ws_read_rows(store, name, row_start, rows, out) -> Bool
fn ws_read_expert(store, name, expert, out) -> Bool
fn ws_resolve_role(store, role) -> String?  // 通过 ModelSpec.tensor_roles
```

- 模型执行层只要求“按 role 读 float/rows/expert”，不知道是 MKW1 F32 还是 GIDX 量化；
- 当前 `lazy_tensor` / `lazy_expert_slice` / `moonku_gguf_dequant` 保留为实现细节；
- 驻留策略（Tier0/缓存/预取/GPU 上传）属于 `ExecutionPlan`，可按 role 配置。

### 3.5 `ExecutionPlan`（架构 × 目标 × 资源 的产物）

```moonbit
pub struct ExecPolicy {
  target : Target            // CpuHost | Sim | Gpu{Ptx}
  vocab_chunk : Int
  residency : ResidencyPolicy // StreamLayer | Resident | Tiered{...} | ExpertLru{...}
  prefetch : PrefetchPolicy
  quant_kernels : KernelPolicy
}

pub struct ExecutionPlan {
  spec : ModelSpec
  policy : ExecPolicy
  layers : Array[LayerPlan]  // 归一化后的可执行层计划
  state_layout : StateLayout // KV/GDN/Delta 槽位、每层/每圈偏移
  ops : Array[OpPlan]        // 每个算子选 Host/PTX/融合实现
}
```

这样：

- `q4full` 的 Tier0/epref/融合内核、`hyfull` 的设备层、`nanbeige` 的主机逐层流式，
  都只是同一 `ExecutionPlan` 的不同 policy/op impl；
- 8 GB/16 GB/32 GB 主机只改 `ExecPolicy` 预算，不改模型代码；
- 环境开关可映射为 policy 字段，继续保留 A/B 回退。

### 3.6 `ModelRunner` 统一接口

```moonbit
pub struct ModelRunner { spec; store; plan; state; }

pub fn runner_new(store, spec, policy) -> ModelRunner?
pub fn runner_prefill(runner, tokens) -> Result[PrefillResult, String]
pub fn runner_step(runner, token) -> Result[StepResult, String]
pub fn runner_logits(runner, hidden, top_k) -> Result[Array[(Int, Float)], String]
pub fn runner_free(runner) -> Unit
```

- 文本生成、bench、HTTP 服务、selfcheck 都只调用 `ModelRunner`；
- 现有 `run_full_forward` / `run_nanbeige_forward` / `run_q4_full_forward`
  迁移期保留为薄命令包装；
- host reference 与设备优化路径共享同一接口，便于 diff 对拍。

### 3.7 Tokenizer 小树

```moonbit
pub enum TokenizerKind {
  Gpt2ByteBpe                // qwen GGUF 导出 MKT1
  SentencePieceBpe{          // nanbeige 等
    metaspace : Bool,
    byte_fallback : Bool,
    add_bos : Bool,
    add_eos : Bool,
  }
}
```

- MKT1 文件携带 `kind`（或 `ModelSpec.tokenizer.kind` 指定），`load_tokenizer` 返回统一 `Tokenizer`，
  `encode/decode` 内部按族分派；
- 模型文本入口只接受 `Tokenizer` 接口，不再出现“nanbeige 走 encode_sp、qwen 走 encode”。

### 3.8 自检与能力查询

把 selfcheck 改为由 spec 生成检查计划：

- C1-META：通用字段 + 当前树路径节点的必填能力校验（如 Looped 检查 physical/loops、
  MoE 检查 expert_count/used/ffn_exp、Hybrid 检查 layer_kinds 长度）；
- C2-DIMS：按 `TensorRole` 检查所有必需 role 的维度/布局；
- C3-REPLAY：按 `WeightStore` 的反量化/读取能力检查（无量化则 F32 读取）；
- C4-ROUTE：仅 `FfnSpec::Moe` 执行，否则输出 `SKIP (无 MoE 节点)`；
- C5-FORWARD：由 `ModelRunner` 通用跑 token A/B，检查 finite / RMS / 区分度。

工作台/服务/CLI 统一查询：

```moonbit
fn engine_support(store) -> Result[ModelSpec, SupportReport]
// 失败时返回缺失的树路径/能力，如 ["decoder","hybrid","moe","qwen4exp","qsa"] 或
// "unsupported attention.layout=rotary_interleaved"
```

不再有模糊的 `forward-pending`；而是明确“缺哪个节点/哪个参数不支持”。

---

## 4. 迁移路线（保持现有数值与门禁，不推倒重来）

原则：**先加抽象壳层与双跑对拍，再逐模型迁移，最后删旧重复实现**。
每个阶段都可独立回退（保留旧入口/环境开关），不改变已有基线。

### Phase 0 — 基线与契约冻结（本轮规划后第一步）

- 固化当前基线证据：`q4full token 1/2` top10/RMS、`hyfull`、`gfull`、
  `full` qwen08b/qwen2b、`nbfull` token1 2 步、`selfcheck` 双模型、150 测试；
- 定义 `ModelSpec` schema v1（JSON）+ `TensorRole` enum + `SpecError`；
- 写一个只读的 `spec dump` 工具/命令：对现有 GIDX/MKW1 生成 spec 并打印树路径，
  不接入执行层；
- 判据：无任何数值路径变化；输出与现有归档基线一致。

### Phase 1 — 元数据统一（数据迁移，不动计算）

- 转换器输出 `ModelSpec` 边车/头部扩展：
  - Nanbeige：把 `nb_config_for` 的 `loops=2/theta=1.2e8/skip_final_norm=false`
    移入 converter 产出的 spec，删除 runtime 的 key 前缀判断；
  - qwen35：`ModelConfig` 从导出配置迁移为 spec 生成；
  - qwen4exp/hy_v3/gemma4：GIDX 头部字段迁入同一 schema，旧 GIDX 走 legacy resolver；
- `LazySnapshot` 只保留存储字段（path/tensors/format），架构字段通过 `ModelSpec` 访问；
- 判据：`ginfo`/`SNAPSHOT`/日志输出与旧值一致；150 测试 + 双 selfcheck 全过。

### Phase 2 — 统一 Host Runner（先覆盖 dense + looped + qwen35）

- 实现 `DecoderRoot` 通用层遍历与 `ScheduleSpec`（Uniform/Hybrid/Looped）；
- 把现有 `stack.mbt` 的 attention/ssm、`nanbeige.mbt` 的 attention/MLP/RoPE 包装成
  特征节点实现（先作为 adapter 调用旧函数）；
- 新增统一命令（暂定 `model run/generate`），旧 `full/nbfull/qwen08b/2b` 保留为 alias；
- 双跑对拍：old runner vs new runner 的 hidden/logits Rms/top10；
- 判据：nanbeige tiny fixture 与官方 PyTorch 对拍保持；qwen35/bench/文本输出不变；
  测试数不减少，selfcheck 不变。

### Phase 3 — 设备执行与驻留策略统一（qwen4exp / hy_v3 / gemma4）

- 定义 `ExecPolicy`/`ExecutionPlan`，把 `MOONKUDA_Q4_*` 映射为 policy 字段；
- qwen4exp 的快速路径（Tier0、epref、融合 GEMV、GPU 小算子）作为
  `OpImpl`/`ResidencyPolicy` 替换现有 `q4_forward.mbt` 中硬编码策略；
- hy_v3/gemma4 的设备层 similarly 接入 `OpPlan`；先双路径对拍，再切换默认；
- 判据：q4full token 1/2 top10 一致、RMS 相对差保持现有容差；hyfull/gfull 基线不变；
  selfcheck C1–C5 全 PASS；旧环境开关继续可用。

### Phase 4 — 服务/工作台/tokenizer/自检收敛

- `service.mbt` 去掉 `bind_entry` vs `bind_gidx_entry` 的架构分支，统一 `ModelRunner`；
- `catalog`/`workbench` 保存 `tree_path`、能力报告、缺失节点，支持新架构自动识别；
- tokenizer 树合并 `tokenizer.mbt` / `tokenizer_sp.mbt` 到统一入口；
- `selfcheck.mbt` 由 spec 生成 C1–C5；新增架构只补节点校验；
- 判据：HTTP 生成不回归；workbench 对未知架构给出具体缺失节点；测试与 selfcheck 全过。

### Phase 5 — 清理与防回归

- 删除/降级不再使用的旧 per-arch 层循环、重复配置结构、CLI 专属分支；
- 增加静态检查规则（CI / review checklist）：
  - 引擎核心、调度、服务、selfcheck 不允许出现 `arch ==`、`model_key` 前缀判断；
  - 新模型必须提交 `ModelSpec` + converter 校验 + fixture/对拍证据；
  - 公共结构体禁止新增架构专属字段（只允许 `ModelSpec` 扩展节点）；
- 文档：新增《如何新增一个架构》流程：选树路径 → 复用/新增特征节点 →
  converter 产 spec → fixture 对拍 → 自检能力校验 → 旧基线回归。

---

## 5. 关键接口边界与命名约定

| 层 | 输入 | 输出 | 不允许知道 |
|---|---|---|---|
| Converter | 原始权重 + config | `WeightStore` 文件 + `ModelSpec` + `.idx/.mcfg` | 目标 GPU/主存大小 |
| Spec/Registry | 元数据 | `ModelSpec` + 树路径 + 校验错误 | 调度/采样/HTTP |
| Planner | `ModelSpec` + `ExecPolicy` | `ExecutionPlan`（层计划/op impl/驻留） | 具体模型名 |
| Runner | `ExecutionPlan` + `WeightStore` | hidden/logits | tokenizer/服务 |
| Tokenizer | MKT1/spec | tokens/text | 权重格式/架构执行 |
| Service/Scheduler | ModelRunner + Sequence | HTTP/流式响应 | 任何模型内部差异 |
| SelfCheck | spec + store + runner | C1–C5 报告 | 架构硬编码分支 |

命名建议：

- canonical role 用 `blk.N.attn_q`、`blk.N.ffn_gate` 等已有 GGUF 风格名；
  新模型转换器负责把原生态命名（如 HuggingFace `self_attn.q_proj`）映射到 role；
- 树路径字符串稳定（如 `decoder/hybrid/moe/qwen4exp`），用于工作台和日志，
  不用于执行期字符串比较分支（执行看 `ModelSpec` 枚举）。

---

## 6. 验收与回退

每阶段必须同时满足：

1. `moon check --target native --deny-warn` 0 error；
2. `moon build --target native` 成功；
3. `moon test --target native` 全过（当前基线 150/150，只允许增加）；
4. `selfcheck qwen4-exp.gidx`、`selfcheck hy-mt3.gidx` C1–C5 PASS；
5. 各模型基线逐项 diff：
   - `q4full ... 1/2` top10 与 RMS 容差；
   - `hyfull`/`gfull`/`nbfull`/`full` qwen08b/2b 输出与日志基线；
   - `nanbeige` tiny fixture 官方 PyTorch 对拍与真实权重 Python 参考对拍；
6. 每阶段保留旧入口或环境开关（如 `MOONKUDA_ENGINE_LEGACY=1`）至少一个迭代周期。

风险与对策：

| 风险 | 对策 |
|---|---|
| 重构影响 qwen4exp 高度优化路径 | 先以 adapter 双跑，按 stage 对比 top10/RMS；优化内核原样保留在 OpImpl |
| 递归/复杂类型影响 MoonBit 编译与可读性 | 用扁平 spec + 枚举组合，不引入动态对象系统/深递归 |
| 旧快照无 arch 元数据 | Legacy resolver 显式表（仅迁移期），新转换器必须产 spec |
| 配置/格式版本分叉 | Schema version + 转换器校验 + `spec dump` 检查 |
| 工作量失控 | 按 Phase 提交，每个 Phase 独立可回退、可验收；先跑通 dense/looped/qwen35 再迁 MoE 设备路径 |

---

## 7. 下一步（本规划落地顺序）

1. 先落 **L42 文档 + `ModelSpec`/`TensorRole` schema 草案**（可先放 `src/engine/spec.mbt` 类型定义与纯校验单测）；
2. 做 `spec dump`（不改执行），给现有 5 个模型生成 spec，确认每个树路径都能完整表达现有语义；
3. 从 **Nanbeige + Qwen35** 开始迁统一 Host Runner（路径最短、无量化设备策略干扰）；
4. 再迁 qwen4exp/hy_v3/gemma4 到 `ExecutionPlan`/`OpImpl`，保持 q4full/hyfull/gfull 基线；
5. 最后收敛 service/catalog/workbench/selfcheck/tokenizer 并加防回归检查。

---

## 8. Phase 0 落地记录（2026-12-18）

本轮只加元数据 schema 与只读 dump，未触碰任何前向/设备 kernel 路径：

| 交付 | 位置 |
|---|---|
| `ModelSpec` schema v1 / 子 spec 枚举 / 校验 / JSON 序列化 | `src/engine/spec.mbt` |
| 现有 MKW1/GIDX → ModelSpec 的 legacy resolver；`specdump` CLI | `src/model_spec.mbt`、`src/main.mbt`（`specdump` 分支） |
| 规范 `TensorRole` 扩展（global / MoE / shared / HC / PLE / indexer / ffn_post_norm） | `src/engine/tensor_names.mbt`、`src/engine/role_report.mbt` |
| 未改动前向：`stack.mbt` / `gemma4.mbt` / `hy_v3.mbt` / `qwen4_forward.mbt` / `nanbeige.mbt` 均零改动 | — |
| 证据日志（7 个模型全部 `SPECDUMP: PASS`） | `docs/evidence/l42-phase0-specdump-2026-12-18.log` |

现有模型树路径（由 `moonkuda specdump` 实测）：

| 模型 | 树路径 | 关键能力 |
|---|---|---|
| qwen35 (0.8B/2B) | `decoder/hybrid/dense/qwen35` | hybrid attn=6/recurrent=18；fused_q_gate；partial RoPE(64)；GDN state |
| nanbeige (4.3-3B) | `decoder/uniform/dense/looped/nanbeige` | looped physical=22 loops=2 norm_per_loop=true；full RoPE(128)；untied lm_head |
| gemma4 | `decoder/uniform/moe/gemma4` | freq_table RoPE；MoE 128/8 ffn=704 shared=true；GEGLU |
| hy_v3 | `decoder/uniform/moe/hy_v3` | MoE 128/8 ffn=768 router=sigmoid shared=true |
| qwen4exp | `decoder/hybrid/moe/qwen4exp` | hybrid attn=10/recurrent=30；qwen4 41 声明层排除 MTP 后 40 执行层；gqa_qsa；sectioned RoPE(64)；delta_ssm；HC(4/256)；MoE 256/8 shared=true；PLE |

Phase 0 测试：`moon test --target native -f "*L42 spec*"` 3/3（tiny nanbeige spec + JSON parse、
schema 校验成功/失败路径）；总测试 153/153。下一阶段（Phase 1）把 legacy resolver 的
架构常量迁入转换器产出的 `<snapshot>.spec.json` 边车/元数据段，并引入 `WeightStore` 接口壳层。

---

## 9. Phase 1 落地记录（2026-12-18）

| 交付 | 位置 |
|---|---|
| ModelSpec schema v1 JSON 解析/序列化、`<path>.spec.json` 读取 | `src/spec_json.mbt`（`parse_model_spec_json`、`read_spec_sidecar`、`spec_meta_source`） |
| `build_model_spec` 优先 sidecar、缺失时回退 legacy resolver；`specdump` 打印 `META: source=...` | `src/model_spec.mbt` |
| Nanbeige 转换器输出 `.spec.json`（`num_loops`、`rope_theta`、`skip_loop_final_norm`、`max_position_embeddings` 等进入 spec）；新增 `--spec-only` | `tools/export_nanbeige_snapshot.py` |
| Nanbeige runtime 不再用 model_key 前缀硬编码：`nb_config_for` 从 ModelSpec 的 `Looped`/`rope.theta` 派生 | `src/nanbeige.mbt` |
| `WeightStore` 接口壳层（format/has_tensor/tensor_meta/read_tensor/read_expert_slice） | `src/weight_store.mbt` |
| 证据日志（tiny + 真实 Nanbeige 均 `META: source=...spec.json`） | `docs/evidence/l42-phase1-sidecar-2026-12-18.log` |

要点：

- tiny fixture 重新生成后 `common.context=64`（legacy resolver 为 0），测试据此证明 sidecar 生效；
  真实 Nanbeige4.3-3B `nanbeige43-3b-full.bin.spec.json` 已生成（被 `.gitignore` 忽略，本地保留）。
- tiny fixture sidecar `tests/fixtures/nanbeige_tiny.bin.spec.json` 入库，JSON 解析 roundtrip 测试
  `spec_to_json(parse(js)) == js`。
- 现有 qwen4exp/hy_v3/gemma4/qwen35 仍走 legacy resolver（无 sidecar 时打印 `META: source=legacy resolver`），
  下一阶段随转换器/Phase 2 统一迁移；所有前向数值路径零改动。
- 测试：`moon test --target native -f "*L42*"` 5/5（Phase 0 三项 + JSON roundtrip/sidecar + WeightStore）；
  全套 155/155；双 selfcheck PASS；Phase 0 的 `specdump` 7 模型结果仍 PASS。

下一阶段（Phase 2）：统一 Host Runner —— `DecoderRoot` 通用层遍历 + `ScheduleSpec`（Uniform/Hybrid/Looped）
覆盖 nanbeige 与 qwen35，旧函数先作为特征节点 adapter 双跑对拍。

---

## 10. Phase 2 落地记录（2026-12-18）

| 交付 | 位置 |
|---|---|
| `DecoderRunner`（`DecoderRoot` 通用调度、embedding/lm_head、per-loop/final norm、prefill/step API） | `src/host_runner.mbt` |
| 统一前向 CLI `runmodel <snapshot.bin> [token_id] [steps]` | `src/main.mbt` + `run_unified_forward` |
| 双跑对拍 CLI `runnercheck <snapshot.bin> [token_id]` | `src/main.mbt` + `run_runner_check` |
| `WeightStore` 行读取与通用 LM head（F32 snapshot / GIDX 分块点积） | `src/weight_store.mbt`（`read_embedding_row`、`logits_for`） |
| 证据日志（nanbeige tiny + qwen08b） | `docs/evidence/l42-phase2-host-runner-2026-12-18.log` |

实现要点：

- `runner_new` 从 `ModelSpec` 选择 backbone：
  - `Looped/Uniform + KvOnly + Gqa` → `HostBackbone::Dense`（Nanbeige 路径，复用 `NbLayerWeights`/`nb_layer_step`）
  - `Hybrid + Gdn` → `HostBackbone::GdnHybrid`（qwen35 路径，复用 `ssm_step`/`attention_step`/`StackState`）
- 调度遍历统一：
  - `Looped` 按 `physical_layers × loops`、每 `(loop, layer)` 独立 KV slot；
  - `Hybrid` 按 `ScheduleSpec.layer_kinds` 分派 Recurrent/FullAttention；
  - prefill 采用层外层顺序（每个 `(loop, layer)` 权重加载一次应用到全部 prompt token）；
  - norm 规则：`Looped.norm_per_loop=true` 每圈后 norm；其余所有模型在末尾做一次 `output_norm`。
- 旧入口 `full` / `nbfull` / `q4full` / `hyfull` / `gfull` 与现有数值 kernel 全部保留；Phase 2 仅新增并行统一入口。

双跑结果（maxdiff 为全部 logits 最大绝对差）：

| 模型 | 新 runner top10 | 旧路径 top10 | logits maxdiff | 结果 |
|---|---|---|---|---:|
| nanbeige tiny (`[1,2,3]` prefill + step) | 与旧一致 | 与旧一致 | **0** | PASS |
| qwen08b snapshot token 1 | `[220,198,95772,264,16,561,760,17,357,5328]` | 相同 | **0** | PASS |

测试：新增 `L42 unified runner: nanbeige tiny matches legacy NbRunner`，总测试 **156/156**；
`moon check --deny-warn` / `moon build` 通过；qwen4exp/hy-mt3 selfcheck PASS。

下一阶段（Phase 3）：把统一 `ExecutionPlan`/`ExecPolicy` 与 `WeightStore` 接入设备快速路径
（qwen4exp / hy_v3 / gemma4），先以 adapter 切换并保持 `q4full`/`hyfull`/`gfull` 数值基线与环境开关。

---

## 11. Phase 3 落地记录（2026-12-18）

| 交付 | 位置 |
|---|---|
| `ExecPolicy`（target/residency/batch/aux/prefetch/tier0/delta_gpu/vocab_chunk）、`ExecutionPlan`/`LayerPlan`/`StateLayout`/`OpImpl`；`exec_policy_from_env` / `execution_plan_build` / `execution_plan_summary` | `src/exec_policy.mbt` |
| qwen4exp 快速路径环境开关迁入 `ExecPolicy`：`q4_forward_build_with_policy`，`q4_forward_build` 保留为 env 包装；`q4_gpu_init(f.policy)`、`q4_forward_ensure_gpu`、delta GPU 判定读取 policy | `src/qwen4_forward.mbt` |
| hy_v3 / gemma4 CLI 入口改用 `WeightStore` 打开 GIDX 并打印 `PLAN:`（纯壳层，不改变数值/内核） | `src/hy_v3.mbt`、`src/full_forward.mbt` |
| 证据日志（含 `PLAN:` 行、q4full/hyfull/gfull 基线与双 selfcheck） | `docs/evidence/l42-phase3-exec-policy-2026-12-18.log` |

要点：

- 默认 `ExecPolicy`（env 未设置）保持原 qwen4 快速路径语义：batch/aux/prefetch/tier0/delta_gpu 全开，residency=tiered；`MOONKUDA_Q4_*=0` 映射到对应 false（tier0=false 时 residency=stream_layer）。
- `execution_plan_build` 仅把 ModelSpec+policy 投影为 `LayerPlan`（Uniform/Hybrid/Looped 展开、physical_layer/loop_idx/slot）与 `StateLayout`（kv_slots/recurrent_slots/loops/delta_gpu）；当前阶段不分配设备内存、不切换内核。
- 基线一致：qwen4exp token1 `rms=1.8035543 top10=[1,220,13,63,332,487,83,294,2,510]`，token2 `rms=1.855236`；hy_v3 token1 top10 `[34,32,42,50,44,628,35,51,37,54]`；gemma4 token1 top10 `[146672,12023,87578,91966,28943,45379,150994,12799,123202,104751]`。
- 测试：新增 `L42 ExecPolicy` 与 `L42 ExecutionPlan` 两项，总测试 **158/158**；`moon check --deny-warn` / `moon build` 通过；qwen4exp/hy-mt3 selfcheck PASS。

下一阶段（Phase 4）：service/catalog/workbench/selfcheck/tokenizer 收敛到统一 ModelRunner/WeightStore/Tokenizer；Phase 5 清理 per-arch 循环并加防回归检查（核心层禁止 `arch ==` / model_key 前缀）。

---

## 12. Phase 4 落地记录（2026-12-18）

| 交付 | 位置 |
|---|---|
| `TokenizerKind` 树（Gpt2ByteBpe / SentencePieceBpe）、MKT1 词表自动识别、统一 `encode`/`decode` 分派；Nanbeige 文本入口改用统一入口 | `src/tokenizer.mbt`、`src/tokenizer_sp.mbt`、`src/nanbeige.mbt` |
| `SpecCapability` 与 `spec_forward_missing`（纯 ModelSpec 特征枚举判定缺失节点）；`spec_capability_from_snapshot` / `spec_capability_for_path` | `src/spec_capability.mbt` |
| `ModelEntry` 增加 `tree_path`/`capability`/`missing_nodes` 并写入/读取 catalog JSON；`inspect_model`、`apply_gidx` 通过 spec 能力报告填充 | `src/catalog.mbt`、`src/catalog_load.mbt` |
| workbench `Prep`/`ModelGroup` 保存树路径/能力/缺失节点；`wb_gidx_report` 用特征判定 verdict 与具体缺失节点；`wb_connect_load/generate` 改用 `WeightStore` 与 spec 能力；cache 写入保留能力字段 | `src/workbench.mbt` |
| service `bind_model` 统一 snapshot/GIDX 唤醒与能力日志（保留 `bind_entry`/`bind_gidx_entry` 兼容入口）；`run_completion_timed` 统一 GIDX 就绪判定；server completion 统一委托 service，models JSON 输出树路径/能力/缺失节点 | `src/service.mbt`、`src/server.mbt` |
| selfcheck 通过 `WeightStore` 加载并先输出 `SC SPEC`（ModelSpec 树路径/tokenizer）；C1–C5 分支判定改用 spec 枚举，不再有 `arch ==` | `src/selfcheck.mbt` |
| 证据日志（workbench 缺失节点、qwen4exp/hy_v3/gemma4 selfcheck、160/160 测试） | `docs/evidence/l42-phase4-service-tokenizer-selfcheck-2026-12-18.log` |

要点：

- `spec_forward_missing` 对当前 GIDX 服务/生成支持面给出具体缺失节点：例如 gemma4 为 `forward:ffn/router=softmax`，qwen4exp 为 hybrid/gqa_qsa/delta_ssm/router/residual/ple 等节点，nanbeige 为 looped/dense；未知架构走 legacy resolver 的 `arch_id` 错误并原样成为缺失节点。
- workbench 测试实测：`gemma4moe.gidx` → `verdict=forward-pending missing=["forward:ffn/router=softmax"]`；`hy-mt3.gidx` → `verdict=ready missing=[]`。
- selfcheck 新增 `SC SPEC: PASS | tree=... arch=... tokenizer=...`，qwen4exp / hy_v3 / gemma4 均 `SELFCHECK: PASS`；C1–C5 语义与数值结果不变。
- 测试：新增 `L42 SpecCapability` 与 `L42 workbench` 两项，总测试 **160/160**；`moon check --deny-warn` / `moon build` 通过。
- 兼容说明：本次通过 service 层统一 GIDX 的 forward-ready 判定与生成调用，`hyv3_generate`/`hyv3_top_tokens` 等既有内核保持不变；HTTP 生成路径对已验证的 hy_v3 特征组合与旧实现调用同一函数、同一 scope。

下一阶段（Phase 5）：清理/降级旧 per-arch 循环与配置结构，增加静态防回归检查（核心/服务/自检禁止 `arch ==`、model_key 前缀判断），补《如何新增一个架构》流程文档。

---

## 13. Phase 5 落地记录（2026-12-18）

| 交付 | 位置 |
|---|---|
| 静态防回归脚本：扫描 `src/**.mbt` 禁止 `arch ==` / `arch_id ==` / `model_key` 前缀分支（显式 allowlist 仅 `model_spec.mbt` legacy resolver 与 `qwen4_forward.mbt` feature leaf）；扫描 10 个收敛模块的公共结构体禁止架构专属字段；fixture 必须带 `.spec.json` | `tools/check_l42_rules.py`、`tools/verify_all.ps1` |
| `moon test` 内建防回归测试（核心/服务/自检文件分支扫描） | `src/l42_rules.mbt` |
| 清理：`host_runner` legacy adapter 按 `ScheduleSpec`/`StateKind`/`FfnSpec` 特征选择（去掉 `arch_id ==`）；`nanbeige` config 按 Looped+Dense 特征判断；`service.bind_model` 合并 snapshot/GIDX 公共路径；workbench 复用 snapshot 报告并单次查找 prep；engine profile 元数据 schema 改为 match 表（扫描 0 违规） | `src/host_runner.mbt`、`src/nanbeige.mbt`、`src/service.mbt`、`src/workbench.mbt`、`src/engine/profile.mbt` |
| 降级旧路径：`model_configs.mbt` 标注为 legacy qwen35 engine-loop fixture；`bind_gidx_entry` 标注为兼容 alias | `src/model_configs.mbt`、`src/service.mbt` |
| 新增架构流程指南（选树路径 → 复用/新增特征节点 → converter 产 spec → fixture 对拍 → 自检能力 → 基线回归 + review checklist） | `docs/blueprints/L42-adding-an-architecture.md` |
| 证据日志（规则扫描 PASS、runnercheck 双模型、selfcheck 双模型、161/161 测试） | `docs/evidence/l42-phase5-cleanup-guard-2026-12-18.log` |

要点：

- `python tools/check_l42_rules.py`：`scanned 92 source files / 28245 lines, field-guard files=10, violations=0` → `L42 RULES: PASS`。
- 旧基线保持：`runnercheck nanbeige_tiny` 与 `runnercheck qwen08b-full.bin` 均 `maxdiff=0, top10_match=true`；`selfcheck qwen4-exp.gidx` / `hy-mt3.gidx` 均 PASS。
- 测试：新增 `L42 anti-regression: core/service/selfcheck have no arch or model_key branches`，总测试 **161/161**；`moon check --deny-warn` / `moon build` 通过。
- 备注：`engine/profile.mbt` 的 GGUF metadata schema 允许表仍是显式表（用 match 表达）；若未来新增 profile 支持的 metadata schema，需要同步维护该表和对应测试，但不得在 core/service/selfcheck 增加架构字符串分支。
