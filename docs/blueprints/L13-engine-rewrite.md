# L13 蓝图：MoonKUDA 引擎一次性重写（统一架构描述 + 纯 GPU 路径）

> **口径优先级（2026-12-12 修订：分层驻留）**：本蓝图的**目标架构**仍有效；其 **§3.4 R3 权重面口径**
> 已被用户 2026-12-12 拍板的「分层驻留」取代：token 无关权重常驻显存，热专家用显存 LRU，
> 其余经 RAM→PCIe 流过。**「权重零常驻」不再是有效口径**。
> 权威路径以 `docs/blueprints/L14-pure-gpu-path.md`（断言表）与 canonical `plan.md` 为准。
> 本文件保留 §3.4 的修订痕迹以备追溯，不删除（AGENTS.md 硬规则 5）。

## 0. 目标与边界

**目标**：重写推理引擎——从「1 条 GPU 引擎 + 6 条 host-only 分架构前向」改为「**1 条架构描述驱动的统一引擎 + 1 套算子层（GPU 生产 / CPU oracle）**」。生产路径纯 GPU：算子数学全部在设备执行；CPU 后端仅作单测与 A/B 对拍 oracle，不进生产路径。

**用户已拍板（2026-12-10）**：
- 落地方式：**一次性重写**（新包全新实现，架构差异全数据化，hy-mt3 语义按 fork 重新实现，最后整体切换）。
- CPU 定位：**纯 GPU**（无驱动即报错退出；CPU 仅作对拍 oracle）。

**非目标**：
- 不做 qwen4exp 的完整前向语义（重写后由统一引擎承载，但分阶段接入；本蓝图以 hy-mt3 为首个完整落地目标）。
- 不追 llama.cpp 逐 bit 对齐；A/B 判据为逐 token id 相同 + 数值容差（沿用既有 logit 差 <0.05 近平局判据）。
- 不引入新外部依赖：PTX/C ABI 在现有 52 入口内扩展；解析层复用现有 `tools/export_gguf_weights.py`。
- 不改权重文件格式语义（GIDX v3 头可追加字段，不改已有字段含义）。

## 1. 现状证据（实测）

| 事实 | 证据 |
|---|---|
| 生产前向零 GPU 执行 | `bench` 默认 0.294 tok/s vs `MOONKUDA_FORCE_SIM=1` 0.307 tok/s（强制 CPU 不变慢） |
| 一条 GPU 引擎 + 六条 host-only 前向 | `block.mbt`(872, GPU) vs `full_forward.mbt`(522)、`hy_v3.mbt`(655)、`gemma4.mbt`(246)、`ssm.mbt`(398)、`moe.mbt`(247)、`qwen4exp.mbt`(445) |
| 六条前向均无 GPU 调用 | 上述文件中 `ku_launch`/`ku_*` 零命中；GPU 只在 `api.mbt`→`block.mbt`→`kernels.mbt` 与算子级 e2e |
| 每模型新增一份前向 = 病因 | `hy_v3.mbt` 为 30B 新增 655 行；`qwen4exp.mbt` 新增 445 行；架构差异被写成代码而非数据 |
| gemv PTX 已是 M 行并行 | `PTX_GEMV`：每 warp 一行，`blockIdx.x=m`，grid=M，params p_A/p_x/p_y/p_k；dispatch 固定 M=1 |
| sim 孪生支持任意 M | `sim_gemv(mat,x,y,m,k)` |
| 硬件 | RTX 5060 Laptop，8151 MiB 总 / 6917 MiB 空闲 |
| 包布局支持多包 | `moon.mod` 已 import `across2005/moonkuda/src/console`；子包格式 `pkgtype(kind="library")` |

## 2. 目标架构

```
新包 src/engine/  (pkgtype(kind="library")，旧 src/ 保持不动直到最终切换)
├─ arch_spec.mbt     架构描述：ArchSpec + 架构注册表（架构差异全部数据化）
├─ tensor_names.mbt  张量名模板 + 别名解析（取代 per-arch 硬编码字符串）
├─ op_layer.mbt      算子层：统一 op 接口 + 后端选择（GPU 生产 / CPU oracle）
├─ dequant_gemv.mbt  量化融合 GEMV（Q4_K/Q6_K/BF16/Q8_0）设备端实现
├─ weights_dev.mbt   设备常驻权重 + 专家按路由流式（pinned staging + 双缓冲）
├─ layer_exec.mbt    统一层循环：按 ArchSpec 层类型执行 attention/ssm/moe/hc/ple
├─ engine.mbt        引擎入口：生成/批处理，GPU 必需，CPU 仅 oracle 模式
└─ engine_test.mbt   单测（含 CPU oracle 对拍）
```

**数据化架构差异**（全部进 ArchSpec，不写 per-arch 代码）：

| 维度 | 字段 | hy_v3 例 | qwen4exp 例 |
|---|---|---|---|
| 层类型序列 | layers : Array[LayerKind] | dense×1 + moe×47 | ssm/attn/moe 混合 |
| 张量名 | names : NameMap（模板+别名） | blk.{i}.attn_q.weight | blk.{i}.hc_attn_down_inject.weight（合并 down+inject） |
| rope | rope_base / rope_sections / rope_pairing | 11158840 / 无 / NEOX | 1e7 / [11,11,10,0] / NeoX+IMRoPE |
| MoE 语义 | gate_mode / selection_bias / weights_norm / weights_scale | sigmoid + bias 只喂 top-k | 同族 |
| 混合专家 | hc_count / hc_low_rank | 0 | 4 / 256 |
| PLE | ple_ngram / ple_heads / ple_conv / ple_layer | 无 | 3 / 8 / 4 / 1 |
| SSM | ssm_conv/state/group/dt_rank/inner + 张量名变体 | 无 | 4/128/16/32（ssm_beta 与 ssm_beta_alpha 别名） |

**算子层统一接口**（每个 op 有 GPU 实现 + CPU oracle 孪生）：

| op | 输入 | 备注 |
|---|---|---|
| op_gemv | 权重(device, 量化形态) + x(device) | 复用 M 行并行 PTX gemv；新增量化融合核 |
| op_rmsnorm | x + gamma | 已有 PTX |
| op_rope | x + cos/sin | 已有 PTX；配对方式由 ArchSpec 决定 |
| op_silu / op_gelu | x | 已有 PTX |
| op_softmax | scores | 已有 PTX |
| op_attention | q/k/v + KV(device) | GQA 组映射由 ArchSpec 决定 |
| op_moe_route | gate_inp + bias | 设备算 logits → 读回 128 float → 主机选 top-k |

**设备常驻与流式**（hy-mt3 30B 口径）：

| 项 | 量化字节 | FP32 字节 | 策略 |
|---|---|---|---|
| 每专家 3 张量（gate/up Q4_K + down Q6_K，各 1,572,864 elem） | 2.83 MiB | 18 MiB | 按路由流式，设备端融合反量化 |
| 每 token 专家集（47 层 × 8 专家，实测 3,059,712 B/专家） | 1.07 GiB | 6.7 GiB | 流式上传，≤1.3 GiB/token |
| 注意力权重（47 层 × 15.3 MiB，实测） | 717 MiB | 1.4 GiB | **流过式**：每 token 随层流到设备，用完即覆盖（不常驻） |

**主机侧职责边界**：只做层循环驱动、路由 top-k 选择（读回 128 个 float）、KV 账本、H2D/D2H 搬运、专家 ID 排序去重。**任何与被加速算子等价的标量计算都不得留在主机侧**。

## 3. 断言表

### 3.1 L0 全局硬约束（8 条）

| # | 约束 | 通道 |
|---|---|---|
| L0-01 | 生产路径纯 GPU：无驱动/初始化失败时以非零码退出并打印原因，禁止回退 CPU | cmd |
| L0-02 | 生产路径零 CPU 等价算子：主机侧不得出现与 op_layer 等价的标量实现 | read |
| L0-03 | 数值不回归：新引擎与既有 oracle 逐 token id 相同 | cmd |
| L0-04 | 显存峰值 ≤ 空闲显存 − 512 MiB | cmd |
| L0-05 | 每断言完成即提交；证据落 docs/evidence/ 带日期 | read |
| L0-06 | 门禁全绿：moon check --deny-warn / moon test / build / verify_all | cmd |
| L0-07 | 旧代码先归档再下线（docs/archive/<日期>/），不删除 | read |
| L0-08 | 申报书性能表述与实测口径一致（禁止出现与实测矛盾的 GPU 参与描述） | read |

### 3.2 R1 算子层与设备常驻（地基）

| # | 断言 | 通道 |
|---|---|---|
| R1-01 | 量化融合 GEMV 核：Q4_K/Q6_K/BF16/Q8_0 各一，与 host 反量化逐值一致（相对误差 ≤1e-5） | cmd（真实 GGUF 块） |
| R1-02 | 设备 GEMV 批量：M 行一次 launch，结果与 sim_gemv 最大差 ≤1e-3 | cmd |
| R1-03 | 设备常驻：权重 buffer 一次上传后跨 token 复用，第 2 个 token 权重 H2D 字节数为 0 | cmd |
| R1-04 | op_layer 每个 op 均有 CPU oracle 孪生且有单测 | cmd |
| R1-05 | 既有 9 个 PTX kernel 与其 CPU 孪生行为不变（回归不退） | cmd |

### 3.3 R2 统一层循环与架构描述

| # | 断言 | 通道 |
|---|---|---|
| R2-01 | ArchSpec 覆盖 hy_v3 全部结构要素：48 层（dense×1+moe×47）、dim2048、32/4 头、hd128、128/8 专家、rope base 11158840、sigmoid+bias 路由 | cmd（结构体字段断言） |
| R2-02 | 层类型序列由 ArchSpec 驱动；同一份层循环代码处理 dense 与 moe 层 | read |
| R2-03 | 张量名解析支持模板与别名（hc_attn_down_inject 合并列、ssm_beta/ssm_beta_alpha 变体） | cmd（单测） |
| R2-04 | 统一层循环对 hy-v3 产出与既有 hy_v3 实现相同的 token id 序列（≥6 token） | cmd |
| R2-05 | 层 RMS 有限性断言通过（每层 RMS 有界且有限） | cmd |

### 3.4 R3 权重面与数据搬运

| # | 断言 | 通道 |
|---|---|---|
| R3-01 | 专家权重按路由流式：单 token 专家 H2D ≤1.3 GiB，且无 >256 MiB 的单次设备端分配 | cmd（埋点） |
| R3-02 | ~~注意力权重量化常驻显存~~ **已作废**（与用户拍板的流过式冲突）：改为「注意力权重随层流过，显存零权重常驻」—— 以 L14 的 R3-01/R3-02 为准 | cmd（埋点） |
| R3-03 | 双缓冲 staging：H2D 与 kernel 重叠（第二 token 的上传与第一 token 的计算并发） | cmd（时间戳序列） |
| R3-04 | 专家 ID 升序去重后上传（固定累加序，无 atomics） | read |
| R3-05 | 显存峰值 ≤ 空闲 − 512 MiB | cmd（nvidia-smi 采样） |

### 3.5 R4 引擎入口与服务面

| # | 断言 | 通道 |
|---|---|---|
| R4-01 | 新引擎提供统一生成入口（generate / generate_batch），服务面只此一条路径 | read |
| R4-02 | 无 GPU 时非零码退出 + 明确原因文本 | cmd |
| R4-03 | engine_scope 如实反映执行范围（device-resident / device-stream / oracle） | cmd |
| R4-04 | CPU oracle 模式仅用于对拍与单测，默认不启用 | cmd |
| R4-05 | hy-mt3 服务续写可读（The capital of France is → 首 token 13847）且两次逐位一致 | cmd |

### 3.6 R5 切换与旧代码下线

| # | 断言 | 通道 |
|---|---|---|
| R5-01 | 新引擎通过全部既有门禁与 selfcheck C1–C5 | cmd |
| R5-02 | 旧前向文件（full_forward/hy_v3/gemma4/ssm/moe/qwen4exp）归档到 docs/archive/<日期>/，不删除 | read |
| R5-03 | 切换后仓库内仅一条前向实现路径 | read（grep 层循环定义点=1） |
| R5-04 | 申报书更新为新引擎实测数据，删除旧 host-only 口径描述 | read |

## 4. 阶段、顺序与依赖

| 阶段 | 内容 | 会话数 | 产出 |
|---|---|---|---|
| R0 | 旧代码归档基线 + 申报书误述更正 | 0.5 | docs/archive/2026-12-10/ + 申报书 |
| R1 | 算子层：量化融合 GEMV 核 + 批量 GEMV + 设备常驻 buffer | 2-3 | op_layer / dequant_gemv / weights_dev |
| R2 | 架构描述 + 统一层循环（hy_v3 先行） | 2-3 | arch_spec / tensor_names / layer_exec |
| R3 | 专家流式 + 双缓冲 + 注意力常驻 | 1-2 | weights_dev 完善 + 埋点 |
| R4 | 引擎入口 + 服务面切换 | 1 | engine.mbt + server 改指 |
| R5 | 旧前向归档下线 + 申报书更新 | 0.5 | docs/archive/ + README |

依赖：R0→R1→R2→R3→R4→R5 串行。R1 与 R2 可并行（R1 写 op/dequant/weights_dev，R2 写 arch_spec/tensor_names/layer_exec，写入域互斥）；R3/R4 需合并后串行。

切换策略：新引擎在 src/engine/ 内自建闭环（独立自测入口），R4 才把服务指向它；此前旧路径始终可用。任一阶段失败→回退到该阶段起点。
## 5. 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| 量化融合 GEMV PTX 难度超预期 | R1 延期 | 四类型分立交付：先 Q6_K（占专家字节 43%），再 Q4_K；BF16/Q8_0 可用 F32 中转兜底 |
| 6.9 GiB 显存不足 | R3-05 失败 | 注意力权重量化常驻（1.3 GiB）；专家流式分块；必要时 KV 量化 |
| PCIe 传输主导（1.06 GiB/token） | 性能不达标 | 专家 ID 升序去重 + 双缓冲预取 + 路由稳定时复用上 token 专家（命中率埋点） |
| 统一抽象过度、难覆盖 qwen4exp 的 HC/PLE | R2 延期 | ArchSpec 预留扩展字段；qwen4exp 接入独立成阶段，不阻塞 hy_v3 |
| 旧路径下线后回归风险 | 服务不可用 | R4 前旧路径始终可用；R5 归档不删除；oracle 模式可随时对照 |

## 6. 未决事项

- qwen4exp 的 HC/PLE 接入排在 R2 之后独立阶段（ArchSpec 已预留字段），是否并行取决于 R2 的实际抽象成本。
- 性能目标阈值：R3 完成时以首轮实测为准，判据写进证据并同步申报书（阈值来源：本项目自定；基准 = 消除主机反量化与标量 GEMV 两项主项后应显著优于 host 基线；若实测显示 PCIe 主导则按实测下调并写明原因）。
- 是否保留 MOONKUDA_FORCE_SIM 为生产可选项：默认否（纯 GPU），仅供对拍与单测。

## 7. 验证总入口（恒有）

```bash
& 'C:/Program Files/Git/bin/bash.exe' -lc 'cd /e/A3.8/release/moonkuda && ./tools/moonkuda-ctl.sh stop'
moon check --target native --deny-warn   # exit 0
moon test --target native                # 全过，测试数不回退
moon build --target native               # exit 0
pwsh tools/verify_all.ps1                # VERIFY-ALL: PASS
bash tools/ab_engine.sh                  # 新引擎 vs oracle：逐 token id + 加速比 + 显存峰值
```
