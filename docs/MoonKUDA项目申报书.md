# MoonKUDA 项目申报书

## 基本信息

- 项目名称：MoonKUDA：基于 MoonBit 的本地推理引擎核心
- 参赛者：郑越/Across2005
- 联系方式：across2005@163.com
- GitHub 仓库链接：<https://github.com/Across2005/moonkuda>
- GitLink 仓库链接：<https://gitlink.org.cn/Across2005/moonkuda>
- 项目方向：面向 LLM 的推理或服务框架的moonbit语言探索（系统软件 / AI 基础设施）
- 是否为移植项目：否。参考 KUDA 的接口风格与双后端验证思路，代码独立实现，未复制上游源码。

## 项目简介

MoonKUDA 把本地推理引擎的核心逻辑放进 MoonBit：调度、采样、序列状态机、KV 账本、权重解析与算子编排都在语言侧实现，C 侧只保留 52 个无策略的原子 ABI 入口（CUDA 驱动转发、文件读写、loopback socket、GGUF 按需读取）。引擎通过 `nvcuda.dll` 直接做 PTX JIT，不依赖 CUDA Toolkit。

本项目用两条路径保证数值可信：GPU kernel 与 MoonBit sim 孪生逐算子对拍；外部 llama.cpp 参考实现做端到端逐 token 对拍。量化模型直接读 GGUF 原始量化字节进显存，反量化在设备端融合 GEMV 核内完成。

当前状态：0.8B、2B、hy-mt3 30B 三个模型的服务路径输出可读续写，hy-mt3 30B 与 llama.cpp 逐 token 对拍一致；Qwen4-35B-A3B 兼容层（量化核、架构契约、HC/PLE 核）已就绪，完整前向实现中。

## 代码实现

### 引擎核心（MoonBit，56 个 .mbt 文件，13,821 行）

| 组件 | 实现内容 |
|---|---|
| 架构描述 | `arch_spec.mbt`：层类型序列、GQA 映射、RoPE、SSM 参数、绑定关系全部从 GGUF 元数据推导，不硬编码模型名；张量按「角色 + 候选名」解析，候选列表即别名机制（融合 `attn_qkv_gate` vs 分离 `attn_q/k/v`、`ssm_beta_alpha` 融合 vs 拆分形） |
| GGUF 读取器 | `gguf.mbt`：直接解析 GGUF 头与张量索引（metadata 块含 tokenizer 词表，本模型达 10.4 MiB），逐字节边界检查，越界返回 None 而非崩溃 |
| 分层驻留器 | `weights_dev.mbt`：原始量化字节直传显存，不解量化。0.8B 的 284 个张量共 800,881,920 B（763.8 MiB）驻留，逐字节回读校验 0 差异 |
| 设备端状态 | `state_dev.mbt`：6 个注意力层的 KV cache（1024 f32/token/层）与 18 个 recurrent 层的 SSM 状态（卷积环 24,576 + delta 状态 262,144 f32/层）全在设备，消除每层每 token 的状态重传 |
| 带宽微基准 | `bench_bw.mbt`：CUDA event 计时，实测设备 D2D 138–147 GB/s、pinned H2D 26 GB/s |
| 传输层 | `transport.mbt`：pinned host 内存、流序异步 H2D/D2H、设备间拷贝、event 同步；无驱动时显式报错，不回退 CPU |
| 既有引擎 | 算子目录（9 算子 × GPU/sim 孪生）、decoder block 前向、采样与序列状态机、连续批处理、MKW1 快照与 GIDX 直连索引、OpenAI 兼容 HTTP/SSE 服务、全盘模型工作台 |

### 设备算子（13 个 PTX kernel）

9 个通用算子（vec_add/mul/scale、silu、gelu、rope、rmsnorm、softmax、gemv）加 4 个量化融合 GEMV 核（Q8_0/Q4_K/Q6_K/BF16）。融合核在设备端直接反量化并完成点积，与 CPU oracle 及 ggml 权威 host 反量化三方逐位一致（实测 `FUSEDREL maxrel=0`，`Q4KREALBLOCK oracle_vs_host=0 device_vs_oracle=0`）。证据：`docs/evidence/r1-02-q4k-fix-2026-12-11.log`。

### 数值正确性的工程保障

三个 0.8B 量级的「不报错但算错」缺陷在本轮开发中被对拍机制逐个钉住：pinned staging 复用与异步拷贝竞争（长度与总量都正确，但每个权重都是脏数据）；GGUF 张量按字典序存层号（0,1,10,11,…，按文件位置建表会让第 15 层拿到第 1 层的结构）；本架构无独立 `ffn_norm`（前馈前的归一化就是 `post_attention_norm`）。同类方法也定位了 hy-mt3 30B 前向的五个语义根因（RoPE 配对、GEMV 转置、KV stride、双重 softmax、MoE bias 语义）与 0.8B 的十处数值缺陷，全部对照 llama.cpp/ggml 源码修复并经 oracle 对拍验证。证据：`docs/evidence/p1-2-weight-residency-2026-12-12.log`、`p1-1-arch-spec-2026-12-12.log`、`hymt3-m2-2026-12-10.log`。

## 实测性能

测量口径：release 构建、3 轮取中位数、权重预热后；GPU 与强制 CPU 对照在同一会话内交替执行。所有数字可在 `docs/evidence/` 复现。

| 项 | 实测值 | 证据 |
|---|---|---|
| 0.8B 吞吐（release） | 0.319 tok/s | `perf-audit-2026-12-12.log` |
| 0.8B 吞吐（debug） | 0.145 tok/s | 同上 |
| hy-mt3 30B 单 token 全前向（release，3 轮中位） | 25.1 s（层 17.3 s + LM head 7.3 s），top-10 与 debug 逐位一致 | 同上 |
| 设备内存带宽 W（D2D 拷贝） | 147.4 GB/s（128 MiB）/ 137.9 GB/s（512 MiB） | `p1-0-reconcile-2026-12-12.log` |
| PCIe pinned H2D | 26.4 GB/s（512 MiB） | 同上 |
| GPU 档 vs 强制 CPU 档（0.8B，交替 3 轮） | 0.31220 vs 0.31220 tok/s，四位小数相同 | 同上 |
| 量化融合 GEMV 设备核 | 与 CPU oracle、ggml 权威 host 三方逐位一致 | `r1-02-q4k-fix-2026-12-11.log` |
| 权重驻留 | 284 张量 800,881,920 B，逐字节回读 0 差异 | `p1-2-weight-residency-2026-12-12.log` |
| 测试与门禁 | 96/96 通过；`moon check --deny-warn` exit 0；`verify_all.ps1` 四阶段 PASS | 本轮门禁输出 |

GPU 档与强制 CPU 档同速是当前架构的直接证据：生产前向尚未接入设备算子，0.8B 的全部计算在主机标量循环中完成（现为 0.319 tok/s，有效带宽 0.96 GB/s）。设备侧工作已就绪，按实测带宽推算上界：**0.8B 全驻显存约 172 tok/s**（0.801 GB ÷ 138 GB/s ≈ 5.8 ms/token），端到端验收门槛定为 ≥50 tok/s，为 kernel launch 开销留裕度，不因上界更高而放松；**hy-mt3 30B 分层驻留约 22.9 tok/s**（token 无关权重 1.64 GiB 常驻 + 热专家 LRU，每 token 跨 PCIe 字节从 2.50 GB 降至 1.15 GB；零常驻对照为 10.6 tok/s，分层驻留仍是 2.2 倍）。上界与门槛是已完成设备侧工作的直接推论，实测数字在引擎层循环接入后给出（进行中：设备端注意力、SSM step 核、LM head、统一层循环）。

## 当前状态与进行中工作

- 已完成：架构描述驱动的引擎骨架、边界安全 GGUF 读取、分层驻留器、设备端状态、带宽与驻留的对拍验证。
- 进行中：设备端注意力（按 fork 语义：逐头交错的 q+gate、sigmoid 门控在输出投影前、MRoPE）、设备端 SSM step 核（18 层）、设备端 LM head、统一层循环与生成入口、prefill 批量化。
- 后续：hy-mt3 30B 分层驻留流式供给链（RAM LRU + slot 环 + 跨层预取 + 有序调度）、KV cache 落盘、服务面切换。
- 模型状态：0.8B / 2B / hy-mt3 30B 服务路径可读且确定性可复现（hy-mt3 与 llama.cpp 逐 token 对拍，唯一分歧为 logit 差 0.033 的近平局）；Qwen4-35B-A3B 六类量化核补齐（类型门 234→0）、架构契约 PASS、前向实现中。证据：`hymt3-m2-2026-12-10.log`、`qwen4-p204-2026-12-10.log`。

## 使用方式与补充材料

```bash
moon check --target native
moon test --target native          # 96/96 通过
moon build --target native
./_build/native/debug/build/src/src.exe serve   # OpenAI 兼容服务，默认 0.0.0.0:8642
```

GPU 路径另需 Windows 与 NVIDIA 驱动；无驱动时引擎显式报错退出。构建不需要 CUDA Toolkit。

- 架构与验收细节：`docs/blueprints/`（L14 为当前推进路径），`docs/evidence/` 为全部实测证据
- 许可：MIT；ggml/llama.cpp 衍生实现细节以上游 MIT 声明落地（`LICENSE.ggml` 与分发文件头）
- 双仓库同步：GitHub 与 GitLink 均在提交 `b4905a6`（2026-12-12）
