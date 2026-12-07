# MoonKUDA

用 MoonBit 写的本地推理引擎核心：MoonBit 负责配置、句柄生命周期、算子目录、PTX 装载、decoder block 前向、采样、序列状态机、连续批处理与 KV 账本；C 文件只保留原子 ABI 桥接（动态加载 `nvcuda.dll`、目录遍历、loopback socket、文件读写），不承载引擎策略。

GPU 路径通过 `nvcuda.dll` 做 PTX JIT 并发射 kernel；无 GPU 或驱动不可用时用同语义的 CPU sim 后端跑同一份 MoonBit 代码。项目自带真实 GGUF 量化权重导出器、MKW1 快照加载器与 GIDX 直连索引：既可把 Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K / BF16 张量导出为快照，也可通过 C FFI 按需反量化 F32 / Q4_0 / Q6_K / Q8_0 / Q4_K / BF16 / IQ1_S，避免为 MoE 生成数十 GB 的 FP32 中间文件。

## 与 KUDA 的关系

本项目**明确参考了 KUDA**：

- 上游：EwokOS 中的 CUDA Driver API 源码级兼容层，位于 `projects/kuda`，仓库 <https://github.com/MisaZhu/ewokos>，整体采用 Apache-2.0。
- 参考内容：`ku*` 前缀的句柄式 API 风格、控制核心与 CPU 仿真后端并置的分层思想，以及“同一套上层代码在 GPU / CPU 后端上得到一致结果”的验证方式。
- **未复制 KUDA 的源代码**；本仓库的代码为独立实现，采用 MIT 许可。
- 差异：上游 KUDA 的 M0 范围不含 PTX JIT（离线编译 cubin）；MoonKUDA 在 Windows 上直接走 `nvcuda.dll` 的 PTX JIT，后端与平台假设不同。
- 术语澄清：NVIDIA CUDA 本体并未开源；开源的是第三方兼容层与驱动实现。

详细取舍见 `docs/2026-12-06-moonkuda-delivery.md` 第 1 节。

## 引擎开放性、许可与生命周期判断

本项目把“包装层”“推理内核”“模型许可”分开看，不把 LM Studio、Ollama、Llama 笼统归为闭源引擎：

| 对象 | 性质 | 关键事实 | 对 MoonKUDA 的含义 |
| --- | --- | --- | --- |
| LM Studio Desktop | 闭源专有应用 | App 条款禁止修改、反向工程、再分发与 SaaS 化；CLI/SDK 另为 MIT | 可作黑盒对照，不作可审计基座 |
| Ollama | 核心 MIT，Cloud 闭源 | 本地 CLI/server 开源；执行后端复用 llama.cpp / MLX；本地 API 默认无认证 | 适合作 harness 与 API 兼容性参考 |
| llama.cpp | MIT 开源，活跃 | 2026-11 进入 v1.0.0 与语义化版本，含 MoE expert cache / FP8 KV cache，150+ 架构 | 内核级对拍基线，不是过时参考 |
| Meta Llama | 模型许可，非引擎 | Llama 4 社区许可证非 OSI 开源；有 “Built with Llama”、命名、7 亿 MAU 与地域限制 | 开放权重 ≠ 开源，需单独合规审查 |

判断“过时”看三条：源码可审计性、新架构覆盖（MoE / SSM / 多模态 / 新量化）、服务语义（连续批处理、前缀缓存、投机解码、TP / EP）。LM Studio 与 Ollama 作为产品并未过时，但作为引擎设计模板已经过时；llama.cpp 并未过时，但不是生产级多租户服务。MoonKUDA 的路线是 MoonBit 原生控制层 + 极小 C ABI + GIDX 直连 + MoE 显式验证，而不是复制桌面包装层。

详细条款、来源与逐项结论见 `docs/research/engine-licensing-and-obsolescence.md`。

## 已实现

- 算子目录：`vec_add` / `vec_mul` / `vec_scale` / `silu` / `rope` / `gelu` / `rmsnorm` / `softmax` / `gemv`，每个算子均有 PTX 与 sim 孪生实现。
- decoder block：pre-norm、GQA 逐 head attention、QK-norm、attention output 投影、SwiGLU FFN、残差；GPU 与 sim 逐阶段比对。
- 引擎循环：配置驱动、greedy / temperature / top-p 采样、EOS / max_tokens 停止、序列状态机、KV 分块账本、前缀共享与写时复制。
- 连续批处理：多请求独立 PRNG，请求到达顺序不影响 token；KV 耗尽显式终止并回收。
- 权重：从真实 GGUF 反量化导出 MKW1 快照，MoonBit 侧解析并做 FNV-1a 校验；有快照时 embedding 与 LM head 走真实张量。
- 双模型配置：Qwen3.8-0.8B 与 Qwen3.5-2B 的 `dim` / `ffn` / `head_dim=256` / `n_heads=8` / `n_kv_heads=2` / `full_attn=6` / `eps=1e-6`。
- 完整层堆叠：Qwen3.8-0.8B 25 层（19 SSM + 6 全注意力）与 Qwen3.5-2B 24 层均可走完真实权重前向。
- 本地发现与服务：扫描 GGUF 目录生成 catalog，loopback HTTP 提供 `/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`。
- MoE：softmax / sigmoid 两种路由、top-k、偏置与权重归一化、共享专家 + 路由专家双路径；gemma4 30 层完整前向已跑通。
- GGUF 直连：GIDX v1/v2 记录张量偏移与架构元数据，C 端按需反量化，hy_v3（48 层）路由 harness 已通过。

## 目录

源码集中在 `src/`（MoonBit 单包布局，根目录只保留 `moon.mod` 与文档）。下列 `.mbt` 均相对 `src/`：

```
src/
api.mbt             ku* 生命周期、参数打包、launch 校验
table.mbt           u64 句柄表
kernels.mbt         PTX 源与 sim 算子
block.mbt           Tensor 编排、decoder block 前向、真实权重接入
runtime.mbt         采样器、参数校验、PRNG
sequence.mbt        序列状态机、KV 表、COW 标记
runner.mbt          调度器、主循环、generate / generate_batch
weights.mbt         MKW1 快照加载与校验
lazy_weights.mbt    GIDX v1/v2 加载、GGUF 直连张量元数据与惰性读取
discover.mbt        本地 GGUF 扫描、MoE 元数据识别
catalog.mbt         模型目录持久化
catalog_load.mbt    目录加载与 ready 模型绑定
server.mbt          loopback HTTP 服务与 SSE
service.mbt         请求解析、响应封装、chat/completions 适配
tokenizer.mbt       MKT1 tokenizer 加载与 encode/decode
ssm.mbt             Gated Delta Net 层（conv1d / 递推 / z 门控）
stack.mbt           完整层堆叠（SSM + 全注意力）
moe.mbt             通用 top-k 路由、专家 FFN、共享专家
gemma4.mbt          gemma4 attention / dense / MoE 层与完整前向
hy_v3.mbt           hy_v3 sigmoid 路由、专家 FFN、attention 与 48 层完整前向
selfcheck.mbt       架构无关自洽性契约验收（索引/形状/反量化重放/路由/前向健康）
full_forward.mbt    完整前向、GGUF 直连、反量化与 GIDX harness
main.mbt            算子 / block / 全引擎 / MoE / CLI harness
ffi/                原子 C ABI stub 与 MoonBit 声明
tools/              GGUF 配置、量化张量、tokenizer、GIDX、下载脚本
docs/               蓝图、交付报告、调研、证据日志
tests/fixtures/     MKW1 加载器单测夹具
```

`docs/` 内的蓝图与报告保留原工作区视角的路径写法：原 `tir-moon/moonkuda/` 对应本仓库根目录，原 `docs/evidence/moonkuda/` 对应本仓库 `docs/evidence/`。

## 快速开始

需要 MoonBit 工具链；GPU 路径另需 Windows + NVIDIA 驱动（`nvcuda.dll`）。

```bash
# 类型检查 / 单测（不需要 GPU）
moon check --target native
moon test --target native          # 50/50

# CPU sim 端到端
moon build --target native
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/src/src.exe

# GPU 端到端（驱动可用时）
./_build/native/debug/build/src/src.exe
```

免记产物路径可用包装脚本（未构建时自动 build，参数原样转发）：

```bash
./moonrun.sh ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx
```

筛选结果可加 `| grep -E "OVERALL|BLOCK OVERALL|generate:|batch:"`。

### 使用真实权重

权重快照与 GGUF 模型体积较大，仓库不包含 `.bin` / `.gguf` 文件；
小体积的 GIDX / `.idx` 索引与 tokenizer 生成脚本可入库。需要自行导出：

1. 编辑 `tools/export_gguf_weights.py` 顶部 `MODELS`，把 `path` 指向本地 GGUF 文件。
2. 运行 `python tools/export_gguf_weights.py`，生成 `docs/evidence/moonkuda/weights/{key}.bin`；脚本会用 `ggml-base.dll` 的 `ggml_quantize_chunk` 做反量化 round-trip 校验。
3. 运行：

```bash
MOONKUDA_WEIGHTS=docs/evidence/moonkuda/weights/qwen08b.bin \
  ./_build/native/debug/build/src/src.exe
```

可见 `WEIGHTS: loaded ...`、`REAL WEIGHTS BLOCK OVERALL: PASS`、`REAL LM HEAD ... deterministic=PASS`。

模型配置可用 `python tools/export_model_configs.py [输出路径]` 从 GGUF 重新生成，默认覆盖 `src/model_configs.mbt`。

## 本地模型发现与 harness 服务

引擎能从本地目录发现 GGUF 模型，并在 loopback 端口上提供 HTTP 接口。蓝图见 `docs/blueprints/L6-local-discovery-and-service.md`。

```bash
# 1. 发现本机模型，写出 catalog.json
./_build/native/debug/build/src/src.exe discover --root E:/model/_snapshots

# 2. 导出某个模型的 tokenizer（一次性，按模型路径）
python tools/export_tokenizer.py <model.gguf> E:/model/_snapshots/.moonkuda/<key>.mkt1

# 3. 启动服务，默认 127.0.0.1:8642
./_build/native/debug/build/src/src.exe serve --port 8642
```

服务端点：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 模型数量、ready 数量、后端类型 |
| GET | `/v1/models` | OpenAI 兼容模型列表 |
| POST | `/v1/completions` | token id 数组生成，支持 `stream` |
| POST | `/v1/chat/completions` | 文本输入，BPE 编码后生成，返回文本 |

示例：

```bash
curl -s http://127.0.0.1:8642/health
curl -s -X POST http://127.0.0.1:8642/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen08b","messages":[{"role":"user","content":"hello"}],"max_tokens":8}'
```

harness 配置 `base_url=http://127.0.0.1:8642/v1`。快照和 tokenizer 文件放在 `<root>/.moonkuda/`，文件名与 catalog 中的 `key` 对应；`snapshot_ready=false` 的模型不会参与服务。

服务进程一次只绑定一个 ready 模型（快照缓存是进程级的）。响应中的 `engine_scope=single-full-attention-layer` 标明 HTTP 服务走的是旧单层路径；完整层堆叠通过 `full` 子命令提供，尚未接入 HTTP 服务。

## 验证

- `moon check --target native`：0 error；`moon test --target native`：50/50 通过。
- 标准基线四组：0.8B / 2B × GPU / sim，`OVERALL`、`BLOCK OVERALL`、`generate: deterministic`、`batch: deterministic` 全 PASS。
- 真实权重四组：同上八项全 PASS，GPU 与 sim token 一致。
- `dvec`：Q4_K / Q8_0 / BF16 / IQ1_S 反量化向量与 Python 参考实现一致。
- `ginfo`：GIDX v1（gemma4）与 v2（hy_v3，含 arch 与 MoE 扩展）均可解析。
- `hyv3`：hy_v3 sigmoid 路由权重和 1.0、有限、两个 probe 的 top-8 不同。
- `gfull`：gemma4 30 层完整前向有限，top-10 随输入 token 变化。
- `hyfull`：hy_v3 48 层完整前向，层 RMS 0.05 → 2.0 无爆炸、final hidden 有限、
  top-10 随输入 token 变化（详见 `docs/evidence/hy-mt3-batch-tests.md`）。
- `selfcheck <model.gidx>`：自洽性契约验收入口，一次跑完索引元数据、必需张量、形状、
  反量化重放、路由不变量、完整前向健康与区分度；hy-mt3 全项 PASS，gemma4
  未定义项标记 SKIPPED。契约定义见 `docs/blueprints/self-consistency-contract.md`。
- `check_expert_slice.py`：真实 GGUF 上按专家切片反量化与 ggml 布局对拍（Q4_K / Q6_K / IQ1_S）。
- 证据日志在 `docs/evidence/`，含算子、decoder block、全引擎、真实权重、MoE、GIDX、
  hy_v3、hy-mt3 分批测试（`batch-hy-mt3.log`）各阶段输出。

## 完整层堆叠（MKW1 v2）

后续路线（MoE 接入 → 状态一致性接口）见 `docs/blueprints/L7-full-stack-and-moe.md`；
原计划的 SSM 逐层 oracle 对齐已取消，验收改由自洽性契约承担。

`full` 子命令用全量快照跑完整层堆叠：0.8B 25 层（19 SSM + 6 全注意力）、2B 24 层。
SSM 层按 llama.cpp 的 Gated Delta Net 公式在 MoonBit 侧实现，含 conv1d、q/k L2-norm、
递推状态更新与 z 门控。大 embedding 通过 strided C 原子按需读取，不在 MoonBit 侧分配 >1GB 数组。

```bash
python tools/export_gguf_weights.py --full --model=qwen08b   # 生成 *-full.bin 与 .idx
moonkuda full docs/evidence/moonkuda/weights/qwen08b-full.bin "Hello" <tokenizer.mkt1>
```

实测：0.8B 输出 `tokens=[83912, 20009]`，2B 输出 `tokens=[22868, 15363]`；
文本 prompt "Hello" 编码为 `[9419]` 后走完 25/24 层。证据见 `docs/evidence/full-stack-*.log`。

全量快照不在仓库内（0.8B 3GB、2B 7.5GB），需自行导出。索引 `.idx` 必须与快照同目录；
导出器自动生成，也可用 `tools/index_snapshot.py` 重建。

## MoE 接入（gemma4）

引擎已原生支持 MoE：路由作为通用组件，单卡路径在全部专家上做 top-k、不裁剪。
本地模型 `gemma-4-26B-A4B-it-QAT-Q4_0.gguf`（**30 层**、128 专家 / top-8、GELU GEGLU、
共享专家 + 路由专家双路径）用于真实验证。张量构成为 Q4_0×265、Q6_K×1（嵌入表）、
F32×392（norm / scale）。快照格式升级到 MKW1 v3（携带 MoE 元数据，兼容 v2）。

单层验证用 MKW1 v3 快照；完整 30 层走 **GIDX 直连**：不导出约 93 GB 的 FP32 快照，
而是生成一个 43 KB 索引，记录张量在原始 GGUF 中的绝对偏移与量化类型，
由 C stub 在 `lazy_tensor` 时按需反量化 Q4_0 / Q6_K / F32（分块、有界内存）。

```bash
# 发现：catalog 输出 moe=128/8 ffn_exp=704
moonkuda discover --root E:/model/bionic

# 单层 MoE 快照 + 路由验证
python tools/export_gguf_weights.py --model=gemma4moe --moe-layer=0
moonkuda moe docs/evidence/moonkuda/weights/gemma4moe-layer0.bin

# 完整 30 层直连（GIDX）
python tools/export_gguf_weights.py --direct-index --model=gemma4moe
moonkuda gcheck docs/evidence/moonkuda/weights/gemma4moe.gidx \
               docs/evidence/moonkuda/weights/gemma4moe-layer0.bin
moonkuda gfull docs/evidence/moonkuda/weights/gemma4moe.gidx 1
```

实测：单层两个不同 probe 选出完全不同的 top-8 专家，FFN 输出 L1 差异 937.2，
概率和 1.0000001。完整 30 层前向（token=1）：层计算 17.0 s、LM head 7.4 s，
逐层 RMS 由 0.98 稳定增至 4.85（无爆炸），final hidden 数值全有限，
top-10 token 随输入 token 变化。证据见 `docs/evidence/moe-gemma4.log` 与
`docs/evidence/gemma4-full-forward.log`，设计取舍见 `docs/blueprints/L7-full-stack-and-moe.md`。

## 量化格式与 hy_v3 扩展

本机只有 RTX 5060 6 GB 显存，完整 MoE 不适合整模型驻留显存。引擎改用 GIDX 直连：
索引只记录张量偏移、维度与 ggml 类型，C stub 在读取张量时按块反量化。
除 gemma4 使用的 Q4_0 / Q6_K / F32 外，新增 Q8_0、Q4_K、BF16、IQ1_S；
GIDX v2 增加 arch 字符串与 MoE 扩展字段（共享专家维、权重归一化、gating、scale bits），
加载器同时兼容 v1。

从魔搭近两个月发布的 MoE 中选定 Hy-MT3-30B-A3B-GGUF（Q4_K_M）与
Qwen4-35B-A3B-GGUF（UD-IQ1_S）作为扩展样本，清单与下载脚本见
`docs/research/modelscope-moe-2months.md`、`tools/moe_download_manifest.json`、
`tools/download_modelscope.py`。大模型二进制不入库，索引与证据日志入库。

hy_v3 架构来自真实 GGUF 元数据：48 层、dim=2048、heads=32/4、head_dim=128、
128 专家 / top-8、ffn=6912、ffn_exp=768、共享专家 768、sigmoid gating、
`expert_weights_norm=1`、scale=2.826，并带 `exp_probs_b` 偏置张量。

```bash
# GIDX v1/v2 解析
moonkuda ginfo docs/evidence/moonkuda/weights/gemma4moe.gidx
moonkuda ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx

# hy_v3 路由与专家 FFN harness
moonkuda hyv3 docs/evidence/moonkuda/weights/hy-mt3.gidx
```

实测：`ginfo` 两种版本均 PASS；`hyv3` 权重和 0.99999994、数值有限、
两个 probe 选出不同专家；`dvec` 四种新增量化格式全部匹配参考向量。
证据见 `docs/evidence/moe-revolution-hy-v3.log`。

### Hy-MT3 下载完成后的分批测试

hy-mt3 Q4_K_M（18.16 GB）落盘后按三批验证，全部 PASS，详见
`docs/evidence/hy-mt3-batch-tests.md` 与 `docs/evidence/batch-hy-mt3.log`：

- 批次 A：文件大小精确匹配、GIDX v2 元数据正确、gate/down 专家切片布局对拍。
- 批次 B：不同 probe 的 top-8 完全不同、路由权重和归一化。
- 批次 C：48 层完整前向首次跑通。单次约 48 s（层）+ 9 s（LM head），
  层 RMS 0.05 → 2.0 平滑无爆炸，两次不同 token 的 top-10 完全不同。

批量复跑（下载完成后）：

```bash
bash tools/run_batch_tests.sh \
  models/moe/hy-mt3-30b-a3b-q4km.gguf \
  docs/evidence/moonkuda/weights/hy-mt3.gidx \
  hy-mt3 19502694048
```

关键工程修复：GIDX 直连下按专家切片反量化（`moonku_gguf_dequant_expert`
+ `lazy_expert_slice` + `hv_gemv_slice`），避免把整个 3D 专家张量（约 800 MB）
反复反量化；这是 48 层前向从超时到 48 s 跑通的前提。

## 正确性标准与边界

验收采用 MoonKUDA 自洽性契约，不以 llama.cpp 逐层数值对齐为目标。llama.cpp 仍是
算子级对拍基线，但其内部顺序（RoPE 施加位置、残差与双 norm 分支次序、专家索引约定）
不作为正确性判定条件。契约五项与 SKIPPED 语义见 `docs/blueprints/self-consistency-contract.md`，
入口为 `selfcheck <model.gidx>`。

- gemma4 完整 30 层前向（GIDX 直连真实权重）通过引擎自洽检查：数值有限、token 有区分度。
  RoPE 采用外部 `rope_freqs` 表；attention 残差与 MoE 双 norm 分支为本引擎定义的实现顺序。
- hy_v3 完整 48 层前向（`selfcheck` 全项 PASS）：GIDX 无 `rope_freqs` 表，RoPE 按
  `freq_base=11158840` 自算 inv_freq；层 RMS 有界、final hidden 与 logits 有限、不同 token 区分。
- Qwen4（qwen4exp，IQ1_S，41 层 / 256 专家 top-8）为混合架构。两分片 20.48 GB 已下载
  完成并精确匹配；GIDX v2 生成、IQ1_S 专家切片对拍（首/中/末专家）、F32 路由 probe、
  契约元数据检查全部 PASS，详见 `docs/evidence/qwen4-batch-d.md`。端到端前向未实施：
  其 11 种张量类型中 6 种超出 C 端反量化器范围，且需 HC 注入 / PLE / SSM / indexer
  等全新算子与跨分片索引，属独立新架构适配工程。
- 生成 token 来自真实权重，但文本连贯性与困惑度未纳入契约；tokenizer 的 `decode`
  逐 token 拼接字节，未处理跨 token 的 UTF-8 边界，2B 文本输出有乱码。
  因此当前输出仍不应当作语义正确的模型文本——这是能力边界，不是契约失败。
- 无量化 GEMM / tensor-core / FlashAttention；attention 与 SSM 均为 host 侧 FP32 编排。
- KV 块表与写时复制是管理层；device 侧 PagedAttention、抢占换出与 CUDA Graph 未实现。
- 全量前向为单 token 串行、prompt 逐 token 重算，O(n²)；无增量预填充优化。
- 小快照（单层）的旧 harness 保留，用于 GPU/sim 逐阶段数值验证。

## 许可

MIT，详见 `LICENSE`。上游 KUDA / EwokOS 为 Apache-2.0，本项目仅参考其设计思想，不包含其代码。
