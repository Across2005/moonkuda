# 推理引擎架构、GGUF 直连与模块设计

## 一、四层架构

| 层 | 职责 | MoonKUDA 对应 |
| --- | --- | --- |
| 接口层 | 对外 API、配置、采样参数 | main.mbt CLI 分派、server.mbt、service.mbt、model_configs.mbt |
| 引擎层 | 主循环：调度 → 前向 → 采样 → 写回 | runner.mbt、runtime.mbt |
| 调度层 | 请求状态、KV 块分配、前缀共享 | sequence.mbt（状态机 / KV 表 / COW） |
| 执行层 | 算子、模型前向、权重加载 | kernels.mbt、block.mbt、stack.mbt、各架构文件、lazy_weights.mbt、full_forward.mbt |

调用自上而下，KV Cache 与 logits 自下而上回流。**Prefill 与 Decode 分批调度**：前者计算密集，后者访存密集。

一个请求的生命周期：分词 → 入队 → 调度组 batch → 张量化 → 前向（写 KV + 注意力）→ 采样 → 写回序列 → 解码。

## 二、MoonBit 单包布局约定

- 源码集中在 src/，moon.mod 在根目录；根目录不放 .mbt。
- moon.pkg 随源码进 src/，pkgtype(kind: "executable") 声明可执行。
- 子目录无 moon.pkg 时不会被归入根包；要拆包必须自带 moon.pkg，并补 .mbti 接口与 pub。
- **产物路径 = _build/native/debug/build/<包名>/<包名>.exe**。路径变更须同步活跃文档与脚本，历史证据日志保留原样。
- C stub 通过 ffi/moon.pkg 的 options("native-stub": ["xxx.c"]) 绑定，MoonBit 侧用 extern "C" fn + #borrow 声明。

## 三、GGUF 权重直连与 GIDX

**GIDX** 是轻量索引，记录 GGUF 路径、架构元数据、张量名 / 维度 / 类型 / 偏移，避免物化百 GB 级 FP32 快照。

- v1：gemma4 系列，融合 gate_up，无 exp_probs_b。
- v2：hy_v3 系列，含 arch 字符串与 MoE 扩展（ffn_shexp、weights_norm、gating、scale_bits）。
- 张量维度按 **GGUF 最快维在前** 约定：token_embd=[dim,vocab]、q/k 内积维=dim、gate_exps=[dim,ffn_exp,E]、down_exps=[ffn_exp,dim,E]。

**关键性能约定**：GIDX 直连下若按 whole-tensor 反量化，3D 专家张量可达数百 MB，逐专家读取不可行。必须按专家切片反量化——给定 3D 偏移与 ne0/ne1，只取第 e 个 ne0×ne1 切片。切片边界须对齐量化块元素数。

**ggml 3D 布局**：element(i,o,e) = w[i + o*ne0 + e*ne0*ne1]（ne0 为最快维）。专家 matvec 按此写，勿套用已验证于 MKW1 快照的列主序写法——两者是转置关系。

## 四、量化类型与块几何

| 类型 | 编号 | 块字节 / 元素 |
| --- | --- | --- |
| F32 | 0 | 4 / 1 |
| F16 | 1 | 2 / 1 |
| Q4_0 | 2 | 18 / 32 |
| Q8_0 | 8 | 34 / 32 |
| Q4_K | 12 | 144 / 256 |
| Q6_K | 14 | 210 / 256 |
| IQ1_S | 19 | 50 / 256 |
| BF16 | 30 | 2 / 1 |

接入新架构前先统计其张量类型分布：若出现 C 端反量化器不支持的类型（如 Q5_K=13、IQ2_XXS=16、IQ4_XS=29），端到端前向必须先扩展反量化器，不能只改配置。

## 五、MoE 路由语义（两种）

- **softmax top-k（gemma4）**：logits = gate_inp @ x + exp_probs_b，probs = softmax，选 top-k 后归一化，共享专家 + 路由专家双路径。
- **sigmoid top-k（hy_v3）**：logits = gate_inp @ x + exp_probs_b，probs = sigmoid，top-k 后按权重和归一化，再乘 scale，FFN 为 down(SiLU(gate) * up)。
- 其他架构（qwen4exp、F32 路由、无 exp_probs_b）属独立语义，需要单独的路由适配与 probe 验证。

## 六、模块设计：seam、depth 与 adapter

设计模块时用这一套词，不要用「组件 / 服务 / API / 边界」：

- **module**：有 interface 与 implementation 的任何东西（函数、类、包、跨层切片皆可）。
- **interface**：调用者为了正确使用它必须知道的全部——类型签名，以及不变量、顺序约束、错误模式、必需配置、性能特征。
- **seam**：可以改行为而不必改那处代码的位置；即 interface 所在处。
- **adapter**：在 seam 上满足某个 interface 的具体实现；描述角色，不描述内容。
- **depth**：interface 背后的行为密度。interface 小而行为多 = 深；interface 复杂度接近实现 = 浅。
- **leverage**：调用者从深度中得到的收益——每单位必须学会的 interface 换来多少能力。
- **locality**：维护者从深度中得到的收益——改动、缺陷、知识、验证集中在一处。

**删除检验**：想象删掉这个 module。若复杂度随之消失，它是转发层；若复杂度在 N 个调用方之间重新出现，它在挣自己的饭。

**interface 就是测试面**：调用者与测试走同一个 seam。要越过 interface 去测，说明 module 形状不对。

**一个 adapter 是假 seam，两个 adapter 才是真 seam。** MoonKUDA 的 PTX 与 sim 孪生就是教科书式的真 seam：同一 interface、两个 adapter（GPU kernel 与 CPU sim），GPU 不可用时 sim 跑同一份 MoonBit 代码——有第二个 adapter 才值得抽出这层 interface。

### 依赖分类决定怎么测

| 依赖类别 | 引擎里的例子 | 测试策略 |
| --- | --- | --- |
| 进程内纯计算 | kernels / moe / 路由 | 直接穿过新 interface 测，无需 adapter |
| 本地可替代 | GGUF 文件 → 本地小夹具；nvcuda.dll → sim 后端 | 用替身跑，seam 留在内部 |
| 远端自有 | HTTP 服务与前端、harness 接入 | 端口 + adapter：生产用 HTTP adapter，测试用内存 adapter |
| 真正外部 | 模型下载源（魔搭 / HF） | 注入 port，测试用 mock adapter；不把外网放进回归 |

### 测试策略：替换而非叠加

- 深化后的 module，其 interface 上已有测试时，旧 module 上的浅层单测变成负担，删掉。
- 新测试写在深化后的 interface 上，断言可观察结果，不断言内部状态。
- 内部 seam 只供该 module 自己的测试用，不要因为测试方便就把它暴露进 interface。

## 七、组件扩展检查清单

接入新模型架构时逐项确认：

- [ ] derive_arch 是否正确推导各维（投影维 key_length 与 RoPE 维 rope.dimension_count 可能不同）
- [ ] 张量命名与 GIDX 生成是否覆盖全部所需张量
- [ ] 量化类型是否都在 C 端反量化器范围内
- [ ] 路由语义是否已被现有 harness 覆盖
- [ ] 是否有新算子（HC 注入 / PLE / SSM / indexer 等）需要单独实现
- [ ] 多分片 GGUF 是否需要跨分片索引
- [ ] 自洽性契约是否为其定义了断言，否则明确标 SKIPPED


## 八、GPU 原生 Target/Draft 与批量验证分层（2026-12 实战）

- **Target 分层**：Tier0 常驻 attention q/k/v/o/gate、layer0 dense、MoE router/exp_probs_b/shared expert、output_norm、LM head；路由专家切片走 `WeightPlane`（后台 reader + Tier1 显存缓存，动态预算来自空闲显存）；KV、隐藏 ping-pong、捕获层 hidden copy、argmax 留设备。
- **Draft 分层**：DSpark draft 5 层 Qwen3 BF16 + fc + `enc.output_norm`/`output_norm` + markov_w1/w2 全 Tier0 常驻（约 858 MB）；上下文 KV、7-token noise block、Markov 链、置信度所需 hidden 在设备执行；只 token id 与置信度输入回 host。
- **WeightPlane 生命周期（全模型共享）**：
  - reader = 后台读盘线程 + pinned slots；ring = transfer window 的预分配设备 slot；
  - Tier1 entries 在 ring 路径下 `dev` 指向 ring slot，`plane_free` 必须先排除 ring.slots 再释放 legacy 指针，再 `slot_ring_free` 一次；无 ring 才逐条 `dev_free`。
  - `moonku_reader_free` 持锁 set quit + WakeAll 后必须 `WaitForSingleObject(..., INFINITE)` 再 free；worker 用 `SleepConditionVariableCS` 时调用前持 CS、前后不要再手动 Leave/Enter。
- **批量验证（layer-major）**：B 个连续位置先按顺序完成 attention（target KV 写 pos=start+b，causal 次序保持），MoE 层取 B 个 token 的专家并集，每层每个唯一 expert 切片只 fetch 一次到 GPU VRAM，复用于选中它的多个 token；router 的 B 个 token 只做一次 stream_sync；capture 写到 `feat_dst + b*feat_dim + ci*dim`；prompt prefill 同样可按 chunk 批量。
- **复用边界**：`moonbitstack/mooninfer`（独立 skill）面向通用 GGUF/Safetensors 推理库使用，提供 Engine::from_gguf/from_safetensors、PagedKvCache、GenerateRequest::resolve、KvCache/Sampler/LogitsProcessor/GrammarMask/ModelRunner trait、backend cpu/wgpu/wnpu、CLI 与 JsonSchemaProcessor；MoonKUDA 的 MoE/PTX/GIDX/Tier0-1/自检契约继续自研，借鉴其 trait seam 与选项合并形状。
- **同类崩溃排查**：修改共享 WeightPlane/reader 代码时，所有模型（hy_v3/hy_forward、MiniCPM5 target/DSpark、复用这些模块的 GPU 路径）同时受影响；各模型自有 buffer 释放/上下文 free 仍需逐个审计。