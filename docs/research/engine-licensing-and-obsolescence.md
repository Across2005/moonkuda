# 本地推理引擎的开放性、许可与生命周期研究

日期：2026-12-07
范围：LM Studio、Ollama、llama.cpp、Meta Llama，以及“这些方案是否已经过时”的判断
结论口径：许可条款以官方原文为准；活跃度与生态判断以官方发布页、GitHub 仓库与可回源资料为准。

## 0. 先纠正一个常见混用

“LM Studio / Ollama / Llama 都是闭源引擎”并不成立。三者处在完全不同的层次：

| 层次 | 代表 | 本质 |
| --- | --- | --- |
| 桌面 / CLI 包装层 | LM Studio Desktop、Ollama CLI | 模型管理、API、交互体验；底层通常复用 llama.cpp / MLX |
| 推理内核 | llama.cpp、MLX、vLLM、SGLang | 调度、KV 管理、算子、量化执行 |
| 模型与权重许可 | Meta Llama、Gemma、Qwen | 决定能否商用、能否改名、是否有地域或规模限制 |

因此判断“闭源”时要分开问：闭的是应用源码、云服务，还是模型权重许可？三者不能互相替代。

## 1. 逐项核实

### 1.1 LM Studio Desktop：闭源专有应用

官方《LM Studio Desktop App Terms of Service》（2026-08-23 版）明确：

- 软件、结构、组织与源代码构成 Element Labs 及其供应商的商业秘密和保密信息；
- 授予的是“非独占、不可转让，仅限个人或内部业务目的”的使用许可；
- 禁止修改、改编、翻译、创建衍生作品；
- 禁止反向工程、反编译、反汇编；
- 禁止再许可、分发、出售、用作 service bureau / application service provider / SaaS；
- 所有未明确授予的权利保留给公司。

来源：<https://lmstudio.ai/terms>

补充：LM Studio 的 CLI（`lms`）、Python / TypeScript SDK、MLX engine 在 lmstudio-ai GitHub 组织下以 MIT 公开。周边开发工具开放，不改变桌面 App 本体闭源的事实。对 MoonKUDA 的含义：可以把它当黑盒对照端，不能当可审计、可嵌入、可改造的引擎基座。

### 1.2 Ollama：核心 MIT 开源，云服务闭源

官方 `github.com/ollama/ollama/blob/main/LICENSE` 为 MIT：允许使用、复制、修改、合并、发布、分发、再许可与销售，只需保留版权与许可声明。

来源：<https://github.com/ollama/ollama/blob/main/LICENSE>

但需要区分：

- 本地 CLI / server / desktop 是 MIT；
- Ollama Cloud 是依 `ollama.com` 条款运行的闭源托管服务，按 token 计费；
- 本地 HTTP API 默认无认证、只绑定回环地址，不应直接暴露到公网；
- 2026 年的 Ollama 已转向复用上游 llama-server / MLX 作为执行后端，自身更像体验与分发层，而非独立内核。

对 MoonKUDA 的含义：Ollama 适合做 harness 对照和本地 API 兼容性参考；若研究调度、KV、量化执行，必须下沉到 llama.cpp 或自建路径。

### 1.3 llama.cpp：MIT 开源，且远未过时

官方 `LICENSE` 为 MIT，版权归 ggml authors（2023-2026）。

来源：<https://github.com/ggml-org/llama.cpp/blob/master/LICENSE>

活跃度证据：

- 2026-10 的 v0.7.0 引入 MoE 专家 GPU LRU cache（`--moe-cache-mib`），在专家卸载场景报告最高约 2.2× decode 加速；
- 2026-11-13 发布 v1.0.0，libllama / libggml 同时进入语义化版本：MAJOR 对应公共 C API 破坏性变更，MINOR 对应向后兼容的新功能、后端、模型支持；
- v1.0.0 移除 35 个废弃函数，加入 FP8 KV cache、MoE expert cache、OpenAI 兼容 `/v1/audio/speech`，并加固 server 的 SSRF / CORS / DNS rebinding；
- 支持 150+ 模型架构变体，分发渠道覆盖 Docker、Debian、Homebrew、conda-forge、MacPorts、Winget、XCFramework。

来源：<https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0>
辅助来源：<https://huggingface.co/blog/ggml-org/llama-cpp-v1>

对 MoonKUDA 的含义：llama.cpp 不是“过时参考”，而是必须持续对拍的语义基线。MoonKUDA 的差异不在“比它更通用”，而在 MoonBit 原生控制层、极小 C ABI 边界、GIDX 直连索引与多架构 MoE 的显式验证路径。

### 1.4 Meta Llama：模型许可，不是引擎；也不是 OSI 开源

Llama 4 Community License Agreement（2025-04-05 生效）要点：

- 授予非独占、全球、不可转让、免版税的有限许可，可使用、复制、分发、修改 Llama Materials；
- 分发模型、衍生品或包含它的产品 / 服务时，必须附协议副本并显著标注 “Built with Llama”；
- 若用 Llama 材料或输出创建、训练、微调、改进 AI 模型并分发，模型名称必须以 “Llama” 开头；
- 保留商标权，不授予使用 Meta 商标的普通许可；
- 使用须遵守 Acceptable Use Policy；
- 发布日时产品 / 服务月活超过 7 亿，须另行向 Meta 申请许可；
- 对 Meta 提起知识产权诉讼会触发许可终止；
- 适用加州法律。

来源：<https://www.llama.com/llama4/license/>

这些条款包含按群体 / 领域 / 规模限制，不符合 OSI 对开源的定义。更准确的说法是“开放权重 + 定制商业许可”，不是“开源模型”。对 MoonKUDA 的含义：可以把 Llama 系列当评测对象，但不能把其许可当作 Apache/MIT 那样无摩擦地嵌入商业产品。

## 2. “是否过时”的判断框架

不用“发布时间早”判断过时，而看三件事：

1. **可审计性**：源码是否开放，条款是否允许修改、嵌入、再分发。
2. **架构覆盖**：是否跟进 MoE、SSM / GDN、多模态、新量化格式与 sidecar 张量。
3. **服务语义**：是否有 PagedAttention / 连续批处理 / 前缀缓存 / 投机解码 / TP / EP / 可观测性。

按这三条，2026-12 的结论是：

| 方案 | 作为产品是否过时 | 作为引擎基座是否过时 | 判断 |
| --- | --- | --- | --- |
| LM Studio Desktop | 否，GUI 体验仍主流 | 是 | 闭源、禁止改造与 SaaS 化；底层依赖 llama.cpp / MLX |
| Ollama | 否，本地开发体验强 | 部分是 | 核心 MIT，但已偏包装层；生产并发与调度语义弱于 vLLM / SGLang |
| llama.cpp | 否，v1.0.0 刚建立 ABI 契约 | 否 | 活跃、架构覆盖广、MoE cache 正在演进；是内核级对拍基线 |
| Meta Llama | 否，模型仍广泛使用 | 不适用 | 是模型许可，不是引擎；许可限制需单独审查 |

一句话：LM Studio 和 Ollama 并不过时，但把它们当“推理引擎设计模板”已经过时；llama.cpp 并不过时，但也不等于生产级多租户服务。MoonKUDA 不应复制包装层路线，而应把 GIDX 直连、MoE 路由、数值证据与显式边界做成可验证的内核能力。

## 3. 对 MoonKUDA 的直接取舍

- 可借鉴：llama.cpp 的 GGUF / KV / MoE 语义、llama-server 的 OpenAI 兼容接口、vLLM / SGLang 的调度与缓存证据等级。
- 不借鉴：LM Studio 的闭源黑盒路径；Ollama 的“包装层即引擎”叙事；Llama 许可的模糊开源表述。
- 必须保留：MoonBit 控制层、C ABI 原子化、`moon check/test` 回归、证据日志、模型二进制不入仓。
- 当前验证等级：第 0 级（自身 sim 孪生与有限真权重前向），尚未达到 llama.cpp 逐层 oracle 对齐。

## 4. 资料来源

- LM Studio App Terms of Service（2026-08-23）：<https://lmstudio.ai/terms>
- Ollama LICENSE（MIT）：<https://github.com/ollama/ollama/blob/main/LICENSE>
- llama.cpp LICENSE（MIT）：<https://github.com/ggml-org/llama.cpp/blob/master/LICENSE>
- llama.cpp v1.0.0 release：<https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0>
- llama.cpp v1.0.0 说明：<https://huggingface.co/blog/ggml-org/llama-cpp-v1>
- Llama 4 Community License：<https://www.llama.com/llama4/license/>
- 本地运行时横向对照（2026-10）：<https://www.developersdigest.tech/local-models/runtimes>
- 生产与本地引擎选型对照：<https://gpucenter.io/zh/blog/vllm-vs-ollama>
