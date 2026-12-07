# L6 蓝图：本地模型自主检索与 harness 服务端口

日期：2026-12-07
状态：待实施
关联：`L4-full-engine-blueprint.md`（引擎要素）、`L5-quantized-weight-loading.md`（MKW1 快照）、
`2026-moonbit-contest-proposal.md`（已声明的交付边界）

## 1. 目标与验收口径

两个能力要补进引擎：启动时自主发现本机 GGUF 模型，并在本地端口上提供供 harness 调用的 HTTP 接口。

验收以可观察结果为准，分成四阶段，每阶段独立可验：

| 阶段 | 验收命令 | 通过标准 |
| --- | --- | --- |
| P0 模型发现 | `moonkuda discover --root E:/model/_snapshots` | 输出 `catalog.json`，含本机 4 个 GGUF 的架构参数、量化类型、MKW1 快照状态 |
| P1 服务骨架 | `moonkuda serve --port 8642` + `curl localhost:8642/v1/models` | 返回发现到的模型列表，`/health` 返回 200 |
| P2 推理接口 | `curl -X POST /v1/completions` | 用 token id 数组触发 `generate`，返回 token 序列；SSE 逐 token 推送 |
| P3 harness 联调 | harness 配置 `base_url=http://127.0.0.1:8642/v1` | 走完一次真实请求，日志可追溯到具体模型与提示词 |

P0 到 P3 每阶段产物都能单独运行，不依赖后续阶段。

## 2. 现状盘点（实测证据）

| 项 | 现状 | 证据 |
| --- | --- | --- |
| 工具链 | moon 0.1.20261104 / moonc 0.10.20 | `moon --version` |
| 引擎本体 | 50/50 单测通过，两个模型 GPU/sim 全 PASS | 2026-12-07 四组实测 |
| FFI | 只有 `moonku_read_file` 和 `moonku_file_size` | `ffi/ffi.mbt` |
| 模型配置 | 编译期生成 `model_configs.mbt`，路径硬编码 | `tools/export_model_configs.py` 的 MODELS |
| 生成接口 | `generate(cfg, runtime, prompt: Array[Int], sp) -> Array[Int]` | `runner.mbt:304` |
| 批处理 | `generate_batch` 已有，请求顺序无关 | `runner.mbt:326` |
| 本地模型 | `E:/model/_snapshots` 下 4 个 GGUF | 0.8B 三份（F16/Q8_0/Q8_0-ollama40）+ 2B Q4_K_M |
| JSON 库 | `moonbitlang/core/json` 已随工具链安装 | `~/.moon/lib/core/json` |

两个缺口决定架构：没有目录遍历与 socket 原语，所以必须扩 C stub；没有 tokenizer，所以 P2 之前接口只接受 token id 数组，文本接口要等 tokenizer 落地。

## 3. 分层架构

沿用现有"MoonBit 管策略、C stub 只做原子 ABI"的分层，新增三块：

```
harness (HTTP client)
    |
    v  HTTP/1.1 + OpenAI 兼容 JSON
server.mbt       路由、请求解析、SSE 推送、错误映射
    |
    v  ModelKey + token ids + SamplingParams
service.mbt      模型选择、请求到 generate/generate_batch 的编排
    |
    v
catalog.mbt      本地模型注册表（发现结果）
discover.mbt     GGUF 头解析、模型指纹、快照状态判定
    |
    v  原子 ABI
ffi/             目录遍历 + socket + 文件读取（已有）
    |
    v
nvcuda.dll / native socket / 文件系统
```

策略全在 MoonBit。C stub 不解析 JSON、不判断模型、不做采样，只提供可替换的原子操作。

## 4. 新增原子 ABI

扩展 `ffi/moonkuda_stub.c` 与 `ffi/ffi.mbt`。沿用现有 `#borrow` 约定和 UInt64 句柄表，不返回裸指针给 MoonBit。

### 4.1 目录遍历

```
moonku_dir_open(out : FixedArray[UInt64], path : FixedArray[Byte], path_len : Int) -> Int
moonku_dir_next(dir : UInt64, name : FixedArray[Byte], cap : Int,
                is_dir : FixedArray[Int]) -> Int      // >0 名称字节数，0 结束，<0 错误
moonku_dir_close(dir : UInt64) -> Int
```

Windows 用 `FindFirstFileA`/`FindNextFileA`，其他平台用 `opendir`/`readdir`。`moonku_dir_next` 只返回单一条目名，不返回整个目录缓冲，避免 MoonBit 侧做内存管理。

### 4.2 Socket 原语

```
moonku_sock_listen(out : FixedArray[UInt64], port : Int, backlog : Int) -> Int
moonku_sock_accept(listener : UInt64, out : FixedArray[UInt64]) -> Int
moonku_sock_recv(sock : UInt64, buf : FixedArray[Byte], cap : Int) -> Int
moonku_sock_send(sock : UInt64, buf : FixedArray[Byte], len : Int) -> Int
moonku_sock_close(sock : UInt64) -> Int
```

默认只绑定 `127.0.0.1`，不允许通过配置改成 `0.0.0.0`。端口占用返回明确错误码，由 MoonBit 侧映射成启动失败信息。设置为阻塞 socket，单连接串行处理；harness 场景并发度低，不用先上事件循环。

### 4.3 错误码约定

沿用现有 `kuResult` 风格，新增 `DIR_*` 与 `SOCK_*` 段，每段独立编号，MoonBit 侧的 `error.mbt` 增加对应文案。测试要覆盖：目录不存在、socket 端口占用、accept 中断、recv 提前关闭。

## 5. P0：模型发现

### 5.1 扫描规则

- 根目录由 `--root` 指定，可重复；默认 `E:/model/_snapshots`。
- 递归深度上限 4，跳过符号链接与隐藏目录，避免误扫整个磁盘。
- 只认扩展名 `.gguf`，读前 4 字节校验 magic `GGUF`，不匹配直接跳过。
- 单文件超过 8 GiB 时仍只读头部，不做整文件读取。

### 5.2 GGUF 头解析（MoonBit 实现）

复用 `tools/inspect_gguf.py` 的字段规则，在 MoonBit 侧实现同样的 KV 解析：

| 用途 | GGUF key |
| --- | --- |
| 架构 | `general.architecture` |
| 显示名 | `general.name` |
| 层数 | `<arch>.block_count` |
| dim | `<arch>.embedding_length` |
| ffn | `<arch>.feed_forward_length` |
| 注意力头 | `<arch>.attention.head_count` / `.head_count_kv` |
| head_dim | `<arch>.attention.key_length`（优先，缺失则用 `dim / heads`） |
| eps | `<arch>.attention.layer_norm_rms_epsilon` |
| 量化类型 | `general.file_type` 数值映射到 Q8_0 / Q4_K_M / F16 等 |

`full_attn` 不能靠字符串猜。按 `L5` 的做法，统计形如 `blk.<i>.attn_qkv` 且不含 `_gate` 的张量名，得到真实全注意力层数。此前把 `attn_qkv_gate` 算进去导致 18 层的错误，必须保留这条过滤条件并写成单测。

### 5.3 模型指纹与快照状态

key 由 `general.name` 归一化得到：小写、非字母数字转 `-`、连续 `-` 合并。重名时在尾部追加路径哈希前 6 位。本机 4 个模型会得到 4 个不同 key。

对每个 GGUF 计算 MKW1 快照状态：

- 快照路径约定 `<model_root>/.moonkuda/<key>.bin`
- 存在且 FNV-1a 校验通过，标记 `snapshot_ready = true`
- 不存在或校验失败，标记 `snapshot_ready = false`，并在输出中给出导出命令

发现阶段不自动导出快照。导出是分钟级操作（2B 快照 210MB），由 `tools/export_gguf_weights.py` 显式执行，避免每次启动扫描都触发重活。

### 5.4 catalog.json

发现结果写入 `catalog.json`，格式固定：

```json
{
  "version": 1,
  "roots": ["E:/model/_snapshots"],
  "models": [
    {
      "key": "qwen38-08b-distill-q8-0",
      "label": "Qwen3.8-0.8B-Distill-Q8_0",
      "gguf": "E:/model/.../Qwen3.8-...Q8_0.gguf",
      "arch": "qwen35",
      "quant": "Q8_0",
      "dim": 1024, "ffn": 3584,
      "n_heads": 8, "n_kv_heads": 2,
      "head_dim": 256, "layers": 25, "full_attn": 6,
      "eps": 0.000001,
      "snapshot": "E:/model/_snapshots/.moonkuda/...bin",
      "snapshot_ready": true
    }
  ]
}
```

`catalog.json` 是发现层与服务层之间的唯一契约。服务启动只读它，不重新扫描，不读 GGUF 头。

## 6. P1：服务骨架

### 6.1 启动流程

1. 读取 `catalog.json`；不存在则报"先运行 discover"并退出。
2. 过滤 `snapshot_ready = true` 的模型，逐个加载 MKW1 快照。没有可用模型时退出，不启动空服务。
3. `moonku_sock_listen` 绑定 `127.0.0.1:<port>`，默认 8642。
4. accept 循环：读请求 → 路由 → 处理 → 写响应 → 关闭连接。

### 6.2 HTTP 最小实现

只处理 HTTP/1.1，按 `\r\n\r\n` 切分头与体，读 `Content-Length` 指定的字节数。分块传输（chunked）暂不支持，harness 默认不会用。

路由表：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 存活检查，返回模型数量与后端类型 |
| GET | `/v1/models` | OpenAI 兼容模型列表 |
| POST | `/v1/completions` | token id 数组生成 |
| POST | `/v1/chat/completions` | P3 tokenizer 完成后开放 |

错误映射：400 参数错误、404 未知模型或路径、405 方法不符、413 body 过大、500 引擎内部错误、503 无可用模型。响应统一 OpenAI 风格 `error` 对象，含 `message` 与 `type`。

### 6.3 请求与响应

P2 的 completions 请求接受 token id 数组，字段名用 `prompt_tokens`，避免与 OpenAI 的文本 `prompt` 混淆：

```json
{
  "model": "qwen38-08b-distill-q8-0",
  "prompt_tokens": [1, 2, 3],
  "max_tokens": 8,
  "temperature": 0.0,
  "top_p": 1.0,
  "seed": 12345,
  "stream": false
}
```

响应沿用 OpenAI 结构：`id`、`object`、`created`、`model`、`choices[].text`（这里是 token id 数组的 JSON 字符串）、`usage`。显式返回 `usage.prompt_tokens` 和 `usage.completion_tokens`，harness 好做计量。

参数校验复用 `runtime.mbt` 的 `validate_sampling` 和 `validate_runtime`，不在服务层另写一套。校验失败直接返回 400，不进引擎。

## 7. P2：生成与 SSE

### 7.1 非流式

`service.mbt` 根据 `model` 字段查 catalog，取 `ModelConfig`（由 catalog 字段构造，不依赖编译期 `model_configs.mbt`），调用 `generate`。返回 token 数组，按 OpenAI 结构封装。

这里要改一处引擎接口：`generate` 现在自己构造 `EngineLoop` 和 `RuntimeConfig`，服务层无法复用已加载的快照上下文。需要新增一个接受已加载上下文的重载，避免每个请求重新读 210MB 快照。快照缓存在服务启动时一次性建立，请求只拿引用。

### 7.2 流式

`stream = true` 时返回 `Content-Type: text/event-stream`，逐 token 推送：

```
data: {"id":"cmpl-1","choices":[{"delta":{"token":3},"finish_reason":null}]}

data: {"id":"cmpl-1","choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

现有 `generate` 一次性返回数组，做不到逐 token 推送。需要在 `runner.mbt` 暴露单步接口，把 `EngineLoop::step` 包成可迭代的生成流，服务层每拿一个 token 就 send 一次。 scheduler、采样、KV 回收逻辑不变。

### 7.3 批处理

P2 先按串行处理。P3 再把同时到达的请求收集成 `BatchRequest` 数组调用 `generate_batch`，利用已有的 continuous batching。批处理只在同模型请求之间合并，跨模型不合并。

## 8. P3：Token id 到文本

harness 通常传文本，不传 token id。这一步补 tokenizer 才有真正可用的文本接口。

GGUF 头里带 `tokenizer.ggml.tokens`、`tokenizer.ggml.merges`、`tokenizer.ggml.bos_token_id`、`tokenizer.ggml.eos_token_id`。发现阶段顺带提取这些字段写入 catalog 的 `tokenizer` 段，服务启动时构造 BPE 编码器。

要点：

- qwen35 的 BPE 合并规则要按 GGUF 里的顺序应用，不能自造词表。
- 解码时处理 UTF-8 字节边界，避免半个汉字被切开。
- `bos`/`eos` 由 tokenizer 配置决定，不再硬编码。
- 文本接口开放后，`/v1/chat/completions` 才能按 OpenAI 消息格式解析并拼接提示词。

## 9. 模块与文件清单

| 文件 | 新增/修改 | 职责 |
| --- | --- | --- |
| `ffi/moonkuda_stub.c` | 修改 | 目录遍历、socket 原语 |
| `ffi/ffi.mbt` | 修改 | 对应 extern 声明 |
| `error.mbt` | 修改 | `DIR_*` / `SOCK_*` 错误文案 |
| `gguf_header.mbt` | 新增 | GGUF 头 KV 解析，纯函数，可单测 |
| `discover.mbt` | 新增 | 扫描、指纹、快照状态判定 |
| `catalog.mbt` | 新增 | `catalog.json` 读写与查询 |
| `service.mbt` | 新增 | 模型选择、上下文缓存、generate 编排 |
| `server.mbt` | 新增 | HTTP 解析、路由、SSE |
| `tokenizer.mbt` | 新增（P3） | BPE 编解码 |
| `main.mbt` | 修改 | `discover` / `serve` 子命令分发 |
| `runner.mbt` | 修改 | 单步生成接口、上下文复用重载 |
| `tools/export_gguf_weights.py` | 修改 | 支持按 catalog key 批量导出 |
| `README.md` | 修改 | 服务启动、curl 示例、harness 配置 |

## 10. 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 端口被占用 | 服务起不来 | 启动时明确报错并给出占用提示，不改绑其他端口 |
| catalog 与 GGUF 实际内容不一致 | 加载到错误模型 | 快照 FNV-1a 校验 + 发现时写入文件路径，加载前复核 |
| 一次加载 210MB 快照耗时 | 启动慢 | 启动时一次性加载并缓存，请求只拿引用；日志打印加载耗时 |
| HTTP body 过大 | 内存打满 | 限制 `Content-Length` 上限，超限返回 413 |
| 流式连接中途断开 | send 失败导致进程异常 | `moonku_sock_send` 返回错误时终止该请求的流，继续 accept |
| 无 tokenizer 时 harness 传文本 | 请求失败 | P2 接口用 `prompt_tokens` 明确区分，文档写清文本接口在 P3 |
| 引擎只覆盖单层前向 | 输出 token 无语义 | 服务响应带 `engine_scope` 字段标明范围，不伪装成完整模型 |

## 11. 明确不在范围内

- 模型自动下载、自动导出快照。发现只读本机已有文件。
- 公网暴露、TLS、认证、多租户。只绑定 loopback。
- 完整 qwen35 层堆叠、SSM 层、量化 GEMM、FlashAttention、PagedAttention、CUDA Graph。这些是引擎本体边界，服务层不绕过。
- 多模型并发推理。P2 串行，P3 只在同模型内做批处理。
- Web UI。交互面只有 HTTP API。

## 12. 迭代顺序

P0 → P1 → P2 → P3，每阶段跑完对应的验收命令再进下一阶段。每阶段结束更新 `docs/evidence/` 下的日志，记录命令、退出状态、关键输出行。P0 的日志要能从 4 个 GGUF 反推 `catalog.json` 的每一行；P1 的日志要有 `/health` 与 `/v1/models` 的实际响应；P2 的日志要有非流式和流式两种响应；P3 的日志要有 harness 真实请求与解码后的文本。
