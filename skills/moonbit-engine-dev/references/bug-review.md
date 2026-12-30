# 审查：风险分级、四维清单、双轴 review、FFI 高频坑

## 一、风险分级

| 级别 | 含义 | 处理 |
| --- | --- | --- |
| 严重 Critical | 内存破坏、越界写、可直接崩溃或数据损坏 | 立即修复，修复前不跑真实权重 |
| 高危 High | 数值错误导致输出不可用、FFI 签名错配、敏感信息泄露 | 当轮修复 |
| 中危 Medium | 边界条件错误、资源未释放、路径脆弱 | 本迭代修复 |
| 低危 Low | 命名、死代码、注释、风格 | 后续迭代 |

分析基于现有代码，不猜未展示的上下文；不确定处标注置信度。

## 二、四维审查清单

### 静态 Bug

- 空值 / 可选值未解包、缺 guard；数组越界（尤其 3D 专家张量步长）
- 整数溢出与下溢、除零、Int 与 Float 转换、mut 参数误用
- 资源句柄未关闭、文件短读未检测
- 错误处理：空 catch、忽略返回值、静默失败

### 安全

- 硬编码绝对路径与凭据（本地模型路径可接受，凭据不可）
- 外部输入拼接路径导致遍历；HTTP 监听地址与端口暴露面
- 大文件入库风险：.gguf / .bin / 快照必须被 .gitignore 排除，小索引可入库
- 凭据只由脚本或服务端读取指定文件，不出现在命令、日志与报告中

### 逻辑正确性

- 差一错误：循环边界 <= 与 <、切片长度
- 语义误用：= 与 ==、sigmoid 与 softmax、归一化分母
- 数据流：未初始化使用、忽略返回值、张量转置关系搞反
- 边界：空输入、单 token、边界专家索引（0 与 E-1）、浮点精度

### 代码质量

- 死代码、重复逻辑、过长函数、参数过多
- 循环中无意义分配、O(n²) 当 O(n) 可行
- 既有约定被绕过：MKW1 快照写法套到 GIDX 直连路径

## 三、双轴 review

一次改动同时过两轴，两轴互不遮蔽：

- **Standards 轴**：改动是否符合本仓库已写明的规范？逐条引用规范出处。
- **Spec 轴**：改动是否忠实实现了 spec？分三类报：spec 要求但缺失或只做一半、spec 没要求却做了（范围蔓延）、看着实现了但实现方向是错的。

执行方式：两轴各派一个子 Agent 并行跑（互不污染上下文），再并列汇总；不要合并排序，否则一轴会盖掉另一轴。

**Repo 规范优先**：仓库已写明的规范永远压过通用启发式；仓库认可的做法即使命中启发式也要放过。

### 启发式基线（仓库没写规范时仍然适用，每条都是判断题而非硬违规）

- Mysterious Name：名字不揭示其行为 → 改名；取不出诚实的名字说明设计还糊着。
- Duplicated Code：同一逻辑形状出现在多处 → 抽出共享形状。
- Feature Envy：方法更想去动别人的数据 → 把方法搬到它羡慕的数据上。
- Data Clumps：同几个字段总是一起传 → 打包成一个类型。
- Primitive Obsession：用基本类型代替领域概念 → 给概念自己的小类型。
- Repeated Switches：同一类型上的 switch 级联反复出现 → 多态或共用映射表。
- Shotgun Surgery：一个逻辑改动散落多文件 → 聚到一个 module。
- Divergent Change：一个文件因多种无关原因被改 → 按原因拆开。
- Speculative Generality：为 spec 没提的需求加抽象 → 删掉，等真需求出现。
- Message Chains：调用方依赖 a.b().c().d() 的长链 → 在第一个对象上藏起来。
- Middle Man：函数只做转发 → 删掉直接调。
- Refused Bequest：实现者忽略或覆盖掉大部分继承内容 → 改用组合。

## 四、MoonBit / C FFI 高频坑与修复对比

### 坑 1：3D 专家张量步长写反（高危）

- 现象：单层误差小、逐层放大，最终 hidden 数值爆炸。
- 原因：把 MKW1 快照的列主序 w[o + i*ne0] 套到 GIDX 直连，或把 ne0/ne1 写反。
- 修复：按 ggml 布局 element(i,o,e)=w[i + o*ne0 + e*ne0*ne1]；ne0 是最快维（输入维）。用独立 Python 脚本从真实 GGUF 反量化一个切片做对拍，确认偏移与布局后再改 MoonBit。

### 坑 2：whole-tensor 反量化导致超时 / OOM（高危）

- 现象：完整前向命令无输出后被终止，单层耗时异常。
- 原因：lazy_tensor 每次反量化整个 3D 专家张量（可达 800MB），48 层不可行。
- 修复：新增按专家切片反量化的 C 接口（给定偏移、类型、ne0*ne1、expert 索引，只反量化一个切片），配 lazy_expert_slice 与 hv_gemv_slice；切片边界须对齐块元素数。

### 坑 3：产物路径失效（中危）

- 现象：文档或脚本里的 exe 路径执行失败。
- 原因：moon.pkg 移入子目录后产物从 build/moonkuda.exe 变为 build/<dir>/<dir>.exe。
- 修复：同步活跃文档与脚本，历史证据日志保留；提供包装脚本免记路径。

### 坑 4：契约断言写反导致假阴性（中危）

- 现象：前向正确但 selfcheck 的形状项 FAIL。
- 原因：把 embedding 断言写成 [vocab,dim]，而 GGUF 最快维在前实际是 [dim,vocab]。
- 修复：按 GGUF 布局修正断言；契约未定义的架构标 SKIPPED 而非 FAIL。

### 坑 5：head_dim 推导来源错误（中危）

- 现象：新架构配置 head_dim 明显偏大。
- 原因：取了投影维（attention.key_length）当 RoPE 维，实际应使用 rope.dimension_count。
- 修复：按架构语义区分两类维度，分别推导。

### 坑 6：Windows 路径跨 shell 失效（中危）

- 现象：服务开关脚本报「系统找不到文件」，但 exe 明明在。
- 原因：Git Bash 的 POSIX 路径（/e/...）被直接传给 PowerShell 的 Start-Process -FilePath。
- 修复：跨 shell 传路径前先 cygpath -w 转换；脚本内统一一种路径形态。

### 坑 7：绝对路径配置泄漏（低危）

- 判断：指向本地模型文件的路径是运行环境配置，可接受；含凭据不可接受。

## 五、修复对比输出格式

对每个 High 及以上问题给出：位置、风险（级别 + 触发条件 + 影响范围）、原代码最小片段、修复后可直接替换的代码、为何有效（根因对应关系）、验证（原失败用例 + 相关回归 + 数值对拍）。


### 坑 8：slot ring + plane_free 二次释放（严重）

- 现象：全量 engine 测试偶发 `0xc0000005`，单个测试文件通过；事件日志 faulting module ntdll.dll 固定 offset。
- 原因：`plane_free` 在 `ring Some` 时先 `slot_ring_free` 释放全部 ring slot，随后又遍历 `p.tier1` 对每个 `e.dev` 调 `dev_free`；ring 路径的 tier1.dev 正是 slot 指针，同一批设备指针被释放两次。
- 修复：ring 存在时先遍历 tier1，仅释放**不在** `ring.slots` 中的 legacy dev_alloc 指针，再 `slot_ring_free`；ring 为 None 时才逐条 `dev_free`。
- 另：`plane_free_tier0` 应在释放后清空 tier0 map 与 bytes，避免重复调用 double-free；调用方（如部分测试）不要把 `plane_free` 当作 tier0 释放。

### 坑 9：后台 reader 条件变量 + 超时释放（严重）

- 现象：全量测试随机在 ntdll（临界区/条件变量内部）崩溃，崩溃测试点漂移。
- 原因 1：worker 在 `SleepConditionVariableCS(&cv,&cs,20)` 前手动 `LeaveCriticalSection`，返回后又 `EnterCriticalSection`。该 API 要求调用者持有 CS，函数会原子释放并在返回前重新持有；前后手动操作破坏递归锁计数/CS 状态。
- 原因 2：`reader_free` 用 `WaitForSingleObject(thread, 3000)` 忽略超时直接释放 reader/pinned 内存，worker 晚到会 UAF。
- 正确 worker 模式：
  ```c
  EnterCriticalSection(&r->cs);
  for (;;) {
      if (r->quit) { LeaveCriticalSection(&r->cs); goto done; }
      /* 扫描 jobs 或 sleep */
      if (found) break;
      SleepConditionVariableCS(&r->cv, &r->cs, 20); /* 返回时已重新持有 CS */
  }
  LeaveCriticalSection(&r->cs);
  ```
  `reader_free`: 持锁设置 `quit=1`、`WakeAllConditionVariable`、离开 CS，然后对所有线程 `WaitForSingleObject(..., INFINITE)` + `CloseHandle`（置 NULL），最后才 free buffers；`moonku_reader_init_n` 的 CreateThread 失败清理路径同样要无限等待并 CloseHandle，否则留下同一类 UAF + 句柄泄漏。实现变更后检查 `hy_forward_free`/`m5_target_free`/`m5_dspark_gpu_free`/`slot_ring_free` 是否幂等（freed 标志、slots 清空）。

### 坑 10：后加载常驻权重挤占 GPU 专家缓存（高/中）

- 现象：DSpark GPU early-stop 后 target forward 次数与纯 target 相同，但仍慢 10–15%；draft 常驻权重约 858 MB。
- 原因：target build 时按空闲显存设置的 WeightPlane Tier1 预算在 draft 上传后已超过真实余量，8 GB 卡上挤压专家缓存命中率。
- 修复：draft/scratch 上传后重新 `mem_get_info`，按 `free - reserve` 重设 target plane tier1 预算（当时为 512 MiB / cap 4.2 GB；现代码 gemma4/minicpm5/dspark 已演进为 768 MiB 预留 / cap 5600000000L≈5.2 GiB，改前读当前常量）；之后 32-token DSpark 仅慢 3–5%，再叠加批量验证后净快约 14%。

### 其他模型同类排查清单

- 所有使用 `WeightPlane` / `plane_attach_ring` / `plane_attach_reader` / `plane_free` 的路径（hy_forward/hy_v3、MiniCPM5 target/DSpark、以及复用这些模块的 GPU 模型）：检查 ring/tier1 释放、tier0 map 清理、reader 线程 join。
- 各模型自有 `dev_alloc/dev_free` 上下文（static_devs、kvks/kvvs、draft_devs、scratch）：确认每个指针只释放一次，错误早退路径不重复 free。2026-12 审计已为 `HyForward`、`M5TargetDev`、`M5DSparkGpu`、`NbDev`、`ResidentWeights` 加 `freed` 幂等保护，`Q4Forward.q4_forward_free` 清空 `gpu`，`Q4State.q4_state_free` 原有清零保持；新增 `plane_dev_test.mbt` 回归覆盖 ring/Tier0 重复释放与 reader open/fetch/free 循环。
- 其他 C 线程路径已核对：`mk_pool_worker` 持 CS 调用 `SleepConditionVariableCS` 正确；`mkb_worker`（block_store）为正确持锁模式并在 init 失败/close 路径 `INFINITE` 等待 + `CloseHandle`。
- C stub 中所有 CreateThread/WaitForSingleObject/条件变量/临界区：join 必须无限等待或明确可恢复，不得超时后释放被线程引用的内存。
## 六、全引擎审查专项清单（2026-12 实战）

审 100+ 文件时先用脚本覆盖结构性问题，再对关键文件定向精读；子 Agent 只分小文件组并强制产出报告，没报告不算通过。

### PTX / Kernel 审计

- 静态扫描每个 `.entry` 作用域：收集 `.reg/.param/.local` 声明的 `%name`，与所有使用处 `%name` 对比；同时检查同名重复声明。项目实测抓到 `dequant_q4k` 缺 `%w`、`dequant_q6k` 缺 `%sb` 且 `%qf/%c32f` 重复声明。
- 动态拼接 `.entry` 的文件要人工复核（多 kernel 合并作用域会假报重复/未声明）。
- 死分支/关闭的 F32 中间路径里的 kernel 仍属公开 API 风险；有条件时加载每个 `ptx_for_*` 入口做 JIT smoke，否则在证据里明确“静态审计通过、路径未启用”。
- launch 参数个数与 `.param` 列表、blockDim/grid 约定按 kernel 成对核对；`launch` 返回值不能一律 `ignore`。

### 二进制解析器（GGUF/MKW1/MKT1/GIDX/.idx）

- `gg_ok` 类函数用 `p >= 0 && n >= 0 && p <= len && n <= len - p`；禁止 `p + n <= len` 形式。
- 从 u64 读入再 `.to_int()` 的值可能为负/截断：先判 `nlen < 0`，对元素数/计数/长度设上限，再决定 `Bad`（格式错）或 `NeedMore`（缓冲不够）。
- 乘法 `n_elems * 4`、`w * cnt`、`nd * 8` 先做范围判断或用 `Int64`，避免 Int32 回绕后通过检查再传给 `FixedArray::make`。
- 不可信计数进入循环前用最小记录大小约束：`n_kv > buf.len / 12`、`n_tensors > remaining / 24` 直接判截断。
- 头部读取窗口不要写死为调用方给定值：`head_bytes` 作为初始窗口，遇到 `NeedMore` 倍增读取直到文件大小（设上限，如 512 MiB）；`got < cap` 时拷贝精确 `got` 字节，避免把零填充当有效数据。
- 所有边界解析失败必须返回 `None/Err`，不能索引越界 panic；对截断/损坏 sidecar 做负向用例（权重/MKT1/.idx/GGUF 头）。

### GPU 资源生命周期与失败清理

- 大 builder（gemma4/minicpm5/dspark/nanbeige/hy 等）统一 wrapper + tracker 模式：`*_BuildTrack { mut stream, mut staging, mut plane, scratch?, devs: Array[UInt64] }`；分配成功立即登记，失败时释放 devs/static_devs → scratch 结构 → plane（自带 reader）→ pinned → stream；成功路径不调用清理。
- scratch 分配器闭包在任一分配失败时释放此前已分配（`owned` 数组）；`upload_*` 在 `stream_sync` 失败时 `dev_free(rt.dev)`；`slice_reader_open`/`plane_attach_reader` 交给 tracker/plane_free 释放。
- 失败清理要覆盖所有早退分支（读到一半 metadata、缺张量、形状不符、VRAM 不足、H2D/sync 失败）；测试若无法注入故障，要在证据里标注仅代码审查验证。
- 设备入口先校验 token id（`0 <= tok < vocab`）、position（`0 <= pos < kv_cap`）和 batch 边界，再发 kernel；不要让非法输入写到 KV 缓冲区外。
- WeightPlane：ring 驱逐若取到 legacy `dev_alloc` 条目，先 `dev_free` 再继续找 ring-backed slot；legacy 路径切片大于 Tier2 预算时返回明确错误，不能拿 `src_pin=0` 发 H2D；`slot_ring_new` 用 Int64 算 cap 并拒绝非正尺寸。
- 释放函数幂等（`freed` 标志 / slots 清空 / map 清空）；同一指针只释放一次（ring slot 与 tier1 legacy 区分）。

### HTTP/服务面

- `recv` 单次 64 KiB 不足以覆盖头部+body 分片：循环读到 `\r\n\r\n` 完整头部并按大小写不敏感解析 `Content-Length`，再读满 body；总上限（如 4 MiB）超限回 413，非法头部回 400；`parse_request` 接收精确请求长度。
- 请求体须按 UTF-8 解码（不能字节 1:1 当 Latin-1）；响应编码与 `Content-Length` 要处理 UTF-16 代理对；JSON 字符串转义覆盖 `\r`、`\t` 与所有 `<0x20` 控制字符。
- `engine_scope` 等观测字段不要留在旧硬编码字符串上；`ModelRunner` 真实后端名与响应字段要一致，历史兼容字段在文档中明确标注。

### 文档与交付（审查的一部分）

- 检查 README 双语一致性、历史数字（测试数、L42 行数/文件数）、不存在的环境变量开关、过期“进行中/无 GPU”表述、缺失的 CLI 子命令与目录结构。
- 用脚本检查文档内 `docs/...` 等路径都存在；陈旧词扫描（`进行中`、旧行数、旧开关、`single-full-attention-layer` 等）作为审查项。
- 文档改动后重新生成 `docs/index.html`；核对远端 raw README 与所有分支/默认分支，不只核对本地或 `main`。
