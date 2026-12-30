# 算子优化配方卡与性能预算

统一模板：适用场景 / 瓶颈特征 / 配方 / 预期收益 / 验证指标。**先定位瓶颈，再查卡**；禁止跳过定位直接套卡。

## 性能预算（动手前先写死）

| 指标 | 含义 | 怎么测 |
| --- | --- | --- |
| TTFT | 首 token 延迟 | 冷唤醒 + 计时，剔除 warmup |
| TPOT | 每 token 延迟 | 连续生成的稳态均值 |
| 吞吐 | tokens/s | 固定并发下测量 |
| 显存峰值 | 占用上限 | 采样点取最大值 |
| 精度容差 | 允许的数值偏差 | 与基线输出比对 |

**先量基线再优化**：固定环境多轮取中位数。没有基线，任何「变快了」都不可信。

## 瓶颈判定

| 瓶颈 | 特征 | 主攻方向 |
| --- | --- | --- |
| 计算 | 算术强度高，tensor pipe 打满 | 融合、向量化、tensor core |
| 访存 | DRAM 带宽打满，算力闲置 | 量化、分块、复用、融合 |
| 调度 | CPU 提交开销占比高 | 图捕获、批处理 |
| 通信 | 跨设备同步多 | 少同步、分区 |

Roofline 算术强度给收益上限；上限很低时，先降数据量而不是改 kernel。

## 配方卡

### 卡 1：QKV 融合

- 场景：Q/K/V 共享同一输入投影。瓶颈：输入被读 3 次、3 次 kernel 启动。
- 配方：权重预拼接 → 单次大矩阵乘 → 按 chunk 做零拷贝视图切分。
- 收益：内核 3→1，读取 3→1。验证：该段内核数、HBM 读取量。

### 卡 2：Scale + Mask + Softmax 融合

- 场景：attention 分数后处理。瓶颈：多份中间大张量反复读写。
- 配方：单内核完成缩放、掩码、online softmax，分块流式计算不物化全矩阵。
- 收益：中间张量 4→0，该环节显存峰值降约 75%。验证：显存峰值、中间张量分配数。

### 卡 3：残差 + RMSNorm 融合

- 场景：Pre-Norm 每子层出口。瓶颈：写后即读大中间张量。
- 配方：单内核先加后归一，平方和用流式 / warp 规约，只写最终输出。
- 验证：该段内核数、临时张量数。

### 卡 4：CUDA Graph / 图重放

- 场景：Decode 形状固定、kernel 多而碎。瓶颈：CPU 逐次提交，launch 开销累积。
- 配方：按 batch 档位捕获图（pad 到档位）→ 静态输入缓冲 → replay。
- 收益：消除大部分 CPU-GPU 交互与 kernel 间隙。验证：kernel 间隙占比、TPOT。
- 注意：形状必须固定，Prefill 变长阶段不适用。

### 卡 5：向量化读写

- 场景：逐元素算子、带宽瓶颈 kernel。配方：加载 / 存储改向量类型，一次事务搬 128bit，配合对齐检查。
- 验证：DRAM 吞吐占比、每 SM 加载指令数。

### 卡 6：循环展开

- 场景：小循环体高频执行，ILP 不足。配方：手动展开 2/4 倍或 pragma unroll。
- 验证：指令数、IPC。

### 卡 7：分支优化

- 场景：kernel 内含条件逻辑（mask / 边界）。配方：数据重排使同 warp 同路径；分支外提为 select/min/max；边界移到独立 kernel。
- 验证：branch 效率、warp execution efficiency。

### 卡 8：数据预取与双缓冲

- 场景：迭代式计算。配方：算第 k 块时预取 k+1 块；共享内存双缓冲交替。
- 验证：long scoreboard 占比下降、MFU 上升。

### 卡 9：共享内存 tiling 与 bank conflict 消除

- 场景：块内数据复用（GEMM / 转置 / reduction）。配方：分块装入 shared memory；padding 或 swizzle 消除冲突。
- 验证：bank conflict 次数、共享内存吞吐。

### 卡 10：Warp 级原语

- 场景：warp 内规约 / 广播。配方：shuffle butterfly 规约。验证：规约段耗时、同步指令数。

### 卡 11：线程配置策略

- 场景：kernel 启动配置。配方：按数据维度选 1D/2D/3D grid-block，封装 launch config。
- 验证：occupancy、访存合并度。

### 卡 12：索引计算优化

- 场景：kernel 内高频除法取模。配方：乘法 + 移位 fast_divmod 替换 / 与 %。
- 验证：整数指令占比、kernel 耗时。

### 卡 13：归约树形优化

- 场景：Reduce/Sum/Max、logits 统计。配方：warp shuffle 树形 → block 级二次归约 → 两阶段 kernel。
- 验证：归约 kernel 时间、原子操作占比。

### 卡 14：GEMM 优化阶梯

- 配方：naive → shared memory 分块 → 寄存器 tiling → 向量化 + 双缓冲 → tensor core → tile 自动调优。
- 检验：分块实现达成熟库 50%+；成熟场景直接选成熟库。验证：MFU、tensor pipe 利用率。

### 卡 15：图优化三板斧

- 配方：常量折叠 → 公共子表达式消除 → 子图替换（SDPA / 融合算子）。验证：图节点数、执行 kernel 数。

### 卡 16：库替代自研

- 配方：优先成熟库（matmul / attention / 求解器 / 排序）；自研仅在库不覆盖（融合边界、特殊 shape、量化算子）时进行。
- 验证：与库实现对比的相对性能。

### 卡 17：量化内核优化

- 场景：weight-only 反量化 GEMM，反量化 + 乘法混合热点。
- 配方：热点函数逐级重构 → 循环展开 → 向量化乘加。验证：耗时占比下降、输出位级一致。

### 卡 18：激活与逐元素融合

- 场景：SwiGLU / GeGLU、bias + 激活。配方：单 kernel 完成门控乘加，配合编译器自动融合。
- 验证：逐元素段总耗时、HBM 读写量。

## MoonBit 引擎特殊说明

- **PTX 与 sim 孪生**：每个算子需有 GPU kernel 与 CPU sim 两份同语义实现，用逐阶段比对验证一致性。
- **FFI 边界**：重活放 C stub 时，优先按「所需最小切片」传参，避免把整个张量反量化后跨 ABI 搬运。
- **量化优先于算力**：Decode 阶段通常访存受限，专家切片反量化、KV Cache 量化、权重低精度往往比改 GEMM 收益更大。
- **管理面与执行面分层**：KV 块表、写时复制、连续批处理属管理层；device 侧 paged attention、抢占换出、CUDA Graph 属执行层。前向是单 token 串行、prompt 逐 token 重算（O(n²)）、无增量预填充时，先做增量预填充，收益通常高于任何算子微调。


## 投机解码 / 批量验证配方（2026-12 MiniCPM5 DSpark 实战）

### 卡 19：Early-stop 顺序验证（先打到天花板）

- 场景：draft 提出 block，target 逐 token 验证。瓶颈：顺序单 token 前向，每个位置都要一次完整 target forward。
- 配方：从首个 draft 不匹配处立即停止；只前向已匹配前缀 + correction 位置；尾部剩余 1 token 直接 target forward；`max_drafts = min(remaining - 1, block_size)` 防止全接受时超 max_new。
- 收益：32-token 的 target forward 从 76 降到 36（与纯 target 相同），从慢 2.2× → 基本持平。
- 注意：顺序验证硬上限 = 1 token/forward；即使 draft 100% 命中也不能超过纯 target，只能打平（还要扣 draft 开销）。
- 验证：target_forwards = prompt + max_new - 1；输出 token 与 target-only 逐 token 一致。

### 卡 20：Layer-major 批量验证 + 并集专家共享加载

- 场景：顺序验证已到天花板，需要真正净加速。瓶颈：MoE 路由专家权重流式读取（每 token 约 0.88 GB）+ 逐 token router sync。
- 前置测量：先导出验证块每层路由，算 B→并集/顺序切片比与 plane 命中率（实测 B=8 比≈0.46，命中 62%）；再计算 `static + B*expert` vs 顺序成本；接受率低时用 confidence `p_min` 缩短 proposal/降低 B。
- 配方：
  1. B 个验证位置逐位置先完成 attention（按 position 顺序写 target KV，causal 顺序不变），保存各自 post-attn hidden；
  2. MoE：B 行 norm 一次 kernel；B 次 router GEMV 后只做**一次** stream_sync；host 对 B 个 token 各做 top-k，取每层专家并集；
  3. 每个唯一 expert 的 gate/up/down 只从 WeightPlane fetch 一次到 GPU VRAM，然后对选中它的所有 token 复用同一设备指针做 FFN（NVMe 只在 miss 回源，共享点在 GPU VRAM）；
  4. shared expert 按 token 写入各自 ffn row；残差 add 用一次 flat vector add 覆盖 B*dim；
  5. capture layer 按 `feat_dst + b*feat_dim + ci*dim` 写出（与顺序 slot 布局一致）；LM head + argmax 每位置。
  6. 批量模式同时用于 prompt prefill（按 block_size+1 slot 分块），因为 prefill 的并集共享收益更大。
- 实测（MiniCPM5-15B-A2.5B + DSpark，RTX 5060 8GB）：batch + p_min=0.7 时 32-token gen 7.67–7.75 s vs 纯 target 8.84–9.13 s（快约 14%，输出一致）；12-token prompt+4 快约 26%；8-token 短生成慢约 6%（位置数/cycle 未摊薄）。
- 边界：attention/静态投影仍是逐 token kernel（尚无 Q4_K/Q6_K batched GEMM），LM head/argmax 仍逐位置；继续加速需 batched GEMM 与多 token expert 分组。

### 卡 21：GPU 显存预算与常驻权重

- Tier0 常驻（target 静态 ~0.8 GB + draft 5 层/fc/markov ~858 MB）+ WeightPlane Tier1 专家缓存 + KV/scratch，8 GB 卡总账先算清。
- 任何后加载常驻权重上传后重新 `mem_get_info` 计算 Tier1 budget，改前读对应模型当前常量（当前代码：hy_forward 用 free - 512 MiB / cap 4.2 GB；gemma4/minicpm5/dspark 用 768 MiB 预留 / cap 5600000000L≈5.2 GiB）；不要把 build 初的预算直接用到后续阶段。
- 批量验证前先用 route overlap/命中率决定 B 与 `p_min`；不要一次性把整块专家全部驻留，按层并集逐层 fetch/复用。

## 硬件上限与代码优化上限（强制，详见 hardware-ceilings.md）

- 动手前先写主机画像（`scripts/host_probe.py`：GPU/VRAM free/RAM/磁盘/moon 版本）与四类上界：容量、带宽、算力、调度/磁盘；至少一条定量公式。
- Decode 访存型：`tok/s <= 实测带宽 / 每 token 活跃字节`；容量：`常驻 + KV/状态 + scratch + reserve <= free VRAM`；调度：`kernel×launch + sync×sync_latency + copy`；磁盘流式：`disk_bw / miss_bytes_per_token`。
- 必须把「硬件硬顶」与「当前代码路径上界」分开：从真实代码统计字节/launch/sync/拷贝/重复读盘/反量化/循环/批次，找出可消除 overhead 与可优化空间；不得只用硬件带宽一句话停止。
- 禁止以「收益小/太复杂/已到上限/当前方向无意义」拒绝：必须给出代码依据 + 主机数据 + 上界推导/实测 + 最小可验证 spike 或切片。
- 若优化卡在硬件上界，也需说明在何种主机档位/何种改动下才有收益，以及估算的收益量级；负结果同样保留实测数据。