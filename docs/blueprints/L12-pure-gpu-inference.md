# L12 蓝图：MoonKUDA 纯 GPU 推理路径（hy-mt3 30B）

## 0. 目标与边界

**目标**：hy-mt3 30B 的推理路径改为纯 GPU 执行——所有算子数学在设备完成；MoonBit 主机侧只做编排、专家选择、KV 账本与数据搬运。CPU 标量孪生从生产路径移除，保留为单测与 A/B 对拍 oracle。

**必须同时修正的既有错误**：申报书把纯 host 吞吐数字描述为「GPU 执行小算子」，与实测矛盾（实测：默认 0.294 tok/s vs `MOONKUDA_FORCE_SIM=1` 0.307 tok/s → 该路径零 GPU 执行）。

**非目标**：
- 不做 qwen4exp 前向语义（另线）；本蓝图只做 hy-mt3 的设备化。
- 不追 llama.cpp 逐 bit 对齐；A/B 判据为逐 token id 相同 + 数值容差。
- 不改 GIDX/GGUF 格式语义（仅新增设备侧数据面）。
- 不引入新依赖（PTX/C ABI 现有 52 入口内扩展）。

## 1. 现状证据（本轮实测）

| 事实 | 证据 |
|---|---|
| 真实权重路径零 GPU 执行 | `bench` 默认 0.294 tok/s vs `MOONKUDA_FORCE_SIM=1` 0.307 tok/s；强制 CPU 不变慢 |
| hy_v3 前向是纯标量 MoonBit | `src/hy_v3.mbt` 仅 5 处 `moonku_`（lm_head + 计时），无 `ku_launch` |
| GPU 后端真实可用但只在算子级 e2e | `api.mbt`(ku_*) → `block.mbt`(ku_launch) → `kernels.mbt`(9 PTX kernel)；`block.mbt`/`kernels.mbt` 无 `moonku_` 直接调用，走 `ku_*` 包装 |
| gemv PTX 已是 M 行并行 | `PTX_GEMV` 注释：每 warp 一行，`blockIdx.x=m`，grid=M，params p_A/p_x/p_y/p_k；只是 dispatch 固定 M=1 |
| sim 孪生已支持任意 M | `sim_gemv(mat,x,y,m,k)` |
| 硬件 | RTX 5060 Laptop，8151 MiB 总 / 6917 MiB 空闲 |

## 2. 关键设计

### 2.1 纯 GPU 的判定标准
- 推理路径中**任何算子数学**都在设备执行；主机侧不得出现与被加速算子等价的标量计算。
- GPU 不可用（无驱动/初始化失败）→ **显式报错并退出**，不静默回退 CPU。CPU sim 仅由 `MOONKUDA_FORCE_SIM=1` 显式开启，用于对拍与单测。
- 主机侧允许的工作：路由 logits 的 128 个 float 读回、序列/批调度、KV 账本、H2D/D2H 搬运、专家 ID 计算。

### 2.2 瓶颈定位（决定为什么必须写新核）
hy-mt3 每 token 工作集（48 层，layer0 dense + 47 层 MoE，top-8/128 专家）：

| 项 | 量化字节 | FP32 字节 |
|---|---|---|
| 每专家 3 张量（gate/up Q4_K + down Q6_K，各 1,572,864 elem） | 2.83 MiB | 18 MiB |
| 每 token 专家集（47 层 × 8 专家） | **1.06 GiB** | 6.6 GiB |
| 注意力权重（47 层，跨 token 不变） | 1.3 GiB | 3.4 GiB |

算力：每 token ≈ 3 GFLOP（专家 2.4 + attention 0.3 + LM head 0.5）。若算力能到 1 TFLOP/s，理论 3 ms。**因此瓶颈不是算力，是①主机端反量化（当前 ~17-20 s/token 的主项）②权重搬运**。

结论：必须做**设备端反量化 + 融合 GEMV**（直接在设备上把 Q4_K/Q6_K/BF16 解码并点积），否则主机反量化会继续拖住 GPU。

### 2.3 数据面（权重从哪来）
- 专家权重：GGUF → 主机 pinned staging buffer（双缓冲）→ H2D → 设备端融合反量化 GEMV。**不落 F32 中间量**。
- 注意力权重：跨 token 不变 → 量化形态**常驻显存**（1.3 GiB），按层载入一次；FP32 形态 3.4 GiB 亦可常驻（6.9 GiB 空闲下需与 KV/激活/工作区共存，按实测决定）。
- LM head（BF16 [2048,120832]）：分块流式 + 设备端 BF16 反量化（或按 vocab 块载入常驻）。

### 2.4 主机侧编排（每 token）
1. 读入 token embedding（BF16，设备端反量化）。
2. 逐层：设备端 rmsnorm → 设备端 q/k/v GEMV（权重常驻）→ 设备端 rope → 设备端 softmax+注意力（KV 在设备）→ 设备端 wo GEMV。
3. FFN：设备端 ffn_norm → 路由器 GEMV（gate_inp F32，常驻）→ **读回 128 个 logits 到主机** → 主机算 top-8 + 权重（复刻 fork 的 sigmoid+bias 语义）→ 主机把专家 ID 排序去重 → 设备端按专家流式载入并做融合 GEMV → 设备端 silu → 设备端 down GEMV → 共享专家设备端 FFN → 设备端残差合成。
4. 最终 output_norm + LM head（设备端分块 GEMV）→ 读回 top-k。

## 3. 断言表（L1）

### 3.1 L0 全局硬约束（≤10 条）

| # | 约束 | 判据通道 |
|---|---|---|
| L0-01 | 推理路径不得回退 CPU：无驱动时显式报错退出 | cmd（退出码≠0 + 错误文本含 GPU） |
| L0-02 | 生产路径零 CPU 等价算子：设备化算子不得保留主机标量分支 | read（源码检查） |
| L0-03 | 数值不回归：设备路径与 host 基线逐 token id 相同 | cmd（A/B 脚本） |
| L0-04 | 显存不溢出：峰值显存 ≤ 空闲显存 − 512 MiB | cmd（nvidia-smi 采样） |
| L0-05 | 每步提交，证据落 `docs/evidence/` 带日期 | read（git log + 文件存在） |
| L0-06 | 门禁全绿：check/test/build/selfcheck/verify_all | cmd（退出码） |
| L0-07 | 诊断开关默认关闭；生产默认不打印每步 logits | cmd（输出行数） |
| L0-08 | 申报书性能表述与实测口径一致 | read |

### 3.2 A 段：纠错与债务清理（先行，1 个会话内）

| # | 断言 | 通道 |
|---|---|---|
| A-01 | 申报书性能表改为「纯 host 侧 FP32 编排」，并单列「GPU 后端当前覆盖范围：算子级 e2e」 | read |
| A-02 | `q4_hc_mix` 每次调用不再复制 ~17 MB 权重：改为直接索引 FixedArray | cmd（单测新增「调用后权重缓冲长度不变」） |
| A-03 | `hyv3_generate` 默认路径每 token 不打印 top-10 诊断（显式开关控制） | cmd（输出行数 ≤ 2） |
| A-04 | hy_v3 KV 分配量复核：字节数与 seq_cap 绑定，不按固定 8 常数分配 | read + cmd |
| A-05 | 门禁全绿且测试数不回退 | cmd |

### 3.3 B 段：设备端融合反量化 GEMV 核（新 PTX，工作量主体）

| # | 断言 | 通道 |
|---|---|---|
| B-01 | Q4_K 融合反量化 GEMV 核：与 host `ku_dequant_q4_k` 逐值一致（相对误差 ≤1e-5） | cmd（真实 GGUF 单块对拍） |
| B-02 | Q6_K 融合反量化 GEMV 核：同上 | cmd |
| B-03 | BF16/F16 融合 GEMV 核（embedding/LM head 用） | cmd |
| B-04 | 设备 GEMV 与 `sim_gemv` 在 M 行、K=2048 上最大绝对差 ≤ 1e-3 | cmd |
| B-05 | 每个新核都有 CPU 孪生与单测 | cmd（moon test） |
### 3.4 C 段：hy-mt3 设备化前向（接线 + 数据面）

| # | 断言 | 通道 |
|---|---|---|
| C-01 | 设备路径单 token 产出与 host 基线相同的 token id 序列（≥6 token） | cmd（A/B 脚本） |
| C-02 | 生产路径中 hy_v3.mbt 不再出现等价标量 GEMV/rmsnorm/rope/softmax 实现 | read |
| C-03 | 无驱动时进程以非零码退出并打印 GPU 不可用原因（不回退 CPU） | cmd |
| C-04 | 专家权重按路由流式：单 token H2D 字节数 ≤ 1.3 GiB，且无 >256 MiB 的设备端分配 | cmd |
| C-05 | 注意力权重跨 token 常驻：第 2 个 token 的权重 H2D 字节数为 0 | cmd |
| C-06 | 显存峰值 ≤ 空闲显存 − 512 MiB | cmd |
| C-07 | 设备路径单 token 延迟 ≤ host 基线的 1/5（≥5× 加速） | cmd（各 3 轮取中位数） |

### 3.5 D 段：服务与验收收口

| # | 断言 | 通道 |
|---|---|---|
| D-01 | 服务 /v1/completions 在 hy-mt3 上输出可读续写（The capital of France is → 首 token 13847）且两次逐位一致 | cmd |
| D-02 | engine_scope 标注设备路径（如 gidx-multi-token-gpu），不再暗示 GPU 参与而实为 host | cmd |
| D-03 | verify_all.ps1 四阶段 PASS，bench 基线 [15,1,198,2,3] 不变 | cmd |
| D-04 | 申报书性能表更新为设备路径实测值，并注明与 host 基线的对比 | read |
## 4. 实施顺序与依赖

A（纠错+清理，1 会话）→ B（新 PTX 核，2-3 会话）→ C（接线+数据面，2-3 会话）→ D（服务与验收，1 会话）

- B 与 C 可并行准备，但 C 依赖 B 的核；A 必须先做，否则后续性能对比的基线含已知缺陷。
- 每完成一个断言即提交；证据落 docs/evidence/hymt3-gpu-2026-12-XX.log。
- 与 qwen4exp Phase 2 写入域互斥：本阶段不改 src/qwen4exp.mbt 与 src/lazy_weights.mbt。

## 5. 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| 设备端 Q4_K/Q6_K 反量化 PTX 难度超预期 | B 段延期 | B-01/B-02 分立；先用 Q6_K（down_exps，占 43% 字节）打通通路，再补 Q4_K |
| 6.9 GiB 空闲显存不足（注意力 FP32 3.4 GiB + KV） | C-04/C-06 失败 | 注意力权重保持量化常驻（1.3 GiB）；必要时按层换入换出 |
| PCIe 带宽成新瓶颈（每 token 1.06 GiB 专家流） | C-07 达不到 5 倍 | 专家 ID 排序去重 + 双缓冲预取；必要时引入 host FP32 专家热缓存（蓝图 v3 Phase 5 LRU） |
| 设备数值与 host 近平局分歧 | C-01 失败 | 沿用已建立的 logit 差 <0.05 近平局判据，记录差值而非强行对齐 |

## 6. 未决事项

- C-07 的 5 倍加速阈值可按 C 段首轮实测调整（阈值来源：本项目自定，依据 = 设备化后应消除主机反量化与标量 GEMV 两项主项；若首轮实测显示 PCIe 传输主导，阈值下调并在证据中写明原因）。
- 是否保留 MOONKUDA_FORCE_SIM 作为生产可选项：默认否（纯 GPU），仅供对拍与单测；若用户要求保留「无 GPU 也能跑」的部署能力，需另立蓝图（届时 CPU 路径需单独优化，不再是同一份代码）。

## 7. 验证总入口（恒有）

```bash
& 'C:/Program Files/Git/bin/bash.exe' -lc 'cd /e/A3.8/release/moonkuda && ./tools/moonkuda-ctl.sh stop'
moon check --target native --deny-warn   # exit 0
moon test --target native                # 全过，测试数不回退
moon build --target native               # exit 0
pwsh tools/verify_all.ps1                # VERIFY-ALL: PASS
# 设备 vs host A/B（新增脚本 tools/ab_gpu.sh）
bash tools/ab_gpu.sh                     # 逐 token id 一致 + 加速比 + 显存峰值
```
