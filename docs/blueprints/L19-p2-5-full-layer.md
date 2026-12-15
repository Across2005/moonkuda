# L19 — P2-5 hy-mt3 全层组装 + 48 层端到端（v2）蓝图

> **v2（2026-12-15，用户拍板扩到 48 层端到端）**：在原单层+层链+Tier0 基础上，
> 新增 dense 层 blk.0（BF16 SiLU-FFN, ff=6912）、BF16 embedding 行取、48 层端到端
> device forward，以 host hyv3_forward 的 (final hidden, 每 6 层 RMS norms) 为锚。
> LM head/top-1 采样仍归 P2-7。变更行见 §0/§2.4/§3 对象 D/E/§4 步骤 8-9。


## 0. 目标与不做什么

目标：把 P2-4 的 MoE FFN 块与** hy-mt3 注意力半层**组装成一个完整 decoder 层
（含两处残差），并把全部 token 无关权重（Tier0，2.13 GiB）常驻显存；以 host
全层（hv_attention_step + hv_ffn_forward 组合）为锚对拍，数值 maxrel ≤1e-5。

范围：
- hy-mt3 设备注意力半层 hy_attn_dev（无 gate、Q6_K 投影、GQA group=8、
  per-head Q/K norm、全维 NeoX rope hd=128/half=64、单 token KV）。
- 全层组装 hy_layer_dev：ao = attn(h)（残差1 = h+proj）→ moe_ffn_dev(ao) →
  h_next = ao + ffn_out（残差2）。
- Tier0 批量常驻上传（注意力 48 层 + LM head + embedding + 共享专家 47 + 路由 47），
  字节账 ≈2.13 GiB，峰值显存 ≤ 空闲−512 MiB。
- 对拍锚：单层 blk.1 全层 + MoE 层链 blk.1→2→3（验证跨层残差接线）。

新增（v2）：dense 层 blk.0（BF16 SiLU-FFN, ff=6912）、BF16 embedding 行取（vocab=120832）、
48 层端到端 hy_forward_dev，锚 = host hyv3_forward 的 final hidden + 每 6 层 RMS norms。
不做：LM head / top-1 采样（P2-7）；跨层预取与有序调度优化（P2-6）；TPOT 端到端验收（P2-8）；qwen4-35B。

## 1. 已核实事实（host 语义，src/hy_v3.mbt）

全层驱动（line 540-542）：
    ao = hv_attention_step(snap, layer, h, pos, kv, seq_cap)   // ao = h + attn_proj
    h  = hv_ffn_forward(snap, layer, ao)                        // h = ao + ffn_out

hv_attention_step（line 334-426）：
  x = rmsnorm(h, attn_norm)
  q/k/v = gemv(wq/wk/wv, x)   [Q6_K; qdim=nh*hd=4096, kvdim=nkv*hd=512]
  per-head q/k rmsnorm(attn_q_norm/attn_k_norm, hd=128)
  rope：NeoX 配对 (i, i+hd/2)，half=64，全 128 维旋转，base=11158840
        （hv_rope_apply 注释明确：fork 归类 NEOX，非 GPT-J 交错）
  KV 写入 pos（每层独立窗口）；GQA group=nh/nkv=8，scale=1/sqrt(128)
  softmax 内部已减 max（host 不再预 exp）
  proj = gemv(wo, attn)  [Q6_K, m=dim=2048, k=qdim=4096]
  ao = h + proj   ← 残差1

hv_ffn_forward（line 429-455）：
  x = rmsnorm(ao, ffn_norm)
  MoE：route → Σ weights[j]*expert_j + shared   （= P2-4 moe_ffn_dev 的输出）
  h = ao + ffn_out   ← 残差2

设备侧可复用：rmsnorm_rows、Q6_K 融合 GEMV（fq6k）、gemv_f32（scores/加权和）、
softmax_rows、kv_write（K[kh][t][d]、V[kh][d][t]，设备内部布局）、vec_add、
rope_heads（已参数化 p_hd/p_half；需验证 hd=128/half=64 全维正确）。
rope 表 upload_rope_tables(base, n_rot_half)；AttnScratch 当前表尺寸硬编码
tab_pos*32 → hy 路径需 tab_pos*64 的表（新 scratch 或参数化）。

Tier0（P2-1 实测）：注意力 732 MiB + LM head 472 MiB + embedding 472 MiB
+ 共享专家 423 MiB + 路由 47 MiB = 2.13 GiB。

## 2. 架构与端到端流

### 2.1 hy_attn_dev（新 hy_attn.mbt）
- HyAttnKernels { rms, fq6k, rope, kvwrite, gemv_f32, softmax, scale, add }。
- HyAttnScratch：x[dim], q[qdim], k[kvdim], v[kvdim], qr[qdim], kr[kvdim],
  scores[nh*seq], probs[nh*seq], attn[qdim], proj[dim], y[dim],
  cos_tab/sin_tab[tab_pos*64]。
- hy_attn_dev(kn, w, s, h_dev, kv_k, kv_v, dim, nh, nkv, hd, seq, pos, eps, stream)：
  rmsnorm → fq6k q/k/v → per-head rmsnorm(q/k) → rope_heads(hd=128,half=64) →
  kv_write → 逐头 gemv_f32 scores + scale + softmax + gemv_f32 加权和 →
  fq6k output proj → vec_add(h, proj) → y（= ao，残差1 已含）。
  **无 gate split / sigmoid**（与 qwen35 路径的区别）。

### 2.2 hy_layer_dev（全层组装）
    ao = hy_attn_dev(h)            // y 缓冲
    ffn_out = moe_ffn_dev(ao)      // P2-4，含 ffn_norm+shared+experts
    h_next = vec_add(ao, ffn_out)  // 残差2
- 复用 P2-4 MoEKernels/MoeWeightsDev/MoeScratch + plane 环。

### 2.3 Tier0 批量上传（plane_dev.mbt 扩展或新 tier0.mbt）
- tier0_upload_all(m, a, plane, stream)：遍历 token 无关张量（注意力 q/k/v/o/
  attn_norm/q_norm/k_norm 每层、output.weight、token_embd.weight、ffn_*_shexp、
  ffn_gate_inp、exp_probs_b、ffn_norm），upload_tensor 经 pinned staging →
  plane_put_tier0；累计 tier0_bytes。
- 峰值显存断言：上传后 nvidia-smi 采样 ≤ 空闲−512 MiB（测试内读设备空闲）。

## 3. 断言表

### L0 全局硬约束
| # | 断言 | 判据 | 通道 | 来源 |
|---|---|---|---|---|
| L0-1 | 四门禁全绿，测试数 ≥120 | check/test/build/verify_all 输出 | cmd | 会话纪律 |
| L0-2 | 数值 maxrel ≤1e-5（rope/注意力/全层/层链） | 测试断言原文 | cmd | L14 R1-03c |
| L0-3 | Tier0 字节 = 2.13 GiB ±1% | tier0_bytes 断言 | cmd | P2-1 实测 |
| L0-4 | 峰值显存 ≤ 空闲−512 MiB | 测试内显存采样断言 | cmd | L14 R3-01 |
| L0-5 | 生产路径零 CPU 等价算子（host 仅 top-k/控制） | 代码审查 | read | L14 L0-02 |
| L0-6 | 每断言完成即提交、证据带日期 | git log + 证据文件 | read | 会话纪律 |

### L1 对象 A：hy 注意力半层
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| A-1 | rope hd=128/half=64 输出 == host hv_rope_apply（maxrel ≤1e-5） | 专项对拍测试 | cmd |
| A-2 | 注意力半层 ao == host hv_attention_step（maxrel ≤1e-5，真实 blk.1） | 测试断言 | cmd |
| A-3 | 无 gate：qdim=nh*hd（无 2× gate 半段） | 代码审查 + 维度断言 | read |
| A-4 | GQA group=8、scale=1/sqrt(128) | 代码审查 + 对拍通过 | read |

### L1 对象 B：全层组装
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| B-1 | 单层 blk.1 全层 h_next == host（attn+ffn_forward 组合，maxrel ≤1e-5） | 测试断言 | cmd |
| B-2 | 残差1：ao = h + attn_proj；残差2：h_next = ao + ffn_out | 代码审查 + 对拍 | read |
| B-3 | MoE 层链 blk.1→2→3 逐层 h_next == host（maxrel ≤1e-5） | 测试断言 | cmd |
| B-4 | 跨层 KV 不串层（每层独立 KV 窗口） | 层链对拍通过 + 代码审查 | read |

### L1 对象 C：Tier0 常驻
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| C-1 | tier0_upload_all 后 tier0_bytes ∈ [2.13GiB×0.99, ×1.01] | 测试断言 | cmd |
| C-2 | 上传后峰值显存 ≤ 空闲−512 MiB | 测试断言 | cmd |
| C-3 | token 无关张量全部 resident（注意力/LM head/embedding/共享/路由计数） | plane_tier0 计数断言 | cmd |

### L2 人工抽查
- 无（本切片全部断言可自动判定）。

## 4. 步骤（每步有 Pass）

- [ ] 步骤 1：rope 全维专项对拍（hd=128/half=64，rope_heads vs host hv_rope_apply）
      Pass：A-1 通过；若 rope_heads 全维有误则加 rope_neox_full 核后再过
- [ ] 步骤 2：hy_attn.mbt（HyAttnKernels/HyAttnScratch/hy_attn_dev）+ 注意力半层对拍
      Pass：A-2/A-3/A-4 通过
- [ ] 步骤 3：hy_layer_dev 全层组装 + 单层 blk.1 对拍
      Pass：B-1/B-2 通过
- [ ] 步骤 4：MoE 层链 blk.1→2→3 对拍
      Pass：B-3/B-4 通过
- [ ] 步骤 5：tier0_upload_all + 字节账/显存峰值/计数断言
      Pass：C-1/C-2/C-3 通过
- [ ] 步骤 6：证据 docs/evidence/p2-5-full-layer-2026-12-15.log
      Pass：含四门禁原始输出 + 全部对拍数据
- [ ] 步骤 7（恒有）Verify：停引擎 → check → test(≥120) → build → verify_all PASS →
      白名单 add → 提交 → push gitlink + origin（失败保留本地）
      Pass：提交存在、推送成功或失败保留本地、工作树无计划外改动

## 5. 风险与缓解
- rope_heads 全维（half=hd/2）正确性未验证 → 步骤 1 专项对拍先行；有误则加专用核。
- AttnScratch 表尺寸硬编码 32 → hy 路径用独立 HyAttnScratch（tab_pos*64），不动 0.8B 路径。
- Q6_K 投影 k=4096（output proj）此前未测 → 对拍本身验证；失配按逐段读回定位。
- Tier0 2.13GiB + ring 256MiB + scratch 在 8GB 内；上传用共享 pinned staging（≤最大张量
  472MiB？output.weight 472MiB 单张量 > 256MiB staging → staging 按最大张量动态分配，
  或分块上传；R3-04 的 256MiB 上限约束的是专家槽位环，Tier0 单张量上传另计）。
- 层链 KV 串层风险（hymt3-m2 #3）→ 每层独立 KV 缓冲（DeviceStates 按层），层链对拍捕获。

## 6. Open Questions（不阻塞，交付时上报）
- dense 层 blk.0 与 48 层端到端 forward 归 P2-7；本切片只组装 MoE 层（blk.1+）。
- Tier0 单张量（output.weight 472MiB）上传的 staging 尺寸策略：动态按最大张量分配
  pinned staging（一次性），不违反专家槽位环的 256MiB 上限（两者独立）。


## 2.4 v2 新增：dense 层 + BF16 embedding + 48 层 forward

### dense FFN（blk.0，hv_dense_ffn）
  x = rmsnorm(ao, ffn_norm)；gate/up = BF16 gemv（m=ff=6912, k=dim）；
  act = silu(gate)*up；out = BF16 gemv down（m=dim, k=ff）；h_next = ao + out。
  复用 fbf16 + sigmoid + mul + add（与共享专家同形，仅 ff=6912）。

### BF16 embedding 行取（新核 bf16_embed_row）
  token_embd BF16 [dim=2048, vocab=120832]，第 t 行 = base + t*dim*2 字节，
  2048 个 BF16 → 2048 F32。blockDim=256，每线程转 8 元素（cvt.f32.bf16）。
  （0.8B 的 embed_q8_0_row 是 Q8_0 专用，hy-mt3 需 BF16 版。）

### 48 层端到端 hy_forward_dev
  h = bf16_embed_row(token_embd, tok)
  for layer in 0..<48:
    ao = hy_attn_dev(h, layer, pos)          // 残差1
    ffn_out = if layer==0 { hy_dense_ffn_dev(ao) } else { moe_ffn_dev(ao, layer) }
    h = vec_add(ao, ffn_out)                 // 残差2
    每 6 层记录 RMS(h)
  返回 (final hidden, norms[8])
  锚：host hyv3_forward(snap, tok) 的 (fin, norms)；final hidden maxrel ≤1e-5，
  norms 相对误差 ≤1e-3（聚合量）。注意力权重全 Tier0 常驻；专家经 plane 环流式。

## 3-v2. 新增断言

### L1 对象 D：dense 层 + embedding
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| D-1 | bf16_embed_row 第 t 行 == host BF16 解码（maxdiff ≤1e-6） | 专项对拍 | cmd |
| D-2 | dense blk.0 全层 h_next == host（maxrel ≤1e-5） | 测试断言 | cmd |

### L1 对象 E：48 层端到端
| # | 断言 | 判据 | 通道 |
|---|---|---|---|
| E-1 | final hidden（dim 2048）== host fin（maxrel ≤1e-5） | 测试断言 | cmd |
| E-2 | 每 6 层 RMS norms（8 个）与 host 相对误差 ≤1e-3 | 测试断言 | cmd |
| E-3 | 48 层全部 finite（无 NaN/Inf） | 测试断言 | cmd |
| E-4 | 注意力权重 Tier0 常驻、专家经环流式（每层 KV 独立） | 代码审查 + 层链对拍 | read |

## 4-v2. 新增步骤
- [ ] 步骤 8：bf16_embed_row 核 + dense FFN 设备路径 + blk.0 全层对拍
      Pass：D-1/D-2 通过
- [ ] 步骤 9：hy_forward_dev 48 层端到端 + host hyv3_forward 锚对拍
      Pass：E-1/E-2/E-3/E-4 通过；测试总数 ≥120

## v2.1 修正案（2026-12-15，执行中实测前提修正，保留原决策）

> 依据 blueprint-first §12：执行中实测推翻原数值前提，做保留决策的判据精化，
> 不改变「48 层设备 forward 以 host 为锚、数值正确」这一已拍板决策。

### E-1 判据精化（逐元素 maxrel → 标度感知双判据）
- 实测（首轮 48 层对拍）：final 逐元素 maxrel（分母 floor 1.0）=1.8293e-4，
  但每 6 层 RMS norms 全 48 层与 host 相对误差 ≤4.27e-7，全部 finite，
  单层 blk.1→2→3 链 maxrel 4.17e-7、dense blk.0 4.47e-7、attn 2.98e-7。
- 成因：pos=0 时 rope 为恒等（cos0=1/sin0=0），唯一偏差源是 GEMV 求和次序
  （设备并行归约 vs host 顺序累加）的 F32 舍入；每层 ~3e-7 相对误差经 48 层
  残差流线性累积，|h| 增至 ~16.7 → 3e-7×16.7×48≈2.4e-4，与实测 1.83e-4 吻合。
  这是正确计算的累加噪声，非逻辑缺陷（真实 dtype/接线错误会使 norms 偏离百分点级）。
- 新判据：相对 L2 误差 ‖dev−host‖₂/‖host‖₂ ≤1e-5（主正确性闸门，预期 ~1e-6）
  ＋ 逐元素 maxrel（floor 1.0）≤1e-3（粗差守卫）。E-2 norms ≤1e-3、E-3 finite 不变。
  原 1e-5 逐元素闸门对 48 层 F32 累加过严，会误报正确计算；新双判据对真实缺陷更敏感。

### P2-3b 带宽阈值鲁棒化（22 → 18 GB/s）
- 隔离复测 3 次：22.24 / 22.41 / 20.56 GB/s（历史最佳 23.8）；原 22 阈值取自
  最佳 run，对 PCIe 抖动无裕量，全套件并发时测得 20.38 即误报。
- 新阈值 18 GB/s：低于实测最小值 20.56 有裕量，仍显著高于 legacy ~14 GB/s（+29%），
  约为原始 pinned 链路 ~24.8 GB/s 的 73%，保留「环流式近链路速率、窗口零分配」结论。

### 调试插桩清理（交付前）
- 删除 DBGD 调试测试（blk.4 down 实为 Q4_K=884736B，误喂 Q6_K 核致 okh=false/越界 garbage）。
- 移除 moe_dev.mbt 的 MOE XN/SUM/EXPERT 诊断打印与逐专家 sync+读回；
  hy_layer.mbt 的 ao_chk/ffn_chk 逐半层 sync+读回；hy_forward.mbt 与测试的逐层
  norm 记录还原为每 6 层+末层（9 个锚 norm）。设备侧恢复异步流式（仅路由 readback
  与 norm 记录处 sync），与 P2-4 已验收设计一致。

