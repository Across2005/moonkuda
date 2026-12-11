p = r"E:/A3.8/release/moonkuda/docs/blueprints/L14-pure-gpu-path.md"
d = open(p,"rb").read()

old = "| 六条前向全部无 GPU 调用 | `src/{full_forward,hy_v3,qwen4exp,gemma4,ssm,moe}.mbt` | `ku_launch` 在这 6 个文件中零命中 |".encode()
new = "| 六条前向全部无 GPU 调用 | `src/{full_forward,hy_v3,qwen4exp,gemma4,ssm,moe}.mbt` | `ku_launch|moonku_cu_` 在这 6 个文件中的实测命中数 **全为 0**（2026-12-11 逐文件复核） |".encode()
assert d.count(old)==1
d = d.replace(old,new)

old = "**结论**：R1 已把「设备算子」造出来，但**没有任何一条生产前向把它接上**。所以当前 `bench` 的 0.294 tok/s 与 `MOONKUDA_FORCE_SIM=1` 的 0.307 tok/s 几乎相同 —— GPU 对生产吞吐零贡献。这是推进路径的起点，也是唯一真正要解决的问题。".encode()
new = """**结论**：R1 已把「设备算子」造出来，但**没有任何一条生产前向把它接上**。

**今日实测（2026-12-11，qwen08b-full.bin，8 token，1 round，同一构建）**：

| 档位 | tok/s | ms/token | 有效带宽 | first_token_ids |
|---|---|---|---|---|
| GPU 可用（默认） | **0.14035** | 7125 | 0.422 GB/s | [15,1,198,2,3] |
| `MOONKUDA_FORCE_SIM=1`（强制 CPU） | **0.14152** | 7066 | 0.426 GB/s | [15,1,198,2,3] |

GPU 档比强制 CPU 档**还慢 0.8%**，token id 完全相同 —— 这是「生产路径零 GPU 执行」的决定性证据：**GPU 对生产吞吐的贡献为零，且强制 CPU 并不慢**。0.42 GB/s 的有效带宽也正是 host F32 访存的量级，不是任何 GPU 路径的量级。

> 口径更正：早前记录过的「0.294 vs 0.307 tok/s」来自更早的构建与不同权重档，已被本次同构建对照测量取代。**后续一切吞吐结论以本表为准**。""".encode()
assert d.count(old)==1
d = d.replace(old,new)

old = """- **OQ-2**：LM head（vocab×dim，hy-mt3 约 1.4 GB 量化）是**每 token 都要算**的最大单点。它走「每次从 RAM 流到设备再算」还是「分块常驻设备」？前者符合流过式但每 token 传 1.4 GB（PCIe 口径 ≈44 ms），后者违背 L0-04。建议前者，并把 LM head 纳入 R3-01 的「不含权重」统计，但**必须**在 R3-07 的 TPOT 预算里显式计入这 44 ms（现有 2.49 GB/token 流量表已含注意力 1.38 GB，但 LM head 的 1.4 GB 是否计入需复核）。""".encode()
new = """- **OQ-2**：LM head 是**每 token 都要算**的最大单点。其形态由 GGUF 实测确定：
  `output.weight` = **[2048, 120832]，ggml type 30 (BF16)，494,927,872 字节（472 MiB）**。
  它走「每次从 RAM 流到设备再算」还是「分块常驻设备」？前者符合流过式但每 token 传 472 MiB
  （PCIe Gen5 x8 ≈31.5 GB/s 口径 ≈15 ms），后者违背 L0-04（但 472 MiB 相对 6.9 GiB 空闲显存是可行的）。
  **建议**：按用户拍板的流过式走「流到设备算」，并把 LM head 的 472 MiB/token **显式计入**
  R3-07 的 TPOT 预算 —— 早前流量表的 2.49 GB/token 未含此项（该表按 47 层注意力+专家计，
  未含 LM head），修正后每 token 流量 ≈ 2.49 GB + 0.47 GB ≈ **2.96 GB**。
  （注意：`ffi/moonkuda_stub.c:2445` 注释里的「1.4GB table」是旧 Q6_K 口径，与当前
  BF16 实测 472 MiB 不符，以 GGUF 实测为准。）""".encode()
assert d.count(old)==1
d = d.replace(old,new)

old = "| R1-03c | **真实权重端到端**：从真实 hy-mt3 GGUF 取一个专家（Q4_K/Q6_K 各一），设备融合 GEMV 结果与 `moonku_gguf_dequant` 权威 host 逐值一致（≤1e-5），非仅合成块 | cmd |".encode()
new = "| R1-03c | **真实权重端到端**：从真实 hy-mt3 GGUF（`models/moe/hy-mt3-30b-a3b-q4km.gguf`，19,502,694,048 字节）取一个专家（Q4_K/Q6_K 各一），设备融合 GEMV 结果与 `moonku_gguf_dequant` 权威 host 逐值一致（≤1e-5），非仅合成块 | cmd |".encode()
assert d.count(old)==1
d = d.replace(old,new)

open(p,"wb").write(d)
print("L14 corrected", len(d))
