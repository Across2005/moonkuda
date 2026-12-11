p = r"E:/A3.8/release/moonkuda/docs/blueprints/L14-pure-gpu-path.md"
d = open(p,"rb").read()

anchor = "### 1.3 口径澄清：什么算「纯 GPU」".encode()
assert d.count(anchor)==1

block = """### 1.2.1 权重字节实测（hy-mt3，GGUF 直读，2026-12-11）

权威来源：`models/moe/hy-mt3-30b-a3b-q4km.gguf`（19,502,694,048 字节，766 个张量，arch=hy_v3）。

| 项 | 形态 | 字节 | 每 token 流量 |
|---|---|---|---|
| `output.weight`（LM head） | [2048, 120832] BF16 | 494,927,872（472 MiB） | **472 MiB**（每 token 必算） |
| `token_embd.weight` | [2048, 120832] BF16 | 494,927,872（472 MiB） | 首次 embedding 1 次 |
| 每 MoE 层全部 128 专家（gate+up Q4_K / down Q6_K） | 3 张量 | 391,643,136（374 MiB） | 每专家 3,059,712 B × 8 专家 × 47 层 = **1.07 GiB** |
| 每层注意力权重（q Q6_K / k,v Q8_0 / output Q6_K） | 4 张量 | 15,990,784（15.3 MiB） | × 47 层 = **717 MiB** |

**修正后的每 token 权重流量** = 专家 1.07 GiB + 注意力 717 MiB + LM head 472 MiB ≈ **2.96 GB**
（早前流量表的 2.49 GB/token **未含 LM head**，本表以 GGUF 实测为准。）

**这组数字的含义**：按 PCIe Gen5 x8 ≈31.5 GB/s 口径，单 token 光搬权重就需 ≈94 ms；
按显存 179.2 GB/s 口径需 ≈16.5 ms。**因此「纯 GPU」的收益不在算子本身，而在把这条
搬运流水线做到有序、重叠、且不被 host 反量化拖慢** —— 这正是 R3 的重心。

""".encode()
d = d.replace(anchor, block + anchor)
open(p,"wb").write(d)
print("inventory added", len(d))
