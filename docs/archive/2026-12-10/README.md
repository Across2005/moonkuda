# 归档：引擎重写前的旧前向实现基线（2026-12-10）

本目录是 **L13 引擎一次性重写**（统一架构描述 + 纯 GPU 流过式权重面）开工前的快照。
归档原因：现行仓库存在 **1 条 GPU 引擎 + 6 条 host-only 分架构前向**，真实权重路径**零 GPU 执行**
（实测：`bench` 默认 0.294 tok/s vs `MOONKUDA_FORCE_SIM=1` 0.307 tok/s，强制 CPU 不变慢）。
重写完成后旧路径将下线（R5），本目录作为可回退基线保留，**不删除**。

## 快照内容

| 文件 | 字节 | SHA256 |
|---|---|---|
| api.mbt | 10493 | 5C778033D228D09774B97FE343DF37788AF893A3515FE917E0D55B6DBF995CFF |
| block.mbt | 30569 | E9A7458D5DD3573238A40C705B83C69A8B28D1ACAEF747058041AF41751DFB04 |
| full_forward.mbt | 22415 | 454634CAB8E21B5E75382D981F72B676772E7B993C288A18B7B024933A54FD15 |
| gemma4.mbt | 8215 | 2A2B7F4264754B966F233BB47EA0CFB7155C87B23D3016EC159A1685C07BD747 |
| hy_v3.mbt | 26645 | 93633AF8B7F52EFC6F20B29CC47A5FED7F269FD99971CEE269D4A84B8754B03E |
| kernels.mbt | 22117 | DD95A1CD9F7E44F6BFEC8DC1A947ED1FF8627F6E55D858B71BCD9F409732E2A4 |
| moe.mbt | 8381 | 769CBE39A0A8F692238D32700BAD863306D94E31E8A2B9977F6D828B61B648DD |
| qwen4exp.mbt | 21504 | E6F35FAFB8E8D8A68A31CFB8FAF5BF9C65928CB2A0A2E389C650EADA189EC4E1 |
| ssm.mbt | 13170 | C02DBDC9660B1A16685B3151FDA438214A46A16850483E97352F464E223E509E |

## 角色

- `api.mbt` / `kernels.mbt` / `block.mbt`：**唯一**的 GPU 后端与算子层（9 个 PTX kernel + CPU 孪生）。新引擎复用并扩展。
- `full_forward.mbt`（522 行）：0.8B/2B dense 的 host-only 全栈前向。
- `hy_v3.mbt`（655 行）：hy-mt3 30B 的 host-only 前向（M-2 五根因修复后的状态）。
- `gemma4.mbt`（246 行）：gemma4 MoE host-only 前向。
- `ssm.mbt`（398 行）/ `moe.mbt`（247 行）：SSM 与 MoE 路由的 host-only 实现。
- `qwen4exp.mbt`（445 行）：qwen4exp 的 HC/PLE 核（P2-04b 产出，尚未接入前向）。

## 恢复方式

本目录为**快照副本**，不是构建输入。需要回退时用 `git checkout` 对应提交即可；
此副本用于保留「重写前各文件的确切内容与哈希」，便于核对重写过程中是否发生语义漂移。
