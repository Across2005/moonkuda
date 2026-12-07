# 魔搭 MoE 模型调研（近两个月）

日期：2026-12-07
筛选窗口：2026-10-07 之后（CreatedTime 严格在两个月内）
数据来源：魔搭 ModelScope 站内搜索 + `/api/v1/models/{owner}/{name}` 元数据 API
说明：所有条目的架构与 MoE 性质均已通过模型卡或架构标签核实；`创建/更新` 为仓库 CreatedTime / LastUpdatedTime。

## 一、两个月内新发布（8 个）

| 模型 | 架构/激活 | 格式 | 定位 | 许可 | 备注 |
|---|---|---|---|---|---|
| [Hy-MT3-30B-A3B-GGUF](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy-MT3-30B-A3B-GGUF) | MoE 30B-A3B | GGUF / BF16 / FP8 | 翻译(102语种) | Apache-2.0 | 2026-11-20 / 2026-11-27；65.38GB GGUF；3B激活；含 imatrix 量化 |
| [Qwen4-35B-A3B-GGUF](https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) | MoE qwen4_moe 35B-A3B | GGUF | 通用/多模态 | Apache-2.0 | 2026-12-04 / 2026-12-04；Unsloth 动态量化；12-04 最新 |
| [Phai-A1-35B-1M](https://www.modelscope.cn/models/PhaiModelLab/Phai-A1-35B-1M) | Qwen3_5MoeForConditionalGeneration | Safetensors | Coding/Agent 1M上下文 | Apache-2.0 | 2026-11-14 / 2026-11-18；基于 Qwen3.6-35B-A3B；昇腾 SFT+RL |
| [MiniMax-M3.1-Flash](https://www.modelscope.cn/models/MiniMax/MiniMax-M3.1-Flash) | MiniMaxM3SparseForConditionalGeneration | Safetensors | 多模态 Agent | minimax-community | 2026-10-19 / 2026-11-05；428B总/23B激活；稀疏注意力+QAT |
| [ERNIE-5.5-Flash-Base-BF16](https://www.modelscope.cn/models/baidu/ERNIE-5.5-Flash-Base-BF16) | Ernie5_5_MoeForCausalLM | Safetensors | 基座/通用 | 定制许可 | 2026-10-30 / 2026-11-05；280B总/14B激活；33.5T tokens |
| [Hy4-FP8](https://www.modelscope.cn/models/Tencent-Hunyuan/Hy4-FP8) | HYV4VLForConditionalGeneration (MoE) | FP8 Safetensors | 旗舰多模态 | - | 2026-11-18 / 2026-11-26；770B总/49B激活；256路由专家+1共享；top-8 |
| [Kimi-K3.1-Pro](https://www.modelscope.cn/models/moonshotai/Kimi-K3.1-Pro) | KimiK31ForConditionalGeneration (MoE) | MXFP4/MXFP8 | 旗舰 Agent 多模态 | Kimi 许可 | 2026-11-05 / 2026-11-25；2.8T总/104B激活；896专家 top-16；93层 |
| [LongCat-2.5-W4A4](https://www.modelscope.cn/models/meituan-longcat/LongCat-2.5-W4A4) | LongcatCausalLM (MoE) | W4A4 Safetensors | 多模态 Agent | MIT | 2026-11-10 / 2026-11-10；1.6T总/48B激活；国产加速器优化 |

## 二、近期更新但仓库更早创建（5 个，供参考）

| 模型 | 架构/激活 | 格式 | 定位 | 许可 | 备注 |
|---|---|---|---|---|---|
| [Qwen3.6-35B-A3B](https://www.modelscope.cn/models/qwen/Qwen3.6-35B-A3B) | Qwen3_5MoeForConditionalGeneration | Safetensors | 通用/多模态 | Apache-2.0 | 2026-04-16 / 2026-11-07；仓库4月建、11-07更新；35B-A3B MoE |
| [Qwen3.8-Flash-Next-GGUF](https://www.modelscope.cn/models/ggml-org/Qwen3.8-Flash-Next-GGUF) | qwen4exp (MoE) | GGUF | 旗舰多模态 | other | 2026-08-28 / 2026-12-03；176.94B；路由专家Q2_K/IQ4_NL；MTP+DFlash2 sidecar |
| [MiniMax-M2](https://www.modelscope.cn/models/MiniMax/MiniMax-M2) | MiniMaxM2ForCausalLM (MoE) | Safetensors | Coding/Agent | modified-mit | 2025-10-26 / 2026-11-23；230B总/10B激活；仓库去年建、11-23更新 |
| [InternLumina-U2](https://www.modelscope.cn/models/Shanghai_AI_Laboratory/InternLumina-U2) | MoE 16B-A1B | Safetensors | 统一多模态(含生成) | Apache-2.0 | 2026-09-01 / 2026-11-03；16B总/1B激活；8码本离散视觉 |

## 三、面向 MoonKUDA 接入的优先级

1. **Tencent-Hunyuan/Hy-MT3-30B-A3B-GGUF** — 现有 GIDX 直连路径可直接读取；30B 总参但 3B 激活，专家规模适中，是当前最接近 gemma4（128E/top-8）可对照的 GGUF MoE。
2. **unsloth/Qwen4-35B-A3B-GGUF** — qwen4_moe 架构，与本地已有 Qwen3.5 栈同源，迁移成本最低；12-04 最新。
3. **ggml-org/Qwen3.8-Flash-Next-GGUF** — qwen4exp，含 MTP/DFlash2 sidecar；176B 偏大，适合作为"多 sidecar 张量布局"的解析测试样本。
4. 旗舰级（Kimi-K3.1-Pro / Hy4-FP8 / LongCat-2.5 / MiniMax-M3.1-Flash）体量 250GB–1.5TB，不适合本地全量前向，仅作架构趋势参考。

## 四、边界

- 仓库 `CreatedTime` 不等于权重首次上传日（如 Qwen3.6-35B-A3B 仓库 4 月建、11 月才更新模型卡）；"新发布"按 API 创建时间判定。
- 文件分片列表 API（`/repo`）返回 400，未逐文件核实量化类型；格式列取自模型卡与标签。
- 未下载任何模型；本清单仅为检索与接入优先级建议。
