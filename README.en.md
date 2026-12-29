# MoonKUDA

**Languages:** [简体中文](README.md) | English

[![CI](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml) [![Preprint DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--12206897%2Fv1-blue)](https://doi.org/10.21203/rs.3.rs-12206897/v1)

MoonKUDA is a MoonBit-native local LLM inference engine core. Configuration, handles, the operator catalog, PTX loading, decoder-block / SSM / MoE forward paths, sampling, sequence state machines, continuous batching and KV bookkeeping are controlled in MoonBit; the C layer is kept to an atomic ABI bridge (dynamic loading of `nvcuda.dll`, file I/O, directory traversal, loopback sockets and on-demand GGUF tensor dequantization). The GPU path JIT-compiles PTX through `nvcuda.dll`; without a GPU or driver, a CPU sim backend executes the same MoonBit code.

Weights have two paths. MKW1 snapshots cover small-model loading and per-stage numerical checks; GIDX indexes point directly into the original GGUF file, storing only tensor offsets, dimensions and ggml types, and dequantize expert slices on demand instead of materializing tens-of-GB FP32 intermediates. Correctness is defined by MoonKUDA's self-consistency contract C1–C5 rather than by layer-by-layer numerical equality with llama.cpp.

Repository: GitHub <https://github.com/Across2005/moonkuda> · GitLink <https://gitlink.org.cn/Across2005/moonkuda>

Current release: mooncakes `Across2005/moonkuda@0.1.6` · CI (windows-latest) green · MIT license

## Paper and case study

The paper serves as the project's complete case study and demonstration material: design principles, architecture, capacity ledger, L45 optimization curve, full-engine audit conclusions and stated boundaries are all presented systematically and trace back to the measurement logs under `docs/evidence/`. It is available as a preprint on Research Square (posted December 22, 2026):

> **MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU**
> Yue Zheng — DOI: [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)

- Preprint: <https://doi.org/10.21203/rs.3.rs-12206897/v1>
- Source and PDF: `docs/paper/submission/` (`main.pdf`, `main.tex`; anonymous version `main_anonymous.pdf` / `main_anonymous.tex`), see [`docs/paper/README.md`](docs/paper/README.md).
- Citation metadata: [`CITATION.cff`](CITATION.cff) (software and preprint).
- **Version note**: the repository baseline used when the paper was written and submitted is commit `247eb4ee02e7b58a4ae17551e5a77f4304398ea3` (2026-12-22, L45 P3c, `moon.mod` version 0.1.0), **earlier than the current final version 0.1.6**. The measurements and model states in the paper correspond to that writing-time version; the repository subsequently completed L46/L47 (MiniCPM5 Q3_gud-LCO, Qwen4exp QSA long context, GPU service wiring), so the two differ: the preprint/submission is authoritative for the paper, and the repository is authoritative for the final code.

This English file is the English overview of the repository. The [Chinese README](README.md) keeps the full historical validation logs; detailed blueprints and evidence live under `docs/`.

## Latest updates (as of 2026-12-27)

- **L47: Qwen4exp QSA long context + GPU paths in service/workbench**: implemented the QSA k-pool indexer (raw/pooled indexer key cache, mean -> RMSNorm -> sectioned RoPE, lightning-indexer head scores, top-2048-cell pool selection plus tail; mathematically dense while all pools fit the 2048-cell budget), removed the `pos<4` limit in `q4full`/`ModelRunner`, and wired the dedicated GPU runners into `ModelRunner` service/workbench (`Qwen4Gpu`, `Gemma4Gpu`, `MuseGpu`, `NanbeigeGpu`, MiniCPM5 GPU under `GpuPtx`; DSpark dual-model speculative decoding stays CLI-only). Full test suite **180/180 PASS**; L42 rules **119 files / 42,346 lines, 0 violations**.
- **Repository release**: module `Across2005/moonkuda@0.1.6` published on mooncakes; the paper package is tracked under `docs/paper/`, the preprint DOI is linked across both READMEs, `CITATION.cff` and `docs/index.html` were refreshed; local verification reran the 43-test CPU-only subset (43/43 PASS) and the CPU sim end-to-end example (`OVERALL: PASS` / `BLOCK OVERALL: PASS`).
- **MiniCPM5-15B-A2.5B on-device Q3_gud-LCO + built-in expert predictor landed** (evidence `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log`):
  - Pulled `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF` from ModelScope (6.82 GB Q3_gud GGUF + predictor safetensors); added Q3_K single/dual/scaled-add PTX kernels, CPU oracle, and LCO expert-major packed layout (`stride = 1,351,680 = 3 × 450,560 B`); `q3k_test` parity maxrel = 0.
  - Wired the embedded predictor (`ffn_gate_inp_pred` / `_pred_prev`): `sigmoid(W_pred·ffn_norm[b-1](t) + W_prev·ffn_norm[b](t-1)) + exp_probs_b[b]` predicts the next layer's top-16 for cross-layer prefetch; measured top-16 overlap **85.61%**, outputs unchanged token-for-token.
  - Generalized `plane_prefetch_expert` (skip Tier1-resident slices) to MiniCPM5, hy_v3/MoE and Gemma4 prefetch paths, removing redundant per-layer reader I/O.
  - RTX 5060 Laptop 8 GB native-debug 32-token session: LCO+predictor gen **2.07 s** (15.5 tok/s) vs Q4_K_M 3.16 s (10.1 tok/s) vs Q4+DSpark 2.47 s (13.0 tok/s); LCO expert cold-read 3.21 GB vs Q4 4.60 GB (-30.2%).
- **Acceptance readiness**: added `.github/workflows/ci.yml` (windows-latest: `moon check --deny-warn`, `moon build`, `tools/check_l42_rules.py`, CPU-only test subset, CPU sim end-to-end example); added `examples/cpu_sim_smoke.ps1/.sh`; `moon.mod` now sets `readme`/`repository` and uses the mooncakes username `Across2005/moonkuda`; added `MOONKUDA_FORCE_SIM=1` to force the CPU scalar twin.
- **L45 Tier1 / prefill / attention / KV-paging optimization P0–P4 landed** (see `docs/blueprints/L45-tier1-prefill-optimization.md` and `docs/evidence/l45-*.log`):
  - Gemma4 / MedGemma now support layer-major **batch prefill** (chunk ≤ 512), token-major **batch GEMV / 32-token register-tiled GEMM**, **FlashAttention prefill** (online softmax, causal + SWA + GQA, no global scores/probs), and **device-side paged KV** (16-token pages, u64 page tables, 128-page SWA ring reuse, contiguous per-layer page buffers).
  - MedGemma 64-token prompt `gen_ms` dropped from 8.06 s (P2) to 3.06 s; 512-token from 16.17 s to 7.44 s (native debug). Paged and flat KV outputs match token-for-token; `kv_cap=4096` capacity is 960 MiB vs 1.72 GiB flat, and 1563/2050-token long prompts match flat in both output and throughput.
  - Fallback switches: `G4_KV_PAGED=0` (flat KV), `G4_KV_CAP=<n>` (override logical cap); Muse also supports `MUSE_BATCH=0` (serial prefill fallback), `MUSE_RESIDENT`, `MUSE_KV_CAP`.
- **Muse-Glimmer 1.5 30B Coder393 EfficientThink (Q4_LynnStyle 17.90 GB GGUF) GPU path landed (first slice)** (see `docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log`):
  - New `muse`/`musegpu` path (`src/engine/muse_ptx.mbt`, `src/engine/muse_dev.mbt`, `src/muse_gpu.mbt`): 52-layer dense text decoder (39 SWA window=2048 with interleaved RoPE + 13 full NoPE), GQA 32/2×128, sigmoid attention-output gate, centered RMSNorm (pre eps 1e-5 / post eps 1e-8), SwiGLU FFN; Q4_K/Q5_K/Q6_K/Q8_0/F32 weights all use the existing fused GEMV kernels, with resident Q6_K LM head and three-stage device argmax (`logit_scale` 0.196116 and tanh softcap 20 are monotonic and do not change the greedy argmax).
  - On the 8 GB RTX 5060 Laptop the planner keeps 16/52 layers resident in VRAM and streams 36 layers through two SliceReader prefetch slots (layer span 329,366,528 B, alloc ≈6.36 GB); `MUSE_RESIDENT`/`MUSE_KV_CAP` override the defaults.
  - Verification: `The capital of France is` → `[13796,26,589,7963]` = ` Paris. The capital` (first-token argmax `13796` matches an independent Python GGUF reference forward); `2 + 2 =` → ` 4\n2 + `; 12-token generation is coherent; `resident=0` (all 52 layers streamed) produces the same tokens. Limits: decode remains single-token; prompt prefill is chunked (chunk=32, `MUSE_BATCH=0` falls back to serial) and reuses `attn_g4_flash`; no paged KV or concurrent batching, no mmproj vision tower or DFlash-2 draft, CLI accepts token ids only, ~10 s/single-token forward on this 8 GB host.
  - **Batch prompt prefill landed (chunk=32)**: reuses the existing token-major batch GEMV kernels (Q4_K/Q6_K/Q8_0/F32, still grouped in ≤8-token calls; Q5_K falls back to the per-token single kernel) and `attn_g4_flash` (causal/SWA/GQA online softmax), sharing one weight pass per layer; adds `MUSE_BATCH` (enabled by default, `0` forces serial prefill) and `prefill_chunks` in `MUSE STATS`. As a dense model it keeps tuning lightweight (no MoE expert cache or paged KV): 13-token prompt max_new=1 matches serial (`[20589]`) with `gen_ms` 136,328→10,641 (12.8×; chunk=8 was 20,391); 9-token prompt max_new=4 `[7963,323,11698,373]` (`gen_ms` 52,547→39,469); 6-token `The capital of France is` max_new=4 still `[13796,26,589,7963]` (1 chunk, 144 reads); 34-token two-chunk (32+2) prompt outputs ` Tokyo.` (`prefill_chunks=2`). Evidence: `docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log`.
- **Full engine audit and hardening landed** (evidence `docs/evidence/l45-p5-engine-audit-2026-12-24.log`):
  - Coverage: 118 non-test source files plus 37 PTX files (automated register declaration/use audit, binary header parser review, HTTP/UTF-8 service, tokenizers, KV/snapshot, WeightPlane, and each model's GPU build/forward paths).
  - Confirmed defects fixed: missing `%w` in dequant_q4k and missing `%sb`/duplicate declarations in dequant_q6k (latent while the F32-intermediate path was disabled); HTTP request UTF-8 decoding, surrogate-pair UTF-8 encoding/length, JSON control-character escaping; bounds/overflow/hang guards in MKW1/MKT1/GIDX/.idx and GGUF discovery (corrupt sidecars now error instead of panicking); partial-failure VRAM leaks in `upload_all`, eight scratch allocators and `alloc_device_states`; `hy_layer` Tier0 sync-failure free and expert shape validation; `plane_fetch_expert` budget/geometry guards; GGUF `general.alignment` and sorted layer lists; MiniCPM5/Hy GPU token/position bounds.
  - Residual items all fixed (evidence `docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log`): the gemma4/minicpm5/dspark/nanbeige builders now use wrapper + tracker cleanup that releases all device buffers, scratch structs, readers, pinned staging and streams on failure; `nb_dev_generate` resets the context first; WeightPlane ring eviction frees and skips mixed legacy entries; HTTP reads until Content-Length is satisfied (4 MiB cap, 413/400); `read_gguf_meta` treats `head_bytes` as an initial window and grows it up to the file size (512 MiB cap).
- **Current quality gates**: `moon check --target native --deny-warn`, `moon build --target native`, `moon test --target native --no-parallelize` (180 tests; GPU tests need Windows + NVIDIA driver), `tools/check_l42_rules.py` **PASS (119 source files / 42,346 lines, 0 violations)**; CI runs the 43-test CPU-only subset plus the CPU sim end-to-end example.
- Earlier L45 baseline: 118 source files / 41,319 lines, 0 violations.
- New quality work does not add external oracle tests; correctness is enforced by the engine's own regression, self-consistency checks and baseline token sequences.

## Multilingual docs (translate.js)

`docs/index.html` is generated from `README.md` by `tools/build_i18n_docs.py` and embeds [translate.js](https://github.com/xnx3/translate) (MIT, local copy in `docs/vendor/translate.js/`) with a fixed top-right language menu. GitHub Pages served from `/docs` gives browser-side language switching. Regenerate with `python tools/build_i18n_docs.py` after README edits. Thanks to translate.js author **管雷鸣 (xnx3)** for the support.

## Tested models and architectures

Weights are not distributed in this repository; indexes and paths are under `docs/evidence/moonkuda/weights/` and in the evidence logs.

| Model / architecture | Structure and size | Quantization / format | Verified paths and results |
| --- | --- | --- | --- |
| **MiniCPM5-15B-A2.5B** (`minicpm5_moe`) | 28 layers: layer 0 dense + 27 MoE (160 experts / top-16, expert_ffn=512, 1 shared expert), GQA 32/2×128, attention gate, FullNeoX RoPE, vocab 130560 | Q4_K_M (9.12 GB GGUF, GIDX streaming) | Host `m5full`/`m5gen`/`m5prompt`/`m5dspark`; GPU `m5gpu`/`m5dsparkgpu` (Tier0 resident + WeightPlane expert streaming); `selfcheck` C1–C5 PASS. GPU A/B (native debug, 8 GB): 32-token DSpark **3.36–3.38 s** vs target-only 4.27–4.39 s (~21–24% faster); 8-token 1.48 vs 1.81 s; 12-token prompt + 4 tokens 1.44 vs 2.05 s; outputs match token-for-token |
| **DSpark draft** (`dflash`) | 5-layer Qwen3 backbone (dim=2048, ff=8192, nh=32/nkv=2×128) + `fc[10240,2048]` + `markov_w1/w2[256,130560]` + confidence head, `block_size=7`, shares target LM head | BF16 draft GGUF 862,445,472 B (GIDX) | Greedy speculative decoding with MiniCPM5 (`m5dspark`/`m5dsparkgpu`, `batch=0/1`, `p_min` prefix truncation); 32-token `p_min=0.7`: 11 proposals / 20 accepted / 38 target forwards |
| **Qwen4-35B-A3B** (`qwen4exp`) | 40 trunk MoE layers (QSA/SSM structure; QSA k-pool indexer long context: dense budget + top-k pool selection + tail) | IQ1_S two shards, 20.5 GB (GIDX expert streaming) | GPU-accelerated `q4full`, multi-token long-context (QSA indexer) PASS (~0.30–0.47 s/token warm); `selfcheck` C1–C5 PASS; service/workbench via `Qwen4Gpu` |
| **Hy-MT3-30B-A3B** (`hy_v3`) | 48 MoE layers (top-8, Q4_K_M) | 19.5 GB GGUF (GIDX) | Host `hyfull` / GPU resident + streaming forward and `selfcheck` C1–C5 PASS; 8 GB GPU decode ~2.91 tok/s (344 ms/token, limited by `E:` NVMe streaming) |
| **gemma4 MoE (Gemma 4 26B-A4B QAT Q4_0)** | 30 MoE layers (128 experts / top-8, expert_ffn=704, shared FFN 2112); 25 SWA layers (hd=256, n_kv=8, window 1024) + 5 full layers (hd=512, n_kv=2) | Q4_0/Q6_K/F32 | GGUF (GIDX or `.gguf`). Host `gfull` PASS; GPU `g4gpu`/`gemma4gpu` (Tier0 resident + WeightPlane streaming + background reader): 4-token greedy output matches llama.cpp CPU oracle token-for-token, debug ~270–310 ms/forward; L45 batch prefill/FlashAttention/paged KV verified (4-token `[9079,236761,107,100]`, 64-token `[7001]`). Limits: requires `embedding_length_per_layer_input=0`, `attention.shared_kv_layers=0` |
| **MedGemma 2 26B-A4B** | Same Gemma 4 architecture, independent weights/quant mix; 30 MoE layers, 25 SWA + 5 full | Q8_0/Q4_K/Q5_0/F32 (16.39 GB Q4_K_M) | `G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m`; same GPU path, static 2.58 GB, Tier1 ~3.73 GB, active experts 862 MB/token; prefix matches llama.cpp oracle; 32-token coherent; L45 paged KV default (`G4_KV_PAGED=1`) with flat fallback; same PLE/shared-KV limits |
| **Muse-Glimmer 1.5 30B Coder393 EfficientThink** (`muse-glimmer`) | 52-layer dense text decoder: 39 SWA (window=2048, interleaved RoPE θ=500000) + 13 full (NoPE), GQA 32/2×128, dim=6656, ffn=19968, sigmoid attention-output gate, centered RMSNorm (pre eps 1e-5 / post eps 1e-8), vocab=202048; frozen 50-layer vision tower not integrated | Q4_LynnStyle GGUF 17,896,096,224 B (Q4_K/Q5_K/Q6_K/Q8_0/F32, 731 tensors) | GPU `muse`/`musegpu` (contiguous per-layer GGUF span + SliceReader prefetch; on 8 GB: 16/52 resident, alloc ≈6.36 GB): `The capital of France is` → `[13796,26,589,7963]` = ` Paris. The capital`, matching an independent Python GGUF reference argmax `13796`; `2 + 2 =` → ` 4\n2 + `; 12-token coherent; batch prompt prefill (chunk=32, `MUSE_BATCH=0` falls back to serial) + FlashAttention reuse: 13-token prompt `gen_ms` 136.3 s→10.6 s (12.8×), 9-token 52.5→39.5 s, 34-token two-chunk prompt outputs ` Tokyo.`; `resident=0` full-streaming output identical. Limits: decode remains single-token (no paged KV or concurrent batching), no mmproj vision or DFlash-2 draft |
| **Nanbeige4.3-3B** | Looped Transformer 22×2 layers | F32 MKW1 snapshot / Q8_0 GGUF 4.43 GB | Host `nbfull`/`full`, GPU `nbgpu` (22/22 or 17/22 resident + NVMe prefetch); main output `[13,13]`, tiny Q8_0 fixture `[17,31]`; ~48.75 ms/token (20.5 tok/s) fused full-resident |
| **Qwen3.8-0.8B / Qwen3.5-2B dense/SSM** | 24 layers (18 SSM + 6 full-attention) + MTP | F32 MKW1 snapshots (3.01 GB / 7.53 GB) | Host full layers, unified Host Runner and `full`/`bench`; 0.8B all 284 tensors (800,881,920 B) resident with zero read-back diff; device-layer loop covered by engine tests (`P1-9b PERF` ~60 tok/s native debug); `selfcheck` coverage |

## All-model GPU inference implementation and online status (2026-12-27)

The repository contains the complete GPU inference implementation for every supported model (device ops, KV/SSM state, PTX kernels and dedicated runners); every model with a dedicated GPU runner is wired through the unified `ModelRunner` into the HTTP service and workbench, which select the matching GPU backend under the `GpuPtx` policy (one bound model at a time). The Qwen3.8-0.8B / Qwen3.5-2B device-layer GPU path is verified by engine tests `P1-x`, while its service entry uses the host `HostDecoder`; the table below distinguishes this accurately:

| Model | GPU inference path | HTTP service / workbench (ModelRunner) |
| --- | --- | --- |
| Qwen4-35B-A3B | `q4full` (fused GEMV/prefetch/Tier0/SSM delta + QSA long-context indexer) | Online: `Qwen4Gpu` → `gidx-qwen4-gpu` |
| MiniCPM5-15B-A2.5B (incl. Q3_gud-LCO) | `m5gpu` (Tier0 resident + WeightPlane expert streaming, `GpuPtx` target) | Online: `SigmoidMoe` → `gidx-multi-token` (host fallback) |
| DSpark draft | `m5dsparkgpu` (paired GPU speculative decoding with MiniCPM5) | CLI dual-model pair (the service catalog binds one model) |
| Gemma4 26B-A4B / MedGemma 2 26B-A4B | `g4gpu`/`gemma4gpu` (Tier0 + WeightPlane, batch prefill/FlashAttention/paged KV) | Online: `Gemma4Gpu` → `gidx-gemma4-gpu` |
| Hy-MT3-30B-A3B | `hy_forward_build`/`hy_generate_dev` (tiered residency + expert streaming) | Online: `SigmoidMoe` → `gidx-multi-token` |
| Muse-Glimmer 1.5 30B | `muse`/`musegpu` (52-layer GPU, chunk=32 batch prefill) | Online: `MuseGpu` → `gidx-muse-gpu` |
| Nanbeige4.3-3B | `nbgpu` (Q8_0 GPU looped, layer residency + NVMe prefetch) | Online: `NanbeigeGpu` → `gidx-nanbeige-gpu` (`GpuPtx` policy) |
| Qwen3.8-0.8B / Qwen3.5-2B | Device-layer loop and device attention/SSM/KV verified by engine tests `P1-x` | `HostDecoder` → `full-stack` / `gidx-host-decoder` (host FP32 reference path) |

## Status snapshot

| Dimension | Current state |
| --- | --- |
| Control layer | MoonBit package `src/`: handles, operator catalog, model layers, sampling and scheduling all in MoonBit |
| System bridge | Minimal C ABI; no engine policy in C |
| Backend | Windows `nvcuda.dll` PTX JIT; CPU sim backend with the same semantics |
| Weight formats | MKW1 snapshots; GGUF direct indexes GIDX v1 / v2 |
| Dequantization | F32, Q4_0, Q8_0, Q4_K, Q6_K, BF16, IQ1_S; expert slices on demand |
| Device ops | Base PTX ops + quantized fused GEMV kernels (Q4_K/Q8_0/Q5_K/Q6_K/BF16/IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M with device lookup) + qwen4exp SSM delta GPU kernels + Muse interleaved RoPE / attention gate kernels; batch GEMV / 32-token GEMM, FlashAttention and paged KV for Gemma4/MedGemma |
| Model coverage | MiniCPM5 + DSpark, Qwen4-35B-A3B, Hy-MT3-30B-A3B, Gemma4 / MedGemma, Muse-Glimmer 1.5 30B (52-layer dense, GPU `muse`/`musegpu`), Nanbeige4.3-3B, Qwen3.8-0.8B / Qwen3.5-2B, generic ops / quantized fused kernels |
| Validation | `selfcheck` C1–C5 (qwen4exp / hy_v3 / gemma4moe PASS, node-based C1–C4); 180 tests (GPU tests require Windows + NVIDIA driver); `tools/check_l42_rules.py` PASS; evidence logs in `docs/evidence/` |
| License | MIT; KUDA is referenced for design ideas only, no KUDA source included |

## Design principles

1. **Control and policy live in MoonBit.** C performs atomic operations only and holds no model state, routing rules or sampling logic.
2. **Large weights never materialize as FP32 intermediates.** GIDX records metadata and dequantizes tensors by block; MoE experts are dequantized as individual expert slices rather than whole 3D tensors.
3. **New architectures are not forced into old assertions.** Undefined contract items are reported as SKIPPED instead of misjudging layouts such as gemma4's fused gate_up.
4. **Openness and licensing are judged separately.** Engine source, runtime kernels and model-weight licenses are three different questions.
5. **Layer-by-layer numerical equality is not the correctness criterion.** llama.cpp remains an operator-level oracle; implementation details such as RoPE placement or residual order are not pass/fail gates.

## Relation to KUDA

MoonKUDA references KUDA's `ku*` handle-style API, its separation of control core and CPU simulation backend, and its validation style; it does not copy KUDA source and is independently implemented under MIT. Upstream KUDA's M0 scope has no PTX JIT, while MoonKUDA uses `nvcuda.dll` PTX JIT directly on Windows. NVIDIA CUDA itself is not open source; third-party compatible layers and drivers are.

## Architecture

```text
MoonBit control layer
  config / handles -> operator catalog -> decoder block / SSM / MoE -> sampling -> sequence / KV -> HTTP service
        |                         |
   GIDX / MKW1 weight parsing   selfcheck C1-C5
        |                         |
   raw GGUF files            C ABI stub
                                  |
                      nvcuda.dll PTX JIT / CPU sim
```

## Implemented capabilities

| Layer | Contents |
| --- | --- |
| Operators | `vec_add` / `vec_mul` / `vec_scale` / `silu` / `rope` / `gelu` / `rmsnorm` / `softmax` / `gemv`, each with PTX and sim twins |
| Blocks | Pre-norm, GQA per-head attention, QK-norm, attention output projection, SwiGLU FFN, residuals |
| Runtime | Greedy / temperature / top-p sampling, EOS / max_tokens stopping, independent PRNG, sequence state machine, KV block ledger, prefix sharing and copy-on-write |
| Scheduling | Multi-request continuous batching; request arrival order does not change tokens; explicit termination and reclamation on KV exhaustion |
| Weights | MKW1 v2/v3 snapshot loading + FNV-1a checks; GIDX v1/v2 offset indexes; per-expert slice dequantization |
| Full layers | Qwen3.8-0.8B 24 layers (18 SSM + 6 full attention), Qwen3.5-2B real weights |
| MoE | Softmax / sigmoid routing, top-k, bias and weight normalization, shared + routed expert paths; gemma4 30 layers, hy_v3 48 layers, MiniCPM5 28 layers |
| Service | Local GGUF discovery, catalog persistence, loopback HTTP `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` |
| Workbench | `/ui` desktop workbench: disk-wide model search, availability grading, three-level connectivity probe (`meta` / `load` / `generate`) |

## Directory structure

```text
src/
  api.mbt table.mbt error.mbt                 handles, tables, error codes, C ABI wrappers
  kernels.mbt block.mbt                       base operator catalog and decoder blocks
  runtime.mbt sequence.mbt runner.mbt         sampling, sequence state machine, continuous batching
  weights.mbt lazy_weights.mbt weight_store.mbt  MKW1/GIDX weight loading and storage
  ssm.mbt stack.mbt full_forward.mbt          Gated Delta Net, full-layer stack, text forward
  moe.mbt gemma4.mbt hy_v3.mbt minicpm5.mbt dspark.mbt qwen4_forward.mbt  host architecture forwards
  model_spec.mbt spec_json.mbt exec_policy.mbt model_configs.mbt  ModelSpec and execution policy
  discover.mbt catalog.mbt catalog_load.mbt workbench.mbt  discovery, catalog and workbench
  server.mbt service.mbt tokenizer.mbt tokenizer_sp.mbt   HTTP service and both tokenizers
  selfcheck.mbt selfcheck_nodes.mbt main.mbt  self-consistency contracts, node checks, CLI
  engine/     engine library: GGUF/ModelSpec/arch specs, WeightPlane residency and expert
              streaming, device state, PTX kernels (base/fused/batch/FlashAttention/paged KV),
              GPU runners (hy_v3/gemma4/minicpm5+dspark/qwen4exp/muse/nanbeige)
  console/    typed HTML builder and /ui workbench page
ffi/        atomic C ABI stub and MoonBit declarations
tools/      GGUF export, quantization, tokenizer, GIDX, download and batch scripts
docs/       blueprints, research, delivery reports, paper material and evidence logs
tests/      MKW1 loader test fixtures
examples/   minimal runnable CPU sim smoke scripts
.github/    GitHub Actions CI workflow (windows-latest)
```

## Quick start

Requires the MoonBit toolchain; the GPU path additionally requires Windows and an NVIDIA driver (`nvcuda.dll`).

```bash
# Type check / build
moon check --target native --deny-warn
moon build --target native

# CPU-only test subset (no GPU; same as CI)
moon test --target native --no-parallelize src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt src/tokenizer_sp.mbt src/spec_json.mbt

# Full test suite (180 tests; GPU tests require Windows + NVIDIA driver)
moon test --target native --no-parallelize

# CPU sim end-to-end example (no GPU / weights required)
pwsh examples/cpu_sim_smoke.ps1
bash examples/cpu_sim_smoke.sh
MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/src/src.exe

# GPU end-to-end (when the driver is available)
./_build/native/debug/build/src/src.exe
```

A wrapper script builds when needed and forwards arguments:

```bash
./moonrun.sh ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx
```

### Real weights

The repository does not contain `.bin` or `.gguf` files; small GIDX/`.idx` indexes and tokenizer generation scripts are tracked.

```bash
# 1. Edit MODELS at the top of tools/export_gguf_weights.py to point at local GGUF files
python tools/export_gguf_weights.py

# 2. Run with the snapshot
MOONKUDA_WEIGHTS=docs/evidence/moonkuda/weights/qwen08b.bin \
  ./_build/native/debug/build/src/src.exe
```

Model configs can be regenerated with `python tools/export_model_configs.py [out]` (defaults to `src/model_configs.mbt`).

### Local discovery and HTTP service

```bash
# Discover local GGUF files and write catalog.json
./_build/native/debug/build/src/src.exe discover --root E:/model/_snapshots

# Export tokenizer
python tools/export_tokenizer.py <model.gguf> E:/model/_snapshots/.moonkuda/<key>.mkt1

# Start service: zero preload, models wake on request
./_build/native/debug/build/src/src.exe serve \
  --catalog E:/model/_snapshots/catalog.json \
  --host 0.0.0.0 --port 8642 --idle-unload 300
```

The service preloads nothing; requests select `snapshot_ready=true` entries by `model`, switching models when needed, and unknown/not-ready ids return 503. Idle models are released after `--idle-unload` seconds. `--idle-exit <sec>` can make the process exit when idle.

```bash
./tools/moonkuda-ctl.sh start|stop|restart|status|models|test [model]|ui
```

The workbench (`/ui`) is implemented in MoonBit (`src/console/`) and offers disk-wide scanning, model listing and three-level connectivity tests. HTTP endpoints: `/api/workbench/models`, `/api/workbench/scan`, `/api/workbench/scan/<id>`, `/api/workbench/connect` (all with CORS and OPTIONS preflight).

## Quality status and validation

Current gates on the repository:

| Check | Result |
| --- | --- |
| `moon check --target native --deny-warn` | exit 0 (0 errors; one pre-existing moon package notice) |
| `moon build --target native` | PASS |
| `moon test --target native --no-parallelize` | 180 tests (GPU tests need Windows + NVIDIA driver; CI runs the 43-test CPU-only subset; local rerun 43/43 PASS plus CPU sim end-to-end PASS) |
| `tools/check_l42_rules.py` | **PASS (119 source files / 42,346 lines, 0 violations)** |
| Self-consistency contract | C1–C5 PASS for qwen4exp / hy_v3 / gemma4moe; undefined items SKIPPED |

### L45 prefill optimization curve (MedGemma Q4_K_M, native debug)

| Stage | Key changes | 64-token prompt | 512-token prompt | 32-token gen | 8-token gen |
| --- | --- | ---: | ---: | ---: | ---: |
| P0 baseline | Serial forward; Tier1 profile | ~13.4 s (extrapolated) | ~105 s (extrapolated) | 10.0 s | — |
| P2 | Layer-major batch prefill, expert union prefetch, one router sync/layer | 8.06 s | — | — | 3.70 s |
| P3a | Token-major batch GEMV, batched norm/RoPE/KV/GELU/routing | 3.84 s | 16.17 s | 8.92 s | 3.59 s |
| P3b | FlashAttention prefill, unified `[kh][cap][hd]` K/V layout, decode `attn_g4_v` | 3.34 s | 12.45 s | 8.33 s | 3.42 s |
| P3c | 32-token register-tiled batch GEMM, 32-row expert gather/scatter | **3.06 s** | **7.44 s** | **8.25 s** | **3.19 s** |
| P4 | Device-side paged KV (16-token pages, u64 page tables, SWA ring, contiguous per-layer buffers, paged flash/decode) | output/timing parity with flat | 9.27 s (paged) | 12.02 s (paged) | 4.83 s (paged) |

P4 output equality: MedGemma 8/32/64/512/1563/2050-token prompts and Gemma4 4/64-token prompts are token-for-token identical between paged and flat KV. Paged KV capacity: 28.84 MB at `kv_cap=64` (same as flat), 237.90 MB at `kv_cap=521`, and 960 MiB at `kv_cap=4096` (flat 1.72 GiB; SWA ring fixed 800 MiB + full layers 160 MiB). 1563-token: paged 24.1 s vs flat 24.4 s; 2050-token (crosses the 128-block SWA table wrap at 2048 tokens): paged 30.1 s vs flat 29.8 s.

### Self-consistency contract

| ID | Invariant | Criterion |
| --- | --- | --- |
| C1-META | Index metadata consistency | `layers` / `dim` / `vocab` / `head_dim` / `heads` / `n_kv` > 0; under MoE `expert_used <= expert_count` |
| C1-TENSORS | Required tensors present | embedding / output_norm / output / qkv / both norms exist |
| C2-DIMS | Shapes match declarations | `emb=[dim,vocab]`; q/k inner dim = `dim`; `gate_exps=[dim,ffn_exp,E]` |
| C3-REPLAY | Dequantization replayable | Same expert slice read twice is elementwise identical, finite and non-zero |
| C4-ROUTE | Routing invariants | top-k count equals `expert_used`; indices in `[0,E)`; weights finite; distinct probes select distinct experts |
| C5-FORWARD | Forward health and discrimination | Two tokens produce bounded non-zero RMS; hidden and logits finite; top-10 has discrimination |

SKIPPED means the contract item is not defined for that architecture; it is not failed. `selfcheck` prints `SELF-CONTRACT: PASS` when all defined items pass.

## CLI entry points

`moonkuda` below means `./_build/native/debug/build/src/src.exe` or `./moonrun.sh`.

| Subcommand | Purpose |
| --- | --- |
| `runmodel <snapshot.bin> [token_id] [steps]` | Unified Host Runner forward (ModelSpec Uniform/Hybrid/Looped) |
| `runnercheck <snapshot.bin> [token_id]` | Host Runner vs legacy path A/B comparison |
| `specdump <snapshot.bin\|model.gidx> [--json]` | Read-only ModelSpec schema v1 dump |
| `specwrite <snapshot.bin\|model.gidx> [out.spec.json]` | Write schema v1 `.spec.json` sidecar |
| `ginfo <gidx>` | Parse GIDX v1/v2 metadata and MoE extensions |
| `gfull <gidx> <token>` | gemma4 30-layer host forward |
| `g4gpu <target.gidx\|model.gguf> <id1,id2,...> [max_new_tokens]` (alias `gemma4gpu`) | gemma4/MedGemma GPU greedy generation (Tier0 resident + WeightPlane expert streaming); env `G4_KV_PAGED`, `G4_KV_CAP`; prints `G4GPU KV:` paged/flat stats |
| `hyv3 <gidx>` | hy_v3 routing / expert FFN probe |
| `hyfull <gidx> <token>` | hy_v3 48-layer full forward |
| `q4full <gidx> <token>` | qwen4exp 40-trunk-layer GPU-accelerated forward (QSA k-pool indexer long context) |
| `layerdump <gidx> <token>` | hy_v3 per-layer hidden/RMS diagnostic dump |
| `selfcheck <gidx>` | Run self-consistency C1–C5 |
| `discover --roots <a;b> --gidx-dir <dir> --out <file>` | Scan GGUF roots, associate GIDX, write catalog |
| `serve --catalog <path> --host <addr> --port <n> --idle-unload <sec>` | Zero-preload HTTP service |
| `full <snapshot> <prompt> <tokenizer>` | MKW1 full-layer forward |
| `nbfull <snapshot.bin\|model.gidx> [token_id] [steps]` | Nanbeige host forward (MKW1 F32 or Q8_0 GIDX) |
| `nbgpu <model.gidx> [token_id] [steps] [resident_layers]` | Nanbeige Q8_0 GPU looped forward (auto or forced residency) |
| `m5full` / `m5gen` / `m5prompt` | MiniCPM5 host forward / greedy generation |
| `m5gpu <target.gidx> <id1,id2,...> [max_new_tokens]` | MiniCPM5 GPU greedy generation |
| `m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min]` | MiniCPM5 + DSpark host speculative decoding |
| `m5dsparkgpu <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min] [batch]` | MiniCPM5 + DSpark GPU speculative decoding |
| `muse <model.gguf> <id1,id2,...> [max_new_tokens] [resident_layers]` (alias `musegpu`) | Muse-Glimmer 1.5 30B dense text GPU greedy generation (`<id>` includes BOS=200000; layer spans are packed resident/streamed automatically, `resident_layers` omitted/-1 auto, `0` streams all 52 layers; `MUSE_KV_CAP`/`MUSE_RESIDENT`/`MUSE_BATCH` overrides (`MUSE_BATCH=0` disables batch prefill, default chunk=32); prints `MUSE BUILD/INFO/TOKENS/TIMING/STATS`) |
| `wbscan --roots <a;b> --depth <n> --timeout <ms> --cache <file>` | Disk-wide model discovery with cache |
| `bench <snapshot.bin\|gidx> --tokens <n> --rounds <r>` | Full-layer generation metrics |

## Model coverage and boundaries

- Generated tokens come from real weights; both tokenizer families concatenate raw token bytes before decoding UTF-8 as one sequence (cross-token UTF-8 boundaries are handled), while text fluency/perplexity is not part of the contract.
- MKW1 snapshot `bench`/`full` CLI paths still use host FP32 orchestration; hy_v3 provides both host and GPU paths (`hy_forward_build`/`hy_generate_dev`, selected by ModelRunner under `GpuPtx`); qwen4exp has GPU-accelerated forward (fused GEMV + async slice prefetch + device SSM delta state), while HC/MoE/SSM orchestration remains on host; qwen4exp / hy-mt3 currently lack batch prefill, FlashAttention and quantized GEMM. Gemma4 / MedGemma have batch prefill, batch GEMV / 32-token register-tiled GEMM, FlashAttention prefill and device paged KV, but no tensor-core/WMMA.
- KV block tables and copy-on-write are management layers; Gemma4 / MedGemma implement device-side paged KV (u64 page table, SWA ring reuse, paged flash/decode, flat fallback via `G4_KV_PAGED=0`), while other models' device PagedAttention, preemption/swap-out and CUDA Graph are not implemented.
- Gemma4 / MedGemma support batch prefill in chunks ≤ 512; other models' full forward is still single-token serial with per-token prompt recomputation, O(n²).
- The HTTP service binds one ready model at a time and selects a backend through `ModelRunner`: MKW1 HostDecoder reports `engine_scope=full-stack`, GIDX HostDecoder reports `gidx-host-decoder`, SigmoidMoe (hy_v3 host/GPU, MiniCPM5 host and MiniCPM5 GPU under `GpuPtx`) reports `gidx-multi-token`, and the dedicated GPU backends `Qwen4Gpu`/`Gemma4Gpu`/`MuseGpu`/`NanbeigeGpu` report `gidx-qwen4-gpu`/`gidx-gemma4-gpu`/`gidx-muse-gpu`/`gidx-nanbeige-gpu`; only unsupported architectures have `service_ready=false`, and DSpark dual-model speculative decoding remains CLI-only (`m5dspark`/`m5dsparkgpu`); `/v1/chat/completions` still carries the historical fixed field `engine_scope=single-full-attention-layer`, which does not reflect the active backend.
- Qwen4exp implements the QSA long-context k-pool indexer (pooled keys, lightning-indexer top-k pool selection and tail; dense-equivalent within the 2048-cell budget) and is wired into service/workbench via `Qwen4Gpu`; Gemma4 family requires `embedding_length_per_layer_input=0` and `attention.shared_kv_layers=0`.
- Nanbeige4.3-3B has `nbfull` (MKW1 F32 / Q8_0 GIDX host) and `nbgpu` (Q8_0 GPU looped forward with layer residency + NVMe prefetch); under `GpuPtx`, `ModelRunner` selects `NanbeigeGpu` and exposes it to the HTTP service/workbench (CPU host policy still uses HostDecoder); Q4_K export remains future work.

## Runtime model sizes

| Model | Local weight file size | Runtime working set / traffic |
| --- | --- | --- |
| Hy-MT3-30B-A3B | 19,502,694,048 B (19.50 GB, Q4_K_M) | Tier0 ≈2.33 GB; top-8 experts ≈1.064 GB/token (active total ≈3.4 GB/token) |
| Qwen4-35B-A3B | 2 shards, 21,272,334,624 B total | Tier0 1.464 GB; active experts ≈0.25 GB/token; SSM delta state 60 MiB |
| Gemma4 26B-A4B QAT | 14,439,363,264 B (Q4_0/Q6_K/F32) | Tier0 static 1,577,172,088 B; KV F32 450,560 B/position; paged KV capacity 28.84 MB@64 / 960 MiB@4096; active experts 802,897,920 B/token |
| MedGemma 2 26B-A4B | 16,392,451,136 B (Q8_0/Q4_K/Q5_0/F32) | Tier0 static 2,578,676,856 B; KV F32 450,560 B/position; active experts 862,371,840 B/token; Tier1 ~3.73 GB |
| MiniCPM5-15B-A2.5B | 9,115,883,936 B + DSpark draft 862,445,472 B | Host streaming 1,634,887,680 B/token; GPU target/draft paths above |
| Nanbeige4.3-3B | MKW1 F32 16,679,202,816 B; Q8_0 GGUF 4,430,832,320 B | Q8_0 GPU 22/22 resident alloc 3,893,874,692 B; 17/22 streams 1,521,008,640 B/token; KV 360,448 B/token |
| Muse-Glimmer 1.5 30B | 17,896,096,224 B (Q4_LynnStyle: Q4_K/Q5_K/Q6_K/Q8_0/F32) | 8 GB plan: 16/52 resident layers + Q6_K LM head + scratch alloc 6,376,535,044 B (includes 17,498,112 B chunk=32 batch scratch); layer span 329,366,528 B; 36 streamed layers read ~10.94 GB/forward; KV F32 ≈6.8 MB at seq_cap=64 |

Full breakdowns, per-layer sizes and formulas are in `docs/runtime-model-sizes.md`.

## Documentation index

| Topic | Location |
| --- | --- |
| Design overview | `docs/L3-moonkuda-design.md`, `docs/2026-12-06-moonkuda-delivery.md` |
| Full engine blueprint | `docs/L4-full-engine-blueprint.md` |
| Quantized weight loading | `docs/L5-quantized-weight-loading.md` |
| Self-consistency contract | `docs/blueprints/self-consistency-contract.md` |
| Tree-compatible engine (L42) | `docs/blueprints/L42-tree-engine-design.md`, `L42-adding-an-architecture.md` |
| Runtime closure (L43) | `docs/blueprints/L43-runtime-closure.md` |
| Tier1/prefill/FlashAttention/paged KV (L45) | `docs/blueprints/L45-tier1-prefill-optimization.md`, `docs/evidence/l45-*.log` |
| Paged KV evidence | `docs/evidence/l45-p4-paged-kv-2026-12-24.log` |
| Muse-Glimmer 1.5 30B GPU evidence | `docs/evidence/l45-p5-muse-glimmer-gpu-2026-12-24.log` |
| Muse-Glimmer 1.5 30B batch prefill evidence | `docs/evidence/l45-p5-muse-glimmer-batch-2026-12-24.log` |
| Full engine audit/hardening evidence | `docs/evidence/l45-p5-engine-audit-2026-12-24.log` |
| Engine audit residual fixes evidence | `docs/evidence/l45-p5-engine-audit-followup-2026-12-24.log` |
| MiniCPM5 Q3_gud-LCO + built-in expert predictor evidence (L46) | `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log` |
| Qwen4exp QSA long-context indexer + GPU service/workbench wiring evidence (L47) | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| Model size ledger | `docs/runtime-model-sizes.md` |
| Paper and case study (preprint, PDF, sources) | DOI [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1), `docs/paper/README.md`, `docs/paper/submission/main.pdf` |
| Paper preparation material | `docs/paper/MoonKUDA-paper-preparation.md` |
| Citation metadata (software and preprint) | `CITATION.cff` |
| Multilingual docs page | `docs/index.html`, `tools/build_i18n_docs.py` |
| Full evidence index | `README.md` (Chinese), `docs/evidence/` |

## CI, runnable example and publishing

- **CI**: `.github/workflows/ci.yml` on `windows-latest` installs MoonBit and runs `moon check --target native --deny-warn`, `moon build --target native`, `python tools/check_l42_rules.py`, the 43-test CPU-only subset (spec/minicpm5/dequant/api/error/table/runtime/sequence/sp/spec_json), and the CPU sim end-to-end example (asserting `OVERALL: PASS` / `BLOCK OVERALL: PASS`).
- **Minimal runnable example**: `examples/cpu_sim_smoke.ps1` and `examples/cpu_sim_smoke.sh` build and run the CPU scalar-twin harness with `MOONKUDA_FORCE_SIM=1`; no GPU or model weights required.
- **Mooncakes**: module `Across2005/moonkuda`, latest published version **0.1.6** (`moon.mod` carries `description`, `readme`, `repository`, `license = "MIT"`); validate with `moon publish --dry-run`.
- **Test coverage**: 43 CPU-only tests plus the 180-test full suite (GPU tests require Windows + NVIDIA; verified on an RTX 5060 Laptop 8 GB).

## Third-party licenses and acknowledgements

MoonKUDA's own code is MIT licensed (`LICENSE`). Upstream copyright and license texts are preserved in `LICENSE.ggml`:

| Upstream | License | Relationship |
| --- | --- | --- |
| [ggml](https://github.com/ggml-org/ggml) | MIT, (c) 2023-2024 The ggml authors | IQ1_S grid table and block dequantization conventions in `ffi/moonkuda_stub.c` and `tools/export_gguf_weights.py` follow ggml |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT, (c) 2023-2024 The ggml authors | Forward algorithms in `src/ssm.mbt`, `stack.mbt`, `moe.mbt`, `gemma4.mbt`, `hy_v3.mbt` are independently implemented from public specifications; no llama.cpp source is embedded |
| [ewokos](https://github.com/MisaZhu/ewokos) | Apache-2.0 | Design reference only for KUDA-style handle API and CPU/GPU twin layering; no source included |
| [translate.js](https://github.com/xnx3/translate) | MIT, (c) 2025 xnx3 | Browser-side docs translation for `docs/index.html`; engine code does not depend on it |

## License

MIT; see `LICENSE`. Upstream KUDA / EwokOS are Apache-2.0; this project references their design ideas only and contains no code from them.
