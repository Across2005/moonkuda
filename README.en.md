# MoonKUDA

**Languages:** [简体中文](README.md) | English

[![CI](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Across2005/moonkuda/actions/workflows/ci.yml) [![Preprint DOI](https://img.shields.io/badge/DOI-10.21203%2Frs.3.rs--12206897%2Fv1-blue)](https://doi.org/10.21203/rs.3.rs-12206897/v1)

MoonKUDA is a MoonBit-native local LLM inference engine core. Configuration, handles, the operator catalog, PTX loading, decoder-block / SSM / MoE forward paths, sampling, sequence state machines, continuous batching and KV bookkeeping are controlled in MoonBit; the C layer is kept to an atomic ABI bridge (`ffi/moonkuda_stub.c`, 3,811 lines, about 100 `moonku_*` atomic entry points) for dynamic loading of `nvcuda.dll`, memory copies, file I/O, directory traversal, loopback sockets and on-demand GGUF tensor dequantization. The GPU path JIT-compiles PTX through `nvcuda.dll` without requiring the CUDA Toolkit; without a GPU or driver, a CPU sim backend executes the same MoonBit logic.

Weights have two paths: MKW1 snapshots cover small-model loading and per-stage numerical checks; GIDX indexes point directly into the original GGUF file and store only tensor offsets, dimensions and ggml types, dequantizing expert slices on demand instead of materializing tens-of-GB FP32 intermediates. Correctness is defined by MoonKUDA's self-consistency contract C1–C5, operator-level parity checks and real-weight evidence logs rather than layer-by-layer numerical equality with llama.cpp.

- GitHub: <https://github.com/Across2005/moonkuda> · GitLink: <https://gitlink.org.cn/Across2005/moonkuda>
- Current release: mooncakes `Across2005/moonkuda@0.1.8` · CI (windows-latest) green · MIT license

## Paper and case study

The paper serves as the project's complete case study and demonstration material: design principles, architecture, capacity ledger, L45 optimization curve, full-engine audit conclusions and stated boundaries are all presented systematically and trace back to the measurement logs under `docs/evidence/`. It is available as a preprint on Research Square (posted December 22, 2026):

> **MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU**
> Yue Zheng — DOI: [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)

- Preprint: <https://doi.org/10.21203/rs.3.rs-12206897/v1>
- Source and PDF: `docs/paper/submission/` (`main.pdf`, `main.tex`; anonymous version `main_anonymous.pdf` / `main_anonymous.tex`), see [`docs/paper/README.md`](docs/paper/README.md).
- Citation metadata: [`CITATION.cff`](CITATION.cff) (software and preprint).
- **Version note**: the repository baseline used when the paper was written and submitted is commit `247eb4ee02e7b58a4ae17551e5a77f4304398ea3` (2026-12-22, L45 P3c, `moon.mod` version 0.1.0), **earlier than the current final version 0.1.8**. The measurements and model states in the paper correspond to that writing-time version; the repository subsequently completed L46/L47 (MiniCPM5 Q3_gud-LCO, Qwen4exp QSA long context, all-model GPU service wiring), so the two differ: the preprint/submission is authoritative for the paper, and the repository is authoritative for the final code.

## Latest updates (as of 2026-12-29)

- **MoonBit engine development skill published**: `skills/moonbit-engine-dev/` (`SKILL.md` + `references/` + `scripts/host_probe.py`) adds hardware-ceiling exploration, code-optimization ceiling analysis, host-tier classification, Roofline/capacity/bandwidth/launch/disk formulas, a five-part response template for user ideas, and hard anti-laziness/anti-“no benefit” rules (any ceiling/no-benefit claim must cite host measurements, code-path counts, quantitative upper bounds or a minimal experiment).
- **L47: Qwen4exp QSA long context + all-model GPU inference online** (evidence `docs/evidence/l47-qsa-gpu-service-2026-12-27.log`):
  - `src/qwen4_forward.mbt` implements the QSA k-pool indexer: raw/pooled indexer key cache, mean → RMSNorm → sectioned RoPE, lightning-indexer head scores (`sum_h ReLU(q_h·k_pool)/sqrt(indexer_dim)`), top-2048-cell pool selection plus incomplete tail; within the 2048-cell budget (`pos <= 2050`) it is mathematically equivalent to dense causal GQA. `q4full` / `ModelRunner` removed the `pos<4` limit.
  - Dedicated GPU backends are fully wired into HTTP service and workbench through `ModelRunner`: `Qwen4Gpu` (qwen4exp), `Gemma4Gpu` (Gemma4/MedGemma), `MuseGpu`, `NanbeigeGpu`, plus hy_v3 GPU and `GpuPtx` MiniCPM5 GPU under `SigmoidMoe` (with host fallback); the DSpark dual-model speculative pair stays CLI-only.
  - Full suite **180/180 PASS**, `tools/check_l42_rules.py` **119 source files / 42,346 lines / 0 violations**; CI green; current release `Across2005/moonkuda@0.1.8`.
- **L46: MiniCPM5-15B-A2.5B on-device Q3_gud-LCO + built-in expert predictor** (evidence `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log`):
  - Pulled `OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF` from ModelScope (6.82 GB Q3_gud GGUF + predictor safetensors); added Q3_K single/dual/scaled-add PTX kernels, CPU oracle, and LCO expert-major packed layout (`stride = 1,351,680 = 3 × 450,560 B`); `q3k_test` parity maxrel = 0.
  - Wired the embedded predictor (`ffn_gate_inp_pred` / `_pred_prev`): `sigmoid(W_pred·ffn_norm[b-1](t) + W_prev·ffn_norm[b](t-1)) + exp_probs_b[b]` predicts the next layer's top-16 for cross-layer prefetch; measured top-16 overlap **85.61%**, outputs unchanged token-for-token.
  - Generalized `plane_prefetch_expert` (skip Tier1-resident slices) to MiniCPM5, hy_v3/MoE and Gemma4 prefetch paths.
  - RTX 5060 Laptop 8 GB native-debug 32-token session: LCO+predictor gen **2.07 s** (15.5 tok/s) vs Q4_K_M 3.16 s (10.1 tok/s) vs Q4+DSpark 2.47 s (13.0 tok/s); LCO expert cold-read 3.21 GB vs Q4 4.60 GB (-30.2%).
- **L45: Tier1 / prefill / attention / KV paging and multi-model GPU paths** (evidence `docs/evidence/l45-*.log`):
  - Gemma4 / MedGemma: layer-major batch prefill (chunk ≤ 512), token-major batch GEMV / 32-token register-tiled GEMM, FlashAttention prefill (online softmax + causal/SWA/GQA), device-side paged KV (16-token pages, u64 page tables, 128-page SWA ring reuse); MedGemma 64-token `gen_ms` 8.06→3.06 s, 512-token 16.17→7.44 s (native debug); paged and flat outputs match token-for-token; `kv_cap=4096` capacity 960 MiB vs 1.72 GiB flat.
  - Muse-Glimmer 1.5 30B: 52-layer dense decoder GPU path (16/52 resident + 36 streamed, alloc ≈6.36 GB); `The capital of France is` → ` Paris. The capital` matches the independent GGUF first-token argmax; chunk=32 batch prompt prefill reduces 13-token `gen_ms` 136.3→10.6 s (12.8×).
  - Full-engine audit and hardening: 118 non-test source files and 37 PTX files; fixed dequant register declarations, HTTP UTF-8/request length, MKW1/MKT1/GIDX/GGUF bounds guards, builder failure VRAM leaks and WeightPlane ring lifecycle defects.
- **Acceptance readiness and release**: `.github/workflows/ci.yml` (windows-latest: `moon check --deny-warn`, `moon build`, `check_l42_rules.py`, 43-test CPU-only subset, CPU sim end-to-end example); `examples/cpu_sim_smoke.ps1/.sh`; `CITATION.cff`, bilingual READMEs and `docs/index.html`; mooncakes published to `0.1.8`; GitHub / GitLink mirrors synced.
- **Current quality gates**: `moon check --target native --deny-warn` PASS; `moon build --target native` PASS; `moon test --target native --no-parallelize` **180/180 PASS** (2 F:-drive-only block tests SKIP as before); `tools/check_l42_rules.py` **PASS (119 source files / 42,346 lines, 0 violations)**; CI runs the 43-test CPU-only subset plus the CPU sim end-to-end example (`OVERALL: PASS` / `BLOCK OVERALL: PASS`).
- Detailed history for earlier L42/L43/L44 stages remains under `docs/evidence/` and `docs/blueprints/`.

## Tested models and architectures

Weights are not distributed in this repository; indexes and paths are under `docs/evidence/moonkuda/weights/` and in the evidence logs.

| Model / architecture | Structure and size | Quantization / format | Verified paths and results |
| --- | --- | --- | --- |
| **MiniCPM5-15B-A2.5B** (`minicpm5_moe`) | 28 layers: layer 0 dense + 27 MoE (160 experts / top-16, expert_ffn=512, 1 shared expert), GQA 32/2×128, attention gate, FullNeoX RoPE, vocab 130560 | Q4_K_M (9.12 GB GGUF, GIDX expert streaming); Q3_gud-LCO (6.82 GB + expert predictor) | Host `m5full`/`m5gen`/`m5prompt`/`m5dspark`; GPU `m5gpu`/`m5dsparkgpu` (Tier0 resident + WeightPlane expert streaming); `selfcheck` C1–C5 PASS. GPU A/B: 32-token DSpark **3.36–3.38 s** vs target-only 4.27–4.39 s (~21–24% faster); LCO+predictor 32-token **2.07 s** (15.5 tok/s) |
| **DSpark draft** (`dflash`) | 5-layer Qwen3 backbone (dim=2048, ff=8192, nh=32/nkv=2×128) + `fc[10240,2048]` + `markov_w1/w2[256,130560]` + confidence head, `block_size=7`, shares target LM head | BF16 draft GGUF 862,445,472 B (GIDX) | Greedy speculative decoding with MiniCPM5 (`m5dspark`/`m5dsparkgpu`, `batch=0/1`, `p_min` prefix truncation); 32-token `p_min=0.7`: 11 proposals / 20 accepted / 38 target forwards |
| **Qwen4-35B-A3B** (`qwen4exp`) | 40 trunk MoE layers (30 SSM + 10 full-attention QSA layers, 256 experts / top-8, HC 4 streams, PLE n-gram, RoPE sections `[11,11,10,0]`) | IQ1_S two shards, 21.27 GB total (GIDX expert streaming) | GPU `q4full` (fused GEMV + async slice prefetch + Tier0 + SSM delta + QSA k-pool indexer long context); ~0.30–0.47 s/token warm; `selfcheck` C1–C5 PASS; service/workbench via `Qwen4Gpu` |
| **Hy-MT3-30B-A3B** (`hy_v3`) | 48 MoE layers (top-8, sigmoid gating, scale=2.826, dim=2048, heads=32/4, expert_ffn=768) | Q4_K_M 19.5 GB GGUF (GIDX) | Host `hyfull` / GPU tiered-resident forward (`hy_forward_build` + `hy_generate_dev`) and `selfcheck` C1–C5 PASS; 8 GB GPU decode ~2.91 tok/s (344 ms/token, limited by `E:` NVMe streaming); service via `SigmoidMoe` |
| **gemma4 MoE** (old Gemma 4 26B-A4B QAT Q4_0) | 30 MoE layers (128 experts / top-8, expert_ffn=704, shared FFN 2112, fused gate/up); 25 SWA + 5 full layers; hd=256/512 | Q4_0/Q6_K/F32; 14.44 GB | Host `gfull`; GPU `g4gpu`/`gemma4gpu` (Tier0 + WeightPlane + background reader): 4-token greedy output matches llama.cpp CPU oracle token-for-token (`The capital of France is` → ` Paris.\n<|channel>`), debug ~270–310 ms/forward; batch prefill / FlashAttention / paged KV; service/workbench via `Gemma4Gpu` |
| **MedGemma 2 26B-A4B** | Same Gemma 4 architecture, independent weights/quant mix (Q8_0/Q4_K/Q5_0/F32); 25 SWA + 5 full layers | 16.39 GB Q4_K_M | `G4GPU MODEL: medgemma-2-26b-a4b-q4_k_m`; Tier0 2.58 GB, Tier1 3.73 GB, active experts 862 MB/token; prefix matches llama.cpp oracle; 32-token 37 forward 7.63 s (~206 ms/forward, 4.2 tok/s); service via `Gemma4Gpu` |
| **Muse-Glimmer 1.5 30B Coder393 EfficientThink** | 52-layer dense text decoder: 39 SWA (window=2048, interleaved RoPE θ=500000) + 13 full (NoPE), GQA 32/2×128, dim=6656, ffn=19968, sigmoid attention gate, centered RMSNorm | Q4_LynnStyle 17,896,096,224 B (Q4_K/Q5_K/Q6_K/Q8_0/F32, 731 tensors) | GPU `muse`/`musegpu` (layer spans + SliceReader prefetch; 8 GB: 16/52 resident, alloc ≈6.36 GB): first token matches independent GGUF reference; batch prompt prefill chunk=32 (13-token `gen_ms` 136.3→10.6 s, 12.8×); service/workbench via `MuseGpu` |
| **Nanbeige4.3-3B** | Looped Transformer 22×2 layers (dim=3072, heads=48/8, SwiGLU, untied lm_head) | F32 MKW1 snapshot 16.68 GB / Q8_0 GGUF 4.43 GB | Host `nbfull`/`full`, GPU `nbgpu` (Q8_0 looped, 22/22 or 17/22 resident + NVMe prefetch); main output `[13,13]`, tiny Q8_0 fixture `[17,31]`; ~48.75 ms/token (20.5 tok/s) fully resident; service/workbench via `NanbeigeGpu` (`GpuPtx` policy) |
| **Qwen3.8-0.8B / Qwen3.5-2B dense/SSM** | 24 layers (18 SSM + 6 full-attention) + MTP; Qwen3.5-2B real weights | F32 MKW1 snapshots (3.01 GB / 7.53 GB) | Host full layers, unified Host Runner and `full`/`bench`; device operator parity and all 284 tensors (800,881,920 B) resident with zero read-back diff; device layer loop `P1-7d GEN` matches host anchor (`P1-9b PERF` ~60 tok/s debug); service entry `HostDecoder` |

Full breakdowns, per-layer sizes and formulas are in [`docs/runtime-model-sizes.md`](docs/runtime-model-sizes.md).

### All-model GPU inference implementation and online status (2026-12-29)

The repository contains the complete GPU inference implementation for every supported model (device ops, KV/SSM state, PTX kernels and dedicated runners). Every model with a dedicated GPU runner is wired through the unified `ModelRunner` into the HTTP service and workbench, which select the matching GPU backend under the `GpuPtx` policy (one bound model at a time). The Qwen3.8-0.8B / Qwen3.5-2B device-layer GPU path is verified by engine tests `P1-x`, while its service entry uses the host `HostDecoder`; DSpark is a paired dual-model speculative path and remains CLI-only:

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
| Control layer | MoonBit package `src/`: handles, operator catalog, model layers, sampling and scheduling in MoonBit; `src/engine/` is the engine library, `src/console/` the typed HTML workbench |
| System bridge | Minimal C ABI (`ffi/moonkuda_stub.c`, 3,811 lines, ~100 atomic entries); no engine policy in C |
| Backend | Windows `nvcuda.dll` PTX JIT; CPU sim backend with the same semantics (`MOONKUDA_FORCE_SIM=1`) |
| Weight formats | MKW1 v2/v3 snapshots; GGUF direct indexes GIDX v1/v2 (manual offsets/dimensions/ggml types + v3 sidecar extensions) |
| Dequantization | F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, BF16, Q3_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ1_M; expert slices on demand |
| Device ops | 9 generic PTX ops + quantized fused GEMV kernels (device lookup) + qwen4exp SSM delta/HC kernels + Muse interleaved RoPE/attention gate; Gemma4/MedGemma batch GEMV / 32-token GEMM / FlashAttention / paged KV |
| Model coverage | MiniCPM5-15B-A2.5B (incl. Q3_gud-LCO) + DSpark, Qwen4-35B-A3B, Hy-MT3-30B-A3B, Gemma4 26B-A4B, MedGemma 2 26B-A4B, Muse-Glimmer 1.5 30B, Nanbeige4.3-3B, Qwen3.8-0.8B / Qwen3.5-2B |
| Validation | `selfcheck` C1–C5 (qwen4exp / hy_v3 / gemma4moe PASS, node-based C1–C4); 180/180 full tests (GPU tests require Windows + NVIDIA driver); `check_l42_rules.py` 119 files / 42,346 lines / 0 violations; evidence logs in `docs/evidence/` |
| License | MIT; KUDA is referenced for design ideas only, no KUDA source included |

## Design principles

1. **Control and policy live in MoonBit.** C performs atomic operations only and holds no model state, routing rules or sampling logic.
2. **Large weights never materialize as FP32 intermediates.** GIDX records metadata and dequantizes tensors by block; MoE experts are dequantized as individual expert slices rather than whole 3D tensors.
3. **New architectures are not forced into old assertions.** Undefined contract items are reported as SKIPPED instead of misjudging layouts such as gemma4's fused gate_up.
4. **Openness and licensing are judged separately.** Engine source, runtime kernels and model-weight licenses are three different questions.
5. **Layer-by-layer numerical equality is not the correctness criterion.** llama.cpp remains an operator-level oracle; implementation details such as RoPE placement or residual order are not pass/fail gates.

## Relation to KUDA

MoonKUDA references EwokOS's CUDA Driver API source-level compatibility layer `projects/kuda` (<https://github.com/MisaZhu/ewokos>, Apache-2.0): the `ku*` handle-style API, the separation of control core and CPU simulation backend, and the validation style where the same upper layer produces consistent results on GPU / CPU backends. No KUDA source is copied; this repository is an independent implementation under MIT. Upstream KUDA's M0 scope has no PTX JIT, while MoonKUDA uses `nvcuda.dll` PTX JIT directly on Windows. NVIDIA CUDA itself is not open source; third-party compatible layers and drivers are.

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
| Blocks | Pre-norm, GQA per-head attention, QK-norm, attention output projection, SwiGLU FFN, residuals; Qwen4exp QSA k-pool indexer long context |
| Runtime | Greedy / temperature / top-p sampling, EOS / max_tokens stopping, independent PRNG, sequence state machine, KV block ledger, prefix sharing and copy-on-write |
| Scheduling | Multi-request continuous batching; request arrival order does not change tokens; explicit termination and reclamation on KV exhaustion |
| Weights | MKW1 snapshot loading + FNV-1a checks; GIDX direct offset indexes; per-expert slice dequantization; GIDX `.spec.json` sidecars |
| Full layers | Qwen3.8-0.8B 24 layers (18 SSM + 6 full attention), Qwen3.5-2B real weights; Nanbeige 22×2 Looped Transformer |
| MoE | Softmax / sigmoid routing, top-k, bias and weight normalization, shared + routed expert paths; Gemma4/MedGemma 30 layers, hy_v3 48 layers, MiniCPM5 28 layers, Qwen4exp 40 trunk layers |
| Device paths | PTX JIT + CPU sim backends; Tier0 residency + WeightPlane expert streaming + prefetch; Gemma4/MedGemma batch prefill, FlashAttention, device paged KV; Muse chunk=32 prefill; MiniCPM5 Q3_K/LCO + expert predictor |
| Service | Local GGUF discovery, catalog persistence, loopback HTTP `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` (SSE/CORS/OPTIONS) |
| Workbench | `/ui` desktop workbench: disk-wide model search, availability grading, three-level connectivity probe (`meta` / `load` / `generate`); dedicated GPU runners wired via `ModelRunner` |

## Directory structure

```text
src/
  api.mbt table.mbt error.mbt                 handles, tables, error codes, C ABI wrappers
  kernels.mbt block.mbt                       base operator catalog and decoder blocks
  runtime.mbt sequence.mbt runner.mbt         sampling, sequence state machine, continuous batching
  weights.mbt lazy_weights.mbt weight_store.mbt  MKW1/GIDX weight loading and storage
  ssm.mbt stack.mbt full_forward.mbt          Gated Delta Net, full-layer stack, text forward
  moe.mbt gemma4.mbt hy_v3.mbt minicpm5.mbt dspark.mbt qwen4_forward.mbt  architecture forwards
  model_spec.mbt spec_json.mbt exec_policy.mbt model_configs.mbt  ModelSpec and execution policy
  discover.mbt catalog.mbt catalog_load.mbt workbench.mbt  discovery, catalog and workbench
  server.mbt service.mbt tokenizer.mbt tokenizer_sp.mbt   HTTP service and both tokenizers
  selfcheck.mbt selfcheck_nodes.mbt main.mbt  self-consistency contracts, node checks, CLI
  model_runner.mbt spec_capability.mbt        unified backend selection, capability reports, service generation
  engine/     engine library: GGUF/ModelSpec/arch specs, WeightPlane residency and expert
              streaming, device state, PTX kernels (base/fused/batch/FlashAttention/paged KV),
              GPU runners (hy_v3/gemma4/minicpm5+dspark/qwen4exp/muse/nanbeige)
  console/    typed HTML builder and /ui workbench page
ffi/        atomic C ABI stub and MoonBit declarations
tools/      GGUF export, quantization, tokenizer, GIDX, download and batch scripts
docs/       blueprints, research, delivery reports, paper and evidence logs
tests/      MKW1/Q8_0 test fixtures (tiny Nanbeige etc.)
examples/   minimal runnable CPU sim smoke scripts
.github/    GitHub Actions CI workflow (windows-latest)
skills/     MoonBit engine development skill: SKILL.md + references/ (incl. hardware-ceilings.md) + scripts/ (host_probe.py, build_probe.py, verify_moonbit_engine.sh)
```

## Quick start

Requires the MoonBit toolchain; the GPU path additionally requires Windows and an NVIDIA driver (`nvcuda.dll`).

```bash
# Type check / build
moon check --target native --deny-warn
moon build --target native

# CPU-only test subset (no GPU; same as CI, 43 tests)
moon test --target native --no-parallelize \
  src/spec_validation_tests.mbt src/minicpm5_test.mbt src/dequant_real_blocks_test.mbt \
  src/api.mbt src/error.mbt src/table.mbt src/runtime.mbt src/sequence.mbt \
  src/tokenizer_sp.mbt src/spec_json.mbt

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

The service selects a backend through `ModelRunner`: MKW1 HostDecoder reports `engine_scope=full-stack`, GIDX HostDecoder reports `gidx-host-decoder`, SigmoidMoe (hy_v3 host/GPU, MiniCPM5 host and `GpuPtx` MiniCPM5 GPU) reports `gidx-multi-token`, and the dedicated GPU backends `Qwen4Gpu` / `Gemma4Gpu` / `MuseGpu` / `NanbeigeGpu` report `gidx-qwen4-gpu` / `gidx-gemma4-gpu` / `gidx-muse-gpu` / `gidx-nanbeige-gpu`; unsupported backends return empty tokens with `forward-pending`/`runner-error`. The DSpark dual-model pair stays CLI-only (`m5dspark`/`m5dsparkgpu`). `/v1/chat/completions` still carries the historical fixed field `engine_scope=single-full-attention-layer`, which does not reflect the active backend.

```bash
./tools/moonkuda-ctl.sh start|stop|restart|status|models|test [model]|ui
```

The workbench (`/ui`) is implemented in MoonBit (`src/console/`) and offers disk-wide scanning, model listing and three-level connectivity tests. HTTP endpoints: `/api/workbench/models`, `/api/workbench/scan`, `/api/workbench/scan/<id>`, `/api/workbench/connect` (all with CORS and OPTIONS preflight). Generate probes go through `ModelRunner` and include dedicated GPU backends.

### Common environment switches

- `MOONKUDA_FORCE_SIM=1`: force the CPU sim backend.
- `MOONKUDA_GIDX` / `MOONKUDA_WEIGHTS` / `MOONKUDA_MODEL`: select GIDX, MKW1 snapshot and model config.
- `G4_KV_PAGED=0` / `G4_KV_CAP=<n>`: Gemma4/MedGemma flat KV fallback and logical cap override.
- `MUSE_BATCH=0` / `MUSE_RESIDENT` / `MUSE_KV_CAP`: Muse serial prefill fallback, resident layers and KV cap.
- `MOONKUDA_Q4_BATCH` / `MOONKUDA_Q4_AUX` / `MOONKUDA_Q4_PREFETCH` / `MOONKUDA_Q4_TIER0` / `MOONKUDA_Q4_DELTA_GPU`: qwen4exp execution-policy switches.

## CLI entry points

`moonkuda` below means `./_build/native/debug/build/src/src.exe` or `./moonrun.sh`.

| Subcommand | Purpose |
| --- | --- |
| `runmodel <snapshot.bin> [token_id] [steps]` | Unified Host Runner forward (ModelSpec Uniform/Hybrid/Looped) |
| `runnercheck <snapshot.bin> [token_id]` | Host Runner vs legacy path A/B comparison |
| `specdump <snapshot.bin\|model.gidx> [--json]` | Read-only ModelSpec schema v1 dump |
| `specwrite <snapshot.bin\|model.gidx> [out.spec.json]` | Write schema v1 `.spec.json` sidecar |
| `ginfo <gidx>` | Parse GIDX v1/v2 metadata and MoE extensions |
| `dvec` | Dequantized vector parity against Python reference |
| `selfcheck <gidx>` | Run self-consistency C1–C5 |
| `gfull <gidx> <token>` | Gemma4 30-layer host forward |
| `g4gpu <target.gidx\|model.gguf> <id1,id2,...> [max_new_tokens]` (alias `gemma4gpu`) | Gemma4/MedGemma GPU greedy generation (Tier0 resident + WeightPlane expert streaming; `G4_KV_PAGED`/`G4_KV_CAP`) |
| `hyv3 <gidx>` / `hyfull <gidx> <token>` | hy_v3 routing/expert FFN probe and 48-layer full forward |
| `q4full <gidx> <token>` | qwen4exp 40-trunk-layer GPU-accelerated forward (fused GEMV/prefetch/SSM delta/Tier0; QSA k-pool indexer long context) |
| `layerdump <gidx> <token>` | hy_v3 per-layer hidden/RMS diagnostic dump |
| `discover --roots <a;b> --gidx-dir <dir> --out <file>` | Scan GGUF roots, associate GIDX, write catalog |
| `serve --catalog <path> --host <addr> --port <n> --idle-unload <sec>` | Zero-preload HTTP service |
| `full <snapshot> <prompt> <tokenizer>` | MKW1 full-layer forward |
| `nbfull <snapshot.bin\|model.gidx> [token_id] [steps]` | Nanbeige host forward (MKW1 F32 or Q8_0 GIDX) |
| `nbgpu <model.gidx> [token_id] [steps] [resident_layers]` | Nanbeige Q8_0 GPU looped forward (auto or forced residency) |
| `m5full` / `m5gen` / `m5prompt` | MiniCPM5 host forward / greedy generation |
| `m5gpu <target.gidx> <id1,id2,...> [max_new_tokens]` | MiniCPM5 GPU greedy generation |
| `m5dspark <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min]` | MiniCPM5 + DSpark host speculative decoding |
| `m5dsparkgpu <target.gidx> <draft.gidx> <id1,id2,...> [max_new_tokens] [p_min] [batch]` | MiniCPM5 + DSpark GPU speculative decoding |
| `muse <model.gguf> <id1,id2,...> [max_new_tokens] [resident_layers]` (alias `musegpu`) | Muse-Glimmer 1.5 30B dense text GPU greedy generation (`MUSE_*` overrides) |
| `wbscan --roots <a;b> --depth <n> --timeout <ms> --cache <file>` | Disk-wide model discovery with cache |
| `bench <snapshot.bin\|gidx> --tokens <n> --rounds <r>` | Full-layer generation metrics |

## Self-consistency contract C1–C5

| ID | Invariant | Criterion |
| --- | --- | --- |
| C1-META | Index metadata consistency | `layers` / `dim` / `vocab` / `head_dim` / `heads` / `n_kv` > 0; under MoE `expert_used <= expert_count` |
| C1-TENSORS | Required tensors present | embedding / output_norm / output / qkv / both norms exist |
| C2-DIMS | Shapes match declarations | `emb=[dim,vocab]`; q/k inner dim = `dim`; `gate_exps=[dim,ffn_exp,E]` |
| C3-REPLAY | Dequantization replayable | Same expert slice read twice is elementwise identical, finite and non-zero |
| C4-ROUTE | Routing invariants | top-k count equals `expert_used`; indices in `[0,E)`; weights finite; distinct probes select distinct experts |
| C5-FORWARD | Forward health and discrimination | Two tokens produce bounded non-zero RMS; hidden and logits finite; top-10 has discrimination |

SKIPPED means the contract item is not defined for that architecture; it is not failed. `selfcheck` prints `SELF-CONTRACT: PASS` when all defined items pass.

## Quality status and validation

| Check | Result | Evidence |
| --- | --- | --- |
| `moon check --target native --deny-warn` | PASS (0 errors; one pre-existing main-package blackbox-test notice) | local output; CI |
| `moon build --target native` | PASS | local output; CI |
| `moon test --target native --no-parallelize` | **180/180 PASS** (2 F:-drive-only block tests SKIP as before) | local full test output; CI CPU-only subset 43/43 |
| CPU sim end-to-end example | `OVERALL: PASS` / `BLOCK OVERALL: PASS` | `examples/cpu_sim_smoke.ps1/.sh`; CI |
| `tools/check_l42_rules.py` | **PASS (119 source files / 42,346 lines, 0 violations)** | local output; CI |
| Self-consistency contract | C1–C5 PASS (qwen4exp / hy_v3 / gemma4moe, undefined items SKIPPED) | `docs/evidence/selfcheck.log` etc. |
| L47 QSA long context / GPU service wiring | `L47 Q4 QSA` 6-token test PASS; `NanbeigeGpu` tiny `[17,31]`; Gemma4 workbench ready | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| Historical stages | L42/L43/L44/L45/L46 records kept under `docs/evidence/` | evidence logs and blueprints |

Key measurements:
- 0.8B fully resident: 284 tensors 800,881,920 B raw quantized bytes uploaded with zero read-back diff; device layer `P1-7d GEN` matches host anchor; `P1-9b PERF` ~60 tok/s (native debug).
- qwen4exp: `q4full` ~0.30–0.47 s/token (about 70–110× vs host 34 s/token); QSA long-context indexer implemented.
- hy_v3: 8 GB host GPU decode ~2.91 tok/s (limited by `E:` NVMe read chain).
- Gemma4 / MedGemma: 4-token greedy output matches llama.cpp CPU oracle token-for-token; MedGemma 512-token prompt `gen_ms` 7.44 s (native debug, P3c+).
- MiniCPM5: LCO+predictor 32-token 2.07 s (15.5 tok/s); DSpark GPU 32-token 3.36–3.38 s (~21–24% faster).
- Muse-Glimmer 1.5 30B: `The capital of France is` → `[13796,26,589,7963]`; chunk=32 prefill 12.8×.
- Nanbeige Q8_0: fully resident median 48.75 ms/token (~20.5 tok/s); forced 17/22 resident + NVMe prefetch 414–453 ms/token.

## Runtime model sizes (summary)

Tracked `docs/evidence/moonkuda/weights/*.gidx` files are 28–63 KB indexes, not weights; real GGUF / MKW1 snapshots are ignored by `.gitignore`. Full breakdowns, per-layer sizes and formulas are in [`docs/runtime-model-sizes.md`](docs/runtime-model-sizes.md).

| Model | Local weight file size | Runtime working set / traffic (current implementation) |
| --- | --- | --- |
| `hy_v3` Hy-MT3-30B-A3B | 19,502,694,048 B (19.50 GB, Q4_K_M) | Tier0 ≈2.33 GB; top-8 experts ≈1.064 GB/token (active total ≈3.4 GB/token) |
| `qwen4exp` Qwen4-35B-A3B | 2 shards, 21,272,334,624 B (~21.27 GB, IQ1_S) | Tier0 1.464 GB; active experts ≈0.25 GB/token; SSM delta state 60 MiB |
| `gemma4` 26B-A4B QAT | 14,439,363,264 B (14.44 GB, Q4_0/Q6_K/F32) | Tier0 1,577,172,088 B; KV F32 450,560 B/position; active experts 802,897,920 B/token; batch prefill/FlashAttention/paged KV |
| `gemma4` MedGemma 2 26B-A4B | 16,392,451,136 B (16.39 GB, Q8_0/Q4_K/Q5_0/F32) | Tier0 2,578,676,856 B; active experts 862,371,840 B/token; Tier1 3,727,687,680 B |
| `nanbeige` Nanbeige4.3-3B | F32 MKW1 16,679,202,816 B; Q8_0 GGUF 4,430,832,320 B | Q8_0 GPU 22/22 resident alloc 3,893,874,692 B; forced 17/22 streams ~1.521 GB/token; KV 360,448 B/token |
| `minicpm5_moe` MiniCPM5-15B-A2.5B | Q4_K_M 9,115,883,936 B; Q3_gud-LCO 6,819,610,624 B; DSpark draft 862,445,472 B | Host streaming ~1.63 GB/token; GPU target Tier0 resident + WeightPlane expert streaming; LCO expert cold-read 3.21 GB / 32 tokens |
| `muse-glimmer` Muse-Glimmer 1.5 30B | 17,896,096,224 B (Q4_LynnStyle) | 8 GB plan: 16/52 resident + Q6_K LM head + scratch alloc ≈6.38 GB; layer span 329,366,528 B; 36 streamed layers |
| MKW1 F32 snapshots | `qwen08b-full.bin` 3.01 GB; `qwen2b-full.bin` 7.53 GB | F32 payload reads; 0.8B device-resident 800,881,920 B |

## Boundaries and known limits

- **Performance optimization boundary**: qwen4exp / hy-mt3 do not yet include batch prefill, FlashAttention or device-sided PagedAttention; other models still lack tensor-core/WMMA, CUDA Graph and concurrent batching; Gemma4/MedGemma and Muse have batch prefill (Muse chunk=32), and Gemma4/MedGemma have FlashAttention and paged KV.
- **qwen4exp**: QSA k-pool indexer long context is implemented (dense-equivalent within the 2048-cell budget, top-2048-cell pool selection + tail beyond); long-context performance tuning is not included.
- **Qwen3.8-0.8B / Qwen3.5-2B**: device-layer GPU path verified by engine tests `P1-x`; the service entry remains host `HostDecoder`.
- **Service boundary**: the HTTP service binds one ready model at a time; the DSpark dual-model speculative pair (`m5dspark`/`m5dsparkgpu`) stays CLI-only and is not in the single-model service catalog. `/v1/chat/completions` keeps the historical fixed `engine_scope=single-full-attention-layer` field.
- **Hardware / weight dependency**: GPU tests require Windows + NVIDIA driver (`nvcuda.dll`); the full 180-test suite and real-model smoke require local GGUF/MKW1 weights (not tracked; GIDX stores local absolute paths); without weights, run the 43-test CPU-only subset and CPU sim end-to-end example.
- **Model-variant limits**: Gemma4 family requires `embedding_length_per_layer_input=0` and `attention.shared_kv_layers=0`; the Nanbeige GPU runner supports Q8_0 matrices + F32 norm, F32 KV, no F16 KV / batch prefill, Q4_K export pending; MiniCPM5/DSpark is greedy-verification only (no probabilistic rejection sampling/confidence scheduler); Muse does not include the mmproj vision tower or DFlash-2 draft.
- **Tokens and text**: generated tokens come from real weights; both tokenizers concatenate raw token bytes before UTF-8 decoding (cross-token UTF-8 boundaries handled); text fluency/perplexity is not part of the contract.
- **Build notice**: `moon check` prints a notice that the main package uses blackbox tests (MoonBit will change this in a future release); it does not affect current builds and tests.

## Documentation index

| Topic | Location |
| --- | --- |
| Design overview | `docs/L3-moonkuda-design.md`, `docs/2026-12-06-moonkuda-delivery.md` |
| Full engine blueprint | `docs/L4-full-engine-blueprint.md` |
| Quantized weight loading | `docs/L5-quantized-weight-loading.md` |
| Self-consistency contract | `docs/blueprints/self-consistency-contract.md` |
| Tree-compatible engine (L42) | `docs/blueprints/L42-tree-engine-design.md`, `docs/blueprints/L42-adding-an-architecture.md` |
| Runtime closure (L43) | `docs/blueprints/L43-runtime-closure.md` |
| Tier1/prefill/FlashAttention/paged KV (L45) | `docs/blueprints/L45-tier1-prefill-optimization.md`, `docs/evidence/l45-*.log` |
| MiniCPM5 Q3_gud-LCO + expert predictor (L46) | `docs/evidence/l46-minicpm5-q3gud-lco-2026-12-27.log` |
| Qwen4exp QSA long context + GPU service/workbench (L47) | `docs/evidence/l47-qsa-gpu-service-2026-12-27.log` |
| Model size ledger | `docs/runtime-model-sizes.md` |
| Paper and case study (preprint, PDF, sources) | DOI [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1), `docs/paper/README.md`, `docs/paper/submission/main.pdf` |
| Paper preparation material | `docs/paper/MoonKUDA-paper-preparation.md` |
| Citation metadata (software and preprint) | `CITATION.cff` |
| Chinese repository overview | `README.md` |
| MoonBit engine development skill (hardware/optimization ceilings, host probe, anti-laziness rules) | `skills/moonbit-engine-dev/SKILL.md`, `references/hardware-ceilings.md`, `scripts/host_probe.py` |
| Multilingual docs page (translate.js) | `docs/index.html`, `tools/build_i18n_docs.py` |
| Evidence logs | `docs/evidence/` |
| ModelScope / DSpark / Nanbeige research | `docs/evidence/modelscope-candidates-2026-12-18.md`, `docs/evidence/minicpm5-dspark-research-2026-12-19.md`, `docs/evidence/nanbeige-research-2026-12-18.md` |

## CI, runnable example and publishing

- **CI**: `.github/workflows/ci.yml` on `windows-latest` installs MoonBit and runs `moon check --target native --deny-warn`, `moon build --target native`, `python tools/check_l42_rules.py`, the 43-test CPU-only subset, and the CPU sim end-to-end example (asserting `OVERALL: PASS` / `BLOCK OVERALL: PASS`).
- **Minimal runnable example**: `examples/cpu_sim_smoke.ps1` and `examples/cpu_sim_smoke.sh` build and run the CPU scalar-twin harness with `MOONKUDA_FORCE_SIM=1`; no GPU or model weights required.
- **Mooncakes**: module `Across2005/moonkuda`, latest published version **0.1.8** (`moon.mod` carries `description`, `readme`, `repository`, `license = "MIT"`); validate with `moon publish --dry-run`.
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
