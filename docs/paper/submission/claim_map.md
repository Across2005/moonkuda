# Claim map — manuscript numbers to evidence IDs

This map links the numerical claims used in `main.tex` and its tables to the Gate A ledger. The manuscript does not introduce a performance number outside this map. Section labels refer to `main.tex`.

| Manuscript location | Claim or number | Evidence ID |
|---|---|---|
| Abstract; §3.1; §5.2; Table 2 | 3,811-line C ABI stub; 99 atomic entry points; 7.8% of MoonBit+C | E-CODE-C; E-ABI; E-RATIO |
| Abstract; §3.1; Table 2 | 45,229 MoonBit lines across 144 files | E-CODE-MB |
| Abstract; §5; Tables 2, 3 | 9.12–21.27 GB model range | E-RANGE |
| Abstract; §5.2; Fig. 5 | Nanbeige 48.75 ms/token; 20.5 tok/s; about 148 GB/s effective | E-NAN48; E-BW |
| Abstract; §5.3; Table 4; Fig. 6 | MedGemma 64-token 8,063 → 3,063 ms; 512-token 16,172 → 7,437 ms | E-P64; E-P512 |
| Abstract; §5.3; Table 5 | Token-level oracle agreement with one near-tie exception | E-COR-TOK |
| §2.2; §3.1; Table 2 | 176/176 tests; three F:-drive skips counted as passing | E-176 |
| §2.2; §3.1; Table 2 | 29 PTX sources; 65 constants/generators; 68 entries; about 72 expanded | E-PTX |
| §3.1; Table 2 | 113 files / 38,566 lines lint; 0 violations; 0 errors | E-RULES |
| §3.1; Table 2 | 140 logs / 11,021 lines; 36 blueprints; 141 commits / 13 days | E-LOGS; E-COMMITS |
| §3.1; Table 2 | 6,244 test lines; 38,665 non-test MoonBit lines | E-176; E-CODE-MB |
| §3.1; §5.1; Fig. 1; Fig. 2 | 8,518,369,280 B total VRAM; 4.4–4.6 GB free; 15.7 GB RAM | E-GPU; E-RAM |
| §3.1; §5.2; Fig. 5 | D2D 147.4 and 137.9 GB/s; 145–149 GB/s summary | E-D2D |
| §3.1; §5.2; Fig. 5 | NVMe 2.4–3.0 GB/s (8–16 threads); 0.7 GB/s single; about 5 GB/s warm; H2D 26.4 GB/s | E-NVME; E-H2D |
| §3.3; Table 3; Fig. 4 | Gemma4 14.44 GB file; 1.577 GB Tier0; 4.713 GB Tier1; 802,897,920 B active | E-GEMMA |
| §3.3; Table 3; Fig. 4 | MedGemma 16.39 GB file; 2.579 GB Tier0; 3.728 GB Tier1; 862,371,840 B active; 3.398 GB at kv_cap 521 | E-MED; E-MEDKV |
| §3.3; Table 3; Fig. 4 | MiniCPM5 9.12 GB + 0.86 GB; 1.55 GB static; 4.88 GB budget/fill; 1.635 GB/token | E-MINI; E-MINIT1 |
| §3.3; Table 3 | Hy-MT3 19.50 GB; 2.33 GB Tier0; 3.4 GB/token | E-HY |
| §3.3; Table 3; Fig. 4 | Qwen4 21.27 GB; 1.464 GB Tier0; 0.25 GB/token; 60 MiB SSM | E-QWEN4 |
| §3.3; Table 3 | Nanbeige 4.43 GB; 3.894 GB resident; 1.521 GB/token at 17/22; 7.23 GB/token at 22/22 | E-NAN |
| §3.3; Table 3 | Qwen3.8 3.01 GB snapshot; 800,881,920 B resident; 284 tensors | E-QWEN38 |
| §3.3 | Tier1 budget min(free−768 MiB, 5.6 GB); observed 3.4–4.71 GB | E-BUDGET |
| §3.3; Table 3 | Tier2 default 300,000,000 B; reader slots and staging | E-TIER2; E-PIN |
| §3.3 | KV 450,560 B/position; 28,835,840 B at cap 64; 234,741,760 B at cap 521; 1,845,493,760 B at 4,096 positions | E-KV |
| §3.3 | Prefill scratch 15.77 MiB at 64 tokens; 119.57 MiB at 512 | E-SCRATCH |
| §4.2; §5.3 | 64-token 5.94 GB misses / about 1.94 GB/s; 512-token P3a 6.81 GB / about 0.42 GB/s | E-MISS64; E-MISS512 |
| §4.2; §5.3; Table 4; Fig. 6 | P2 8,063; P3a 3,844; P3b 3,344; P3c 3,063 ms at 64 tokens | E-P64 |
| §4.2; §5.3; Table 4; Fig. 6 | P3a 16,172; P3b 12,453; P3c 7,437 ms at 512 tokens | E-P512 |
| §4.2; §5.3; Table 4; Fig. 6 | 13.4 s / 105 s projected; 4.4× / 14.1× against projection | E-EXTRA; E-SPEEDEXT |
| §5.3; Table 4; Fig. 6 | Measured factors 2.10×, 1.15×, 2.63×, 1.30×, 1.67×, 2.17× | E-SPEED |
| §4.2; §5.2; §5.3 | 80.3% hit rate vs 82.0% ceiling; LFU 77% and 752 replay; 32-token regression 12,406→13,562 ms | E-DECODE; E-LFU |
| §5.2; Table 3 | Gemma4 64-token 4.625 s; 4-token 1.39–2.38 s; 6.10 GB misses | E-GEMMA4; E-GEMMA4B |
| §5.3; Table 3 | MiniCPM5+DSpark 3.359–3.375 s vs 4.266–4.391 s; 21–24%; 1,484 vs 1,813 ms; 1,438 vs 2,046 ms | E-MINI25 |
| §5.3; Table 3 | Qwen4 34.2 s→0.30–0.47 s/token; 70–110×; syncs 1,465→585 | E-Q4SPEED |
| §5.3; Table 3 | Hy-MT3 344 ms/token; 2.91 tok/s | E-HYSPEED |
| §5.3 | Hy-MT3 280 tok/s upper bound at 0.96 TB/s (projected) | E-STRONG |
| §5.3; Table 5 | Q5_0 real-block 0/0; Qwen3.8 800,881,920 B read-back 0; token lists; C1–C5 SKIPPED | E-COR-Q5; E-COR-BYTE; E-COR-TOK; E-COR-CONTRACT |
| §5.3; Table 5 | DSpark proposals 11, accepted 20, forwards 38 | E-COR-DSPARK |
| §5.1 | Run-to-run variation 10–30% | E-JITTER |
| §6.3; future work | KV paging, >1,024 SWA, QSA pos≥4, PLE/shared KV, HTTP wiring, release baseline, strong GPU, P5 | U01–U08 |

## Explicitly not used as measured results

- 13.4 s and 105 s P0 serial baselines: projected.
- 4.4× and 14.1× ratios: relative to projected baseline; not used as results.
- 280 tok/s: estimated upper bound.
- 148 GB/s: derived from 7.23 GB / 48.75 ms; not a direct D2D measurement.
- 4.4–4.6 GB free VRAM: starting state, not a guaranteed budget.
