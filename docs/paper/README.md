# MoonKUDA paper

**MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU**

- Author: Yue Zheng
- Preprint: Research Square, posted December 22, 2026
- DOI: [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1)
- Preprint link: <https://doi.org/10.21203/rs.3.rs-12206897/v1>

## Manuscript files

The submission package lives in [`submission/`](submission/):

| File | Description |
| --- | --- |
| `main.pdf` / `main.tex` | Named manuscript, 24 pages, A4 (Springer `sn-jnl`, `sn-basic`) |
| `main_anonymous.pdf` / `main_anonymous.tex` | Anonymous review version, 24 pages, A4 |
| `references.bib` | BibTeX references (13 verified records) |
| `cover_letter.pdf` / `cover_letter.tex` | One-page cover letter |
| `figures/fig1_architecture_3d.png` … `figures/fig6_prefill.png` | Final 600 dpi figures |
| `figures/source/` | Figure source scripts and HTML |
| `claim_map.md`, `check_report.md`, `citation_check.md`, `language_check.md` | Claim-to-evidence map and check reports |
| `stage1_evidence_ledger.md`, `literature_pool.md`, `visual_plan.md` | Gate A evidence ledger, literature pool and figure plan |
| `README_submission.md`, `README_anonymous.md` | Submission and anonymous-package notes |
| `sn-jnl.cls`, `sn-basic.bst`, `sn-mathphys-num.bst`, `cuted.sty` | Local LaTeX build support |

## Build

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

`make_anonymous.py` regenerates the anonymous version from the named source.
See [`submission/README_submission.md`](submission/README_submission.md) and
[`submission/check_report.md`](submission/check_report.md) for details.

The earlier preparation notes and measurement ledger remain in
[`MoonKUDA-paper-preparation.md`](MoonKUDA-paper-preparation.md).
