# MoonKUDA — Journal of Supercomputing submission draft

Preprint (Research Square, posted 2026-12-22): **MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU** — DOI [10.21203/rs.3.rs-12206897/v1](https://doi.org/10.21203/rs.3.rs-12206897/v1).

Primary files:

- `main.tex` — named manuscript source (Springer `sn-jnl`, `sn-basic` numeric style)
- `main_anonymous.tex` / `main_anonymous.pdf` — anonymous review version (24 pages)
- `references.bib` — 13 verified records
- `figures/fig1_architecture_3d.png` … `figures/fig6_prefill.png` — final 600 dpi figures
- `main.pdf` — compiled manuscript (24 pages, A4)
- `cover_letter.tex` / `cover_letter.pdf` — one-page cover letter
- `claim_map.md` — manuscript number → Gate A evidence ID
- `check_report.md` — build, citation, figure, and unresolved-item report
- `language_check.md` — spelling, grammar, readability, and defensive-writing check
- `stage1_evidence_ledger.md` — Gate A ledger (70+ rows)
- `literature_pool.md` — verified records and positioning table
- `visual_plan.md` — figure plan and palette

Build sequence used locally:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error cover_letter.tex
```

Local build notes: `latexmk` is unavailable because Perl is missing; a single-column `cuted.sty` shim is present because local MiKTeX lacks the package; `sn-basic.bst` is used as recommended by the journal. `sn-basic` numbers references alphabetically, so citations are numeric but the first cited work is not [1]. See `citation_check.md` and `check_report.md`.

The repository URLs, competing-interest, funding, and acknowledgement statements are filled in the named version; the anonymous version withholds the repository URL and acknowledgements. Before submission, confirm the author metadata and the journal's submission declarations. For anonymous review, upload `main_anonymous.tex` / `main_anonymous.pdf` and the figure files, not the named PDF or cover letter.
