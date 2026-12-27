# Citation and reference style check

Checked against the journal's published Instructions for Authors (Springer, *The Journal of Supercomputing*, accessed 22 December 2026) and the Springer Nature LaTeX author guidelines.

## 1. Journal requirements

From the journal's Submission guidelines:

- In-text citations are identified by numbers in square brackets; examples given are [3], [5], and [1-3, 7].
- The reference list contains only works cited in the text; entries are numbered consecutively.
- Each entry should include the DOI as a full link where available.
- A LaTeX manuscript can use `sn-basic.bst` from the Springer Nature Article Template.
- The journal asks for the journal's numerical citations, not author-year citations.

## 2. Current manuscript

- Document class: `\documentclass[pdflatex,sn-basic,Numbered]{sn-jnl}`.
- Bibliography style: `sn-basic.bst` (journal-recommended style).
- Citation commands: `\cite{...}` only; no `\citep`, `\citet`, `\citeauthor`, or author-year forms.
- In-text citations are numeric and appear in square brackets; the compiled PDF was checked to contain the expected bracket labels.
- The reference list contains 13 entries, numbered 1–13 consecutively. All 13 cited keys appear in the list, and all listed entries are cited at least once.
- Every entry has a DOI or an official software/documentation URL. The complete set is:
  1. Alizadeh et al. (2024), ACL, DOI 10.18653/v1/2024.acl-long.678
  2. Aminabadi et al. (2022), SC22, DOI 10.1109/SC41404.2022.00051
  3. ggml-org, GGUF specification, official URL
  4. ggml-org, llama.cpp, official repository URL
  5. Henriksen et al. (2017), PLDI, DOI 10.1145/3062341.3062354
  6. Kwon et al. (2023), SOSP, DOI 10.1145/3600006.3613165
  7. NVIDIA, Parallel Thread Execution ISA, official documentation URL
  8. Ollama, official repository URL
  9. Sheng et al. (2023), ICML/PMLR, official PMLR URL
  10. Song et al. (2024), SOSP, DOI 10.1145/3694715.3695964
  11. Sparrenberg et al. (2025), DSAA, DOI 10.1109/DSAA65442.2025.11247985
  12. Tillet et al. (2019), MAPS, DOI 10.1145/3315508.3329973
  13. Xue et al. (2024), arXiv, DOI 10.48550/arXiv.2401.14361

## 3. Numbering order

`sn-basic` sorts entries alphabetically by author and then assigns the numeric labels. Thus the first citation in the Introduction, vLLM/PagedAttention, is [6], because Kwon et al. is the sixth entry alphabetically. This still satisfies the journal's stated requirements: square-bracket numeric citations, a consecutively numbered list, and DOI/URL links. It does not satisfy a stricter "first citation = [1]" convention.

The earlier draft used `sn-mathphys-num` to force first-appearance numbering. After checking the journal's recommendation, the source now uses `sn-basic`. If the submission system or a copy-editor requires first-appearance numbering, use `sn-mathphys-num` (or reorder the `.bbl`) and regenerate the references; `sn-basic` will otherwise restore alphabetical numbering.

## 4. Anonymous version

- Source: `main_anonymous.tex`; compiled: `main_anonymous.pdf` (24 pages).
- Author, affiliation, email, and ORCID are removed.
- PDF metadata Author is empty; Title and Keywords remain.
- The Author Contributions paragraph is replaced with "Omitted for anonymous review."
- A text search of the anonymous PDF for the author name, institution, email, and ORCID returned no matches.
- The cover letter is not part of the anonymous version; it remains a separate editor-facing document in the named submission package.

## 5. Verdict

The manuscript's in-text citation format, consecutive numbering, and reference links satisfy the journal's stated citation rules. The reference-list style is now the journal-recommended `sn-basic.bst`. The only convention to confirm is the alphabetical numbering produced by that style; it is not a rule violation, but it is different from first-appearance numbering.
