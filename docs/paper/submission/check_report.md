# Check report — MoonKUDA manuscript draft

Date: 2026-12-22. Scope: Gate B draft after Gate A confirmation. The source material remained the sole numerical source; no model run, benchmark, or new measurement was performed.

## 1. Programmatic checks

Command: `python check_manuscript.py`

```text
ABSTRACT_WORDS 150
KEYWORDS 6
BODY_WORDS_APPROX 8406
CITE_FIRST_APPEARANCE 13
BBL_ORDER 13
CITATION_SET_OK True
NUMBERING_NOTE sn-basic default: alphabetical reference order; citations remain numeric
FIG_FIRST_REFERENCE_ORDER ['fig:arch3d', 'fig:abi', 'fig:tiers', 'fig:capacity', 'fig:bandwidth', 'fig:prefill']
FIG_ORDER_OK True
TAB_FIRST_REFERENCE_ORDER ['tab:related', 'tab:scale', 'tab:models', 'tab:prefill', 'tab:correctness']
TAB_ORDER_OK True
UNDEFINED_WARNINGS 0
OVERFULL_BOXES 0
SOURCE_SHA256 CFC870423B4D7A2B7F732728CE7C2BAD216A44EFF748E0D5750920A95A4FBA49
SOURCE_HASH_OK True
BANNED measured 14 0
BANNED achieved 14 0
BANNED measured 4.4 0
BANNED state-of-the-art 0
BANNED zero-copy 0
BANNED zero-overhead 0
HAS_DATA_AVAILABILITY True
HAS_LIMITATIONS True
HAS_PROJECTED 10
HAS_176 True
HAS_SKIP_NOTE True
```

Image metadata (all six final figures carry 600 dpi metadata):

| Figure | Pixels | dpi |
|---|---:|---:|
| fig1_architecture_3d.png | 4200 × 3150 | 600 |
| fig2_control_plane.png | 4000 × 2640 | 600 |
| fig3_storage_tiers.png | 4000 × 2600 | 600 |
| fig4_capacity.png | 4000 × 2380 | 600 |
| fig5_bandwidth.png | 4000 × 2360 | 600 |
| fig6_prefill.png | 4000 × 2400 | 600 |

PDFs: `main.pdf` is 24 pages, A4; `main_anonymous.pdf` is 24 pages, A4; `cover_letter.pdf` is 1 page, A4. `main.tex` was compiled with pdflatex + BibTeX + two further pdflatex passes. `latexmk` was unavailable because the local MiKTeX installation has no Perl; the manual sequence produced 0 undefined citations, 0 undefined references, and 0 overfull boxes.

## 2. Evidence consistency

- `claim_map.md` maps the manuscript numbers to the Gate A ledger. No performance number was added outside the ledger.
- 13.4 s / 105 s are marked projected in the text and table. The 4.4× and 14.1× ratios are explicitly excluded as measured results. The 280 tok/s value is an estimated upper bound. 148 GB/s is described as derived from 7.23 GB / 48.75 ms.
- The D2D conflict is visible in text and Fig. 5: 147.4 GB/s at 128 MiB and 137.9 GB/s at 512 MiB, alongside the 145–149 GB/s summary interval.
- 176/176 is accompanied by the three conditional F:-drive skips counted as passing.
- Build type is native debug in the main tables; no debug/release comparison is made.
- Data Availability and Threats to Validity are present.
- The source file SHA256 is unchanged from Gate A.

## 3. Visual inspection

- Fig. 1 is a conceptual exploded view generated from build123d geometry; its caption says conceptual and not to scale.
- Fig. 2–6 were rendered from the diagram-design-style SVG sources with a 4× headless capture. The 2D architecture, tier-flow, capacity, bandwidth, and prefill figures were checked in the compiled PDF.
- Table 1 is dense but fits on one page; Tables 2–5 were checked for placement and caption order. All table captions are above the tables, and all floats appear before the References.
- The 3D model came from the text-to-cad modeling stack (build123d). The `cq-viewer` Mini App is open/running, but its local `cadgen` snapshot path rejects OCP 8.0.1.1 on removed symbols (`TDF_LabelSequence`, `TopoDS.Face_s`); the delivered 3D image is rendered from the same STEP/GLB geometry with a deterministic orthographic renderer. This affects the renderer, not the geometry or the evidence.

## 4. Build caveats

- The official `sn-jnl` class loads `cuted.sty`; local MiKTeX does not have it. A single-column no-op `cuted.sty` shim was added so the official class can compile locally. The manuscript is single-column and does not use the `strip` environment. A full TeX installation with the real package is preferable for submission.
- The single-column `sn-jnl` title path issues two page breaks, which left a blank first page in an earlier build; the title call is wrapped to suppress the duplicate break. The class `\keywords` macro also left a stray clipped keyword line in this local build, so the six keywords are set manually immediately after the title block. Title, abstract, and keywords now appear on page 1.
- The manuscript now uses `sn-basic.bst` with the `Numbered` option, matching the journal page's recommended style. Citations are numeric square-bracket references and the list is [1]–[13]; `sn-basic` numbers entries alphabetically, so the first cited work is not [1]. `citation_check.md` records the check; if first-appearance numbering is required, use `sn-mathphys-num` or reorder the generated `.bbl`.
- `latexmk` is unavailable locally because Perl is missing; the manual pdflatex/BibTeX sequence is recorded above.

## 5. Author confirmations needed before submission

Declarations are filled in the named version: Data Availability gives the GitHub and GitLink repository URLs; Competing Interests states no competing interests; Funding states no external funding; Acknowledgements thanks the MoonBit toolchain developers and the GGML/GGUF maintainers. The anonymous version withholds the repository URL and the acknowledgements. The defensive no-comparison statements and the fifth threat paragraph were removed; see language_check.md. Remaining confirmations:

- Whether the author wants the current author metadata (Yue Zheng, South China Normal University, across2005@163.com, ORCID 0009-0001-6730-0935) as final.
- The journal's originality/exclusive-submission declaration, to be confirmed in the submission system.

## 6. What remains unverified by execution

- No new benchmark or independent replication was run; the article relies on the 140 dated logs described in the source material. The logs themselves were not re-audited in this turn because the uploaded preparation document was the sole permitted numerical source.
- No cross-engine throughput experiment was run; the evaluation reports within-engine capacity and stage results.
- No full release-build baseline, second GPU, >1,024-token SWA test, KV-paging implementation, QSA long-context test, or Gemma4 PLE/shared-KV path is included.
- The 176/176 test count is reported as given; the three conditional F:-drive skips are disclosed.
