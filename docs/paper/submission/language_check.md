# Language, style, and defensive-writing check

Date: 2026-12-22. Scope: main.tex and the regenerated anonymous manuscript. No numerical claim, table value, figure data, or reference record was changed.

## 1. Spelling

Command: python language_check.py

The scan flagged 250 distinct tokens. All are technical terms, model names, tool names, LaTeX package names, URLs, author names, or notation, including MoonBit, MoonKUDA, PTX, nvcuda, nvcc, GGUF, GIDX, FlashAttention, Gemma4, MedGemma, Nanbeige, MiniCPM5, DSpark, Hy-MT3, Qwen4, Qwen3.8, and package names such as booktabs and microtype. No genuine misspelling remained. The earlier awkward form "double-faced" was replaced with "has two forms".

## 2. Grammar and mechanical consistency

Regex checks found no real repeated word. The only repeated-word hit was an artifact of removing citation commands from "Ollama \cite{ollama}". The a/an candidates were acronyms or correct usage: an RTX, an LLM, a unified, a one-line, a useful. No mismatched brace or unclosed environment survived compilation. The final pdflatex log has 0 undefined citations, 0 undefined references, and 0 overfull boxes.

## 3. Defensive no-comparison passages removed

The manuscript keeps llama.cpp/GGUF as format and oracle precedents, but no longer explains why llama.cpp or Ollama were not used as throughput baselines. Removed or rewritten passages include:

- "not a head-to-head throughput comparison" and the associated because-clause.
- "structurally not a speed ranking", "no throughput claim", "not measured throughput".
- "the evaluation does not show that MoonKUDA is faster than llama.cpp, Ollama, or vLLM".
- the entire "fifth threat" paragraph on the absence of a head-to-head comparison.
- "not designed to settle that ranking".
- the final "head-to-head comparison" future-work item.
- Table 1's "no throughput claim" and caption's "not measured throughput".
- Fig. 5 caption's "does not claim that NVMe bandwidth alone...".
- "the article does not claim that MoonKUDA replaces paged attention".
- "not a general throughput ranking".

Remaining mentions of llama.cpp are technical uses: GGUF/GGML block geometry, llama.cpp outputs as an oracle, and the Related Work reference.

## 4. Readability and anti-slop edits

- Replaced "rich set of memory mechanisms" with "a set of memory mechanisms".
- Replaced "not a prototype" with "a complete engine".
- Replaced "The numbers describe a boundary, not a purity claim" with "The numbers show where the boundary lies".
- Rewrote the negative ABI paragraph positively: model-aware policy remains in MoonBit; expert selection, eviction, routing, sampling, KV accounting, and execution-path selection are decided there.
- Replaced "The reader is part of the tier rather than an afterthought" with "The reader is part of the tier".
- Replaced "The split is pragmatic" with "The split is practical".
- Replaced "This is a narrower and more reproducible claim than portability" with a direct statement about reproducibility on this device.
- Changed "The bandwidth anchor is double-faced" to "The bandwidth anchor has two forms".
- Replaced "The test count is evidence ... not proof" with a positive statement that operator and token checks carry the semantic-equivalence argument.
- Replaced "The reader should treat ... not as a universal fit formula" with "The capacity table is a ledger for the tested configurations".
- Replaced "These limits leave a clear next step rather than a verdict" with "These limits define the next experiments".
- Added one factual paragraph on typed error handling and unsupported feature nodes in §3.2 to preserve technical depth after removing defensive passages.

## 5. Final metrics

- Abstract: 150 words.
- Keywords: 6.
- Body: approximately 8,406 words.
- Main PDF: 24 pages.
- Anonymous PDF: 24 pages; PDF Author empty; identity search returns no matches.
- Citations: 13, numeric, journal-recommended sn-basic style.
- Figures 1–6 and Tables 1–5 remain in order.
- Defensive-phrase search for head-to-head, throughput ranking, speed ranking, no throughput claim, does not report, does not show, not designed to settle returns no matches in main.tex.

## 6. Verification limits

No dedicated grammar checker such as LanguageTool is installed. Grammar and readability were checked through the spellchecker library, targeted regex scans, manual reading, and the pdflatex/pdftotext passes. A native-speaker copy-edit before submission would still be a reasonable final step.
