from pathlib import Path
import re
base=Path(r"E:\A3.8\release\moonkuda\docs\paper\submission")
t=(base/"main.tex").read_text(encoding="utf-8")
t=re.sub(r"\\author\*\[1\][^\n]*\n\n", "", t)
t=re.sub(r"\\affil\*\[1\][^\n]*\n\n", "", t)
t=t.replace("\\usepackage{microtype}\n", "\\usepackage{microtype}\n\\hypersetup{pdfauthor={},pdftitle={MoonKUDA: A MoonBit-Hosted LLM Inference Engine with Driver-Only PTX JIT and Tiered Expert Storage on an 8 GB Consumer GPU},pdfkeywords={LLM inference, consumer GPU, memory hierarchy, PTX JIT, MoonBit, mixture-of-experts}}\n")
t=re.sub(r"\\paragraph\{Author Contributions\.\} [^\n]*\n", lambda m: "\\paragraph{Author Contributions.} Omitted for anonymous review.\n", t)
t=re.sub(r"\\paragraph\{Data Availability\.\} The project repository is publicly available at .*? It contains", lambda m: "\\paragraph{Data Availability.} The artifact repository is withheld during anonymous review and will be linked in the final version. It contains", t, flags=re.S)
t=re.sub(r"\\paragraph\{Acknowledgements\.\} [^\n]*\n", lambda m: "\\paragraph{Acknowledgements.} Omitted for anonymous review.\n", t)
(base/"main_anonymous.tex").write_text(t, encoding="utf-8")
print("author_left", "Yue Zheng" in t, "orcid_left", "0009-0001" in t, "email_left", "across2005" in t, "repo_left", "Across2005" in t or "github.com/Across2005" in t)
