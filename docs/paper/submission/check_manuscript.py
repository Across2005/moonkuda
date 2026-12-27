from pathlib import Path
import re, hashlib, subprocess, sys, json
from PIL import Image

BASE = Path(r"E:\A3.8\release\moonkuda\docs\paper\submission")
SRC = Path(r"E:\A3.8\release\moonkuda\docs\paper\MooKUDA-paper-preparation.md")
SRC = Path(r"E:\A3.8\release\moonkuda\docs\paper\MoonKUDA-paper-preparation.md")
tex = (BASE / "main.tex").read_text(encoding="utf-8")
bbl = (BASE / "main.bbl").read_text(encoding="utf-8")
log = (BASE / "main.log").read_text(encoding="utf-8", errors="ignore")

def clean(text):
    text = re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = text.replace("~", " ").replace("\\", " ")
    text = re.sub(r"[{}$&]", " ", text)
    return text

m = re.search(r"\\abstract\{(.*?)\}\s*\n\s*\\makeatletter", tex, re.S)
abstract = clean(m.group(1)) if m else ""
aw = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*(?:[.,%/][0-9A-Za-z]+)*", abstract)
print("ABSTRACT_WORDS", len(aw))
km = re.search(r"\\textbf\{Keywords:\}\s*(.*?)\\par", tex, re.S)
print("KEYWORDS", len(km.group(1).split(",")) if km else 0)

# approximate body words: drop floats/tables, comments, commands
body = re.sub(r"(?m)^%.*$", " ", tex)
body = re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", " ", body, flags=re.S)
body = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", body, flags=re.S)
body = clean(body)
bw = re.findall(r"[A-Za-z][A-Za-z\-']*", body)
print("BODY_WORDS_APPROX", len(bw))

# citations in first-appearance order
cite_keys = []
for g in re.findall(r"\\cite\{([^}]*)\}", tex):
    for k in [x.strip() for x in g.split(",") if x.strip()]:
        if k not in cite_keys:
            cite_keys.append(k)
bibitems = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}", bbl)
print("CITE_FIRST_APPEARANCE", len(cite_keys), cite_keys)
print("BBL_ORDER", len(bibitems), bibitems)
print("CITATION_SET_OK", set(cite_keys) == set(bibitems))
print("NUMBERING_NOTE", "sn-basic default: alphabetical reference order; citations remain numeric")

# figure and table reference order
for kind, labels in [("FIG", ["fig:arch3d","fig:abi","fig:tiers","fig:capacity","fig:bandwidth","fig:prefill"]),
                     ("TAB", ["tab:related","tab:scale","tab:models","tab:prefill","tab:correctness"])]:
    refs = re.findall(r"\\ref\{(" + "|".join(map(re.escape, labels)) + r")\}", tex)
    seen=[]
    for r in refs:
        if r not in seen: seen.append(r)
    print(kind + "_FIRST_REFERENCE_ORDER", seen)
    print(kind + "_ORDER_OK", seen == labels)

# warnings
undef = [l.strip() for l in log.splitlines() if "undefined" in l.lower() and "infwarerr" not in l.lower() and "Package:" not in l]
print("UNDEFINED_WARNINGS", len(undef))
for l in undef[:8]: print("  ", l)
overfull = [l.strip() for l in log.splitlines() if "Overfull" in l]
print("OVERFULL_BOXES", len(overfull))
for l in overfull[:8]: print("  ", l)

# image metadata
imgs=[]
for p in sorted((BASE/"figures").glob("fig*.png")):
    im=Image.open(p)
    imgs.append((p.name, im.size, tuple(round(x,1) for x in im.info.get("dpi",(0,0)))))
print("IMAGES", imgs)

# source hash
h=hashlib.sha256(SRC.read_bytes()).hexdigest().upper()
print("SOURCE_SHA256", h)
print("SOURCE_HASH_OK", h == "CFC870423B4D7A2B7F732728CE7C2BAD216A44EFF748E0D5750920A95A4FBA49")

# key wording checks
for term in ["measured 14", "achieved 14", "measured 4.4", "state-of-the-art", "zero-copy", "zero-overhead"]:
    print("BANNED", term, tex.lower().count(term.lower()))
print("HAS_DATA_AVAILABILITY", "Data Availability" in tex)
print("HAS_LIMITATIONS", "Threats to Validity" in tex or "Threats to validity" in tex)
print("HAS_PROJECTED", tex.count("projected"))
print("HAS_176", "176/176" in tex)
print("HAS_SKIP_NOTE", "SKIP" in tex)
