from pathlib import Path
import re
from spellchecker import SpellChecker

base=Path(r"E:\A3.8\release\moonkuda\docs\paper\submission")
t=(base/"main.tex").read_text(encoding="utf-8")
# strip comments
t=re.sub(r"(?m)^%.*$", " ", t)
# drop tables/figures/equations
t=re.sub(r"\\begin\{(table\*?|figure\*?|equation)\}.*?\\end\{\1\}", " ", t, flags=re.S)
# remove common commands but keep their text arguments where useful
t=re.sub(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?", " ", t)
t=re.sub(r"[{}$&~\\]", " ", t)
words=re.findall(r"[A-Za-z][A-Za-z'\-]{1,}", t)
sp=SpellChecker(language="en")
not_words=set()
for w in words:
    lw=w.strip("'-").lower()
    if lw and lw not in not_words:
        not_words.add(lw)
unknown=sp.unknown(sorted(not_words))
print("UNKNOWN_COUNT", len(unknown))
print("UNKNOWN", ", ".join(sorted(unknown)))
# repeated words
for m in re.finditer(r"\b([A-Za-z]{2,})\s+\1\b", t, flags=re.I):
    print("REPEATED", repr(t[max(0,m.start()-40):m.end()+40]))
# a/an candidates
for m in re.finditer(r"\b(a|an)\s+([A-Za-z][A-Za-z\-]+)", t, flags=re.I):
    art=m.group(1).lower(); nxt=m.group(2)
    first=nxt[0].lower()
    if (art=="a" and first in "aeiou") or (art=="an" and first not in "aeiou"):
        print("A_AN", repr(t[max(0,m.start()-30):m.end()+30]))
# slop/overused terms
terms=["delve","leverage","robust","seamless","comprehensive","crucial","pivotal","showcase","underscore","noteworthy","it is worth noting","overall","furthermore","moreover","in conclusion","testament","vibrant","paradigm","realm","intricate","nuanced","landscape","foster","navigate","potential","significant","substantial","dramatic","various","numerous","ensure","ensure that"]
low=t.lower()
for term in terms:
    c=low.count(term)
    if c:
        print("TERM", term, c)
print("NOT_COUNT", len(re.findall(r"\bnot\b", low)))
print("WORDS_TOTAL", len(words))
