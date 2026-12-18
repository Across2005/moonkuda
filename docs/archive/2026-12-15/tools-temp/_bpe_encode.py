import gguf, sys

SRC = r"E:/model/_snapshots/conanfans/Qwen3.8-0.8B-Distill/Qwen3.8-0.8B-Distill-Q8_0.gguf"

def byte_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

class Tok:
    def __init__(self, path):
        r = gguf.GGUFReader(path)
        toks = [str(x) for x in r.fields["tokenizer.ggml.tokens"].contents()]
        merges = [str(x) for x in r.fields["tokenizer.ggml.merges"].contents()]
        self.ids = {t: i for i, t in enumerate(toks)}
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.b2u = byte_to_unicode()
        self.specials = sorted([t for t in toks if t.startswith("<|") and t.endswith("|>")],
                               key=len, reverse=True)

    def bpe(self, text):
        pieces = []
        for b in text.encode("utf-8"):
            ch = self.b2u[b]
            if ch in self.ids:
                pieces.append(ch)
        while len(pieces) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(pieces) - 1):
                r = self.ranks.get(pieces[i] + " " + pieces[i + 1])
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            merged = pieces[best_idx] + pieces[best_idx + 1]
            nxt = []
            for i, p in enumerate(pieces):
                if i == best_idx:
                    nxt.append(merged)
                elif i != best_idx + 1:
                    nxt.append(p)
            pieces = nxt
        return [self.ids[p] for p in pieces if p in self.ids]

    def encode(self, text):
        out = []
        i = 0
        while i < len(text):
            hit = None
            for sp in self.specials:
                if text.startswith(sp, i):
                    hit = sp
                    break
            if hit:
                out.append(self.ids[hit])
                i += len(hit)
            else:
                j = len(text)
                for sp in self.specials:
                    k = text.find(sp, i)
                    if k != -1:
                        j = min(j, k)
                out.extend(self.bpe(text[i:j]))
                i = j
        return out

t = Tok(SRC)
print("Hello ->", t.encode("Hello"))
tmpl = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
ids = t.encode(tmpl)
print("chat prompt len:", len(ids))
print("chat prompt ids:", ids)
for x in ids:
    print(x, repr(t.ids_lookup(x)) if hasattr(t, "ids_lookup") else "")
