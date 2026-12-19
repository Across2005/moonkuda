"""Export a HuggingFace tokenizer.json (BPE) to MoonKUDA MKT1 format.

MKT1 v1 layout:
  "MKT1", u32 version=1, u64 n_tokens,
  tokens: u32 len + utf8 bytes (index = token id),
  u64 n_merges, merges: u32 len + utf8 bytes ("a b"),
  u32 bos, u32 eos, u8 add_bos, u8 add_eos

The HF vocab already stores the GPT-2 byte-unicode spellings that
src/tokenizer.mbt expects; added_tokens fill the special-token ids.

Usage:
  python tools/export_hf_tokenizer.py <model_dir> <out.mkt1>
"""
import json
import os
import struct
import sys


def main():
    model_dir, out_path = sys.argv[1], sys.argv[2]
    tk = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
    cfg_path = os.path.join(model_dir, "config.json")
    vocab_size = None
    cfg_bos = None
    cfg_eos = None
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
        vocab_size = int(cfg.get("vocab_size", 0)) or None
        cfg_bos = cfg.get("bos_token_id")
        cfg_eos = cfg.get("eos_token_id")
    vocab = tk["model"]["vocab"]
    added = tk.get("added_tokens", [])
    max_id = max([vocab_size or 0] + [int(v) + 1 for v in vocab.values()] +
                 [int(t["id"]) + 1 for t in added])
    tokens = [""] * max_id
    for tok, idx in vocab.items():
        tokens[int(idx)] = tok
    for t in added:
        tokens[int(t["id"])] = t["content"]
    merges = []
    for m in tk["model"].get("merges", []):
        if isinstance(m, (list, tuple)):
            merges.append(" ".join(m))
        else:
            merges.append(m)
    bos = tk.get("bos_token_id")
    eos = tk.get("eos_token_id")
    tcfg_path = os.path.join(model_dir, "tokenizer_config.json")
    add_bos = False
    add_eos = False
    if os.path.exists(tcfg_path):
        tcfg = json.load(open(tcfg_path, encoding="utf-8"))
        add_bos = bool(tcfg.get("add_bos_token", False))
        add_eos = bool(tcfg.get("add_eos_token", False))
        if tcfg.get("bos_token_id") is not None:
            bos = tcfg["bos_token_id"]
        if tcfg.get("eos_token_id") is not None:
            eos = tcfg["eos_token_id"]
    if bos is None:
        bos = cfg_bos if cfg_bos is not None else 0
    if eos is None:
        eos = cfg_eos if cfg_eos is not None else 0
    if isinstance(bos, str):
        bos = vocab.get(bos, 0)
    if isinstance(eos, str):
        eos = vocab.get(eos, 0)
    with open(out_path, "wb") as f:
        f.write(b"MKT1")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<Q", len(tokens)))
        for t in tokens:
            b = t.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(struct.pack("<Q", len(merges)))
        for m in merges:
            b = m.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        f.write(struct.pack("<I", int(bos)))
        f.write(struct.pack("<I", int(eos)))
        f.write(bytes([1 if add_bos else 0, 1 if add_eos else 0]))
    print(f"MKT1: tokens={len(tokens)} merges={len(merges)} bos={bos} eos={eos} bytes={os.path.getsize(out_path)}")


if __name__ == "__main__":
    main()
