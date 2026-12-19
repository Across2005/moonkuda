"""Streaming float32 reference forward for Nanbeige4.3-3B safetensors.

Loads tensors on demand from the two BF16 safetensors shards (casting each to
float32), so peak memory stays small. Mirrors modeling_nanbeige.py exactly:
pre-norm RMSNorm, causal GQA attention with full-head NeoX RoPE (theta=1.2e8),
SwiGLU MLP, 2 loops over 22 physical layers with independent per-(loop,layer)
KV caches, and the shared RMSNorm applied after every loop.

Usage:
  python tools/reference_nanbeige.py <model_dir> <token_id> [steps]
Prints hidden/logits RMS and top-10 ids/values for each generated position.
"""
import json
import math
import os
import sys

import torch
from safetensors import safe_open


class Weights:
    def __init__(self, model_dir):
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            meta = json.load(open(idx, encoding="utf-8"))
            shards = sorted(set(meta["weight_map"].values()))
        else:
            shards = ["model.safetensors"]
        self.handles = [
            safe_open(os.path.join(model_dir, s), framework="pt", device="cpu")
            for s in shards
        ]
        self.cache = {}

    def get(self, name):
        # Cache only small rank-1 tensors (norms); streaming 2-D weights avoids
        # holding the 16.7 GB float32 copy in RAM.
        t = self.cache.get(name)
        if t is None:
            for h in self.handles:
                if name in h.keys():
                    t = h.get_tensor(name).to(torch.float32)
                    if t.ndim == 1:
                        self.cache[name] = t
                    break
            if t is None:
                raise KeyError(name)
        return t


def rmsnorm(x, w, eps):
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return w * (x * inv)


def apply_rope(v, pos, head_dim, theta):
    # v: [heads, head_dim]
    half = head_dim // 2
    p = torch.arange(half, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (2.0 * p / head_dim))
    ang = pos * inv_freq
    cos = torch.cos(ang)
    sin = torch.sin(ang)
    x1 = v[:, :half]
    x2 = v[:, half:]
    out = torch.empty_like(v)
    out[:, :half] = x1 * cos - x2 * sin
    out[:, half:] = x2 * cos + x1 * sin
    return out


def main():
    model_dir = sys.argv[1]
    tok = int(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    cfg = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
    dim = cfg["hidden_size"]
    ffn = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    layers = cfg["num_hidden_layers"]
    loops = cfg["num_loops"]
    eps = cfg["rms_norm_eps"]
    theta = float(cfg["rope_theta"])
    vocab = cfg["vocab_size"]
    skip_norm = cfg.get("skip_loop_final_norm", False)
    qdim = nh * hd
    kvdim = nkv * hd
    group = nh // nkv
    scale = 1.0 / math.sqrt(hd)
    W = Weights(model_dir)
    norm_w = W.get("model.norm.weight")

    max_pos = steps + 1
    kvk = [[torch.zeros(max_pos, nkv, hd) for _ in range(layers)] for _ in range(loops)]
    kvv = [[torch.zeros(max_pos, nkv, hd) for _ in range(layers)] for _ in range(loops)]

    def forward(h, pos):
        for loop in range(loops):
            for il in range(layers):
                pre = f"model.layers.{il}."
                x = rmsnorm(h, W.get(pre + "input_layernorm.weight"), eps)
                q = (W.get(pre + "self_attn.q_proj.weight") @ x).view(nh, hd)
                k = (W.get(pre + "self_attn.k_proj.weight") @ x).view(nkv, hd)
                v = (W.get(pre + "self_attn.v_proj.weight") @ x).view(nkv, hd)
                q = apply_rope(q, pos, hd, theta)
                k = apply_rope(k, pos, hd, theta)
                kvk[loop][il][pos] = k
                kvv[loop][il][pos] = v
                kk = kvk[loop][il][: pos + 1].repeat_interleave(group, dim=1)  # [T, nh, hd]
                vv = kvv[loop][il][: pos + 1].repeat_interleave(group, dim=1)
                scores = torch.einsum("hd,thd->ht", q, kk) * scale
                attn = torch.softmax(scores, dim=-1)
                ao = torch.einsum("ht,thd->hd", attn, vv).reshape(qdim)
                proj = W.get(pre + "self_attn.o_proj.weight") @ ao
                res = h + proj
                hn = rmsnorm(res, W.get(pre + "post_attention_layernorm.weight"), eps)
                gate = W.get(pre + "mlp.gate_proj.weight") @ hn
                up = W.get(pre + "mlp.up_proj.weight") @ hn
                act = torch.nn.functional.silu(gate) * up
                fo = W.get(pre + "mlp.down_proj.weight") @ act
                h = res + fo
            if not skip_norm:
                h = rmsnorm(h, norm_w, eps)
        return h

    emb = W.get("model.embed_tokens.weight")
    lm = W.get("lm_head.weight")
    print("CONFIG", dim, ffn, nh, nkv, hd, layers, loops, eps, theta, vocab)
    h = emb[tok].clone()
    pos = 0
    generated = []
    for step in range(steps):
        h = forward(h, pos)
        logits = lm @ h
        hrms = float(h.pow(2).mean().sqrt())
        lrms = float(logits.pow(2).mean().sqrt())
        topv, topi = torch.topk(logits, 10)
        print(
            f"STEP pos={pos} hidden_rms={hrms:.8f} logits_rms={lrms:.8f} "
            f"top10_ids={topi.tolist()} top10_vals={[round(float(v), 6) for v in topv]}"
        )
        best = int(topi[0])
        generated.append(best)
        if step + 1 < steps:
            tok = best
            h = emb[tok].clone()
            pos += 1
    print("GENERATED", generated)


if __name__ == "__main__":
    main()
