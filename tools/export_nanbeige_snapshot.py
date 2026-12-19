"""Export a Nanbeige (Looped Transformer) HF safetensors model to an MKW1 v2 snapshot.

Layout (201 tensors for Nanbeige4.3-3B):
  token_embd.weight        model.embed_tokens.weight   [vocab, dim] -> dims (dim, vocab)
  lm_head.weight           lm_head.weight               [vocab, dim] -> dims (dim, vocab)
  output_norm.weight       model.norm.weight            [dim]
  blk.N.attn_norm.weight             model.layers.N.input_layernorm.weight
  blk.N.attn_q.weight                model.layers.N.self_attn.q_proj.weight
  blk.N.attn_k.weight                model.layers.N.self_attn.k_proj.weight
  blk.N.attn_v.weight                model.layers.N.self_attn.v_proj.weight
  blk.N.attn_output.weight           model.layers.N.self_attn.o_proj.weight
  blk.N.post_attention_norm.weight   model.layers.N.post_attention_layernorm.weight
  blk.N.ffn_gate.weight              model.layers.N.mlp.gate_proj.weight
  blk.N.ffn_up.weight                model.layers.N.mlp.up_proj.weight
  blk.N.ffn_down.weight              model.layers.N.mlp.down_proj.weight

Physical layers are stored once (22); the looped forward reuses them for
num_loops logical passes and keeps a separate KV cache per loop (see
modeling_nanbeige.py: cache_layer_idx = loop_idx * len(layers) + layer_idx).

Usage:
  python tools/export_nanbeige_snapshot.py <model_dir> <out.bin> [--key nanbeige43-3b]
"""
import argparse
import json
import os
import struct
import time

import torch
from safetensors import safe_open


def open_shards(model_dir: str):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        meta = json.load(open(idx_path, encoding="utf-8"))
        shards = sorted(set(meta["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    handles = []
    for s in shards:
        handles.append(safe_open(os.path.join(model_dir, s), framework="pt", device="cpu"))
    return handles


def find_tensor(handles, name: str):
    for h in handles:
        if name in h.keys():
            return h.get_tensor(name)
    raise KeyError(name)


def build_order(layers: int):
    order = ["token_embd.weight", "lm_head.weight", "output_norm.weight"]
    for il in range(layers):
        bp = f"blk.{il}."
        order += [bp + x for x in [
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_output.weight",
            "post_attention_norm.weight", "ffn_gate.weight",
            "ffn_up.weight", "ffn_down.weight",
        ]]
    return order


def build_mapping(layers: int):
    m = {
        "token_embd.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight",
    }
    for il in range(layers):
        pre = f"model.layers.{il}."
        bp = f"blk.{il}."
        m[bp + "attn_norm.weight"] = pre + "input_layernorm.weight"
        m[bp + "attn_q.weight"] = pre + "self_attn.q_proj.weight"
        m[bp + "attn_k.weight"] = pre + "self_attn.k_proj.weight"
        m[bp + "attn_v.weight"] = pre + "self_attn.v_proj.weight"
        m[bp + "attn_output.weight"] = pre + "self_attn.o_proj.weight"
        m[bp + "post_attention_norm.weight"] = pre + "post_attention_layernorm.weight"
        m[bp + "ffn_gate.weight"] = pre + "mlp.gate_proj.weight"
        m[bp + "ffn_up.weight"] = pre + "mlp.up_proj.weight"
        m[bp + "ffn_down.weight"] = pre + "mlp.down_proj.weight"
    return m


def build_spec(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab):
    loops = int(cfg.get("num_loops", 1))
    rope_theta = float(cfg.get("rope_theta", 0.0))
    skip_norm = bool(cfg.get("skip_loop_final_norm", False))
    tied = bool(cfg.get("tie_word_embeddings", False))
    context = int(cfg.get("max_position_embeddings", 0) or 0)
    roles = []
    for role, pat in [
        ("token_embd", "token_embd.weight"),
        ("output_norm", "output_norm.weight"),
        ("lm_head", "lm_head.weight"),
        ("attn_norm", "blk.*.attn_norm.weight"),
        ("attn_q", "blk.*.attn_q.weight"),
        ("attn_k", "blk.*.attn_k.weight"),
        ("attn_v", "blk.*.attn_v.weight"),
        ("attn_output", "blk.*.attn_output.weight"),
        ("post_attention_norm", "blk.*.post_attention_norm.weight"),
        ("ffn_gate", "blk.*.ffn_gate.weight"),
        ("ffn_up", "blk.*.ffn_up.weight"),
        ("ffn_down", "blk.*.ffn_down.weight"),
    ]:
        roles.append({"role": role, "pattern": pat, "required": True})
    return {
        "schema_version": 1,
        "arch_id": "nanbeige",
        "tree_path": ["decoder", "uniform", "dense", "looped", "nanbeige"],
        "common": {
            "dim": dim, "ffn": ffn, "vocab": vocab, "layers": layers,
            "declared_layers": layers, "context": context, "eps": eps,
        },
        "schedule": {
            "kind": "looped", "physical_layers": layers, "loops": loops,
            "norm_per_loop": not skip_norm,
        },
        "attention": {
            "kind": "gqa", "qkv_layout": "separate",
            "n_heads": n_heads, "n_kv": n_kv, "head_dim": head_dim,
            "qk_norm": False, "v_norm": False, "attention_gate": False,
            "causal": True,
            "rope": {"kind": "full_neox", "theta": rope_theta,
                     "dim_count": head_dim, "sections": []},
        },
        "state": {"kind": "kv_only", "ssm_state": 0, "ssm_group": 0,
                  "ssm_dt_rank": 0, "ssm_inner": 0, "ssm_conv": 0,
                  "fused_qkv_gate": False},
        "ffn": {"kind": "dense", "activation": "silu", "gated": True,
                "fused_gate_up": False},
        "residual": {"kind": "standard"},
        "embedding": {"tied_lm_head": tied, "has_lm_head_tensor": True,
                      "has_ple": False, "ple_dim": 0, "ple_layer": -1,
                      "ple_ngram": 0, "ple_heads_per_ngram": 0,
                      "ple_conv_kernel": 0},
        "extras": {"rope_freqs": False, "indexer_heads": 0,
                   "excluded_blocks": []},
        "tokenizer": "sentencepiece_bpe",
        "tensor_roles": roles,
    }


def write_spec_sidecar(out_path, spec):
    side = out_path + ".spec.json"
    with open(side, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("SPEC_SIDECAR", side, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--key", default="nanbeige43-3b")
    ap.add_argument("--spec-only", action="store_true")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "config.json"), encoding="utf-8"))
    dim = int(cfg["hidden_size"])
    ffn = int(cfg["intermediate_size"])
    head_dim = int(cfg["head_dim"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    eps = float(cfg["rms_norm_eps"])
    layers = int(cfg["num_hidden_layers"])
    vocab = int(cfg["vocab_size"])
    assert int(cfg.get("num_loops", 1)) == 2, "expected num_loops=2 snapshot"
    assert cfg.get("hidden_act", "silu") == "silu"

    spec = build_spec(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab)
    if args.spec_only:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        write_spec_sidecar(args.out, spec)
        print("DONE_SPEC_ONLY", args.out + ".spec.json", flush=True)
        return

    handles = open_shards(args.model_dir)
    all_keys = set()
    for h in handles:
        all_keys |= set(h.keys())
    mapping = build_mapping(layers)
    if all_keys != set(mapping.values()):
        missing = sorted(set(mapping.values()) - all_keys)[:8]
        extra = sorted(all_keys - set(mapping.values()))[:8]
        raise SystemExit(f"key mismatch: missing={missing} extra={extra}")

    order = build_order(layers)
    key = args.key.encode()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    idx_entries = []
    with open(args.out, "wb") as out:
        out.write(b"MKW1")
        out.write(struct.pack("<I", 2))
        out.write(struct.pack("<I", len(key)))
        out.write(key)
        out.write(struct.pack("<iiiii", dim, ffn, head_dim, n_heads, n_kv))
        out.write(struct.pack("<f", eps))
        out.write(struct.pack("<iiiiii", layers, 0, 0, 0, 0, 0))
        out.write(struct.pack("<I", len(order)))
        t0 = time.time()
        for i, snapname in enumerate(order):
            t = find_tensor(handles, mapping[snapname])
            sh = tuple(t.shape)
            if snapname in ("token_embd.weight", "lm_head.weight"):
                dims = (dim, vocab)
                if sh != (vocab, dim):
                    raise SystemExit(f"shape mismatch {snapname} {sh}")
            elif len(sh) == 2:
                dims = (sh[1], sh[0])
            else:
                dims = (sh[0],)
            n = 1
            for d in dims:
                n *= d
            if n != t.numel():
                raise SystemExit(f"numel mismatch {snapname} {dims} shape={sh}")
            nb = snapname.encode()
            out.write(struct.pack("<I", len(nb)))
            out.write(nb)
            out.write(struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", d))
            out.write(struct.pack("<I", 0))
            out.write(struct.pack("<Q", n))
            out.write(struct.pack("<I", 0))
            off = out.tell()
            flat = t.contiguous().to(torch.float32).numpy().astype("<f4", copy=False).reshape(-1)
            out.write(flat.tobytes())
            idx_entries.append((snapname, dims, off, n))
            if (i + 1) % 10 == 0 or i + 1 == len(order):
                print(
                    f"{i+1}/{len(order)} {snapname} dims={dims} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
    with open(args.out + ".idx", "wb") as ix:
        for name, dims, off, n in idx_entries:
            nb = name.encode()
            ix.write(struct.pack("<I", len(nb)))
            ix.write(nb)
            ix.write(struct.pack("<I", len(dims)))
            for d in dims:
                ix.write(struct.pack("<Q", d))
            ix.write(struct.pack("<QQ", off, n))
    write_spec_sidecar(args.out, spec)
    print("DONE", args.out, os.path.getsize(args.out), flush=True)


if __name__ == "__main__":
    main()
