#!/usr/bin/env python3
"""Generate GIDX direct index + ModelSpec sidecar for MiniCPM5-15B-A2.5B.

Usage:
  python tools/export_minicpm5_gidx.py --gguf <model.gguf> \
      --gidx <out.gidx> [--spec <out.gidx.spec.json>]

The GIDX index stores absolute paths to the original GGUF (same convention
as docs/evidence/moonkuda/weights/*.gidx). The sidecar records MiniCPM5-MoE
feature nodes: gated attention, leading dense layer 0, 160-expert top-16
sigmoid router with exp_probs_b bias, weights_norm and scale 3.66.
"""
import argparse
import json
from pathlib import Path

import export_gguf_weights as egw


def build_spec(meta):
    p = "minicpm5_moe."
    dim = int(meta.get(p + "embedding_length", 2048))
    n_heads = int(meta.get(p + "attention.head_count", 32))
    n_kv = int(meta.get(p + "attention.head_count_kv", 2))
    head_dim = int(meta.get(p + "attention.key_length", 128))
    layers = int(meta.get(p + "block_count", 28))
    vocab = int(meta.get(p + "vocab_size", 0) or 130560)
    eps = float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6))
    theta = float(meta.get(p + "rope.freq_base", 5000000.0))
    rope_dim = int(meta.get(p + "rope.dimension_count", head_dim))
    ffn = int(meta.get(p + "feed_forward_length", 8192))
    expert_count = int(meta.get(p + "expert_count", 160))
    expert_used = int(meta.get(p + "expert_used_count", 16))
    expert_ffn = int(meta.get(p + "expert_feed_forward_length", 512))
    weights_norm = bool(meta.get(p + "expert_weights_norm", True))
    scale = float(meta.get(p + "expert_weights_scale", 3.66))
    gating = int(meta.get(p + "expert_gating_func", 2))
    context = int(meta.get(p + "context_length", 0))
    return {
        "schema_version": 1,
        "arch_id": "minicpm5_moe",
        "tree_path": ["decoder", "uniform", "moe", "minicpm5_moe"],
        "common": {
            "dim": dim,
            "ffn": ffn,
            "vocab": vocab,
            "layers": layers,
            "declared_layers": layers,
            "context": context,
            "eps": eps,
        },
        "schedule": {"kind": "uniform"},
        "attention": {
            "kind": "gqa",
            "qkv_layout": "separate",
            "n_heads": n_heads,
            "n_kv": n_kv,
            "head_dim": head_dim,
            "qk_norm": False,
            "v_norm": False,
            "attention_gate": True,
            "causal": True,
            "rope": {
                "kind": "full_neox",
                "theta": theta,
                "dim_count": rope_dim,
                "sections": [],
            },
        },
        "state": {
            "kind": "kv_only",
            "ssm_state": 0,
            "ssm_group": 0,
            "ssm_dt_rank": 0,
            "ssm_inner": 0,
            "ssm_conv": 0,
            "fused_qkv_gate": False,
        },
        "ffn": {
            "kind": "moe",
            "activation": "silu",
            "expert_count": expert_count,
            "expert_used": expert_used,
            "expert_ffn": expert_ffn,
            "router": "sigmoid",
            "weights_norm": weights_norm,
            "gating": gating,
            "scale": scale,
            "shared_expert": True,
            "per_layer_ffn": [],
        },
        "residual": {"kind": "standard"},
        "embedding": {
            "tied_lm_head": False,
            "has_lm_head_tensor": True,
            "has_ple": False,
            "ple_dim": 0,
            "ple_layer": -1,
            "ple_ngram": 0,
            "ple_heads_per_ngram": 0,
            "ple_conv_kernel": 0,
        },
        "extras": {"rope_freqs": False, "indexer_heads": 0, "excluded_blocks": []},
        "tokenizer": "gpt2_bpe",
        "tensor_roles": [
            {"role": "token_embd", "pattern": "token_embd.weight", "required": True},
            {"role": "output_norm", "pattern": "output_norm.weight", "required": True},
            {"role": "lm_head", "pattern": "output.weight", "required": True},
            {"role": "attn_norm", "pattern": "blk.*.attn_norm.weight", "required": True},
            {"role": "attn_q", "pattern": "blk.*.attn_q.weight", "required": True},
            {"role": "attn_k", "pattern": "blk.*.attn_k.weight", "required": True},
            {"role": "attn_v", "pattern": "blk.*.attn_v.weight", "required": True},
            {"role": "attn_output", "pattern": "blk.*.attn_output.weight", "required": True},
            {"role": "attn_gate", "pattern": "blk.*.attn_gate.weight", "required": True},
            {"role": "ffn_norm", "pattern": "blk.*.ffn_norm.weight", "required": True},
            {"role": "ffn_gate_inp", "pattern": "blk.*.ffn_gate_inp.weight", "required": True},
            {"role": "ffn_gate_exps", "pattern": "blk.*.ffn_gate_exps.weight", "required": True},
            {"role": "ffn_up_exps", "pattern": "blk.*.ffn_up_exps.weight", "required": True},
            {"role": "ffn_down_exps", "pattern": "blk.*.ffn_down_exps.weight", "required": True},
            {"role": "exp_probs_b", "pattern": "blk.*.exp_probs_b.bias", "required": True},
            {"role": "ffn_gate_shexp", "pattern": "blk.*.ffn_gate_shexp.weight", "required": True},
            {"role": "ffn_up_shexp", "pattern": "blk.*.ffn_up_shexp.weight", "required": True},
            {"role": "ffn_down_shexp", "pattern": "blk.*.ffn_down_shexp.weight", "required": True},
            {"role": "ffn_gate", "pattern": "blk.0.ffn_gate.weight", "required": True},
            {"role": "ffn_up", "pattern": "blk.0.ffn_up.weight", "required": True},
            {"role": "ffn_down", "pattern": "blk.0.ffn_down.weight", "required": True},
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gidx", default="docs/evidence/moonkuda/weights/minicpm5-moe.gidx")
    ap.add_argument("--spec", default=None)
    ap.add_argument("--spec-only", action="store_true")
    args = ap.parse_args()
    src = Path(args.gguf).resolve()
    _ver, meta, _infos, _data_offset = egw.parse_gguf(str(src))
    spec = build_spec(meta)
    spec_path = Path(args.spec) if args.spec else Path(args.gidx + ".spec.json")
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"SPEC {spec_path}: arch={spec['arch_id']} layers={spec['common']['layers']} "
          f"experts={spec['ffn']['expert_count']}/{spec['ffn']['expert_used']}")
    if args.spec_only:
        return
    gidx_path = Path(args.gidx)
    gidx_path.parent.mkdir(parents=True, exist_ok=True)
    spec_stub = {"path": str(src)}
    size = egw.write_direct_index(spec_stub, meta, _infos, _data_offset, egw.derive_arch(meta, _infos), gidx_path)
    print(f"GIDX {gidx_path}: {size} bytes -> {src}")


if __name__ == "__main__":
    main()
