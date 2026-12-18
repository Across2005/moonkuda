"""Export a Qwen3.5-style HuggingFace safetensors text branch to MKW1 v2 snapshot.

Currently maps the Qwen3.5/Sage-Decision text key layout:
  model.language_model.* (or model.*) -> token_embd/output_norm/blk.N.*
and writes:
  <out>      MKW1 v2 file (F32 payload, header + tensor headers)
  <out>.idx  lazy-loader index (name, dims, data_off, n_elems)

Usage:
  python tools/export_safetensors_snapshot.py <language.safetensors> <out.bin> [--key KEY]

Note: data order is preserved (HF [out,in] row-major == GGML [in,out] memory
order for 2D linear weights); token_embd [vocab,dim] is stored with snapshot
dims [dim,vocab]; conv1d [conv_dim,1,k] -> [k,conv_dim].
"""
import argparse
import os
import struct
import time

import torch
from safetensors import safe_open


def build_mapping(prefix: str, layers: int):
    m = {
        "token_embd.weight": prefix + "embed_tokens.weight",
        "output_norm.weight": prefix + "norm.weight",
    }
    for il in range(layers):
        pre = f"{prefix}layers.{il}."
        bp = f"blk.{il}."
        if (il % 4) == 3:
            m[bp + "attn_k.weight"] = pre + "self_attn.k_proj.weight"
            m[bp + "attn_k_norm.weight"] = pre + "self_attn.k_norm.weight"
            m[bp + "attn_norm.weight"] = pre + "input_layernorm.weight"
            m[bp + "attn_output.weight"] = pre + "self_attn.o_proj.weight"
            m[bp + "attn_q.weight"] = pre + "self_attn.q_proj.weight"
            m[bp + "attn_q_norm.weight"] = pre + "self_attn.q_norm.weight"
            m[bp + "attn_v.weight"] = pre + "self_attn.v_proj.weight"
            m[bp + "ffn_down.weight"] = pre + "mlp.down_proj.weight"
            m[bp + "ffn_gate.weight"] = pre + "mlp.gate_proj.weight"
            m[bp + "ffn_up.weight"] = pre + "mlp.up_proj.weight"
            m[bp + "post_attention_norm.weight"] = pre + "post_attention_layernorm.weight"
        else:
            m[bp + "attn_gate.weight"] = pre + "linear_attn.in_proj_z.weight"
            m[bp + "attn_norm.weight"] = pre + "input_layernorm.weight"
            m[bp + "attn_qkv.weight"] = pre + "linear_attn.in_proj_qkv.weight"
            m[bp + "ffn_down.weight"] = pre + "mlp.down_proj.weight"
            m[bp + "ffn_gate.weight"] = pre + "mlp.gate_proj.weight"
            m[bp + "ffn_up.weight"] = pre + "mlp.up_proj.weight"
            m[bp + "post_attention_norm.weight"] = pre + "post_attention_layernorm.weight"
            m[bp + "ssm_a"] = pre + "linear_attn.A_log"
            m[bp + "ssm_alpha.weight"] = pre + "linear_attn.in_proj_a.weight"
            m[bp + "ssm_beta.weight"] = pre + "linear_attn.in_proj_b.weight"
            m[bp + "ssm_conv1d.weight"] = pre + "linear_attn.conv1d.weight"
            m[bp + "ssm_dt.bias"] = pre + "linear_attn.dt_bias"
            m[bp + "ssm_norm.weight"] = pre + "linear_attn.norm.weight"
            m[bp + "ssm_out.weight"] = pre + "linear_attn.out_proj.weight"
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--key", default="sage15-2b")
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--prefix", default="model.language_model.")
    ap.add_argument("--dim", type=int, default=2048)
    ap.add_argument("--ffn", type=int, default=6144)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-kv", type=int, default=2)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--ssm-state", type=int, default=128)
    ap.add_argument("--ssm-group", type=int, default=16)
    ap.add_argument("--ssm-dt-rank", type=int, default=16)
    ap.add_argument("--ssm-inner", type=int, default=2048)
    ap.add_argument("--ssm-conv", type=int, default=4)
    args = ap.parse_args()

    mapping = build_mapping(args.prefix, args.layers)
    f = safe_open(args.src, framework="pt", device="cpu")
    src_keys = set(f.keys())
    if src_keys != set(mapping.values()):
        missing = sorted(set(mapping.values()) - src_keys)[:8]
        extra = sorted(src_keys - set(mapping.values()))[:8]
        raise SystemExit(f"key mismatch: missing={missing} extra={extra}")

    order = ["token_embd.weight", "output_norm.weight"]
    for il in range(args.layers):
        bp = f"blk.{il}."
        if (il % 4) == 3:
            order += [bp + x for x in [
                "attn_k.weight", "attn_k_norm.weight", "attn_norm.weight",
                "attn_output.weight", "attn_q.weight", "attn_q_norm.weight",
                "attn_v.weight", "ffn_down.weight", "ffn_gate.weight",
                "ffn_up.weight", "post_attention_norm.weight"]]
        else:
            order += [bp + x for x in [
                "attn_gate.weight", "attn_norm.weight", "attn_qkv.weight",
                "ffn_down.weight", "ffn_gate.weight", "ffn_up.weight",
                "post_attention_norm.weight", "ssm_a", "ssm_alpha.weight",
                "ssm_beta.weight", "ssm_conv1d.weight", "ssm_dt.bias",
                "ssm_norm.weight", "ssm_out.weight"]]

    key = args.key.encode()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    idx_entries = []
    with open(args.out, "wb") as out:
        out.write(b"MKW1")
        out.write(struct.pack("<I", 2))
        out.write(struct.pack("<I", len(key)))
        out.write(key)
        out.write(struct.pack("<iiiii", args.dim, args.ffn, args.head_dim,
                              args.n_heads, args.n_kv))
        out.write(struct.pack("<f", args.eps))
        out.write(struct.pack("<iiiiii", args.layers, args.ssm_state,
                              args.ssm_group, args.ssm_dt_rank,
                              args.ssm_inner, args.ssm_conv))
        out.write(struct.pack("<I", len(order)))
        t0 = time.time()
        for i, snapname in enumerate(order):
            t = f.get_tensor(mapping[snapname])
            flat = t.contiguous().to(torch.float32).numpy().reshape(-1)
            n = flat.size
            sh = tuple(t.shape)
            if snapname == "token_embd.weight":
                dims = (sh[1], sh[0])
            elif snapname.endswith("ssm_conv1d.weight"):
                dims = (sh[-1], sh[0])
            elif len(sh) == 2:
                dims = (sh[1], sh[0])
            else:
                dims = (sh[0],)
            exp = 1
            for d in dims:
                exp *= d
            if exp != n:
                raise SystemExit(f"numel mismatch {snapname} {dims} n={n} shape={sh}")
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
            out.write(flat.astype("<f4", copy=False).tobytes())
            idx_entries.append((snapname, dims, off, n))
            if (i + 1) % 40 == 0 or i + 1 == len(order):
                print(f"{i+1}/{len(order)} {snapname} elapsed={time.time()-t0:.1f}s", flush=True)
    with open(args.out + ".idx", "wb") as ix:
        for name, dims, off, n in idx_entries:
            nb = name.encode()
            ix.write(struct.pack("<I", len(nb)))
            ix.write(nb)
            ix.write(struct.pack("<I", len(dims)))
            for d in dims:
                ix.write(struct.pack("<Q", d))
            ix.write(struct.pack("<QQ", off, n))
    print("DONE", args.out, os.path.getsize(args.out), flush=True)


if __name__ == "__main__":
    main()
