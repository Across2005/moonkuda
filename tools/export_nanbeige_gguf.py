"""Export a Nanbeige (Looped Transformer) HF model to a quantized GGUF + GIDX.

The engine's GIDX direct path reads GGUF tensor payloads by absolute offset and
ggml type; this tool writes a minimal, valid GGUF v3 file (Nanbeige metadata +
201 tensors in GGUF layout), an accompanying GIDX v2 index, and a ModelSpec
sidecar (`<gidx>.spec.json`). 2D matrices are quantized with gguf-py's
`quantize` (Q8_0 / BF16); 1D norm vectors stay F32 so RMSNorm kernels can read
them as F32 weights.

Usage:
  python tools/export_nanbeige_gguf.py <model_dir> <out.gguf> \
      [--quant Q8_0|BF16|F32] [--gidx out.gidx] [--key nanbeige43-3b]

Output bytes are written in row chunks so a 4.17B model does not have to be
materialized as one huge numpy array. The HF tensor layout is preserved:
linear weights are contiguous [out, in] rows, which equals GGML [in, out] with
ne0 = in fastest; token_embd/lm_head are [vocab, dim] rows -> GGML [dim, vocab].
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for cand in [
    os.environ.get("LLAMA_GGUF_PY", ""),
    os.path.join(REPO_ROOT, "src", "llama.cpp-fork", "gguf-py"),
    "E:/A3.8/src/llama.cpp-fork/gguf-py",
]:
    if cand and os.path.isdir(cand):
        sys.path.insert(0, cand)
        break

import gguf
from gguf.constants import GGMLQuantizationType as GT
from gguf.quants import quantize as gguf_quantize
from export_nanbeige_snapshot import (
    build_mapping,
    build_order,
    build_spec,
    find_tensor,
    open_shards,
)

GGML_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


def align_up(x, a=GGML_ALIGNMENT):
    return ((x + a - 1) // a) * a


def gguf_string(s):
    if isinstance(s, str):
        s = s.encode("utf-8")
    return struct.pack("<Q", len(s)) + s


def gguf_kv_string(key, val):
    return gguf_string(key) + struct.pack("<I", 8) + gguf_string(val)


def gguf_kv_u32(key, val):
    return gguf_string(key) + struct.pack("<II", 4, val)


def gguf_kv_f32(key, val):
    return gguf_string(key) + struct.pack("<If", 6, float(val))


def gguf_kv_bool(key, val):
    return gguf_string(key) + struct.pack("<I?", 7, bool(val))


def hf_shape_for(name, dim, ffn, head_dim, n_heads, n_kv, vocab):
    if name in ("token_embd.weight", "lm_head.weight"):
        return (vocab, dim)
    if name.endswith("attn_q.weight"):
        return (n_heads * head_dim, dim)
    if name.endswith("attn_k.weight") or name.endswith("attn_v.weight"):
        return (n_kv * head_dim, dim)
    if name.endswith("attn_output.weight"):
        return (dim, n_heads * head_dim)
    if name.endswith("ffn_gate.weight") or name.endswith("ffn_up.weight"):
        return (ffn, dim)
    if name.endswith("ffn_down.weight"):
        return (dim, ffn)
    if name.endswith("norm.weight"):
        return (dim,)
    raise SystemExit("unknown tensor name " + name)


def tensor_spec(name, dim, ffn, head_dim, n_heads, n_kv, vocab, quant):
    """Return (gguf_dims, ggml_type, n_elems, nbytes, is_2d)."""
    sh = hf_shape_for(name, dim, ffn, head_dim, n_heads, n_kv, vocab)
    if name in ("token_embd.weight", "lm_head.weight"):
        # HF [vocab, dim] -> GGML dims [dim, vocab]
        dims = [int(sh[1]), int(sh[0])]
        is_2d = True
    elif len(sh) == 2:
        # HF [out, in] -> GGML dims [in, out]
        dims = [int(sh[1]), int(sh[0])]
        is_2d = True
    else:
        dims = [int(sh[0])]
        is_2d = False
    n = 1
    for d in dims:
        n *= d

    if not is_2d:
        # Norms remain F32 for the device RMSNorm kernels.
        return dims, GGML_TYPE_F32, n, n * 4, False
    wide = dims[0]
    if quant == "Q8_0":
        if wide % 32 != 0:
            raise SystemExit(f"{name}: inner dim {wide} not divisible by 32 for Q8_0")
        return dims, GGML_TYPE_Q8_0, n, (n // 32) * 34, True
    if quant == "BF16":
        return dims, GGML_TYPE_BF16, n, n * 2, True
    if quant == "F32":
        return dims, GGML_TYPE_F32, n, n * 4, True
    raise SystemExit(f"unsupported quant {quant}")


def write_payload(fout, t, name, quant, expected_nbytes):
    written = 0
    if quant == "F32" or len(t.shape) == 1:
        flat = t.contiguous().to(torch.float32).numpy().astype("<f4", copy=False).reshape(-1)
        b = flat.tobytes()
        if len(b) != expected_nbytes:
            raise SystemExit(f"{name}: F32 bytes {len(b)} != {expected_nbytes}")
        fout.write(b)
        return
    # 2D quantized: stream row chunks to bound host memory.
    if name in ("token_embd.weight", "lm_head.weight"):
        rows = int(t.shape[0])
        inner = int(t.shape[1])
    else:
        rows = int(t.shape[0])
        inner = int(t.shape[1])
    # target ~64 MiB of F32 staging per chunk
    chunk_rows = max(1, (64 * 1024 * 1024) // max(1, inner * 4))
    qtype = GT.Q8_0 if quant == "Q8_0" else GT.BF16
    t0 = time.time()
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        arr = t[r0:r1].contiguous().to(torch.float32).numpy().astype("<f4", copy=False)
        arr = np.ascontiguousarray(arr)
        q = gguf_quantize(arr, qtype)
        b = np.ascontiguousarray(q).tobytes()
        fout.write(b)
        written += len(b)
    if written != expected_nbytes:
        raise SystemExit(
            f"{name}: quantized bytes {written} != expected {expected_nbytes} "
            f"(rows={rows} inner={inner} quant={quant})"
        )
    print(
        f"  quantized {name}: {rows}x{inner} -> {written} B ({time.time()-t0:.1f}s)",
        flush=True,
    )


def build_metadata(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab):
    loops = int(cfg.get("num_loops", 1))
    rope_theta = float(cfg.get("rope_theta", 0.0))
    skip_norm = bool(cfg.get("skip_loop_final_norm", False))
    context = int(cfg.get("max_position_embeddings", 0) or 0)
    return [
        ("general.architecture", "string", "nanbeige"),
        ("general.name", "string", "Nanbeige4.3-3B"),
        ("general.file_type", "u32", 7),  # mostly-quantized marker (informational)
        ("general.alignment", "u32", GGML_ALIGNMENT),
        ("general.quantization_version", "u32", 2),
        ("nanbeige.context_length", "u32", context),
        ("nanbeige.embedding_length", "u32", dim),
        ("nanbeige.feed_forward_length", "u32", ffn),
        ("nanbeige.block_count", "u32", layers),
        ("nanbeige.attention.head_count", "u32", n_heads),
        ("nanbeige.attention.head_count_kv", "u32", n_kv),
        ("nanbeige.attention.key_length", "u32", head_dim),
        ("nanbeige.attention.value_length", "u32", head_dim),
        ("nanbeige.attention.layer_norm_rms_epsilon", "f32", eps),
        ("nanbeige.rope.dimension_count", "u32", head_dim),
        ("nanbeige.rope.freq_base", "f32", rope_theta),
        ("nanbeige.num_loops", "u32", loops),
        ("nanbeige.skip_loop_final_norm", "bool", skip_norm),
        ("nanbeige.vocab_size", "u32", vocab),
    ]


def write_gguf_header(fout, metadata, tensor_infos):
    fout.write(b"GGUF")
    fout.write(struct.pack("<IQQ", 3, len(tensor_infos), len(metadata)))
    for key, typ, val in metadata:
        if typ == "string":
            fout.write(gguf_kv_string(key, str(val)))
        elif typ == "u32":
            fout.write(gguf_kv_u32(key, int(val)))
        elif typ == "f32":
            fout.write(gguf_kv_f32(key, float(val)))
        elif typ == "bool":
            fout.write(gguf_kv_bool(key, bool(val)))
        else:
            raise SystemExit("unknown metadata type " + typ)
    for name, dims, gtype, rel_off in tensor_infos:
        fout.write(gguf_string(name))
        fout.write(struct.pack("<I", len(dims)))
        for d in dims:
            fout.write(struct.pack("<Q", d))
        fout.write(struct.pack("<IQ", gtype, rel_off))


def write_gidx(gidx_path, gguf_path, cfg_meta, tensor_records, key):
    dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab = cfg_meta
    path_bytes = gguf_path.encode("utf-8") + b"\x00"
    arch = b"nanbeige"
    with open(gidx_path, "wb") as f:
        f.write(b"GIDX")
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<I", len(path_bytes)))
        f.write(path_bytes)
        eps_bits = struct.unpack("<I", struct.pack("<f", eps))[0]
        f.write(struct.pack(
            "<12I",
            dim, ffn, head_dim, n_heads, n_kv, eps_bits, layers,
            0, 0, 0, vocab, 0,  # ec, eu, ffn_exp, vocab, is_moe
        ))
        # v2 extension: arch_len, arch, moe_ext (4 u32), nt
        f.write(struct.pack("<I", len(arch)))
        f.write(arch)
        f.write(struct.pack("<4I", 0, 0, 0, 0))
        f.write(struct.pack("<I", len(tensor_records)))
        for name, dims, abs_off, n_elems, gtype in tensor_records:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<QQI", abs_off, n_elems, gtype))
    print("GIDX", gidx_path, os.path.getsize(gidx_path), "bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_gguf")
    ap.add_argument("--quant", default="Q8_0", choices=["Q8_0", "BF16", "F32"])
    ap.add_argument("--gidx", default="")
    ap.add_argument("--key", default="nanbeige43-3b")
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
    assert int(cfg.get("num_loops", 1)) == 2, "expected num_loops=2"

    handles = open_shards(args.model_dir)
    mapping = build_mapping(layers)
    order = build_order(layers)
    specs = []
    for snapname in order:
        dims, gtype, n_elems, nbytes, is_2d = tensor_spec(
            snapname, dim, ffn, head_dim, n_heads, n_kv, vocab, args.quant
        )
        specs.append((snapname, dims, gtype, n_elems, nbytes, is_2d))

    metadata = build_metadata(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab)
    tensor_infos = []
    rel_off = 0
    for name, dims, gtype, _n, nbytes, _is2d in specs:
        tensor_infos.append((name, dims, gtype, rel_off))
        rel_off += align_up(nbytes)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_gguf)), exist_ok=True)
    t0 = time.time()
    with open(args.out_gguf, "wb") as fout:
        write_gguf_header(fout, metadata, tensor_infos)
        header_end = fout.tell()
        data_start = align_up(header_end)
        fout.write(b"\x00" * (data_start - header_end))
        records = []
        for i, (name, dims, gtype, n_elems, nbytes, is_2d) in enumerate(specs):
            abs_off = data_start + tensor_infos[i][3]
            if fout.tell() != abs_off:
                raise SystemExit(
                    f"offset drift at {name}: pos={fout.tell()} expected={abs_off}"
                )
            t = find_tensor(handles, mapping[name])
            if int(t.numel()) != n_elems:
                raise SystemExit(
                    f"shape mismatch {name}: tensor numel={t.numel()} expected={n_elems} "
                    f"dims={dims}"
                )
            write_payload(fout, t, name, args.quant, nbytes)
            del t
            pad = align_up(fout.tell()) - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)
            records.append((name, dims, abs_off, n_elems, gtype))
            if (i + 1) % 10 == 0 or i + 1 == len(specs):
                print(
                    f"wrote {i+1}/{len(specs)} {name} dims={dims} type={gtype} "
                    f"bytes={nbytes} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    gidx_path = args.gidx if args.gidx else (os.path.splitext(args.out_gguf)[0] + ".gidx")
    write_gidx(
        gidx_path, args.out_gguf,
        (dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab),
        records, args.key,
    )
    spec = build_spec(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab)
    side = gidx_path + ".spec.json"
    with open(side, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("SPEC_SIDECAR", side, flush=True)
    print(
        f"DONE gguf={args.out_gguf} bytes={os.path.getsize(args.out_gguf)} "
        f"gidx={gidx_path} quant={args.quant} total_s={time.time()-t0:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
