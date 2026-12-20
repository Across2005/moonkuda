"""Regenerate the tiny Nanbeige Q8_0 GGUF/GIDX test fixture.

Reads tests/fixtures/nanbeige_tiny.bin (+ .idx, the F32 MKW1 fixture) and
writes:
  tests/fixtures/nanbeige_tiny_q8_0.gguf
  tests/fixtures/nanbeige_tiny_q8_0.gidx
  tests/fixtures/nanbeige_tiny_q8_0.gidx.spec.json

Quantization uses the same gguf-py Q8_0 path as tools/export_nanbeige_gguf.py.
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MOD = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(MOD, "..", "..", "src", "llama.cpp-fork", "gguf-py"))

import gguf
from gguf.constants import GGMLQuantizationType as GT
from gguf.quants import quantize as gguf_quantize
from export_nanbeige_gguf import (
    align_up,
    build_metadata,
    write_gidx,
    write_gguf_header,
)


def main():
    bin_path = os.path.join(MOD, "tests/fixtures/nanbeige_tiny.bin")
    idx_path = bin_path + ".idx"
    out_gguf = "tests/fixtures/nanbeige_tiny_q8_0.gguf"
    out_gidx = "tests/fixtures/nanbeige_tiny_q8_0.gidx"
    spec_src = bin_path + ".spec.json"
    spec_dst = out_gidx + ".spec.json"

    blob = open(bin_path, "rb").read()
    assert blob[:4] == b"MKW1"
    _ver, klen = struct.unpack_from("<II", blob, 4)
    key = blob[12:12 + klen].decode()
    hp = 12 + klen
    dim, ffn, head_dim, n_heads, n_kv = struct.unpack_from("<iiiii", blob, hp)
    eps = struct.unpack_from("<f", blob, hp + 20)[0]
    layers = struct.unpack_from("<i", blob, hp + 24)[0]
    spec = json.load(open(spec_src, encoding="utf-8"))
    vocab = int(spec["common"]["vocab"])

    idx = open(idx_path, "rb").read()
    pos = 0
    records = []
    while pos < len(idx):
        nl = struct.unpack_from("<I", idx, pos)[0]; pos += 4
        name = idx[pos:pos + nl].decode(); pos += nl
        nd = struct.unpack_from("<I", idx, pos)[0]; pos += 4
        dims = list(struct.unpack_from("<" + "Q" * nd, idx, pos)); pos += 8 * nd
        off, n = struct.unpack_from("<QQ", idx, pos); pos += 16
        records.append((name, dims, off, n))

    cfg = {
        "num_loops": 2,
        "rope_theta": 120000000.0,
        "skip_loop_final_norm": False,
        "max_position_embeddings": 64,
    }
    metadata = build_metadata(cfg, dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab)
    tensor_infos = []
    payloads = {}
    rel_off = 0
    for name, dims, off, n in records:
        if len(dims) == 1:
            gtype = 0
            nbytes = n * 4
        else:
            gtype = 8
            assert dims[0] % 32 == 0, (name, dims)
            nbytes = (n // 32) * 34
        payloads[name] = (off, n, nbytes)
        tensor_infos.append((name, dims, gtype, rel_off))
        rel_off += align_up(nbytes)

    out_gguf_abs = os.path.join(MOD, out_gguf)
    with open(out_gguf_abs, "wb") as fout:
        write_gguf_header(fout, metadata, tensor_infos)
        header_end = fout.tell()
        data_start = align_up(header_end)
        fout.write(b"\x00" * (data_start - header_end))
        records_out = []
        for name, dims, gtype, rel in tensor_infos:
            off, n, nbytes = payloads[name]
            abs_off = data_start + rel
            assert fout.tell() == abs_off, (name, fout.tell(), abs_off)
            raw = blob[off:off + n * 4]
            vals = np.frombuffer(raw, dtype="<f4")
            if len(dims) == 1:
                b = vals.astype("<f4", copy=False).tobytes()
            else:
                rows = vals.reshape(dims[1], dims[0]).astype(np.float32, copy=False)
                q = gguf_quantize(np.ascontiguousarray(rows), GT.Q8_0)
                b = np.ascontiguousarray(q).tobytes()
            assert len(b) == nbytes, (name, len(b), nbytes)
            fout.write(b)
            pad = align_up(fout.tell()) - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)
            records_out.append((name, dims, abs_off, n, gtype))

    out_gidx_abs = os.path.join(MOD, out_gidx)
    write_gidx(
        out_gidx_abs, out_gguf,
        (dim, ffn, head_dim, n_heads, n_kv, eps, layers, vocab),
        records_out, key,
    )
    with open(os.path.join(MOD, spec_dst), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("TINY Q8 FIXTURE DONE", out_gguf_abs, os.path.getsize(out_gguf_abs),
          out_gidx_abs, os.path.getsize(out_gidx_abs))


if __name__ == "__main__":
    main()
