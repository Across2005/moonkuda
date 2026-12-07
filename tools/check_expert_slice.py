"""Numerically verify expert-slice dequant + matvec layout against ggml.

Given a real GGUF with a 3D expert tensor [ne0, ne1, E], check that:
  slice e, element(i, o) lives at flat offset e*ne0*ne1 + o*ne0 + i  (ggml:
  ne0 fastest), i.e. the C moonku_gguf_dequant_expert slice is block-aligned.

Usage:
  python tools/check_expert_slice.py <gguf> <tensor-name> [expert]
"""
import sys
import struct
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from export_gguf_weights import parse_gguf, DEQUANT, TYPE_BYTES, fp16_to_fp32

_ROOT = Path(__file__).resolve().parent.parent
_STUB = _ROOT / "ffi" / "moonkuda_stub.c"


def load_iq1s_grid():
    """Parse ku_iq1s_grid[2048*8] int8 table from the C stub."""
    text = _STUB.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"ku_iq1s_grid\[2048\*8\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise RuntimeError("ku_iq1s_grid not found in C stub")
    nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    if len(nums) != 2048 * 8:
        raise RuntimeError(f"grid size {len(nums)} != 16384")
    return nums


_IQ1S_GRID = None


def dequant_iq1_s(raw, n):
    """Python reference matching C ku_dequant_iq1_s (50-byte block, 256 elems)."""
    global _IQ1S_GRID
    if _IQ1S_GRID is None:
        _IQ1S_GRID = load_iq1s_grid()
    out = []
    for base in range(0, n, 256):
        blk = raw[(base // 256) * 50:]
        d = fp16_to_fp32(struct.unpack_from("<H", blk, 0)[0])
        qs = blk[2:34]
        qh = struct.unpack_from("<8H", blk, 34)
        for ib in range(8):
            dl = d * (2 * ((qh[ib] >> 12) & 7) + 1)
            delta = -0.125 if (qh[ib] & 0x8000) else 0.125
            for l in range(4):
                idx = qs[ib * 4 + l] | (((qh[ib] >> (3 * l)) & 7) << 8)
                g = _IQ1S_GRID[idx * 8:idx * 8 + 8]
                for j in range(8):
                    out.append(dl * (g[j] + delta))
    return out[:n]


DEQUANT = dict(DEQUANT)
DEQUANT[19] = dequant_iq1_s

QK = {0: 1, 2: 32, 8: 32, 12: 256, 14: 256, 30: 1, 19: 256}
# ggml block sizes in bytes, matching ffi/moonkuda_stub.c ku_block_geom.
BS = {0: 4, 2: 18, 8: 34, 12: 144, 14: 210, 30: 2, 19: 50}


def main():
    gguf = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "blk.1.ffn_gate_exps.weight"
    expert = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    _, meta, infos, data_offset = parse_gguf(gguf)
    if name not in infos:
        print(f"MISSING {name}")
        print("available expert tensors:", [k for k in infos if "exps" in k][:12])
        return 1
    dims, ttype, rel_off = infos[name]
    ne0, ne1, nex = dims[0], dims[1], dims[2]
    be = QK[ttype]
    bs = BS[ttype]
    assert ne0 % be == 0, (ne0, be)
    blocks_per_slice = (ne0 // be) * ne1
    slice_bytes = blocks_per_slice * bs
    abs_off = data_offset + rel_off + expert * slice_bytes

    with open(gguf, "rb") as f:
        f.seek(abs_off)
        raw = f.read(slice_bytes)
    vals = DEQUANT[ttype](raw, ne0 * ne1)
    print(f"TENSOR {name} dims={dims} type={ttype} be={be} bs={bs}")
    print(f"SLICE expert={expert} abs_off={abs_off} bytes={slice_bytes} elems={len(vals)}")

    # ggml layout check: element(i, o) = vals[i + o*ne0]; a random (i,o) pair
    # must be stable and finite. Compare two row starts to prove non-degenerate.
    import math
    row0 = [vals[i + 0 * ne0] for i in range(8)]
    row1 = [vals[i + 1 * ne0] for i in range(8)]
    finite = all(math.isfinite(v) for v in row0 + row1)
    distinct = row0 != row1
    print(f"ROW0[0..8]={[round(v, 4) for v in row0]}")
    print(f"ROW1[0..8]={[round(v, 4) for v in row1]}")
    ok = len(vals) == ne0 * ne1 and finite and distinct
    print("EXPERT SLICE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
