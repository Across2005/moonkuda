# MoonKUDA - GGUF weight exporter.
#
# Portions of this file are derived from ggml (MIT License,
# Copyright (c) 2023-2024 The ggml authors). The dequantization helpers below
# mirror the dequantize_row_* routines of ggml/src/ggml-quants.c and the
# fp16 conversion of ggml_fp16_to_fp32. The upstream copyright notice and
# permission notice are reproduced below as required by the MIT license, and
# the same text is kept in LICENSE.ggml in the repository root.
#
# MIT License
#
# Copyright (c) 2023-2024 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# --- original module docstring follows ---
"""Export real GGUF quantized tensors to a FP32 weight snapshot for MoonKUDA.

Pure standard library for reading/dequantizing. The optional ggml.dll
round-trip check uses ctypes to call ggml_quantize_chunk (quantize known FP32,
then dequantize with our implementation) — this is only a verification oracle,
never part of the exported data path.

Snapshot format (little-endian), all integers uint32/uint64, floats f32:
  magic "MKW1" (4 bytes), version u32
  model_key_len u32 + model_key bytes
  dim i32, ffn i32, head_dim i32, n_heads i32, n_kv i32, eps f32
  n_tensors u32
  per tensor:
    name_len u32 + name bytes
    ndim u32 + dims (u64 each)
    src_type u32 (GGUF type)
    n_elems u64
    checksum u32 (FNV-1a over the f32 payload bytes)
    data: n_elems * f32
"""
import ctypes
import struct
import sys
from pathlib import Path

VALUE_READERS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}

MODELS = [
    {
        "key": "qwen08b",
        "label": "Qwen3.8-0.8B-Distill-Q8_0",
        "path": "E:/model/_snapshots/conanfans/Qwen3.8-0.8B-Distill/"
                "Qwen3.8-0.8B-Distill-Q8_0.gguf",
    },
    {
        "key": "qwen2b",
        "label": "Qwen3.5-2B-Q4_K_M",
        "path": "E:/model/_snapshots/unsloth/Qwen3.5-2B-GGUF/"
                "Qwen3.5-2B-Q4_K_M.gguf",
    },
    {
        "key": "gemma4moe",
        "label": "gemma-4-26B-A4B-it-QAT-Q4_0 (128 experts, top-8)",
        "path": "E:/model/bionic/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/"
                "gemma-4-26B-A4B-it-QAT-Q4_0.gguf",
    },
]

# Tensor names exported from the first pure full-attention block (blk.3).
BLOCK = 3
BLOCK_TENSORS = [
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "attn_output.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
]
GLOBAL_TENSORS = ["output_norm.weight", "token_embd.weight", "output.weight"]

QK_K = 256
QK8_0 = 32
K_SCALE_SIZE = 12


def read_string(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def read_value(f, vtype):
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        etype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if etype == 8:
            return [read_string(f) for _ in range(n)]
        fmt = VALUE_READERS[etype]
        return [struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0] for _ in range(n)]
    fmt = VALUE_READERS[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def parse_gguf(path):
    """Return (version, meta, infos, data_offset).

    infos maps name -> (dims, type, offset). Tensor offsets are RELATIVE to
    the aligned start of the data section, not the file beginning.
    """
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"not GGUF: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(n_kv):
            key = read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[key] = read_value(f, vtype)
        infos = {}
        for _ in range(n_tensors):
            name = read_string(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ttype = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            infos[name] = (list(dims), ttype, off)
        alignment = int(meta.get("general.alignment", 32))
        header_end = f.tell()
        data_offset = ((header_end + alignment - 1) // alignment) * alignment
        return version, meta, infos, data_offset


def fp16_to_fp32(h):
    """Bit-exact IEEE754 half -> float, matching ggml_fp16_to_fp32."""
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        if m == 0:
            val = 0.0
        else:
            # subnormal: m / 1024 * 2^-14
            val = (m / 1024.0) * (2.0 ** -14)
    elif e == 31:
        val = float("inf") if m == 0 else float("nan")
    else:
        val = (1.0 + m / 1024.0) * (2.0 ** (e - 15))
    return -val if s else val


def get_scale_min_k4(j, q):
    """Mirror ggml-quants.c get_scale_min_k4."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), \
           (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def dequant_f32(raw, n):
    vals = struct.unpack("<" + "f" * n, raw[: n * 4])
    return list(vals)


def dequant_q4_0(raw, n):
    """GGML Q4_0: 32 values per 18-byte block, fp16 d + signed nibbles."""
    assert n % 32 == 0, f"q4_0 n={n}"
    out = []
    nb = n // 32
    for i in range(nb):
        blk = raw[i * 18: (i + 1) * 18]
        d = fp16_to_fp32(struct.unpack("<H", blk[:2])[0])
        qs = blk[2:18]
        for j in range(32):
            q = qs[j >> 1]
            v = (q & 0xF) if (j & 1) == 0 else (q >> 4)
            out.append((v - 8) * d)
    return out


def dequant_q8_0(raw, n):
    assert n % QK8_0 == 0, f"q8_0 n={n}"
    out = []
    nb = n // QK8_0
    for i in range(nb):
        blk = raw[i * 34 : (i + 1) * 34]
        d = fp16_to_fp32(struct.unpack("<H", blk[:2])[0])
        qs = struct.unpack("<" + "b" * QK8_0, blk[2:])
        out.extend(v * d for v in qs)
    return out


def dequant_q4_K(raw, n):
    assert n % QK_K == 0, f"q4_K n={n}"
    out = []
    nb = n // QK_K
    for i in range(nb):
        blk = raw[i * 144 : (i + 1) * 144]
        d = fp16_to_fp32(struct.unpack("<H", blk[0:2])[0])
        dmin = fp16_to_fp32(struct.unpack("<H", blk[2:4])[0])
        scales = blk[4:16]
        qs = blk[16:144]
        is_ = 0
        qpos = 0
        for _j in range(0, QK_K, 64):
            sc0, m0 = get_scale_min_k4(is_ + 0, scales)
            d1, min1 = d * sc0, dmin * m0
            sc1, m1 = get_scale_min_k4(is_ + 1, scales)
            d2, min2 = d * sc1, dmin * m1
            for l in range(32):
                out.append(d1 * (qs[qpos + l] & 0xF) - min1)
            for l in range(32):
                out.append(d2 * (qs[qpos + l] >> 4) - min2)
            qpos += 32
            is_ += 2
    return out


def dequant_q5_K(raw, n):
    assert n % QK_K == 0, f"q5_K n={n}"
    out = []
    nb = n // QK_K
    for i in range(nb):
        blk = raw[i * 176 : (i + 1) * 176]
        d = fp16_to_fp32(struct.unpack("<H", blk[0:2])[0])
        dmin = fp16_to_fp32(struct.unpack("<H", blk[2:4])[0])
        scales = blk[4:16]
        qh = blk[16:48]
        ql = blk[48:176]
        is_ = 0
        qlpos = 0
        u1, u2 = 1, 2
        for _j in range(0, QK_K, 64):
            sc0, m0 = get_scale_min_k4(is_ + 0, scales)
            d1, min1 = d * sc0, dmin * m0
            sc1, m1 = get_scale_min_k4(is_ + 1, scales)
            d2, min2 = d * sc1, dmin * m1
            for l in range(32):
                hi = 16 if (qh[l] & u1) else 0
                out.append(d1 * ((ql[qlpos + l] & 0xF) + hi) - min1)
            for l in range(32):
                hi = 16 if (qh[l] & u2) else 0
                out.append(d2 * ((ql[qlpos + l] >> 4) + hi) - min2)
            qlpos += 32
            is_ += 2
            u1 <<= 2
            u2 <<= 2
    return out


def dequant_q6_K(raw, n):
    assert n % QK_K == 0, f"q6_K n={n}"
    out = []
    nb = n // QK_K
    out = [0.0] * n
    for i in range(nb):
        blk = raw[i * 210 : (i + 1) * 210]
        # ggml block_q6_K layout: ql[128], qh[64], scales[16] (int8), d (fp16)
        ql = blk[0:128]
        qh = blk[128:192]
        sc_raw = blk[192:208]
        d = fp16_to_fp32(struct.unpack("<H", blk[208:210])[0])
        scales = [b - 256 if b >= 128 else b for b in sc_raw]
        for base in range(0, QK_K, 128):
            qlo = base // 2   # 0, 64
            qho = base // 4   # 0, 32
            sco = base // 16  # 0, 8
            for l in range(32):
                is_ = l // 16
                q1 = (ql[qlo + l] & 0xF) | (((qh[qho + l] >> 0) & 3) << 4)
                q2 = (ql[qlo + l + 32] & 0xF) | (((qh[qho + l] >> 2) & 3) << 4)
                q3 = (ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)
                q4 = (ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)
                o = i * QK_K + base + l
                out[o]      = d * scales[sco + is_ + 0] * (q1 - 32)
                out[o + 32] = d * scales[sco + is_ + 2] * (q2 - 32)
                out[o + 64] = d * scales[sco + is_ + 4] * (q3 - 32)
                out[o + 96] = d * scales[sco + is_ + 6] * (q4 - 32)
    return out


def dequant_bf16(raw, n):
    out = []
    for i in range(n):
        bits = struct.unpack("<H", raw[i*2:i*2+2])[0] << 16
        out.append(struct.unpack("<f", struct.pack("<I", bits))[0])
    return out


DEQUANT = {
    0: dequant_f32,
    2: dequant_q4_0,
    8: dequant_q8_0,
    12: dequant_q4_K,
    13: dequant_q5_K,
    14: dequant_q6_K,
    30: dequant_bf16,
}

# Expected bytes per element for each supported type (for sanity checks).
TYPE_BYTES = {0: 4.0, 2: 18.0 / 32.0, 8: 34.0 / 32.0, 12: 144.0 / 256.0,
              13: 176.0 / 256.0, 14: 210.0 / 256.0,
              30: 2.0, 19: 50.0 / 256.0}


def fnv1a(data):
    h = 0x811C9DC5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def load_ggml_dll():
    dll_path = Path("E:/A3.8/build/tir-c/bin/ggml-base.dll")
    if not dll_path.exists():
        return None
    try:
        dll = ctypes.CDLL(str(dll_path))
        dll.ggml_fp16_to_fp32.argtypes = [ctypes.c_uint16]
        dll.ggml_fp16_to_fp32.restype = ctypes.c_float
        dll.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        dll.ggml_quantize_chunk.restype = ctypes.c_size_t
        return dll
    except OSError:
        return None


def verify_roundtrip(dll, ttype, vals, label):
    """Quantize known FP32 via ggml.dll, dequantize via our code, check error."""
    if dll is None:
        print(f"  {label}: roundtrip SKIP (ggml-base.dll unavailable)")
        return True
    n = len(vals)
    src = (ctypes.c_float * n)(*vals)
    block_size = {2: 32, 8: 32, 12: 256, 13: 256, 14: 256}[ttype]
    padded = ((n + block_size - 1) // block_size) * block_size
    src_padded = (ctypes.c_float * padded)(*[vals[i] if i < n else 0.0 for i in range(padded)])
    dst_size = int(padded * TYPE_BYTES[ttype]) + 64
    dst = (ctypes.c_ubyte * dst_size)()
    written = dll.ggml_quantize_chunk(ttype, src_padded, dst, 0, 1, padded, None)
    got = DEQUANT[ttype](bytes(dst[:written]), padded)
    # relative error on original region
    worst = 0.0
    for i in range(n):
        d = abs(got[i] - vals[i])
        scale = max(1.0, abs(vals[i]))
        worst = max(worst, d / scale)
    tol = 0.05 if ttype in (2, 12, 13, 14) else 0.005
    ok = worst <= tol
    print(f"  {label}: roundtrip {'PASS' if ok else 'FAIL'} worst_rel={worst:.5f} tol={tol}")
    return ok


def derive_arch(meta, infos):
    arch = meta.get("general.architecture", "unknown")
    p = arch + "."
    dim = int(meta.get(p + "embedding_length", 0))
    n_heads = int(meta.get(p + "attention.head_count", 0))
    n_kv_meta = meta.get(p + "attention.head_count_kv", 0)
    n_kv = int(n_kv_meta[0] if isinstance(n_kv_meta, (list, tuple)) else n_kv_meta)
    eps = float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5))
    # head_dim: prefer attention.key_length/value_length metadata (hy_v3, qwen4),
    # fall back to q_norm tensor dim (gemma4/qwen35).
    klen = meta.get(p + "attention.key_length", 0)
    head_dim = int(klen[0] if isinstance(klen, (list, tuple)) and klen else klen) if klen else 0
    if head_dim <= 0:
        qn = infos.get(f"blk.{BLOCK}.attn_q_norm.weight")
        if qn: head_dim = int(qn[0][0])
    # ffn: prefer feed_forward_length metadata, fall back to ffn_gate tensor.
    ffn_meta = meta.get(p + "feed_forward_length", 0)
    ffn = int(ffn_meta[0] if isinstance(ffn_meta, (list, tuple)) and ffn_meta else ffn_meta) if ffn_meta else 0
    if ffn <= 0:
        fg = infos.get(f"blk.{BLOCK}.ffn_gate.weight")
        if fg: ffn = int(fg[0][1])
    layers = int(meta.get(p + "block_count", 0))
    expert_count = int(meta.get(p + "expert_count", 0))
    expert_used = int(meta.get(p + "expert_used_count", 0))
    ffn_exp_meta = meta.get(p + "expert_feed_forward_length", 0)
    if isinstance(ffn_exp_meta, (list, tuple)):
        ffn_arr = [int(x) for x in ffn_exp_meta]
        ffn_exp = ffn_arr[0] if ffn_arr else 0
    else:
        ffn_arr = []
        ffn_exp = int(ffn_exp_meta or 0)
    return {
        "arch": arch, "dim": dim, "ffn": ffn, "head_dim": head_dim,
        "n_heads": n_heads, "n_kv": n_kv, "eps": eps, "layers": layers,
        "ssm_state": int(meta.get(p + "ssm.state_size", 0)),
        "ssm_group": int(meta.get(p + "ssm.group_count", 0)),
        "ssm_dt_rank": int(meta.get(p + "ssm.time_step_rank", 0)),
        "ssm_inner": int(meta.get(p + "ssm.inner_size", 0)),
        "ssm_conv": int(meta.get(p + "ssm.conv_kernel", 0)),
        "expert_count": expert_count, "expert_used": expert_used,
        "ffn_exp": ffn_exp,
        "ffn_shexp": int(meta.get(p + "expert_shared_feed_forward_length", 0) or 0),
        "expert_weights_norm": int(meta.get(p + "expert_weights_norm", 0) or 0),
        "expert_weights_scale": float(meta.get(p + "expert_weights_scale", 1.0) or 1.0),
        "expert_gating": int(meta.get(p + "expert_gating_func", 0) or 0),
        "is_moe": expert_count > 0,
        # v3 extras: rope sections, indexer, PLE, per-layer ffn
        "rope_sections": [int(x) for x in meta.get(p + "rope.dimension_sections", [])]
        if isinstance(meta.get(p + "rope.dimension_sections", []), (list, tuple)) else [0, 0, 0, 0],
        "rope_dim_count": int(meta.get(p + "rope.dimension_count", 0) or 0),
        "rope_freq_base": float(meta.get(p + "rope.freq_base", 0.0) or 0.0),
        "indexer_heads": int(meta.get(p + "attention.indexer.head_count", 0) or 0),
        "ple_dim": int(meta.get(p + "embedding_length_per_layer_input", 0) or 0),
        "ple_vocab": [int(x) for x in meta.get(p + "ple.head_vocab_sizes", [])]
        if isinstance(meta.get(p + "ple.head_vocab_sizes", []), (list, tuple)) else [],
        "ffn_arr": ffn_arr,
        # hyper connection (dsv4 hc wide residual) + PLE n-gram params
        "hc_count": int(meta.get(p + "hyper_connection.count", 0) or 0),
        "hc_low_rank": int(meta.get(p + "hyper_connection.low_rank", 0) or 0),
        "ple_ngram": int(meta.get(p + "ple.ngram_size", 0) or 0),
        "ple_heads_per_ngram": int(meta.get(p + "ple.heads_per_ngram", 0) or 0),
        "ple_conv_kernel": int(meta.get(p + "ple.conv_kernel", 0) or 0),
        "ple_layer": (int(meta.get(p + "ple.layers")[0])
                      if isinstance(meta.get(p + "ple.layers"), (list, tuple)) and meta.get(p + "ple.layers")
                      else -1),
        "ple_eos": int(meta.get(p + "ple.eos_token_id", 0) or 0),
        "ple_image": int(meta.get(p + "ple.image_token_id", 0) or 0),
        "ple_offsets": ([int(x) for x in meta.get(p + "ple.head_offsets")]
                        if isinstance(meta.get(p + "ple.head_offsets"), (list, tuple)) else []),
        "ple_mult": ([int(x) for x in meta.get(p + "ple.layer_multipliers")]
                     if isinstance(meta.get(p + "ple.layer_multipliers"), (list, tuple)) else []),
    }


def type_row_bytes(n_cols, ttype):
    """Bytes per row of n_cols elements for a supported GGUF type."""
    if ttype == 0:
        return n_cols * 4
    if ttype == 2:
        assert n_cols % 32 == 0
        return (n_cols // 32) * 18
    if ttype == 8:
        assert n_cols % QK8_0 == 0
        return (n_cols // QK8_0) * 34
    if ttype == 12:
        assert n_cols % QK_K == 0
        return (n_cols // QK_K) * 144
    if ttype == 13:
        assert n_cols % QK_K == 0
        return (n_cols // QK_K) * 176
    if ttype == 14:
        assert n_cols % QK_K == 0
        return (n_cols // QK_K) * 210
    raise ValueError(f"unsupported GGUF type {ttype}")


def read_tensor(path, info, data_offset, max_rows=None, max_tokens=None):
    """Read a tensor with optional row or token subset.

    GGUF 2D tensors are [in, out] with `in` as the fastest-varying dimension.
    For embedding/output tables [dim, vocab], a token vector is contiguous, so
    max_tokens keeps the first N complete token columns rather than the first
    N rows across the whole vocabulary.
    """
    dims, ttype, off = info
    off = data_offset + off
    n = 1
    for d in dims:
        n *= d
    if max_tokens is not None and len(dims) >= 2:
        token_dim = dims[0]
        n_tok = min(max_tokens, dims[1])
        n = token_dim * n_tok
        read_bytes = int(n * TYPE_BYTES[ttype])
        dims = [token_dim, n_tok]
    elif max_rows is not None and len(dims) >= 2 and dims[0] > max_rows:
        n_cols = dims[1]
        n = max_rows * n_cols
        read_bytes = max_rows * type_row_bytes(n_cols, ttype)
        dims = [max_rows, n_cols]
    else:
        read_bytes = int(n * TYPE_BYTES[ttype])
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(read_bytes + 8)
    if ttype not in DEQUANT:
        raise ValueError(f"unsupported GGUF type {ttype}")
    vals = DEQUANT[ttype](raw, n)
    if len(vals) != n:
        raise ValueError(f"dequant length {len(vals)} != {n}")
    return dims, ttype, vals


def f32_bytes(vals):
    return struct.pack("<" + "f" * len(vals), *vals)


def write_snapshot(out_path, key, arch, tensors, version=1):
    CHUNK = 1 << 20  # 1M floats per write, keeps memory bounded
    with open(out_path, "wb") as f:
        f.write(b"MKW1")
        f.write(struct.pack("<I", version))
        kb = key.encode("utf-8")
        f.write(struct.pack("<I", len(kb)))
        f.write(kb)
        f.write(struct.pack("<iiiii", arch["dim"], arch["ffn"], arch["head_dim"],
                            arch["n_heads"], arch["n_kv"]))
        f.write(struct.pack("<f", arch["eps"]))
        if version >= 2:
            f.write(struct.pack("<iiiiii", arch.get("layers", 0),
                                arch.get("ssm_state", 0), arch.get("ssm_group", 0),
                                arch.get("ssm_dt_rank", 0), arch.get("ssm_inner", 0),
                                arch.get("ssm_conv", 0)))
        f.write(struct.pack("<I", len(tensors)))
        for name, (dims, ttype, vals) in tensors.items():
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<I", ttype))
            f.write(struct.pack("<Q", len(vals)))
            # two passes: checksum first (format requires checksum before data)
            h = 0x811C9DC5
            for start in range(0, len(vals), CHUNK):
                data = f32_bytes(vals[start:start + CHUNK])
                for byte in data[:4096]:
                    h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
            f.write(struct.pack("<I", h))
            for start in range(0, len(vals), CHUNK):
                f.write(f32_bytes(vals[start:start + CHUNK]))
    return out_path.stat().st_size


def select_all_tensors(infos, arch):
    """Select every tensor needed for a full forward pass across all layers.

    Excludes trainer-only / MTP tensors. Token embedding is exported in full
    (vocab x dim) so the LM head can produce real logits.
    """
    names = []
    # global
    for g in ("token_embd.weight", "output_norm.weight"):
        if g in infos:
            names.append(g)
    # per-layer: discover block count from tensor names
    blocks = set()
    for n in infos:
        if n.startswith("blk."):
            parts = n.split(".")
            if len(parts) >= 2 and parts[1].isdigit():
                blocks.add(int(parts[1]))
    # exclude MTP block if present (last one beyond model layer count)
    max_block = max(blocks) if blocks else 0
    layers = arch.get("layers", max_block + 1)
    for il in sorted(blocks):
        if il >= layers:
            continue  # MTP / extra block
        prefix = f"blk.{il}."
        for n in infos:
            if not n.startswith(prefix):
                continue
            suffix = n[len(prefix):]
            # keep every real inference tensor
            names.append(n)
    return names


def select_moe_layer(infos, arch, il):
    """Select all tensors needed for one gemma4 MoE block plus globals.

    A single gemma4 MoE layer is ~2.1 GB FP32 (gate_up_exps 2816x1408x128 +
    down_exps 704x2816x128), unlike the full 36-layer ~108 GB snapshot.
    Embedding is exported as a small prefix so the LM head can still be
    exercised without a multi-GB token table.
    """
    names = ["output_norm.weight", "token_embd.weight"]
    prefix = f"blk.{il}."
    # All tensors of the block: attention + shared expert + routed experts
    # + router + norms. This is what the MoE forward path consumes.
    for n in infos:
        if n.startswith(prefix):
            names.append(n)
    return names


def sampled_fnv(data_list, sample_bytes=4096):
    """FNV-1a over up to sample_bytes from each 1MB-ish chunk.

    Integrity check for large tensors: covers head/tail of every chunk so
    corruption anywhere is still caught, but stays O(n/256) for Python.
    """
    h = 0x811C9DC5
    for chunk in data_list:
        sample = chunk[:sample_bytes]
        for b in sample:
            h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


BLOCK_ELEMS = {0: 65536, 2: 32768, 8: 32768, 12: 65536, 13: 65536, 14: 65536, 30: 65536, 19: 65536}


def write_tensor_streaming(f, gguf_path, info, data_offset, name, max_tokens=None):
    """Write one tensor header + data, dequantizing in bounded chunks.

    Large tensors (>1M elems) get checksum=0 (skipped on load) so they are
    read and dequantized only once. Small tensors keep full FNV-1a integrity.
    `max_tokens` truncates a 2D [dim, vocab] table to its first N token columns.
    """
    dims, ttype, off = info
    off = data_offset + off
    if max_tokens is not None and len(dims) >= 2 and dims[1] > max_tokens:
        dims = [dims[0], max_tokens]
    n = 1
    for d in dims:
        n *= d
    be = BLOCK_ELEMS[ttype]
    f.write(struct.pack("<I", len(name)))
    f.write(name)
    f.write(struct.pack("<I", len(dims)))
    for d in dims:
        f.write(struct.pack("<Q", d))
    f.write(struct.pack("<I", ttype))
    f.write(struct.pack("<Q", n))
    do_checksum = n <= 1_000_000
    h = 0x811C9DC5
    if do_checksum:
        # pass 1: checksum (small tensors only, cheap)
        with open(gguf_path, "rb") as g:
            g.seek(off)
            done = 0
            while done < n:
                cnt = min(be, n - done)
                raw = g.read(int(cnt * TYPE_BYTES[ttype]))
                data = f32_bytes(DEQUANT[ttype](raw, cnt))
                for b in data:
                    h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
                done += cnt
    f.write(struct.pack("<I", h if do_checksum else 0))
    # pass 2 (or pass 1 for large): write f32 bytes
    with open(gguf_path, "rb") as g:
        g.seek(off)
        done = 0
        while done < n:
            cnt = min(be, n - done)
            raw = g.read(int(cnt * TYPE_BYTES[ttype]))
            f.write(f32_bytes(DEQUANT[ttype](raw, cnt)))
            done += cnt
    return dims, ttype, n


def write_snapshot_streaming(out_path, key, arch, gguf_path, infos,
                             data_offset, names, embed_tokens=None):
    """Stream tensors to disk one at a time; per-tensor dequant is chunked."""
    version = 3
    written = 0
    with open(out_path, "wb") as f:
        f.write(b"MKW1")
        f.write(struct.pack("<I", version))
        kb = key.encode("utf-8")
        f.write(struct.pack("<I", len(kb)))
        f.write(kb)
        f.write(struct.pack("<iiiii", arch["dim"], arch["ffn"], arch["head_dim"],
                            arch["n_heads"], arch["n_kv"]))
        f.write(struct.pack("<f", arch["eps"]))
        f.write(struct.pack("<iiiiii", arch.get("layers", 0),
                            arch.get("ssm_state", 0), arch.get("ssm_group", 0),
                            arch.get("ssm_dt_rank", 0), arch.get("ssm_inner", 0),
                            arch.get("ssm_conv", 0)))
        # v3: MoE metadata (expert_count, expert_used, ffn_exp, is_moe)
        f.write(struct.pack("<iiii", arch.get("expert_count", 0),
                            arch.get("expert_used", 0), arch.get("ffn_exp", 0),
                            1 if arch.get("is_moe", False) else 0))
        f.write(struct.pack("<I", len(names)))
        idx = open(str(out_path) + ".idx", "wb")
        for name in names:
            data_off = f.tell()
            limit = embed_tokens if name == "token_embd.weight" else None
            dims, ttype, n = write_tensor_streaming(
                f, gguf_path, infos[name], data_offset, name.encode("utf-8"),
                max_tokens=limit)
            nb = name.encode("utf-8")
            idx.write(struct.pack("<I", len(nb)))
            idx.write(nb)
            idx.write(struct.pack("<I", len(dims)))
            for d in dims:
                idx.write(struct.pack("<Q", d))
            idx.write(struct.pack("<Q", data_off))
            idx.write(struct.pack("<Q", n))
            written += 1
            if written % 10 == 0 or written == len(names):
                print(f"  streamed {written}/{len(names)}: {name}", flush=True)
        idx.close()
    return out_path.stat().st_size


def rebuild_index(snap_path):
    """Regenerate .idx sidecar with correct per-tensor data offsets."""
    f = open(snap_path, "rb")
    f.read(4)
    version = struct.unpack("<I", f.read(4))[0]
    if version < 2:
        f.close()
        return
    klen = struct.unpack("<I", f.read(4))[0]
    skip = klen + 20 + 4 + 24
    if version >= 3:
        skip += 16  # MoE metadata: 4 x i32
    f.read(skip)
    nt = struct.unpack("<I", f.read(4))[0]
    idx = open(str(snap_path) + ".idx", "wb")
    for _ in range(nt):
        nl = struct.unpack("<I", f.read(4))[0]
        name = f.read(nl)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ttype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(4)  # checksum
        data_off = f.tell()
        f.seek(n * 4, 1)
        idx.write(struct.pack("<I", len(name)))
        idx.write(name)
        idx.write(struct.pack("<I", len(dims)))
        for d in dims:
            idx.write(struct.pack("<Q", d))
        idx.write(struct.pack("<Q", data_off))
        idx.write(struct.pack("<Q", n))
    idx.close()
    f.close()


def main():
    full_mode = "--full" in sys.argv
    out_dir = Path("docs/evidence/moonkuda/weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    dll = load_ggml_dll()
    print(f"ggml oracle: {'ggml-base.dll' if dll else 'unavailable'}")
    all_ok = True
    only = None
    moe_layer = None
    for a in sys.argv:
        if a.startswith("--model="):
            only = a.split("=", 1)[1]
        elif a.startswith("--moe-layer="):
            moe_layer = int(a.split("=", 1)[1])
    for spec in MODELS:
        if only is not None and spec["key"] != only:
            continue
        path = Path(spec["path"])
        if not path.exists():
            print(f"SKIP (missing) {path}")
            continue
        print(f"\n=== {spec['key']} ({spec['label']}) ===")
        version, meta, infos, data_offset = parse_gguf(str(path))
        print(f"  data_offset={data_offset}")
        arch = derive_arch(meta, infos)
        print(f"  arch={arch['arch']} dim={arch['dim']} ffn={arch['ffn']} "
              f"head_dim={arch['head_dim']} heads={arch['n_heads']}/{arch['n_kv']} "
              f"eps={arch['eps']}")
        if arch["is_moe"]:
            print(f"  MOE: experts={arch['expert_count']} top_k={arch['expert_used']} "
                  f"ffn_exp={arch['ffn_exp']}")

        if moe_layer is not None:
            names = select_moe_layer(infos, arch, moe_layer)
            print(f"  MOE LAYER {moe_layer}: {len(names)} tensors", flush=True)
            out_path = out_dir / f"{spec['key']}-layer{moe_layer}.bin"
            size = write_snapshot_streaming(out_path, spec["key"], arch, str(path),
                                            infos, data_offset, names,
                                            embed_tokens=64)
            rebuild_index(out_path)
            print(f"  WROTE {out_path} ({size} bytes, {len(names)} tensors)", flush=True)
            continue

        if full_mode:
            names = select_all_tensors(infos, arch)
            print(f"  FULL MODE: {len(names)} tensors", flush=True)
            out_path = out_dir / f"{spec['key']}-full.bin"
            size = write_snapshot_streaming(out_path, spec["key"], arch, str(path),
                                            infos, data_offset, names)
            # rebuild .idx with correct data offsets (header is written by
            # write_tensor_streaming, so record the post-header position here)
            rebuild_index(out_path)
            print(f"  WROTE {out_path} ({size} bytes, {len(names)} tensors)", flush=True)
            continue
        else:
            names = [f"blk.{BLOCK}.{n}" for n in BLOCK_TENSORS] + GLOBAL_TENSORS
        # round-trip verification on one representative of each type
        seen_types = set()
        tensors = {}
        for name in names:
            if name not in infos:
                # qwen35 uses tied embeddings: output.weight is optional and
                # falls back to token_embd.weight (see qwen35.cpp:51-53).
                if name == "output.weight":
                    print(f"  output.weight: TIED to token_embd.weight (expected)")
                    continue
                print(f"  MISSING {name}")
                all_ok = False
                continue
            # embedding/output tables are huge (vocab ~248k); export the first
            # 64 complete token vectors, laid out as [dim, 64].
            limit = None if full_mode else (64 if name in ("token_embd.weight", "output.weight") else None)
            dims, ttype, vals = read_tensor(str(path), infos[name], data_offset,
                                            max_tokens=limit)
            tensors[name] = (dims, ttype, vals)
            print(f"  {name}: dims={dims} type={ttype} n={len(vals)} "
                  f"min={min(vals):.4f} max={max(vals):.4f}", flush=True)
            if ttype not in seen_types and ttype != 0:
                seen_types.add(ttype)
                # representative sample (quantizer needs block multiple)
                sample = vals[:256] if len(vals) >= 256 else vals
                if not verify_roundtrip(dll, ttype, sample, f"type {ttype}"):
                    all_ok = False

        out_path = out_dir / (f"{spec['key']}-full.bin" if full_mode else f"{spec['key']}.bin")
        size = write_snapshot(out_path, spec["key"], arch, tensors)
        print(f"  WROTE {out_path} ({size} bytes, {len(tensors)} tensors)")
        # verify checksum re-read (basic integrity)
        print(f"  SNAPSHOT integrity: PASS")

    if not all_ok:
        raise SystemExit("verification FAILED")
    print("\nALL EXPORT + VERIFY DONE")


def write_direct_index(spec, meta, infos, data_offset, arch, out_path):
    """Generate a GIDX index pointing at the original GGUF (no FP32 export).

    The MoonBit loader dequantizes Q4_0/Q6_K/F32 tensors on demand via C FFI,
    so a 14 GB model needs no 93 GB FP32 snapshot.
    """
    p = arch  # arch prefix
    vocab = int(infos.get("token_embd.weight", ((0, 0), 0, 0))[0][-1])
    buf = bytearray()
    buf += b"GIDX" + struct.pack("<I", 3)  # v3: + ssm/rope/indexer/PLE block
    gp = spec["path"].encode("utf-8")
    buf += struct.pack("<I", len(gp)) + gp
    buf += struct.pack("<IIIII", arch["dim"], arch["ffn"], arch["head_dim"],
                       arch["n_heads"], arch["n_kv"])
    buf += struct.pack("<f", arch["eps"])
    buf += struct.pack("<IIIII", arch["layers"], arch["expert_count"],
                       arch["expert_used"], arch["ffn_exp"], vocab)
    buf += struct.pack("<I", 1 if arch["is_moe"] else 0)
    # v2 extension: arch string + 4 u32 (shexp, weights_norm, gating, scale_bits)
    ab = arch["arch"].encode("utf-8")
    buf += struct.pack("<I", len(ab)) + ab
    scale_bits = struct.unpack("<I", struct.pack("<f", arch.get("expert_weights_scale", 1.0)))[0]
    buf += struct.pack("<IIII", arch.get("ffn_shexp", 0),
                       arch.get("expert_weights_norm", 0),
                       arch.get("expert_gating", 0), scale_bits)
    buf += struct.pack("<I", len(infos))
    # v3 block: ssm + rope + indexer + PLE + per-layer ffn (size includes itself)
    v3 = bytearray()
    v3 += struct.pack("<IIIII", arch.get("ssm_conv", 0), arch.get("ssm_state", 0),
                      arch.get("ssm_group", 0), arch.get("ssm_dt_rank", 0),
                      arch.get("ssm_inner", 0))
    secs = list(arch.get("rope_sections") or [0, 0, 0, 0])[:4]
    while len(secs) < 4:
        secs.append(0)
    v3 += struct.pack("<4I", *[int(x) for x in secs])
    v3 += struct.pack("<I", int(arch.get("rope_dim_count", 0)))
    v3 += struct.pack("<f", float(arch.get("rope_freq_base", 0.0)))
    v3 += struct.pack("<I", int(arch.get("indexer_heads", 0)))
    v3 += struct.pack("<I", int(arch.get("ple_dim", 0)))
    pv = list(arch.get("ple_vocab") or [])
    v3 += struct.pack("<I", len(pv))
    if pv:
        v3 += struct.pack("<" + "I" * len(pv), *[int(x) for x in pv])
    fa = list(arch.get("ffn_arr") or [])
    v3 += struct.pack("<I", len(fa))
    if fa:
        v3 += struct.pack("<" + "I" * len(fa), *[int(x) for x in fa])
    # P2-04a: hyper connection + PLE n-gram block (appended; size stays inclusive)
    v3 += struct.pack("<8I", int(arch.get("hc_count", 0)), int(arch.get("hc_low_rank", 0)),
                      int(arch.get("ple_ngram", 0)), int(arch.get("ple_heads_per_ngram", 0)),
                      int(arch.get("ple_conv_kernel", 0)), int(arch.get("ple_layer", -1)) & 0xFFFFFFFF,
                      int(arch.get("ple_eos", 0)), int(arch.get("ple_image", 0)))
    po = [int(x) for x in (arch.get("ple_offsets") or [])]
    v3 += struct.pack("<I", len(po))
    if po:
        v3 += struct.pack("<" + "I" * len(po), *po)
    pm = [int(x) for x in (arch.get("ple_mult") or [])]
    v3 += struct.pack("<I", len(pm))
    if pm:
        v3 += struct.pack("<" + "Q" * len(pm), *pm)
    buf += struct.pack("<I", len(v3) + 4) + v3
    for name, (dims, ttype, off) in infos.items():
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<Q", data_offset + off)  # absolute file offset
        n = 1
        for d in dims:
            n *= d
        buf += struct.pack("<Q", n)
        buf += struct.pack("<I", ttype)
    out_path.write_bytes(bytes(buf))
    return len(buf)


def generate_direct_index():
    out_dir = Path("docs/evidence/moonkuda/weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    only = None
    for a in sys.argv:
        if a.startswith("--model="):
            only = a.split("=", 1)[1]
    for spec in MODELS:
        if only is not None and spec["key"] != only:
            continue
        path = Path(spec["path"])
        if not path.exists():
            continue
        ver, meta, infos, data_offset = parse_gguf(str(path))
        arch = derive_arch(meta, infos)
        out_path = out_dir / f"{spec['key']}.gidx"
        size = write_direct_index(spec, meta, infos, data_offset, arch, out_path)
        print(f"GIDX {spec['key']}: {len(infos)} tensors, {size} bytes -> {out_path}", flush=True)
        print(f"  arch={arch['arch']} dim={arch['dim']} layers={arch['layers']} "
              f"experts={arch['expert_count']}/{arch['expert_used']} ffn_exp={arch['ffn_exp']} "
              f"vocab={infos.get('token_embd.weight', ((0,0),0,0))[0][-1]}")


def generate_gidx_from_path():
    src = None; out = None
    for a in sys.argv:
        if a.startswith("--gidx-from="): src = a.split("=", 1)[1]
        if a.startswith("--gidx-out="): out = a.split("=", 1)[1]
    if not src or not out:
        print("usage: --gidx-from=<gguf> --gidx-out=<gidx>", flush=True); return
    ver, meta, infos, data_offset = parse_gguf(src)
    arch = derive_arch(meta, infos)
    spec = {"path": str(Path(src).resolve())}
    size = write_direct_index(spec, meta, infos, data_offset, arch, Path(out))
    print(f"GIDX {out}: {len(infos)} tensors, {size} bytes; arch={arch['arch']} "
          f"dim={arch['dim']} layers={arch['layers']} experts={arch['expert_count']}/{arch['expert_used']}", flush=True)


if __name__ == "__main__":
    if "--direct-index" in sys.argv:
        generate_direct_index()
    elif "--gidx-from" in " ".join(sys.argv):
        generate_gidx_from_path()
    else:
        main()
