#!/usr/bin/env python3
"""Generate src/dequant_real_blocks_test.mbt from real qwen4 blocks."""
import re, struct, os
import numpy as np
from gguf import GGUFReader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = r'E:/A3.8/src/llama.cpp-fork/ggml/src/ggml-common.h'
SHARD1 = os.path.join(REPO, 'models', 'moe', 'qwen4-35b-a3b-iq1s-00001-of-00002.gguf')
SHARD2 = os.path.join(REPO, 'models', 'moe', 'qwen4-35b-a3b-iq1s-00002-of-00002.gguf')
OUT = os.path.join(REPO, 'src', 'dequant_real_blocks_test.mbt')
F = np.float32

def f16(b):
    return F(struct.unpack('<e', b)[0])

_common_cache = None
def parse_table(name):
    global _common_cache
    if _common_cache is None:
        _common_cache = open(COMMON, encoding='utf-8').read()
    m = re.search(r'GGML_TABLE_BEGIN\([^,]+,\s*' + name + r',\s*([0-9A-Z_]+)\)(.*?)GGML_TABLE_END\(\)', _common_cache, re.S)
    if not m:
        raise SystemExit('table not found: ' + name)
    vals = re.findall(r'-?0x[0-9a-fA-F]+|-?\d+', m.group(2))
    cnt = m.group(1)
    if not cnt.isdigit():
        dm = re.search(r'#define\s+' + cnt + r'\s+(\d+)', _common_cache)
        if not dm:
            raise SystemExit('cannot resolve count macro ' + cnt)
        cnt = dm.group(1)
    if len(vals) != int(cnt):
        raise SystemExit(name + ': count mismatch')
    return vals

KMASK = [int(v) for v in parse_table('kmask_iq2xs')]
KSIGNS = [int(v) for v in parse_table('ksigns_iq2xs')]
IQ2XXS = [int(v, 0) for v in parse_table('iq2xxs_grid')]
IQ2XS = [int(v, 0) for v in parse_table('iq2xs_grid')]
IQ4NL = [int(v) for v in parse_table('kvalues_iq4nl')]
_iq1s_raw = [int(v, 0) for v in parse_table('iq1s_grid')]
# each uint64 entry packs 8 signed grid bytes, little-endian (matches
# ggml's (const int8_t *)(iq1s_grid + idx) pointer arithmetic)
IQ1S = []
for _v in _iq1s_raw:
    _b = _v.to_bytes(8, 'little')
    IQ1S.extend(x - 256 if x > 127 else x for x in _b)

def gbytes(grid, idx):
    return grid[idx].to_bytes(8, 'little')

def scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)), ((q[j + 4] >> 4) | ((q[j] >> 6) << 4))

def deq_q5_k(b):
    d, dm = f16(b[0:2]), f16(b[2:4])
    sc, qh, ql = b[4:16], b[16:48], b[48:176]
    out = np.zeros(256, dtype=np.float32)
    is_, u1, u2, qlo = 0, 1, 2, 0
    for j in range(0, 256, 64):
        s1, m1 = scale_min_k4(is_, sc)
        s2, m2 = scale_min_k4(is_ + 1, sc)
        d1, m1f = d * F(s1), dm * F(m1)
        d2, m2f = d * F(s2), dm * F(m2)
        for l in range(32):
            hi = F(16) if (qh[l] & u1) else F(0)
            out[j + l] = d1 * F((ql[qlo + l] & 0xF) + int(hi)) - m1f
        for l in range(32):
            hi = F(16) if (qh[l] & u2) else F(0)
            out[j + 32 + l] = d2 * F((ql[qlo + l] >> 4) + int(hi)) - m2f
        qlo += 32; is_ += 2; u1 <<= 2; u2 <<= 2
    return out

def deq_iq2_xxs(b):
    d = f16(b[0:2])
    qs = b[2:66]
    out = np.zeros(256, dtype=np.float32)
    for ib32 in range(8):
        aux = qs[4 * ib32:4 * ib32 + 8]
        a1 = int.from_bytes(aux[4:8], 'little')
        db = d * (F(0.5) + F(a1 >> 28)) * F(0.25)
        for l in range(4):
            g = gbytes(IQ2XXS, aux[l])
            signs = KSIGNS[(a1 >> (7 * l)) & 127]
            for j in range(8):
                sgn = F(-1.0) if (signs & KMASK[j]) else F(1.0)
                out[ib32 * 32 + l * 8 + j] = db * F(g[j]) * sgn
    return out

def deq_iq2_xs(b):
    d = f16(b[0:2])
    qs = [int.from_bytes(b[2 + 2 * k:4 + 2 * k], 'little') for k in range(32)]
    scales = b[66:74]
    out = np.zeros(256, dtype=np.float32)
    for ib32 in range(8):
        db0 = d * (F(0.5) + F(scales[ib32] & 0xF)) * F(0.25)
        db1 = d * (F(0.5) + F(scales[ib32] >> 4)) * F(0.25)
        for l in range(4):
            q = qs[4 * ib32 + l]
            g = gbytes(IQ2XS, q & 511)
            signs = KSIGNS[q >> 9]
            db = db0 if l < 2 else db1
            for j in range(8):
                sgn = F(-1.0) if (signs & KMASK[j]) else F(1.0)
                out[ib32 * 32 + l * 8 + j] = db * F(g[j]) * sgn
    return out

def deq_iq1_m(b):
    qs, qh, scb = b[0:32], b[32:48], b[48:56]
    sc = [int.from_bytes(scb[2 * k:2 * k + 2], 'little') for k in range(4)]
    su16 = ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)) & 0xFFFF
    d = f16(su16.to_bytes(2, 'little'))
    out = np.zeros(256, dtype=np.float32)
    qso, qho = 0, 0
    for ib in range(8):
        dl1 = d * F(2 * ((sc[ib // 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1)
        dl2 = d * F(2 * ((sc[ib // 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1)
        idx = [qs[qso] | ((qh[qho] << 8) & 0x700), qs[qso + 1] | ((qh[qho] << 4) & 0x700),
               qs[qso + 2] | ((qh[qho + 1] << 8) & 0x700), qs[qso + 3] | ((qh[qho + 1] << 4) & 0x700)]
        delta = [F(-0.125) if (qh[qho] & 0x08) else F(0.125),
                 F(-0.125) if (qh[qho] & 0x80) else F(0.125),
                 F(-0.125) if (qh[qho + 1] & 0x08) else F(0.125),
                 F(-0.125) if (qh[qho + 1] & 0x80) else F(0.125)]
        qso += 4
        qho += 2
        for l in range(4):
            base = idx[l] * 8
            dl = dl1 if l < 2 else dl2
            for j in range(8):
                out[ib * 32 + l * 8 + j] = dl * (F(IQ1S[base + j]) + delta[l])
    return out

def deq_iq4_nl(b):
    d = f16(b[0:2])
    qs = b[2:18]
    out = np.zeros(32, dtype=np.float32)
    for j in range(16):
        out[j] = d * F(IQ4NL[qs[j] & 0xF])
        out[j + 16] = d * F(IQ4NL[qs[j] >> 4])
    return out

def deq_f16_n(b, n):
    return np.array([f16(b[2 * k:2 * k + 2]) for k in range(n)], dtype=np.float32)

def first_tensor(reader, type_id, name_eq=None):
    for t in reader.tensors:
        if int(t.tensor_type) != type_id:
            continue
        if name_eq and t.name != name_eq:
            continue
        return t
    raise SystemExit(f'no tensor type {type_id} name={name_eq}')

def read_block(path, t, nbytes):
    with open(path, 'rb') as f:
        f.seek(t.data_offset)
        b = f.read(nbytes)
    if len(b) != nbytes:
        raise SystemExit(f'short read {t.name}: {len(b)} < {nbytes}')
    return b

def bits(arr):
    return [int.from_bytes(struct.pack('<f', float(v)), 'little') for v in arr]

r1 = GGUFReader(SHARD1)
r2 = GGUFReader(SHARD2)
t_q5 = first_tensor(r1, 13)
t_xx = first_tensor(r1, 16)
t_xs = first_tensor(r1, 17)
t_m = first_tensor(r1, 29)
t_tok = first_tensor(r1, 20, 'token_embd.weight')
t_f16 = first_tensor(r1, 1)
t_ple = first_tensor(r2, 20, 'per_layer_token_embd.weight')

CASES = [
    ('q5_k', 13, SHARD1, t_q5, 176, 256, lambda b: deq_q5_k(b)),
    ('iq2_xxs', 16, SHARD1, t_xx, 66, 256, lambda b: deq_iq2_xxs(b)),
    ('iq2_xs', 17, SHARD1, t_xs, 74, 256, lambda b: deq_iq2_xs(b)),
    ('iq1_m', 29, SHARD1, t_m, 56, 256, lambda b: deq_iq1_m(b)),
    ('iq4_nl_tok', 20, SHARD1, t_tok, 18, 32, lambda b: deq_iq4_nl(b)),
    ('iq4_nl_ple', 20, SHARD2, t_ple, 36, 64, lambda b: np.concatenate([deq_iq4_nl(b[0:18]), deq_iq4_nl(b[18:36])])),
    ('f16', 1, SHARD1, t_f16, 16, 8, lambda b: deq_f16_n(b, 8)),
]

def moontest(label, type_id, block_bytes, expected, elems):
    full_path = '_build/deq_probe_' + label + '.bin'
    ints = ', '.join(str(x) for x in block_bytes)
    path_codes = ', '.join(str(ord(c)) for c in full_path)
    exp = ', '.join('0x%08xU' % v for v in expected)
    lines = [
        f'test "dequant real block: {label} (ggml type {type_id})" {{',
        f'  let input : Array[Int] = [{ints}]',
        f'  let want : Array[UInt] = [{exp}]',
        f'  let path : Array[Int] = [{path_codes}]',
        "  let bytes : FixedArray[Byte] = FixedArray::make(input.length(), b'\x00')",
        '  for i in 0..<input.length() { bytes[i] = input[i].to_byte() }',
        "  let pb : FixedArray[Byte] = FixedArray::make(path.length(), b'\x00')",
        '  for i in 0..<path.length() { pb[i] = path[i].to_byte() }',
        '  let pn = path.length()',
        '  let w = @ffi.moonku_write_file(pb, pn, bytes, bytes.length())',
        '  assert_eq(w >= 0, true)',
        f'  let out : FixedArray[Float] = FixedArray::make({elems}, 0.0)',
        f'  let got = @ffi.moonku_gguf_dequant(pb, pn, 0L, {type_id}, out, {elems})',
        f'  assert_eq(got, {elems})',
        f'  for i in 0..<{elems} {{ assert_eq(out[i].reinterpret_as_uint(), want[i]) }}',
        '}',
        '',
    ]
    return '\n'.join(lines)


parts = [
  '// Generated by tools/gen_dequant_tests.py - do not edit by hand.',
  '// Real qwen4-35b-a3b blocks vs an independent Python port of ggml',
  '// (tables parsed verbatim from ggml/src/ggml-common.h).',
  '',
]
for label, tid, path, t, bs, elems, fn in CASES:
    b = read_block(path, t, bs)
    ref = fn(b)
    if len(ref) != elems:
        raise SystemExit(f'{label}: ref {len(ref)} != {elems}')
    parts.append(moontest(label, tid, b, bits(ref), elems))

open(OUT, 'w', encoding='utf-8', newline='\n').write('\n'.join(parts))
print(f'wrote {OUT} with {len(CASES)} tests')