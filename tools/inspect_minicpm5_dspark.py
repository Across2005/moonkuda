#!/usr/bin/env python3
"""Static load-compatibility check for the MiniCPM5-15B-A2.5B-DSpark draft GGUF.

Verifies the draft checkpoint layout against its config.json and records the
feature gap versus MoonKUDA: the draft has no token_embd / LM head (shared
with the target), consumes 5 target hidden-state layers through fc [10240,2048],
and adds DSpark Markov/confidence heads. MoonKUDA has no DSpark speculative
schedule/head implementation yet; this tool only validates the checkpoint.
"""
import argparse
import json
import struct
import sys
from pathlib import Path


def parse_gguf_header_only(path):
    buf = open(path, 'rb').read(16 * 1024 * 1024)
    pos = 4
    def u32():
        nonlocal pos
        v = struct.unpack_from('<I', buf, pos)[0]; pos += 4; return v
    def u64():
        nonlocal pos
        v = struct.unpack_from('<Q', buf, pos)[0]; pos += 8; return v
    def i8():
        nonlocal pos
        v = struct.unpack_from('<b', buf, pos)[0]; pos += 1; return v
    def u16():
        nonlocal pos
        v = struct.unpack_from('<H', buf, pos)[0]; pos += 2; return v
    def i16():
        nonlocal pos
        v = struct.unpack_from('<h', buf, pos)[0]; pos += 2; return v
    def i32():
        nonlocal pos
        v = struct.unpack_from('<i', buf, pos)[0]; pos += 4; return v
    def f32():
        nonlocal pos
        v = struct.unpack_from('<f', buf, pos)[0]; pos += 4; return v
    def boolean():
        nonlocal pos
        v = buf[pos] != 0; pos += 1; return v
    def string():
        nonlocal pos
        n = u64(); s = buf[pos:pos + n].decode('utf-8', 'replace'); pos += n; return s
    def u8():
        nonlocal pos
        v = buf[pos]; pos += 1; return v
    def f64():
        nonlocal pos
        v = struct.unpack_from('<d', buf, pos)[0]; pos += 8; return v
    def value(t):
        if t == 0: return u8()
        if t == 1: return i8()
        if t == 2: return u16()
        if t == 3: return i16()
        if t == 4: return u32()
        if t == 5: return i32()
        if t == 6: return f32()
        if t == 7: return boolean()
        if t == 8: return string()
        if t == 9:
            et = u32(); n = u64()
            return [value(et) for _ in range(n)]
        if t == 10: return u64()
        if t == 11: return i32()
        if t == 12: return f64()
        raise ValueError(t)
    assert buf[:4] == b'GGUF'
    ver = u32(); nt = u64(); nkv = u64()
    meta = {}
    for _ in range(nkv):
        k = string(); t = u32(); meta[k] = value(t)
    tensors = {}
    for _ in range(nt):
        name = string(); nd = u32()
        dims = [u64() for _ in range(nd)]
        tt = u32(); off = u64()
        tensors[name] = (dims, tt, off)
    return ver, meta, tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', default='models/candidates/MiniCPM5-15B-A2.5B-DSpark/MiniCPM5-15B-A2.5B-DSpark.gguf')
    ap.add_argument('--config', default='models/candidates/MiniCPM5-15B-A2.5B-DSpark/config.json')
    args = ap.parse_args()
    cfg = json.load(open(args.config, 'r', encoding='utf-8'))
    ver, meta, tensors = parse_gguf_header_only(args.gguf)
    errors = []
    def check(ok, label):
        print(('PASS ' if ok else 'FAIL ') + label)
        if not ok: errors.append(label)

    check(ver == 3, f'GGUF version {ver}')
    check(meta.get('general.architecture') == 'dflash', f"arch={meta.get('general.architecture')}")
    check(meta.get('dflash.block_count') == cfg['num_hidden_layers'] == 5, 'draft layers = 5')
    check(meta.get('dflash.embedding_length') == cfg['hidden_size'] == 2048, 'hidden_size = 2048')
    check(meta.get('dflash.feed_forward_length') == cfg['intermediate_size'] == 8192, 'ffn = 8192')
    check(meta.get('dflash.attention.head_count') == cfg['num_attention_heads'] == 32, 'heads = 32')
    check(meta.get('dflash.attention.head_count_kv') == cfg['num_key_value_heads'] == 2, 'kv heads = 2')
    check(meta.get('dflash.block_size') == cfg['block_size'] == 7, 'block_size = 7')
    check(meta.get('dflash.has_confidence_head') is True, 'has_confidence_head = true')
    check(meta.get('dflash.sample_from_anchor') is True, 'sample_from_anchor = true')
    target_layers = [int(x) for x in meta.get('dflash.target_layers', [])]
    expected_layers = [int(x) + 1 for x in cfg['target_layer_ids']]
    check(target_layers == expected_layers, f'target_layers {target_layers} == config+1 {expected_layers}')
    check(len(tensors) == 62, f'tensor count = {len(tensors)}')
    # shared with target: draft must NOT carry embeddings/LM head
    check('token_embd.weight' not in tensors and 'output.weight' not in tensors,
          'shares target token_embd/output.weight (absent in draft)')
    # DSpark-specific heads
    def dims(name):
        return tensors[name][0] if name in tensors else None
    check(dims('fc.weight') == [10240, 2048], f'fc.weight = {dims("fc.weight")}')
    check(dims('enc.output_norm.weight') == [2048], 'enc.output_norm.weight = [2048]')
    check(dims('output_norm.weight') == [2048], 'output_norm.weight = [2048]')
    check(dims('markov_w1.weight') == [256, 130560], f'markov_w1 = {dims("markov_w1.weight")}')
    check(dims('markov_w2.weight') == [256, 130560], f'markov_w2 = {dims("markov_w2.weight")}')
    check(dims('conf_proj.weight') == [2304, 1], f'conf_proj.weight = {dims("conf_proj.weight")}')
    check(dims('conf_proj.bias') == [1], 'conf_proj.bias = [1]')
    need_layer = [
        'attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight',
        'attn_output.weight', 'attn_q_norm.weight', 'attn_k_norm.weight',
        'ffn_norm.weight', 'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight',
    ]
    missing = [f'blk.{i}.{s}' for i in range(5) for s in need_layer if f'blk.{i}.{s}' not in tensors]
    check(not missing, f'5 draft layers complete (missing={missing})')
    tok = meta.get('tokenizer.ggml.tokens')
    check(isinstance(tok, list) and len(tok) == 130560, f'tokenizer vocab = {len(tok) if isinstance(tok, list) else None}')
    print('DSPARK CHECK:', 'PASS' if not errors else 'FAIL')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
