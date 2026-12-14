"""Fused -> split GGUF converter (P1-9 oracle bridge).

The llama.cpp fork in E:/A3.8/llama_oracle implements the qwen35 architecture
with the SPLIT tensor names (blk.N.ssm_beta.weight / ssm_alpha.weight and
blk.N.attn_qkv.weight / attn_gate.weight), while the 0.8B checkpoint stores the
FUSED forms (ssm_beta_alpha.weight, attn_qkv_gate.weight). This script rewrites
the checkpoint into the split forms so the oracle can load it, and replaces the
chat template with a minimal one that renders only the user content, so the
oracle prompt is the raw prompt (the same token ids the engine feeds itself).

Splitting is a plain byte-slice on the output rows: in ggml layout ne0 (the
fastest dimension) is the input dimension, so every output row of a Q8_0 matrix
is a whole number of 34-byte blocks and the row boundaries are block aligned.

Usage: python tools/convert_gguf_split.py
Output: E:/model/_snapshots/.moonkuda/qwen08b-split.gguf (not tracked by git)
"""
import gguf, numpy as np, os

SRC = r"E:/model/_snapshots/conanfans/Qwen3.8-0.8B-Distill/Qwen3.8-0.8B-Distill-Q8_0.gguf"
DST = r"E:/model/_snapshots/.moonkuda/qwen08b-split.gguf"

Q8_BLOCK = 32
Q8_BYTES = 34
T = gguf.GGUFValueType

def row_bytes_q8(ne0):
    return (ne0 // Q8_BLOCK) * Q8_BYTES

def split_rows_q8(data, ne0, ne1, r0, r1):
    """Split a Q8_0 matrix (ne0 fastest, ne1 output rows) by output rows
    [r0, r1). ggml stores each output row as ne0/32 blocks of 34 bytes, so a
    row boundary is always block aligned and the split is a plain byte slice."""
    row_bytes = row_bytes_q8(ne0)
    flat = np.frombuffer(np.asarray(data), dtype=np.uint8)
    return np.ascontiguousarray(flat[r0 * row_bytes : r1 * row_bytes])

def main():
    r = gguf.GGUFReader(SRC)
    arch = None
    for k, f in r.fields.items():
        if k == "general.architecture":
            arch = str(f.contents())
    print("architecture:", arch)
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    w = gguf.GGUFWriter(DST, arch)
    for key, f in r.fields.items():
        if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count",
                   "general.architecture"):
            continue
        t = f.types[0]
        if t == T.ARRAY:
            et = f.types[1]
            arr = list(f.contents())
            if key == "tokenizer.ggml.tokens":
                # keep the original element type: token entries may be raw bytes
                w.add_token_list(list(arr))
            elif key == "tokenizer.ggml.merges":
                w.add_token_merges(list(arr))
            elif et == T.STRING:
                w.add_array(key, [str(x) for x in arr])
            elif et == T.INT32:
                w.add_array(key, [int(x) for x in arr])
            elif et == T.UINT32:
                w.add_array(key, [int(x) for x in arr])
            elif et == T.BOOL:
                w.add_array(key, [bool(x) for x in arr])
            else:
                raise Exception("unhandled array type %s at %s" % (et, key))
        else:
            val = f.contents()
            if t == T.STRING:
                if key == "tokenizer.chat_template":
                    # a minimal template that renders only the user content, so
                    # the oracle prompt is the raw prompt (same token ids the
                    # engine feeds itself)
                    w.add_string(key, "{% for message in messages %}{{ message['content'] }}{% endfor %}")
                else:
                    w.add_string(key, str(val))
            elif t == T.UINT32:
                w.add_uint32(key, int(val))
            elif t == T.INT32:
                w.add_int32(key, int(val))
            elif t == T.UINT64:
                w.add_uint64(key, int(val))
            elif t == T.INT64:
                w.add_int64(key, int(val))
            elif t == T.FLOAT32:
                w.add_float32(key, float(val))
            elif t == T.FLOAT64:
                w.add_float64(key, float(val))
            elif t == T.BOOL:
                w.add_bool(key, bool(val))
            else:
                raise Exception("unhandled kv type %s at %s" % (t, key))
    n_split = 0
    for t in r.tensors:
        name = t.name
        ne0 = int(t.shape[0]) if len(t.shape) > 0 else 1
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        raw = t.data
        if name.endswith(".ssm_beta_alpha.weight"):
            half = ne1 // 2
            b = split_rows_q8(raw, ne0, ne1, 0, half)
            a = split_rows_q8(raw, ne0, ne1, half, ne1)
            w.add_tensor(name.replace(".ssm_beta_alpha.weight", ".ssm_beta.weight"),
                         b, (half, row_bytes_q8(ne0)), t.tensor_type)
            w.add_tensor(name.replace(".ssm_beta_alpha.weight", ".ssm_alpha.weight"),
                         a, (half, row_bytes_q8(ne0)), t.tensor_type)
            n_split += 1
        elif name.endswith(".attn_qkv_gate.weight"):
            qkv = ne1 * 3 // 4
            q = split_rows_q8(raw, ne0, ne1, 0, qkv)
            g = split_rows_q8(raw, ne0, ne1, qkv, ne1)
            w.add_tensor(name.replace(".attn_qkv_gate.weight", ".attn_qkv.weight"),
                         q, (qkv, row_bytes_q8(ne0)), t.tensor_type)
            w.add_tensor(name.replace(".attn_qkv_gate.weight", ".attn_gate.weight"),
                         g, (ne1 - qkv, row_bytes_q8(ne0)), t.tensor_type)
            n_split += 1
        else:
            # the writer wants a byte shape: (rows, bytes per row)
            shp = (ne1, row_bytes_q8(ne0)) if t.tensor_type == 8 else (ne1, ne0)
            w.add_tensor(name, raw, shp, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    print("split tensors:", n_split)
    print("written:", DST, os.path.getsize(DST), "bytes")

main()
