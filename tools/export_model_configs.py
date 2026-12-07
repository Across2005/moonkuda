"""Export real GGUF model configs into a MoonBit source file.

Project-level alignment: the MoonKUDA engine must be driven by the SAME
architecture numbers that the local GGUF files declare, not by hardcoded
synthetic dimensions. This tool reads the GGUF header (metadata + tensor
shapes only, no weight data) and emits `model_configs.mbt`.

Pure standard library — no gguf / numpy dependency (none available locally).
"""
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
]

# GGUF tensor element types we may encounter in shape scan (value unused).
TENSOR_TYPES = set(range(0, 40))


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
    """Return (metadata dict, tensor shape dict)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not GGUF: {path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta = {}
        for _ in range(n_kv):
            key = read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[key] = read_value(f, vtype)
        shapes = {}
        for _ in range(n_tensors):
            name = read_string(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            _ttype = struct.unpack("<I", f.read(4))[0]
            _off = struct.unpack("<Q", f.read(8))[0]
            shapes[name] = list(dims)
        return version, meta, shapes


def first_int(shapes, name_prefix):
    """Return first dimension of the first tensor whose name starts with prefix."""
    for name, dims in shapes.items():
        if name.startswith(name_prefix) and name.endswith(".weight"):
            return dims[0]
    return None


def out_dim(shapes, name_prefix):
    """Return second dimension (output dim) of a 2D weight tensor."""
    for name, dims in shapes.items():
        if name.startswith(name_prefix) and name.endswith(".weight") and len(dims) >= 2:
            return dims[1]
    return None


def derive(meta, shapes):
    arch = meta.get("general.architecture", "unknown")
    p = arch + "."
    dim = int(meta.get(p + "embedding_length", 0))
    n_heads = int(meta.get(p + "attention.head_count", 0))
    n_kv = int(meta.get(p + "attention.head_count_kv", 0))
    eps = float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-5))
    layers = int(meta.get(p + "block_count", 0))

    # FFN intermediate dim: ffn_gate.weight rows = dim, cols = ffn.
    # 0.8B uses ffn_gate.weight [dim, ffn]; 2B same layout.
    ffn = out_dim(shapes, "blk.0.ffn_gate") or 0

    # Count PURE full-attention layers: qwen35 interleaves linear-attention
    # (SSM) blocks that also carry `attn_qkv_gate`; counting any `.attn_qkv`
    # substring wrongly yields 18. A full-attention block has attn_q.weight
    # and NO ssm_* tensor.
    qkv_blocks = set()
    ssm_blocks = set()
    for name in shapes:
        if not name.startswith("blk."):
            continue
        parts = name.split(".")
        if len(parts) < 2:
            continue
        bid = parts[1]
        if name.endswith(".attn_q.weight"):
            qkv_blocks.add(bid)
        if ".ssm_" in name:
            ssm_blocks.add(bid)
    full_attn = len(qkv_blocks - ssm_blocks)

    # head_dim comes from attn_q_norm's dimension, NOT dim/n_heads: qwen35's
    # q projection emits 2 * n_heads * head_dim (Q+gate), so dim/n_heads=128
    # is wrong for both local models (true head_dim=256).
    head_dim = 0
    for name, dims in shapes.items():
        if name.startswith("blk.") and name.endswith(".attn_q_norm.weight"):
            head_dim = int(dims[0])
            break
    if head_dim == 0 and n_heads:
        head_dim = dim // n_heads
    return {
        "arch": arch,
        "dim": dim,
        "ffn": ffn,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "head_dim": head_dim,
        "eps": eps,
        "layers": layers,
        "full_attn": full_attn,
    }


def f32_literal(x):
    # MoonBit rejects scientific notation in source literals.
    return f"{x:.10f}"


def emit(models):
    lines = [
        "// GENERATED by tools/export_model_configs.py — DO NOT EDIT.",
        "// Architecture numbers are read from the local GGUF headers so that",
        "// the MoonKUDA engine is aligned with the actual model files.",
        "",
        "struct ModelConfig {",
        "  key : String",
        "  label : String",
        "  path : String",
        "  arch : String",
        "  dim : Int",
        "  ffn : Int",
        "  n_heads : Int",
        "  n_kv_heads : Int",
        "  head_dim : Int",
        "  layers : Int",
        "  full_attn : Int",
        "  eps : Float",
        "}",
        "",
    ]
    for m in models:
        c = m["cfg"]
        lines.append(
            "let {} : ModelConfig = {{\n"
            '  key: "{}",\n'
            '  label: "{}",\n'
            '  path: "{}",\n'
            '  arch: "{}",\n'
            "  dim: {},\n"
            "  ffn: {},\n"
            "  n_heads: {},\n"
            "  n_kv_heads: {},\n"
            "  head_dim: {},\n"
            "  layers: {},\n"
            "  full_attn: {},\n"
            "  eps: {},\n"
            "}}\n".format(
                m["key"], m["key"], m["label"], m["path"], c["arch"],
                c["dim"], c["ffn"], c["n_heads"], c["n_kv_heads"],
                c["head_dim"], c["layers"], c["full_attn"], f32_literal(c["eps"]),
            )
        )
    lines += [
        "///| Select a config by env key. Unknown keys fall back to qwen08b.",
        "pub fn select(key : String) -> ModelConfig {",
        "  match key {",
    ]
    for m in models:
        lines.append('    "{}" => {}'.format(m["key"], m["key"]))
    lines += [
        "    _ => {}".format(models[0]["key"]),
        "  }",
        "}",
        "",
    ]
    return "\n".join(lines)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("src/model_configs.mbt")
    models = []
    for spec in MODELS:
        path = Path(spec["path"])
        if not path.exists():
            print(f"SKIP (missing): {path}")
            continue
        version, meta, shapes = parse_gguf(str(path))
        cfg = derive(meta, shapes)
        cfg["quant"] = meta.get("general.name", "")
        models.append({**spec, "cfg": cfg, "version": version})
        print(f"{spec['key']}: arch={cfg['arch']} dim={cfg['dim']} ffn={cfg['ffn']} "
              f"heads={cfg['n_heads']}/{cfg['n_kv_heads']} head_dim={cfg['head_dim']} "
              f"layers={cfg['layers']} full_attn={cfg['full_attn']} eps={cfg['eps']}")
    if not models:
        raise SystemExit("no model configs found")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(emit(models), encoding="utf-8")
    print(f"WROTE {out} ({len(models)} configs)")


if __name__ == "__main__":
    main()
