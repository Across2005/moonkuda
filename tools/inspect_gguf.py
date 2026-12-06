"""Read GGUF header metadata only; no tensor data is loaded."""
import struct
import sys
from pathlib import Path

VALUE_READERS = {
    0: lambda f: struct.unpack("<B", f.read(1))[0],
    1: lambda f: struct.unpack("<b", f.read(1))[0],
    2: lambda f: struct.unpack("<H", f.read(2))[0],
    3: lambda f: struct.unpack("<h", f.read(2))[0],
    4: lambda f: struct.unpack("<I", f.read(4))[0],
    5: lambda f: struct.unpack("<i", f.read(4))[0],
    6: lambda f: struct.unpack("<f", f.read(4))[0],
    7: lambda f: struct.unpack("<?", f.read(1))[0],
    10: lambda f: struct.unpack("<Q", f.read(8))[0],
    11: lambda f: struct.unpack("<q", f.read(8))[0],
    12: lambda f: struct.unpack("<d", f.read(8))[0],
}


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
        reader = VALUE_READERS[etype]
        return [reader(f) for _ in range(n)]
    return VALUE_READERS[vtype](f)


def main(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            print(f"NOT_GGUF magic={magic!r}")
            return
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"GGUF version={version} tensors={n_tensors} kv={n_kv}")
        keys = {}
        for _ in range(n_kv):
            key = read_string(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = read_value(f, vtype)
            keys[key] = val
        for k, v in keys.items():
            if any(
                token in k
                for token in (
                    "arch",
                    "context",
                    "block_count",
                    "head_count",
                    "embedding",
                    "vocab",
                    "rope",
                    "quant",
                    "size_label",
                    "name",
                    "expert",
                    "ssm",
                    "layer_norm",
                )
            ):
                shown = v if not isinstance(v, list) else f"[{len(v)} items] {v[:8]}"
                print(f"{k} = {shown}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
