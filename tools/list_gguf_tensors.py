"""List tensor names from a GGUF file header (no tensor data loaded)."""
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
        return [VALUE_READERS[etype](f) for _ in range(n)]
    return VALUE_READERS[vtype](f)


def main(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            read_string(f)
            read_value(f, struct.unpack("<I", f.read(4))[0])
        names = []
        for _ in range(n_tensors):
            name = read_string(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            f.read(8 * n_dims)
            f.read(4 + 8)
            names.append(name)
        print(f"tensors={len(names)}")
        ssm = [n for n in names if "ssm" in n]
        print(f"ssm tensors={len(ssm)}")
        for n in ssm[:40]:
            print(f"  {n}")
        print("block0 tensors:")
        for n in names:
            if n.startswith("blk.0."):
                print(f"  {n}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
