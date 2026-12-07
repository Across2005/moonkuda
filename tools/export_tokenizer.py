"""Export tokenizer vocab + merges from a GGUF file into a compact text format.

MoonKUDA reads this MKT1 file at runtime for BPE encode/decode. Pure stdlib.

Format (all little-endian binary):
  magic "MKT1" (4 bytes)
  version u32 = 1
  n_tokens u64
  for each token: len u32 + utf8 bytes
  n_merges u64
  for each merge: len u32 + utf8 bytes (form: "a b")
  bos u32, eos u32
  add_bos u8, add_eos u8
"""
import struct
import sys
from pathlib import Path

VALUE_READERS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_string(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def read_value(f, vtype):
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        etype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if etype == 8:
            return [read_string(f) for _ in range(n)]
        reader = struct.Struct(VALUE_READERS[etype]).unpack
        size = SIZES[etype]
        return [reader(f.read(size))[0] for _ in range(n)]
    return struct.unpack(VALUE_READERS[vtype], f.read(SIZES[vtype]))[0]


def main(gguf_path, out_path):
    f = open(gguf_path, "rb")
    magic = f.read(4)
    if magic != b"GGUF":
        print("NOT_GGUF")
        return 1
    _, _, n_kv = struct.unpack("<IQQ", f.read(20))
    keys = {}
    for _ in range(n_kv):
        k = read_string(f)
        t = struct.unpack("<I", f.read(4))[0]
        keys[k] = read_value(f, t)

    tokens = keys.get("tokenizer.ggml.tokens", [])
    merges = keys.get("tokenizer.ggml.merges", [])
    bos = keys.get("tokenizer.ggml.bos_token_id", 0)
    eos = keys.get("tokenizer.ggml.eos_token_id", 0)
    add_bos = keys.get("tokenizer.ggml.add_bos_token", False)
    add_eos = keys.get("tokenizer.ggml.add_eos_token", False)
    if not tokens:
        print("NO_TOKENS")
        return 1

    out = open(out_path, "wb")
    out.write(b"MKT1")
    out.write(struct.pack("<I", 1))
    out.write(struct.pack("<Q", len(tokens)))
    for t in tokens:
        b = t.encode("utf-8")
        out.write(struct.pack("<I", len(b)))
        out.write(b)
    out.write(struct.pack("<Q", len(merges)))
    for m in merges:
        b = m.encode("utf-8")
        out.write(struct.pack("<I", len(b)))
        out.write(b)
    out.write(struct.pack("<I", int(bos)))
    out.write(struct.pack("<I", int(eos)))
    out.write(bytes([1 if add_bos else 0, 1 if add_eos else 0]))
    out.close()
    f.close()
    print(f"MKT1: tokens={len(tokens)} merges={len(merges)} bos={bos} eos={eos} bytes={Path(out_path).stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
