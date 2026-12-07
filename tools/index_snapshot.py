"""Build a .idx sidecar for an MKW1 v2 snapshot without re-dequantizing.

Reads the snapshot header and tensor metadata by seeking over f32 payloads,
then writes name -> (dims, data_offset, n_elems) for lazy tensor loading.
"""
import struct
import sys
from pathlib import Path


def main(snap_path):
    f = open(snap_path, "rb")
    magic = f.read(4)
    if magic != b"MKW1":
        print("NOT_MKW1")
        return 1
    version = struct.unpack("<I", f.read(4))[0]
    if version < 2:
        print("NOT_V2")
        return 1
    klen = struct.unpack("<I", f.read(4))[0]
    key = f.read(klen)
    f.read(20 + 4 + 24)  # dims(5xi32) + eps(f32) + ssm(6xi32)
    nt = struct.unpack("<I", f.read(4))[0]
    idx = open(str(snap_path) + ".idx", "wb")
    for _ in range(nt):
        nl = struct.unpack("<I", f.read(4))[0]
        name = f.read(nl)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ttype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        checksum = struct.unpack("<I", f.read(4))[0]
        data_off = f.tell()
        f.seek(n * 4, 1)  # skip f32 payload
        idx.write(struct.pack("<I", len(name)))
        idx.write(name)
        idx.write(struct.pack("<I", len(dims)))
        for d in dims:
            idx.write(struct.pack("<Q", d))
        idx.write(struct.pack("<Q", data_off))
        idx.write(struct.pack("<Q", n))
    idx.close()
    f.close()
    print(f"IDX: {nt} tensors for {Path(snap_path).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
