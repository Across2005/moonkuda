p = r"E:/A3.8/release/moonkuda/ffi/ffi.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
CR = "\r\n"
def J(x):
    return CR.join(x) + CR
anchor = "pub extern \"C\" fn moonku_cu_memcpy_d2h_bytes(dst : FixedArray[Byte], src : UInt64, bytes : Int64) -> Int = \"moonku_cu_memcpy_d2h_bytes\"" + CR
assert s.count(anchor) == 1, s.count(anchor)
add = J([
  "",
  "///| Device-to-device copy on a stream. Used to measure the device memory bus",
  "///| (the W bandwidth the residency budget is sized against) and to re-lay out",
  "///| resident weights on device without a host round-trip.",
  "pub extern \"C\" fn moonku_cu_memcpy_d2d_async(dst : UInt64, src : UInt64, bytes : Int64, stream : UInt64) -> Int = \"moonku_cu_memcpy_d2d_async\"",
])
s = s.replace(anchor, anchor + add)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("ffi patched", len(s))