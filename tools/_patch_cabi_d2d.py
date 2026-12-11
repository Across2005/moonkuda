p = r"E:/A3.8/release/moonkuda/ffi/moonkuda_stub.c"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
CR = "\r\n"
def J(x):
    return CR.join(x) + CR
a = "typedef int (*fn_cuMemcpyDtoHAsync_v2)(void *, const void *, size_t, void *);" + CR
b = a + "typedef int (*fn_cuMemcpyDtoDAsync_v2)(void *, const void *, size_t, void *);" + CR
assert s.count(a) == 1, s.count(a)
s = s.replace(a, b)
a = "static fn_cuMemcpyDtoHAsync_v2 p_cuMemcpyDtoHAsync_v2;" + CR
b = a + "static fn_cuMemcpyDtoDAsync_v2 p_cuMemcpyDtoDAsync_v2;" + CR
assert s.count(a) == 1, s.count(a)
s = s.replace(a, b)
a = "    LOAD(cuMemcpyDtoHAsync_v2);" + CR
b = a + "    LOAD(cuMemcpyDtoDAsync_v2);" + CR
assert s.count(a) == 1, s.count(a)
s = s.replace(a, b)
a = J([
  "int moonku_cu_memcpy_d2h_async(void *dst, uint64_t src, size_t bytes,",
  "                                uint64_t stream) {",
  "    if (!p_cuMemcpyDtoHAsync_v2) return -996;",
  "    return p_cuMemcpyDtoHAsync_v2(dst, (void *)(uintptr_t)src, bytes,",
  "                                  (void *)(uintptr_t)stream);",
  "}",
])
newfn = J([
  "",
  "/* Device-to-device copy. Two uses: measuring the device memory bus (the W",
  " * bandwidth the residency budget is sized against), and re-laying out",
  " * resident weights on device without a host round-trip. */",
  "int moonku_cu_memcpy_d2d_async(uint64_t dst, uint64_t src, size_t bytes,",
  "                                uint64_t stream) {",
  "    if (!p_cuMemcpyDtoDAsync_v2) return -996;",
  "    return p_cuMemcpyDtoDAsync_v2((void *)(uintptr_t)dst,",
  "                                  (void *)(uintptr_t)src, bytes,",
  "                                  (void *)(uintptr_t)stream);",
  "}",
])
assert s.count(a) == 1, s.count(a)
s = s.replace(a, a + newfn)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("stub patched", len(s))