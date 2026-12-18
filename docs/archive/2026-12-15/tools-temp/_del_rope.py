p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
start = s.index("///| NeoX rotary over the first 2*half dims")
end = s.index("///| Write the current token K/V into the cache") if False else s.index("pub const PTX_KV_WRITE") if "pub const PTX_KV_WRITE" in s else len(s)
# kv_write moved to attn_ptx2; truncate rope_heads to end of file
s = s[:start]
if not s.endswith("\n"):
    s = s + "\n"
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("rope_heads removed, size", len(s))