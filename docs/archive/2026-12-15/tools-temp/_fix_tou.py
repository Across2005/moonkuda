p = r"E:/A3.8/release/moonkuda/src/engine/attn_fwd.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
n = s.count("block.to_uint()")
s = s.replace("block.to_uint()", "block.reinterpret_as_uint()")
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("fixed", n)