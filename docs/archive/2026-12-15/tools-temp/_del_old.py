p = r"E:/A3.8/release/moonkuda/src/engine/attn_ptx.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
# delete the qgate_split block: from its doc marker to the rmsnorm doc marker
start = s.index("///| Split the interleaved")
end = s.index("///| RMS norm, one warp per row")
s = s[:start] + s[end:]
# delete the kv_write block: from its doc marker to the end of the file
start = s.index("///| Write the current token")
s = s[:start]
if not s.endswith("\n"):
    s = s + "\n"
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("old blocks removed, size", len(s))