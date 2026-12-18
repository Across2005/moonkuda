p = r"E:/A3.8/release/moonkuda/src/engine/attn_dev_test.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
bad = "    let mx = scores[0]\n    for t in 1..<seq { if scores[t] > mx { mx = scores[t] } }"
good = "    let mut mx : Float = scores[0]\n    for t in 1..<seq { if scores[t] > mx { mx = scores[t] } }"
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("mx fixed")