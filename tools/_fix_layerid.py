p = r"E:/A3.8/release/moonkuda/src/engine/tensor_names.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
# every resolve_role call inside resolve_layer_tensors must use the layer id
old = ", layer) { Some(x) => x; None => return None }"
new = ", lid) { Some(x) => x; None => return None }"
n = s.count(old)
s = s.replace(old, new)
old2 = "resolve_role(m, SsmBetaAlpha, layer)"
new2 = "resolve_role(m, SsmBetaAlpha, lid)"
s = s.replace(old2, new2)
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("replaced", n, "+betaalpha")