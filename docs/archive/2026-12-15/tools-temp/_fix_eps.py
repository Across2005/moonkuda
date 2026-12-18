p = r"E:/A3.8/release/moonkuda/src/engine/attn_dev_test.mbt"
with open(p, "r", encoding="utf-8", newline="") as f:
    s = f.read()
s = s.replace(", kh * head_dim, eps) }", ", kh * head_dim, eps) }")
# kh * head_dim is Int -> fine; the Double complaints come from kh being used
# where Float expected? No: kh*head_dim is Int and off : Int. The Double is eps?
# eps is Float. Actually the Double mismatch is kh * head_dim used as Int off --
# inspect: t_rmsnorm(x,w,out,n,off,eps); off param Int. So mismatch must be eps
# promoted? Just annotate eps explicitly at declaration.
s = s.replace("let eps = 0.000001", "let eps : Float = 0.000001")
with open(p, "w", encoding="utf-8", newline="") as f:
    f.write(s)
print("eps annotated")