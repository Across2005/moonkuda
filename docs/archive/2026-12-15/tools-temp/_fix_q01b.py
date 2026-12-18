
import io
p = r"E:\A3.8\release\moonkuda\src\engine\attn_dev_test.mbt"
src = open(p, "rb").read().decode("utf-8")

def rep(old, new):
    assert src.count(old) == 1, "count=" + str(src.count(old)) + " for " + old[:60]
    return src.replace(old, new)

# R1: allprobs3 guard
src = rep("    allprobs3[h] = probs[3]\n",
          "    if seq > 3 { allprobs3[h] = probs[3] }\n")

# R2: wrap h0 print
old2 = ('  println("Q0-1 HOST h0 scores=" + h0scores[0].to_string() + "," + h0scores[1].to_string() + "," + h0scores[2].to_string() + "," + h0scores[3].to_string() +\n'
        '    " probs=" + h0probs[0].to_string() + "," + h0probs[1].to_string() + "," + h0probs[2].to_string() + "," + h0probs[3].to_string())\n')
new2 = ('  if seq == 4 {\n'
        '    println("Q0-1 HOST h0 scores=" + h0scores[0].to_string() + "," + h0scores[1].to_string() + "," + h0scores[2].to_string() + "," + h0scores[3].to_string() +\n'
        '      " probs=" + h0probs[0].to_string() + "," + h0probs[1].to_string() + "," + h0probs[2].to_string() + "," + h0probs[3].to_string())\n'
        '  }\n')
src = rep(old2, new2)

# R3+R4: replace risky segments with pre-built seq-guarded strings
old3 = ('    " | p3 per head: " + sprobs[3].to_string() + "," + sprobs[seq + 3].to_string() + "," + sprobs[2 * seq + 3].to_string() + "," + sprobs[3 * seq + 3].to_string() + "," + sprobs[4 * seq + 3].to_string() + "," + sprobs[5 * seq + 3].to_string() + "," + sprobs[6 * seq + 3].to_string() + "," + sprobs[7 * seq + 3].to_string() +\n')
src = rep(old3, "    p3str +\n")

old4 = ('    " | dev scores=" + sscores[0].to_string() + "," + sscores[1].to_string() + "," + sscores[2].to_string() + "," + sscores[3].to_string() +\n'
        '    " dev probs=" + sprobs[0].to_string() + "," + sprobs[1].to_string() + "," + sprobs[2].to_string() + "," + sprobs[3].to_string() +\n')
src = rep(old4, "    scstr +\n")

# insert p3str/scstr definitions before the big println (anchor: the big println start)
anchor = '  println("Q0-1 SEQ" + seq.to_string()'
assert src.count(anchor) == 1
defs = ('  let p3str = if seq == 4 {\n'
        '    " | p3 per head: " + sprobs[3].to_string() + "," + sprobs[seq + 3].to_string() + "," + sprobs[2 * seq + 3].to_string() + "," + sprobs[3 * seq + 3].to_string() + "," + sprobs[4 * seq + 3].to_string() + "," + sprobs[5 * seq + 3].to_string() + "," + sprobs[6 * seq + 3].to_string() + "," + sprobs[7 * seq + 3].to_string()\n'
        '  } else {\n'
        '    ""\n'
        '  }\n'
        '  let scstr = if seq == 4 {\n'
        '    " | dev scores=" + sscores[0].to_string() + "," + sscores[1].to_string() + "," + sscores[2].to_string() + "," + sscores[3].to_string() +\n'
        '      " dev probs=" + sprobs[0].to_string() + "," + sprobs[1].to_string() + "," + sprobs[2].to_string() + "," + sprobs[3].to_string()\n'
        '  } else {\n'
        '    ""\n'
        '  }\n')
src = src.replace(anchor, defs + anchor)

# R5: Vslot readback index fix (V layout [kh][d][t], slot t = pos)
src = rep('" dev Vslot0=" + vslot[0].to_string()', '" dev Vslot0=" + vslot[pos].to_string()')

open(p, "wb").write(src.encode("utf-8"))
print("patched ok")
