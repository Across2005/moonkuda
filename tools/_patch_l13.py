p = r"E:/A3.8/release/moonkuda/docs/blueprints/L13-engine-rewrite.md"
d = open(p,"rb").read()

# pointer at the top
old = "# L13 蓝图：MoonKUDA 引擎一次性重写（统一架构描述 + 纯 GPU 路径）".encode()
new = """# L13 蓝图：MoonKUDA 引擎一次性重写（统一架构描述 + 纯 GPU 路径）

> **口径优先级（2026-12-11 修订）**：本蓝图的**目标架构**仍有效；其 **§3.4 R3 权重面口径**
> 已被用户拍板的「权重流过式、显存零权重常驻」取代，改以
> `docs/blueprints/L14-pure-gpu-path.md`（推进路径 + 断言表）与 canonical `plan.md` 为准。
> 本文件保留 §3.4 的修订痕迹以备追溯，不删除（AGENTS.md 硬规则 5）。""".encode()
assert d.count(old)==1
d = d.replace(old,new)

# section 2 table row
old = "| 注意力权重（47 层，跨 token 不变） | 1.3 GiB | 3.4 MiB | 量化形态常驻显存，跨 token 零传输 |".encode()
new = "| 注意力权重（47 层 × 15.3 MiB，实测） | 717 MiB | 1.4 GiB | **流过式**：每 token 随层流到设备，用完即覆盖（不常驻） |".encode()
assert d.count(old)==1
d = d.replace(old,new)

old = "| 每 token 专家集（47 层 × 8 专家） | 1.06 GiB | 6.6 GiB | 流式上传，≤1.3 GiB/token |".encode()
new = "| 每 token 专家集（47 层 × 8 专家，实测 3,059,712 B/专家） | 1.07 GiB | 6.7 GiB | 流式上传，≤1.3 GiB/token |".encode()
assert d.count(old)==1
d = d.replace(old,new)

# R3-02 assertion
old = "| R3-02 | 注意力权重量化常驻显存：跨 token 零重复传输 | cmd（埋点） |".encode()
new = "| R3-02 | ~~注意力权重量化常驻显存~~ **已作废**（与用户拍板的流过式冲突）：改为「注意力权重随层流过，显存零权重常驻」—— 见 L14 的 R3-01/R3-02 | cmd（埋点） |".encode()
assert d.count(old)==1
d = d.replace(old,new)

open(p,"wb").write(d)
print("L13 amended", len(d))
