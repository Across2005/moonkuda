from pathlib import Path
import math
BASE = Path(r"E:\A3.8\release\moonkuda\docs\paper\submission\figures\source")

def page(title, desc, body, w, h):
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;background:#fcfcf8}}.wrap{{width:{w}px;margin:0 auto}}</style></head>
<body><div class="wrap">
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="fig-title fig-desc" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
<title id="fig-title">{title}</title><desc id="fig-desc">{desc}</desc>
<defs>
  <pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="#F4EFE8"/><line x1="0" y1="0" x2="0" y2="8" stroke="#8A705C" stroke-width="2"/></pattern>
  <style>.sans{{font-family:'Segoe UI','Helvetica Neue',Arial,sans-serif}}.mono{{font-family:'IBM Plex Mono','Consolas',monospace}}</style>
</defs>
<rect width="{w}" height="{h}" fill="#fcfcf8"/>
{body}
</svg></div></body></html>'''

# ---------------- Fig 4: capacity envelope ----------------
x0, x1 = 330, 940
def X(v):
    return x0 + (math.log10(v) - math.log10(1)) / (math.log10(32) - math.log10(1)) * (x1 - x0)

rows = [
    ("Qwen4-35B-A3B", 21.27, 1.464, None, "file 21.27 · Tier0 1.46"),
    ("Hy-MT3-30B-A3B", 19.50, 2.33, None, "file 19.50 · Tier0 2.33"),
    ("MedGemma 2 26B-A4B", 16.39, 2.579, 3.728, "file 16.39 · Tier0 2.58 · Tier1 3.73"),
    ("Gemma4 26B-A4B QAT", 14.44, 1.577, 4.713, "file 14.44 · Tier0 1.58 · Tier1 4.71"),
    ("MiniCPM5-15B-A2.5B", 9.12, 0.754, 4.877, "file 9.12 · Tier0 0.75 · Tier1 4.88"),
]
b = []
b.append('<text x="58" y="42" class="sans" font-size="13" font-weight="600" fill="#6b5b4c" letter-spacing="1.2">EVALUATION / CAPACITY ENVELOPE</text>')
b.append('<text x="58" y="76" class="sans" font-size="25" font-weight="600" fill="#1f2933">The model file is larger than VRAM; the resident state is not</text>')
b.append('<text x="58" y="100" class="sans" font-size="14" fill="#5b6776">Model file size against Tier0 resident state and Tier1 expert budget/fill; log scale</text>')
# grid
for gv in [1,2,4,8,16,32]:
    gx = X(gv)
    b.append(f'<line x1="{gx:.1f}" y1="145" x2="{gx:.1f}" y2="410" stroke="#DFE3E8" stroke-width="1"/>')
    label = str(gv)
    b.append(f'<text x="{gx:.1f}" y="432" class="mono" font-size="11" fill="#5b6776" text-anchor="middle">{label}</text>')
# 8.52 line
x852 = X(8.52)
b.append(f'<line x1="{x852:.1f}" y1="138" x2="{x852:.1f}" y2="410" stroke="#A33D1F" stroke-width="1.2" stroke-dasharray="5 4"/>')
b.append(f'<text x="{x852+6:.1f}" y="132" class="mono" font-size="10" fill="#A33D1F">8.52 GB total VRAM</text>')
# rows
for i,(name,f,t0,t1,sub) in enumerate(rows):
    y = 178 + i*48
    b.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#EEF0F2" stroke-width="1"/>')
    b.append(f'<text x="302" y="{y-4}" class="sans" font-size="13" font-weight="600" fill="#1f2933" text-anchor="end">{name}</text>')
    b.append(f'<text x="302" y="{y+13}" class="mono" font-size="9.5" fill="#5b6776" text-anchor="end">{sub}</text>')
    b.append(f'<line x1="{X(t0):.1f}" y1="{y}" x2="{X(f):.1f}" y2="{y}" stroke="#CBD2DA" stroke-width="1.5"/>')
    if t1 is not None:
        b.append(f'<rect x="{X(t1)-4:.1f}" y="{y-4}" width="8" height="8" transform="rotate(45 {X(t1):.1f} {y})" fill="#D8C7B4" stroke="#8C6B4F" stroke-width="0.9"/>')
    b.append(f'<rect x="{X(t0)-4:.1f}" y="{y-4}" width="8" height="8" fill="#8FA7BD" stroke="#4E657B" stroke-width="0.9"/>')
    b.append(f'<circle cx="{X(f):.1f}" cy="{y}" r="6" fill="#C24E2A" stroke="#8E3518" stroke-width="1"/>')
# legend top right
lx, ly = 330, 458
b.append(f'<circle cx="{lx}" cy="{ly}" r="5" fill="#C24E2A" stroke="#8E3518" stroke-width="0.8"/><text x="{lx+12}" y="{ly+4}" class="sans" font-size="10" fill="#425466">model file</text>')
b.append(f'<rect x="{lx+94}" y="{ly-5}" width="8" height="8" fill="#8FA7BD" stroke="#4E657B" stroke-width="0.8"/><text x="{lx+108}" y="{ly+4}" class="sans" font-size="10" fill="#425466">Tier0</text>')
b.append(f'<rect x="{lx+152}" y="{ly-5}" width="8" height="8" transform="rotate(45 {lx+156} {ly-1})" fill="#D8C7B4" stroke="#8C6B4F" stroke-width="0.8"/><text x="{lx+166}" y="{ly+4}" class="sans" font-size="10" fill="#425466">Tier1</text>')
# notes
b.append('<text x="58" y="486" class="sans" font-size="12" fill="#425466">Tier0 is static or resident VRAM; Tier1 is an expert-cache budget or fill. Connecting lines run from Tier0 to file size, not from file to VRAM.</text>')
b.append('<text x="58" y="508" class="sans" font-size="12" fill="#425466">A file above 8.52 GB marks the starting gap. Only the bytes placed in Tier0, Tier1, KV and scratch occupy VRAM.</text>')
b.append('<text x="58" y="530" class="sans" font-size="12" fill="#425466">Nanbeige Q8 is omitted here: its 4.43 GB file fits the comparison differently and is reported with the bandwidth anchor instead.</text>')
b.append('<text x="58" y="562" class="mono" font-size="10" fill="#7a8594">E-GPU · E-GEMMA · E-MED · E-MINI · E-HY · E-QWEN4 · E-RANGE · E-BUDGET</text>')
(BASE/"fig4_capacity.html").write_text(page("Capacity envelope: model files and VRAM state","A log-scale dot plot comparing model-file sizes from 9.12 to 21.27 GB with Tier0 resident state and Tier1 expert-cache budgets for five model families, against an 8.52 GB total-VRAM reference.", "".join(b), 1000, 595), encoding="utf-8")

# ---------------- Fig 5: bandwidth anchor ----------------
x0, x1 = 280, 920
def BX(v):
    return x0 + (math.log10(v) - math.log10(0.5)) / (math.log10(200) - math.log10(0.5)) * (x1 - x0)
rows = [
    ("D2D 128 MiB [E-D2D]", 147.4, None, "#8FA7BD", False),
    ("D2D 512 MiB [E-D2D]", 137.9, None, "#8FA7BD", False),
    ("Nanbeige effective [E-BW]", 148.3, None, "#C24E2A", False),
    ("Pinned H2D [E-H2D]", 26.4, None, "#8FA7BD", False),
    ("NVMe, warm cache [E-NVME]", 5.0, None, "#8FA7BD", False),
    ("NVMe, 8–16 threads [E-NVME]", None, (2.4,3.0), "#8FA7BD", False),
    ("NVMe, 1 thread [E-NVME]", 0.7, None, "#8FA7BD", False),
]
c = []
c.append('<text x="58" y="42" class="sans" font-size="13" font-weight="600" fill="#6b5b4c" letter-spacing="1.2">EVALUATION / BANDWIDTH ANCHOR</text>')
c.append('<text x="58" y="76" class="sans" font-size="25" font-weight="600" fill="#1f2933">The 148 GB/s effective bandwidth lands on the reported D2D range</text>')
c.append('<text x="58" y="100" class="sans" font-size="14" fill="#5b6776">Points show reported bandwidth on a log scale; model throughput is not bandwidth</text>')
# band 145-149
bx1, bx2 = BX(145), BX(149)
c.append(f'<rect x="{bx1:.1f}" y="135" width="{bx2-bx1:.1f}" height="300" fill="#C24E2A" opacity="0.08"/>')
c.append(f'<text x="{bx1:.1f}" y="128" class="mono" font-size="10" fill="#A33D1F">D2D summary 145–149</text>')
# grid & ticks
for gv in [0.5,1,2,4,8,16,32,64,128,200]:
    gx=BX(gv)
    c.append(f'<line x1="{gx:.1f}" y1="135" x2="{gx:.1f}" y2="435" stroke="#DFE3E8" stroke-width="1"/>')
    if gv in [0.5,1,2,4,8,16,32,64,128]:
        lab = ('0.5' if gv==0.5 else str(gv))
        c.append(f'<text x="{gx:.1f}" y="455" class="mono" font-size="10" fill="#5b6776" text-anchor="middle">{lab}</text>')
for i,(label,v,rng,color,focal) in enumerate(rows):
    y=165+i*38
    c.append(f'<text x="252" y="{y+4}" class="sans" font-size="11" fill="#1f2933" text-anchor="end">{label}</text>')
    c.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#EEF0F2" stroke-width="1"/>')
    if rng:
        a,bb=rng
        c.append(f'<line x1="{BX(a):.1f}" y1="{y}" x2="{BX(bb):.1f}" y2="{y}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>')
        c.append(f'<line x1="{BX(a):.1f}" y1="{y-6}" x2="{BX(a):.1f}" y2="{y+6}" stroke="{color}" stroke-width="1.5"/>')
        c.append(f'<line x1="{BX(bb):.1f}" y1="{y-6}" x2="{BX(bb):.1f}" y2="{y+6}" stroke="{color}" stroke-width="1.5"/>')
        c.append(f'<text x="{BX(bb)+8:.1f}" y="{y+4}" class="mono" font-size="10" fill="#5b6776">2.4–3.0</text>')
    else:
        c.append(f'<line x1="{x0}" y1="{y}" x2="{BX(v):.1f}" y2="{y}" stroke="{color}" stroke-width="1.5"/>')
        c.append(f'<circle cx="{BX(v):.1f}" cy="{y}" r="5" fill="{color}" stroke="#53606D" stroke-width="0.8"/>')
        c.append(f'<text x="{BX(v)+8:.1f}" y="{y+4}" class="mono" font-size="10" fill="{"#A33D1F" if focal else "#425466"}">{v:g}</text>')
# notes
c.append('<text x="58" y="492" class="sans" font-size="12" fill="#425466">Nanbeige 148 is derived from 7.23 GB per token over 48.75 ms. It is not an independently measured D2D copy.</text>')
c.append('<text x="58" y="514" class="sans" font-size="12" fill="#425466">The text reports a 145–149 GB/s D2D summary interval; the size-specific measurements are 147.4 GB/s (128 MiB) and 137.9 GB/s (512 MiB).</text>')
c.append('<text x="58" y="536" class="sans" font-size="12" fill="#425466">NVMe throughput is the supply ceiling for expert streaming; the gap to D2D explains why 64-token prefill is I/O-bound.</text>')
c.append('<text x="58" y="568" class="mono" font-size="10" fill="#7a8594">E-D2D · E-BW · E-H2D · E-NVME · E-NAN48 · E-MISS64</text>')
(BASE/"fig5_bandwidth.html").write_text(page("Bandwidth anchor for Nanbeige decode","A log-scale dot plot comparing 148.3 GB/s effective Nanbeige bandwidth with size-specific D2D measurements, the 145-149 GB/s summary interval, pinned H2D, and NVMe observations.", "".join(c), 1000, 590), encoding="utf-8")

# ---------------- Fig 6: prefill ablation ----------------
d = []
d.append('<text x="58" y="42" class="sans" font-size="13" font-weight="600" fill="#6b5b4c" letter-spacing="1.2">EVALUATION / PREFILL ABLATION</text>')
d.append('<text x="58" y="76" class="sans" font-size="25" font-weight="600" fill="#1f2933">Prefill batching: measured stage-to-stage reductions</text>')
d.append('<text x="58" y="100" class="sans" font-size="14" fill="#5b6776">MedGemma 2 26B-A4B Q4_K_M, max_new = 1, native debug; lower is better</text>')
# left panel title
d.append('<text x="50" y="132" class="sans" font-size="15" font-weight="600" fill="#1f2933">64-token prompt</text>')
d.append('<text x="520" y="132" class="sans" font-size="15" font-weight="600" fill="#1f2933">512-token prompt</text>')
# axes
def panel(px0, px1, y0, y1, ymax, ticks):
    for val in ticks:
        y = y0 + (y1-y0)*(1-val/ymax)
        d.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}" stroke="#DFE3E8" stroke-width="1"/>')
        d.append(f'<text x="{px0-8}" y="{y+4:.1f}" class="mono" font-size="10" fill="#5b6776" text-anchor="end">{int(val):,}</text>')
    d.append(f'<line x1="{px0}" y1="{y1}" x2="{px1}" y2="{y1}" stroke="#54606D" stroke-width="1"/>')
panel(74, 478, 155, 455, 14000, [0,3500,7000,10500,14000])
panel(512, 950, 155, 455, 18000, [0,4500,9000,13500,18000])
d.append('<text x="24" y="320" class="mono" font-size="10" fill="#5b6776" text-anchor="middle" transform="rotate(-90 24 320)">GEN_MS</text>')
# left bars: baseline y=455, scale 300/14000
left = [
    ("P0", 13400, 380, "projected", True),
    ("P2", 8063, 380, "layer-major", False),
    ("P3a", 3844, 380, "batch GEMV", False),
    ("P3b", 3344, 380, "flash attn", False),
    ("P3c", 3063, 380, "32-token GEMM", False),
]
centers=[105,180,255,330,405]
for (lab,val,_,sub,proj),cx in zip(left,centers):
    h=val*300/14000
    y=455-h
    xs=cx-24; w=48
    if proj:
        d.append(f'<rect x="{xs}" y="{y:.1f}" width="{w}" height="{h:.1f}" fill="url(#hatch)" stroke="#8A705C" stroke-width="1.3" stroke-dasharray="5 3"/>')
        d.append(f'<text x="{cx}" y="{y-8:.1f}" class="mono" font-size="11" font-weight="600" fill="#6b5b4c" text-anchor="middle">{val:,}*</text>')
    else:
        fill = "#C24E2A" if lab=="P3c" else "#D7DEE5"
        stroke = "#8E3518" if lab=="P3c" else "#54606D"
        d.append(f'<rect x="{xs}" y="{y:.1f}" width="{w}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
        d.append(f'<text x="{cx}" y="{y-8:.1f}" class="mono" font-size="11" font-weight="{"600" if lab=="P3c" else "400"}" fill="{"#A33D1F" if lab=="P3c" else "#1f2933"}" text-anchor="middle">{val:,}</text>')
    d.append(f'<text x="{cx}" y="{476}" class="sans" font-size="11" font-weight="600" fill="#1f2933" text-anchor="middle">{lab}</text>')
    d.append(f'<text x="{cx}" y="{492}" class="mono" font-size="8.5" fill="{"#8A5A3B" if proj else "#5b6776"}" text-anchor="middle">{sub}</text>')
# right bars
right=[("P3a",16172,"batch GEMV"),("P3b",12453,"flash attn"),("P3c",7437,"32-token GEMM")]
centers=[625,710,795]
for (lab,val,sub),cx in zip(right,centers):
    h=val*300/18000
    y=455-h
    xs=cx-24; w=48
    fill = "#C24E2A" if lab=="P3c" else "#D7DEE5"
    stroke = "#8E3518" if lab=="P3c" else "#54606D"
    d.append(f'<rect x="{xs}" y="{y:.1f}" width="{w}" height="{h:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')
    d.append(f'<text x="{cx}" y="{y-8:.1f}" class="mono" font-size="11" font-weight="{"600" if lab=="P3c" else "400"}" fill="{"#A33D1F" if lab=="P3c" else "#1f2933"}" text-anchor="middle">{val:,}</text>')
    d.append(f'<text x="{cx}" y="{476}" class="sans" font-size="11" font-weight="600" fill="#1f2933" text-anchor="middle">{lab}</text>')
    d.append(f'<text x="{cx}" y="{492}" class="mono" font-size="8.5" fill="#5b6776" text-anchor="middle">{sub}</text>')
# separator
d.append('<line x1="498" y1="120" x2="498" y2="500" stroke="#D7D2C8" stroke-width="1"/>')
# footnotes
d.append('<text x="58" y="528" class="sans" font-size="11" fill="#425466">* P0 64-token is projected as ~206 ms/forward × 65 and is not independently measured. P0 for 512 tokens is projected at ~105 s and is not plotted.</text>')
d.append('<text x="58" y="548" class="sans" font-size="11" fill="#425466">Measured same-build factors: 64-token P2→P3c 2.63×; 512-token P3a→P3c 2.17×. The 4.4× and 14.1× figures use the projected baseline and are excluded from the result.</text>')
d.append('<text x="58" y="574" class="mono" font-size="10" fill="#7a8594">E-P64 · E-P512 · E-EXTRA · E-SPEED · E-MISS64 · E-MISS512</text>')
(BASE/"fig6_prefill.html").write_text(page("MedGemma prefill ablation at 64 and 512 tokens","Two-panel bar chart of measured MedGemma prefill latency across P2, P3a, P3b, and P3c, with the 64-token P0 serial baseline shown as a hatched projected bar and the 512-token projected baseline omitted.", "".join(d), 1000, 600), encoding="utf-8")
print("wrote fig4, fig5, fig6")
