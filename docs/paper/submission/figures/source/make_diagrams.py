from pathlib import Path
BASE = Path(r"E:\A3.8\release\moonkuda\docs\paper\submission\figures\source")

def page(title, desc, body, w, h):
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;background:#fcfcf8}}.wrap{{width:{w}px;margin:0 auto}}</style></head>
<body><div class="wrap">
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="fig-title fig-desc" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
<title id="fig-title">{title}</title><desc id="fig-desc">{desc}</desc>
<defs>
  <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#54606D"/></marker>
  <marker id="arrowAccent" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#A33D1F"/></marker>
  <style>.sans{{font-family:'Segoe UI','Helvetica Neue',Arial,sans-serif}}.mono{{font-family:'IBM Plex Mono','Consolas',monospace}}</style>
</defs>
<rect width="{w}" height="{h}" fill="#fcfcf8"/>
{body}
</svg></div></body></html>'''

# ---------------- Fig 2: control-plane and ABI boundary ----------------
b = []
b.append('<text x="58" y="42" class="sans" font-size="13" font-weight="600" fill="#6b5b4c" letter-spacing="1.2">SYSTEM DESIGN / CONTROL-PLANE OWNERSHIP</text>')
b.append('<text x="58" y="76" class="sans" font-size="25" font-weight="600" fill="#1f2933">MoonBit owns policy and state; C stops at the ABI boundary</text>')
b.append('<text x="58" y="100" class="sans" font-size="14" fill="#5b6776">Native build; the GPU execution path uses nvcuda.dll and embedded PTX, not CUDA Toolkit</text>')

boxes = [
    (140,58,"#F1E9DD","#8C7A66","#1F2933","Application and service","CLI · HTTP service · workbench UI"),
    (208,70,"#DCE6EE","#6D8194","#1F2933","MoonBit control plane","scheduler · sampler · sequence and KV ledger · weight index · execution policy"),
    (288,82,"#C8D2DC","#5E7489","#1F2933","Unified GPU engine","ModelSpec · ExecutionPlan · WeightPlane · 29 PTX sources / 65 generators"),
    (380,50,"#C24E2A","#8E3518","#FFFFFF","C ABI stub","99 atomic extern \"C\" entry points"),
    (440,50,"#E5E7EB","#9AA4B2","#1F2933","NVIDIA driver","nvcuda.dll · PTX JIT · launch / memcpy / pinned slots"),
    (500,68,"#98A2B3","#6F7B8A","#FFFFFF","Hardware and storage","RTX 5060 Laptop 8 GB · NVMe · host RAM 15.7 GB"),
]
for i,(y,h,fill,stroke,ink,title,sub) in enumerate(boxes):
    b.append(f'<rect x="280" y="{y}" width="440" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
    ty = y + (26 if h>=58 else 22)
    b.append(f'<text x="500" y="{ty}" class="sans" font-size="15" font-weight="600" fill="{ink}" text-anchor="middle">{title}</text>')
    if title == "Unified GPU engine":
        b.append(f'<text x="500" y="{y+45}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">{sub}</text>')
        b.append(f'<text x="500" y="{y+63}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">Q4/Q5/Q6/IQ kernels · FlashAttention · 32-token GEMM</text>')
    elif title == "Hardware and storage":
        b.append(f'<text x="500" y="{y+44}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">{sub}</text>')
        b.append(f'<text x="500" y="{y+60}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">Tier0–Tier3 supply chain</text>')
    elif title == "MoonBit control plane":
        b.append(f'<text x="500" y="{y+46}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">{sub}</text>')
    else:
        b.append(f'<text x="500" y="{y+42}" class="sans" font-size="11" fill="{ink}" text-anchor="middle">{sub}</text>')

for y in [208,288,380,440,500]:
    b.append(f'<line x1="500" y1="{y-12}" x2="500" y2="{y-2}" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')

# Left MoonBit bracket
b.append('<path d="M268 140 L258 140 L258 370 L268 370" fill="none" stroke="#5E7489" stroke-width="1.2"/>')
b.append('<text x="58" y="206" class="sans" font-size="18" font-weight="600" fill="#1f2933">MoonBit</text>')
b.append('<text x="58" y="228" class="mono" font-size="12" fill="#425466">45,229 lines</text>')
b.append('<text x="58" y="246" class="mono" font-size="12" fill="#425466">144 files</text>')
b.append('<text x="58" y="274" class="sans" font-size="11" fill="#5b6776">model-aware policy,</text>')
b.append('<text x="58" y="290" class="sans" font-size="11" fill="#5b6776">state, and verification</text>')

# Right C bracket
b.append('<path d="M732 380 L742 380 L742 430 L732 430" fill="none" stroke="#A33D1F" stroke-width="1.2"/>')
b.append('<text x="758" y="392" class="sans" font-size="16" font-weight="600" fill="#A33D1F">C stub</text>')
b.append('<text x="758" y="412" class="mono" font-size="12" fill="#7A3A24">3,811 lines</text>')
b.append('<text x="758" y="430" class="mono" font-size="12" fill="#7A3A24">7.8% of code</text>')

b.append('<text x="58" y="606" class="sans" font-size="12" fill="#425466">The 3,811-line stub still owns reader threads and GGUF dequantization; the claim is that it carries no model state or routing policy.</text>')
b.append('<text x="58" y="634" class="mono" font-size="10" fill="#7a8594">E-CODE-MB · E-CODE-C · E-RATIO · E-ABI · E-PTX</text>')
(BASE/"fig2_control_plane.html").write_text(page("MoonBit control plane and C ABI boundary","Layered architecture in which MoonBit hosts the application, control plane, and unified GPU engine; a 99-entry C ABI stub and the NVIDIA driver sit below.", "".join(b), 1000, 660), encoding="utf-8")

# ---------------- Fig 3: tiered storage and GIDX ----------------
c = []
c.append('<text x="58" y="42" class="sans" font-size="13" font-weight="600" fill="#6b5b4c" letter-spacing="1.2">SYSTEM DESIGN / WEIGHT SUPPLY</text>')
c.append('<text x="58" y="76" class="sans" font-size="25" font-weight="600" fill="#1f2933">Four-tier weight hierarchy with direct GIDX indexing</text>')
c.append('<text x="58" y="100" class="sans" font-size="14" fill="#5b6776">Quantized bytes stay in place; experts move as slices; host memory is a cache, not a mirror of the model</text>')

# tiers top row
tiers = [
    (50,"Tier3","GGUF on NVMe","GIDX offsets · expert slices","NVMe 2.4–3.0 GB/s","#F1E9DD","#8C7A66"),
    (270,"Tier2","Pinned host LRU","300 MB default budget","host cache","#E8EDF2","#6D8194"),
    (480,"Tier1","VRAM expert LRU","budget = min(free−768 MiB, cap)","evict on miss","#C8D2DC","#5E7489"),
    (710,"Tier0","VRAM static + state","static weights · KV · scratch","token-independent","#DCE6EE","#6D8194"),
]
for x,tier,title,sub,sub2,fill,stroke in tiers:
    w = 220 if tier=="Tier0" else 190
    c.append(f'<rect x="{x}" y="140" width="{w}" height="130" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
    c.append(f'<text x="{x+16}" y="166" class="mono" font-size="12" fill="#6b5b4c">{tier}</text>')
    c.append(f'<text x="{x+16}" y="190" class="sans" font-size="15" font-weight="600" fill="#1f2933">{title}</text>')
    c.append(f'<text x="{x+16}" y="216" class="sans" font-size="11" fill="#425466">{sub}</text>')
    c.append(f'<text x="{x+16}" y="236" class="sans" font-size="11" fill="#5b6776">{sub2}</text>')

# arrows between tiers
for x in [(230,238),(440,448),(650,658)]:
    pass
c.append('<line x1="230" y1="200" x2="268" y2="200" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')
c.append('<line x1="448" y1="200" x2="478" y2="200" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')
c.append('<text x="780" y="126" class="mono" font-size="10" fill="#5b6776">loaded once at model build</text>')

# reader box
c.append('<rect x="50" y="330" width="190" height="78" rx="6" fill="#FFFFFF" stroke="#8C7A66" stroke-width="1.2"/>')
c.append('<text x="66" y="354" class="sans" font-size="14" font-weight="600" fill="#1f2933">C reader workers</text>')
c.append('<text x="66" y="374" class="sans" font-size="11" fill="#425466">4 workers · pinned slots</text>')
c.append('<text x="66" y="392" class="sans" font-size="11" fill="#5b6776">64 × 2.29 MB (Gemma4)</text>')

# kernels band
c.append('<rect x="300" y="430" width="630" height="76" rx="6" fill="#FFFFFF" stroke="#5E7489" stroke-width="1.2"/>')
c.append('<text x="320" y="456" class="sans" font-size="14" font-weight="600" fill="#1f2933">Unified op layer and PTX kernels</text>')
c.append('<text x="320" y="476" class="sans" font-size="11" fill="#425466">RMSNorm · quantized GEMV · RoPE · attention · MoE gather/scatter · FlashAttention</text>')
c.append('<text x="320" y="493" class="mono" font-size="10" fill="#7a8594">single-token decode and 8/32-token prefill paths</text>')

# arrows
c.append('<line x1="145" y1="270" x2="145" y2="327" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')
c.append('<text x="158" y="303" class="mono" font-size="10" fill="#5b6776">read slice</text>')
# reader to Tier1: right from reader then up
c.append('<path d="M240 369 L520 369 L520 273" fill="none" stroke="#A33D1F" stroke-width="1.2" stroke-dasharray="5 4" marker-end="url(#arrowAccent)"/>')
c.append('<text x="374" y="360" class="mono" font-size="10" fill="#A33D1F">prefetch / stream</text>')
# Tier1 to kernels
c.append('<line x1="610" y1="270" x2="610" y2="427" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')
# Tier0 to kernels
c.append('<line x1="820" y1="270" x2="820" y2="427" stroke="#54606D" stroke-width="1.2" marker-end="url(#arrow)"/>')
c.append('<text x="822" y="352" class="mono" font-size="10" fill="#5b6776">static + scratch</text>')

c.append('<text x="58" y="556" class="sans" font-size="12" fill="#425466">Tier1 budget on Gemma4/MedGemma is min(free VRAM − 768 MiB, 5.6 GB); observed budgets range from 3.4 to 4.71 GB with KV capacity and free memory.</text>')
c.append('<text x="58" y="584" class="sans" font-size="12" fill="#425466">A 21.27 GB Qwen4 file runs with 1.464 GB Tier0, about 0.25 GB active experts per token, and 60 MiB of SSM state.</text>')
c.append('<text x="58" y="616" class="mono" font-size="10" fill="#7a8594">E-GEMMA · E-MED · E-MINI · E-HY · E-QWEN4 · E-NAN · E-BUDGET · E-TIER2</text>')
(BASE/"fig3_storage_tiers.html").write_text(page("Four-tier weight hierarchy and GIDX data flow","Tier3 GGUF file, Tier2 pinned host LRU, Tier1 VRAM expert LRU, and Tier0 VRAM static state feed the PTX op layer; a C reader prefetches expert slices directly by GIDX offset.", "".join(c), 1000, 650), encoding="utf-8")
print("wrote fig2, fig3")
