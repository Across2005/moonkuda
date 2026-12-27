from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import to_rgb

from build123d import Box, Pos, Compound, export_step, export_gltf

OUT = Path(r"E:\A3.8\release\moonkuda\docs\paper\submission")
SRC = OUT / "figures" / "source"
PREVIEW = OUT / "figures" / "preview"

# (name, x, y, z, dx, dy, dz, color)
boxes = [
    ("Hardware: GPU, NVMe, RAM", 0, 0, 4, 150, 100, 8, "#98A2B3"),
    ("Driver: nvcuda.dll", 0, 0, 14, 134, 86, 4, "#DDE2E8"),
    ("C ABI stub: 99 extern C", 0, 0, 22, 130, 82, 3, "#C24E2A"),
    ("Unified GPU engine", 0, 0, 34, 130, 82, 12, "#C8D2DC"),
    ("MoonBit control plane", 0, 0, 52, 130, 82, 12, "#DCE6EE"),
    ("Application and service", 0, 0, 68, 130, 82, 8, "#F1E9DD"),
]
for i in range(4):
    boxes.append((f"Tier{i}", 96, -33 + i * 22, 27, 20, 18, 18, "#D8C7B4"))

# Export CAD geometry via build123d.
solids = []
for name, x, y, z, dx, dy, dz, color in boxes:
    solids.append(Pos(x, y, z) * Box(dx, dy, dz))
compound = Compound(children=solids)
step_path = SRC / "architecture_concept.step"
glb_path = SRC / "architecture_concept.glb"
export_step(compound, str(step_path))
try:
    export_gltf(compound, str(glb_path))
except Exception as e:
    print("GLB export warning:", e)

# Minimal software renderer: orthographic, face-normal shading, one accent colour.
def hex_to_rgb(h):
    return np.array(to_rgb(h))

def shade(rgb, factor):
    return tuple(np.clip(rgb * factor, 0, 1))

fig = plt.figure(figsize=(14, 10.5), dpi=300, facecolor="#fcfcf8")
ax = fig.add_axes([0.02, 0.08, 0.72, 0.82], projection="3d")
ax.set_facecolor("#fcfcf8")
light = np.array([-0.45, -0.65, 0.75])
light = light / np.linalg.norm(light)

all_polys = []
all_colors = []
for name, x, y, z, dx, dy, dz, color in boxes:
    x0, x1 = x - dx / 2, x + dx / 2
    y0, y1 = y - dy / 2, y + dy / 2
    z0, z1 = z - dz / 2, z + dz / 2
    v = {
        "000": [x0, y0, z0], "100": [x1, y0, z0], "110": [x1, y1, z0], "010": [x0, y1, z0],
        "001": [x0, y0, z1], "101": [x1, y0, z1], "111": [x1, y1, z1], "011": [x0, y1, z1],
    }
    faces = [
        (["001", "101", "111", "011"], np.array([0, 0, 1])),   # top
        (["000", "010", "110", "100"], np.array([0, 0, -1])),  # bottom
        (["000", "100", "101", "001"], np.array([0, -1, 0])),  # front
        (["010", "011", "111", "110"], np.array([0, 1, 0])),   # back
        (["000", "001", "011", "010"], np.array([-1, 0, 0])),  # left
        (["100", "110", "111", "101"], np.array([1, 0, 0])),   # right
    ]
    base = hex_to_rgb(color)
    for keys, n in faces:
        f = 0.72 + 0.28 * max(0.0, float(np.dot(n, light)))
        all_polys.append([v[k] for k in keys])
        all_colors.append(shade(base, f))

coll = Poly3DCollection(all_polys, facecolors=all_colors, edgecolors="#4A5561", linewidths=0.55, alpha=1.0)
ax.add_collection3d(coll)

ax.set_xlim(-92, 120)
ax.set_ylim(-64, 64)
ax.set_zlim(0, 78)
ax.set_box_aspect((212, 128, 86))
ax.view_init(elev=20, azim=-58)
ax.set_proj_type("ortho")
ax.set_axis_off()

# Typography / legend
fig.text(0.055, 0.935, "MOONKUDA RUNTIME / ARCHITECTURE", fontsize=10.5, color="#6b5b4c", weight="semibold", family="DejaVu Sans")
fig.text(0.055, 0.895, "MoonKUDA runtime architecture", fontsize=20, color="#1f2933", weight="semibold", family="DejaVu Sans")
fig.text(0.055, 0.866, "Conceptual exploded view; logical layers only, not to scale", fontsize=11, color="#5b6776", family="DejaVu Sans")

legend = [
    ("Application and service", "#F1E9DD"),
    ("MoonBit control plane", "#DCE6EE"),
    ("Unified GPU engine", "#C8D2DC"),
    ("C ABI stub (99 extern \"C\")", "#C24E2A"),
    ("Driver: nvcuda.dll", "#DDE2E8"),
    ("Hardware: GPU, NVMe, RAM", "#98A2B3"),
    ("Tier0–Tier3 storage", "#D8C7B4"),
]
y0 = 0.76
for i, (label, color) in enumerate(legend):
    y = y0 - i * 0.070
    fig.patches.append(Rectangle((0.775, y - 0.012), 0.016, 0.018, transform=fig.transFigure, facecolor=color, edgecolor="#4A5561", linewidth=0.65))
    fig.text(0.800, y - 0.010, label, fontsize=10.2, color="#35404C", va="center", family="DejaVu Sans")

fig.text(0.775, 0.245, "Tier blocks sit to the right of the stack;\ncolour and the legend identify layers.", fontsize=9, color="#6b7280", family="DejaVu Sans", linespacing=1.45)
fig.text(0.055, 0.040, "3D model generated with build123d; the figure is illustrative and not a physical specification.", fontsize=7.8, color="#7a8594", family="DejaVu Sans")

preview = PREVIEW / "architecture_concept_white_model.png"
final = OUT / "figures" / "fig1_architecture_3d.png"
fig.savefig(preview, dpi=300, facecolor=fig.get_facecolor())
fig.savefig(final, dpi=300, facecolor=fig.get_facecolor())
print("STEP", step_path)
print("GLB", glb_path if glb_path.exists() else "not written")
print("PNG", preview)
print("FINAL", final)
