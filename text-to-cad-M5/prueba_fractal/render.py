"""Ejecuta un script de CadQuery y renderiza el sólido `result` en un PNG (matplotlib, sin ventana)."""

import sys
from pathlib import Path

import cadquery as cq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

codigo, png = Path(sys.argv[1]).read_text(encoding="utf-8"), sys.argv[2]
ns = {}
exec(codigo, ns)  # noqa: S102 - ejecutar el código generado es el objetivo de la prueba
r = ns["result"]
s = r.val() if isinstance(r, cq.Workplane) else r
print(f"válido: {s.isValid()}  volumen: {s.Volume():.5f}  caras: {len(s.Faces())}")
bb = s.BoundingBox()
print(f"caja: {bb.xlen:.3f} x {bb.ylen:.3f} x {bb.zlen:.3f}")

verts, tris = s.tessellate(0.001, 0.1)
v = np.array([p.toTuple() for p in verts])
t = np.array(tris)
caras = v[t]
# Sombreado simple por la normal de cada triángulo
n = np.cross(caras[:, 1] - caras[:, 0], caras[:, 2] - caras[:, 0])
n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
luz = np.array([0.4, -0.5, 0.8])
luz /= np.linalg.norm(luz)
brillo = 0.35 + 0.65 * np.abs(n @ luz)
color = np.array([0.16, 0.42, 0.72])
colores = np.clip(color[None, :] * brillo[:, None] + 0.15 * brillo[:, None], 0, 1)

fig = plt.figure(figsize=(8, 8), dpi=160)
ax = fig.add_subplot(projection="3d")
ax.add_collection3d(Poly3DCollection(caras, facecolors=colores, edgecolors="none"))
c, m = (v.max(0) + v.min(0)) / 2, (v.max(0) - v.min(0)).max() / 2
ax.set_xlim(c[0] - m, c[0] + m)
ax.set_ylim(c[1] - m, c[1] + m)
ax.set_zlim(c[2] - m, c[2] + m)
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=35, azim=-60)
ax.set_axis_off()
ax.set_title("Fractal generado por Qwen3-1.7B + LoRA (réplica M5)", fontsize=12)
fig.savefig(png, bbox_inches="tight", facecolor="white")
print(f"PNG: {png}")
