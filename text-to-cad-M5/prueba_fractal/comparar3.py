"""Rejilla 2x3: nuestro modelo | Opus | esperado, para los dos prompts."""

import os
from pathlib import Path

os.chdir(Path(__file__).parent)  # los scripts de las piezas están junto a este archivo
import cadquery as cq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def solido(ruta):
    ns = {}
    exec(Path(ruta).read_text(encoding="utf-8"), ns)  # noqa: S102
    r = ns["result"]
    return r.val() if isinstance(r, cq.Workplane) else r


def iou(a, b):
    i = a.intersect(b).Volume()
    return i / (a.Volume() + b.Volume() - i)


def iou_c(a, b):
    ca, cb = a.Center(), b.Center()
    return iou(
        a.translate(cq.Vector(0, 0, 0) - ca), b.translate(cq.Vector(0, 0, 0) - cb)
    )


def dibujar(ax, s, titulo, color):
    v, t = s.tessellate(0.0005, 0.1)
    v = np.array([p.toTuple() for p in v])
    caras = v[np.array(t)]
    n = np.cross(caras[:, 1] - caras[:, 0], caras[:, 2] - caras[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    luz = np.array([0.4, -0.5, 0.8])
    luz /= np.linalg.norm(luz)
    b = 0.35 + 0.65 * np.abs(n @ luz)
    ax.add_collection3d(
        Poly3DCollection(
            caras,
            facecolors=np.clip(
                np.array(color)[None] * b[:, None] + 0.12 * b[:, None], 0, 1
            ),
            edgecolors="none",
        )
    )
    c, m = (v.max(0) + v.min(0)) / 2, (v.max(0) - v.min(0)).max() / 2
    ax.set_xlim(c[0] - m, c[0] + m)
    ax.set_ylim(c[1] - m, c[1] + m)
    ax.set_zlim(c[2] - m, c[2] + m)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=40, azim=-60)
    ax.set_axis_off()
    ax.set_title(titulo, fontsize=10)


esp = solido("esperado.py")
filas = [
    ("Prompt 1 (conceptual)", "qwen_prompt1_rescatado.py", "opus_prompt1.py"),
    ("Prompt 2 (estilo dataset)", "qwen_prompt2_rescatado.py", "opus_prompt2.py"),
]
fig = plt.figure(figsize=(15, 10), dpi=140)
for r, (nombre, nuestro, opus) in enumerate(filas):
    a, o = solido(nuestro), solido(opus)
    dibujar(
        fig.add_subplot(2, 3, 3 * r + 1, projection="3d"),
        a,
        f"{nombre}\nQwen3-1.7B + LoRA · no ejecuta (rescatado)\nIoU {iou(a, esp):.3f} · centrado {iou_c(a, esp):.3f}",
        (0.85, 0.40, 0.20),
    )
    dibujar(
        fig.add_subplot(2, 3, 3 * r + 2, projection="3d"),
        o,
        f"{nombre}\nClaude Opus · ejecuta a la primera\nIoU {iou(o, esp):.3f} · centrado {iou_c(o, esp):.3f}",
        (0.45, 0.30, 0.65),
    )
    dibujar(
        fig.add_subplot(2, 3, 3 * r + 3, projection="3d"),
        esp,
        f"{nombre}\nEsperado (Sierpinski nivel 2)",
        (0.16, 0.42, 0.72),
    )
fig.suptitle(
    "Mismo system prompt y mismo pedido: nuestro modelo contra Claude Opus", fontsize=14
)
fig.savefig("fractal_opus_vs_qwen.png", bbox_inches="tight", facecolor="white")
print("ok")
