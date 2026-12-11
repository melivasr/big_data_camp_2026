"""Figura y tabla: corridas de la A100 contra las del M5, desde text-to-cad/results/audit."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AUDIT = Path(__file__).resolve().parents[2] / "text-to-cad" / "results" / "audit"
AQUI = Path(__file__).parent
ORDEN = [
    "20261210-it1",
    "20261210-it2",
    "20261210-it3",
    "20261210-it4",
    "m5-it2-n400",
    "m5-it2-n3500",
]
ETIQUETA = {
    "20261210-it1": "A100 it1\nn=400",
    "20261210-it2": "A100 it2\nn=400",
    "20261210-it3": "A100 it3\nn=400",
    "20261210-it4": "A100 it4\nn=800",
    "m5-it2-n400": "M5 réplica\nn=400",
    "m5-it2-n3500": "M5\nn=3500",
}


def leer(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


corr = {r["corrida"]: r for r in leer(AUDIT / "corridas.csv")}
pz = [
    r
    for r in leer(AUDIT / "piezas.csv")
    if r["split"] == "test" and r["modelo"] == "lora"
]
rng = np.random.default_rng(42)
filas = []
for c in ORDEN:
    iou = np.array([float(r["iou"] or 0) for r in pz if r["corrida"] == c])
    bs = [rng.choice(iou, len(iou)).mean() for _ in range(10_000)]
    filas.append(
        (
            c,
            iou.mean(),
            np.percentile(bs, 2.5),
            np.percentile(bs, 97.5),
            float(corr[c]["ejecuta_lora"]),
            float(corr[c]["min_entrenamiento"]),
            float(corr[c]["mejor_loss_val"]),
            len(iou),
        )
    )

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
x = np.arange(len(filas))
col = ["#7a8aa0" if c.startswith("2026") else "#d9662f" for c, *_ in filas]
m = np.array([f[1] for f in filas])
lo = m - np.array([f[2] for f in filas])
hi = np.array([f[3] for f in filas]) - m
ax[0].bar(x, m, color=col, yerr=[lo, hi], capsize=4)
for i, f in enumerate(filas):
    ax[0].text(i, f[3] + 0.015, f"{f[1]:.3f}", ha="center", fontsize=9)
ax[0].set_title("IoU medio en test con LoRA (IC 95 %)")
ax[1].bar(x, [f[4] for f in filas], color=col)
for i, f in enumerate(filas):
    ax[1].text(i, f[4] + 0.01, f"{f[4]:.0%}", ha="center", fontsize=9)
ax[1].set_ylim(0, 1.08)
ax[1].set_title("Código que ejecuta (LoRA)")
ax[2].bar(x, [f[5] for f in filas], color=col)
for i, f in enumerate(filas):
    ax[2].text(i, f[5] + 2, f"{f[5]:.1f}", ha="center", fontsize=9)
ax[2].set_title("Minutos de ajuste LoRA")
for a in ax:
    a.set_xticks(x, [ETIQUETA[f[0]] for f in filas], fontsize=8.5)
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "Qwen3-1.7B + LoRA: corridas en la A100 (gris) y en la Mac M5 (naranja)",
    fontsize=13,
)
fig.tight_layout()
fig.savefig(AQUI / "comparacion_a100_m5.png", dpi=150)
fig.savefig(AQUI / "comparacion_a100_m5.pdf")

with open(AQUI / "comparacion_a100_m5.md", "w", encoding="utf-8") as f:
    f.write(
        "| Corrida | n train | n test | Ejecuta | IoU medio (IC 95 %) | Mejor loss val | Min. de ajuste |\n|---|---|---|---|---|---|---|\n"
    )
    for c, mu, a, b, ej, mi, lv, n in filas:
        f.write(
            f"| {c} | {corr[c]['n_train']} | {n} | {ej:.0%} | {mu:.3f} ({a:.3f}–{b:.3f}) | {lv:.3f} | {mi:.1f} |\n"
        )
print((AQUI / "comparacion_a100_m5.md").read_text(encoding="utf-8"))
