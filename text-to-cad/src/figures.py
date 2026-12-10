"""
Paso 7: figuras.

  results/entropia_vs_epocas.pdf   pérdida (entropía cruzada) de train y val contra épocas
  results/iou_comparado.pdf        IoU del modelo original contra el ajustado, pieza por pieza (test)

  python figures.py
"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS
from evaluate import bootstrap_ci

GRIS, NARANJA, AZUL, VERDE = "#8C8C8C", "#DD8452", "#4C72B0", "#55A868"
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def entropia_vs_epocas():
    log = json.loads((RESULTS / "train_log.json").read_text(encoding="utf-8"))
    hist = log["log_history"]
    tr = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(*zip(*tr), color=NARANJA, lw=1, label="entrenamiento")
    ax.plot(*zip(*ev), "o-", color=AZUL, ms=4, label="validación")
    best = min(ev, key=lambda p: p[1])
    ax.axvline(best[0], color=VERDE, ls="--", lw=1)
    ax.annotate(
        f"mejor: {best[1]:.3f}",
        best,
        xytext=(8, 12),
        textcoords="offset points",
        color=VERDE,
    )
    ax.set(
        xlabel="época",
        ylabel="entropía cruzada (tokens del código)",
        title=f"Qwen3-1.7B + LoRA, {log['n_train']} ejemplos ({log['train_seconds'] / 60:.1f} min)",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "entropia_vs_epocas.pdf")
    fig.savefig(RESULTS / "entropia_vs_epocas.png", dpi=150)
    plt.close(fig)


def iou_comparado():
    with open(RESULTS / "metrics_test.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def col(name):
        return np.array([float(r[name]) if r[name] != "" else 0.0 for r in rows])

    iou = {"base": col("iou_base"), "lora": col("iou_lora")}
    ex = {"base": col("ejecuta_base"), "lora": col("ejecuta_lora")}
    nombres = {"base": "Qwen3-1.7B original", "lora": "Qwen3-1.7B + LoRA"}
    colores = {"base": GRIS, "lora": NARANJA}

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    a = axs[0]
    x = np.arange(2)
    for k, t in enumerate(["base", "lora"]):
        vals = [ex[t].mean(), iou[t].mean()]
        cis = [bootstrap_ci(ex[t]), bootstrap_ci(iou[t])]
        err = np.array(
            [
                [v - lo for v, (lo, _) in zip(vals, cis)],
                [hi - v for v, (_, hi) in zip(vals, cis)],
            ]
        )
        a.bar(
            x + (k - 0.5) * 0.38,
            vals,
            0.38,
            yerr=err,
            capsize=3,
            color=colores[t],
            label=nombres[t],
        )
    a.set_xticks(x, ["ejecuta", "IoU medio"])
    a.set(ylim=(0, 1), title=f"(a) Tasas por modelo (n = {len(rows)}, IC 95 %)")
    a.legend(frameon=False, fontsize=8)

    a = axs[1]
    a.scatter(iou["base"], iou["lora"], s=8, alpha=0.5, color=AZUL)
    a.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    d = iou["lora"] - iou["base"]
    a.text(
        0.03,
        0.95,
        f"mejora: {(d > 0).sum()}\nempeora: {(d < 0).sum()}\nempata: {(d == 0).sum()}",
        va="top",
        fontsize=8,
    )
    a.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="IoU original",
        ylabel="IoU con LoRA",
        title="(b) Pareado por pieza",
    )

    a = axs[2]
    for t in ["base", "lora"]:
        s = np.sort(iou[t])
        a.step(
            s,
            np.arange(1, len(s) + 1) / len(s),
            where="post",
            color=colores[t],
            label=nombres[t],
        )
    a.set(
        xlabel="IoU",
        ylabel="fracción de piezas ≤ IoU",
        title="(c) Distribución acumulada",
    )
    a.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(RESULTS / "iou_comparado.pdf")
    fig.savefig(RESULTS / "iou_comparado.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    entropia_vs_epocas()
    iou_comparado()
    print(f"figuras en {RESULTS}")
