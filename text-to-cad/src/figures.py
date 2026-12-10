"""
Paso 7: figuras.

  results/entropia_vs_epocas.pdf   pérdida (entropía cruzada) de train y val contra épocas
  results/iou_comparado.pdf        IoU del modelo original contra el ajustado, pieza por pieza (test)
  results/iou_vs_prompt.pdf        IoU de test contra la longitud del prompt en tokens

  python figures.py
"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, load_split, prompt_messages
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


def longitud_prompt(model: str = "Qwen/Qwen3-1.7B") -> dict[str, int]:
    """Tokens del prompt (system + user con la plantilla de chat) por uid del test.

    preprocessing.py ya guarda `n_prompt`; en datos de antes de ese cambio se cuenta aquí.
    """
    rows = load_split("test")
    if all("n_prompt" in r for r in rows):
        return {r["uid"]: r["n_prompt"] for r in rows}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    out = {}
    for r in rows:
        text = tok.apply_chat_template(
            prompt_messages(r),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        out[r["uid"]] = len(tok(text, add_special_tokens=False)["input_ids"])
    return out


def iou_vs_prompt(n_bins: int = 5):
    with open(RESULTS / "metrics_test.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    largo = longitud_prompt()
    rows = [r for r in rows if r["uid"] in largo]
    x = np.array([largo[r["uid"]] for r in rows], dtype=float)
    nombres = {"base": "Qwen3-1.7B original", "lora": "Qwen3-1.7B + LoRA"}
    colores = {"base": GRIS, "lora": NARANJA}

    # Intervalos por cuantiles, para que cada uno tenga el mismo número de piezas
    bordes = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    grupo = np.clip(np.searchsorted(bordes, x, side="right") - 1, 0, len(bordes) - 2)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for t, dx in [("base", -0.15), ("lora", 0.15)]:
        iou = np.array([float(r[f"iou_{t}"] or 0) for r in rows])
        ej = np.array([float(r[f"ejecuta_{t}"] or 0) for r in rows])
        jit = np.random.default_rng(0).uniform(-0.01, 0.01, len(iou))
        axs[0].scatter(x, iou + jit, s=10, alpha=0.35, color=colores[t])
        for a, y in [(axs[0], iou), (axs[1], ej)]:
            cx, m, lo, hi = [], [], [], []
            for g in range(len(bordes) - 1):
                sel = grupo == g
                if sel.sum() < 2:
                    continue
                ci = bootstrap_ci(y[sel], b=2000)
                cx.append(np.median(x[sel]) + dx * np.ptp(x) / n_bins / 2)
                m.append(y[sel].mean())
                lo.append(m[-1] - ci[0])
                hi.append(ci[1] - m[-1])
            a.errorbar(
                cx,
                m,
                yerr=[lo, hi],
                fmt="o-",
                ms=4,
                capsize=3,
                color=colores[t],
                label=nombres[t],
            )
        r = np.corrcoef(x, iou)[0, 1] if iou.std() > 0 else float("nan")
        axs[0].plot([], [], " ", label=f"r de Pearson ({t}) = {r:+.2f}")
    axs[0].set(
        ylim=(-0.03, 1.03),
        xlabel="tokens del prompt",
        ylabel="IoU",
        title=f"(a) IoU por pieza y media por quintil (n = {len(rows)}, IC 95 %)",
    )
    axs[1].set(
        ylim=(0, 1.03),
        xlabel="tokens del prompt",
        ylabel="fracción que ejecuta",
        title="(b) Tasa de ejecución por quintil",
    )
    axs[0].legend(frameon=False, fontsize=7, loc="upper right")
    for b in bordes[1:-1]:
        for a in axs:
            a.axvline(b, color="k", lw=0.4, ls=":")
    fig.tight_layout()
    fig.savefig(RESULTS / "iou_vs_prompt.pdf")
    fig.savefig(RESULTS / "iou_vs_prompt.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    entropia_vs_epocas()
    iou_comparado()
    iou_vs_prompt()
    print(f"figuras en {RESULTS}")
