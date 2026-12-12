"""
Figuras de la diapositiva de resultados (docs/presentacion_final/), en español y en inglés.

  python slide_figures.py                 # pérdida, IoU y código válido por corrida
  python slide_figures.py --renders ../results/paper/slides/renders   # además, el montaje de Blender

Lee results/runs/ con las utilidades de paper_figures.py y escribe los PDF en figuras/ de la presentación.
No toca las figuras del artículo. La IoU de forma sale de iou_alineada.csv o de
iou_forma_gguf.csv (la corrida de molab cuyo modelo está publicado, vuelto a generar con su GGUF Q8_0).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import paper_figures as pf
from evaluate import bootstrap_ci

SLIDES = Path(__file__).resolve().parents[2] / "docs" / "presentacion_final" / "figuras"
BASE_RUN = "m5-it2-n3500"  # salidas del modelo original en las 50 piezas comunes
C_BASE = "#8C8C8C"
GGUF = "iou_forma_gguf.csv"
# corridas de molab que no se reportan: sin salidas guardadas no se puede calcular su IoU de forma
OMIT = ("20261211-0525-molab-m5", "20261211-0618-molab-completo")
# De la A100 se reporta solo it2: mismas 50 piezas de prueba y mismo evaluador que la M5 (M5-400 es su réplica)
OMIT += ("20261210-it1", "20261210-it3", "20261210-it4", "m5-it2-n400")
COLORS = [*pf.C_RUNS, "#882255"]
MARKERS = "osD^vPX*h"

TXT = {
    "es": {
        "valid": "Código válido",
        "fail": "Falla",
        "overlay": "Superposición\n(alineada)",
        "gguf": "* medida con el modelo publicado (GGUF, 8 bits)",
    },
    "en": {
        "valid": "Valid code",
        "fail": "Fails",
        "overlay": "Overlay\n(aligned)",
        "gguf": "* measured with the published model (8-bit GGUF)",
    },
}


def name(run: dict) -> str:
    """Equipo y muestras de entrenamiento: A100-400, M5-3500, Blackwell-93k."""
    k, n = run["dir"].name, run["meta"].get("n_train") or 0
    hw = "M5" if pf.is_m5(k) else "Blackwell" if pf.is_molab(k) else "A100"
    return f"{hw}-{n // 1000}k" if n >= 10000 else f"{hw}-{n}"


def shape_iou(run: dict, tag: str = "lora") -> np.ndarray | None:
    for name in (GGUF, "iou_alineada.csv"):
        p = run["dir"] / name
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["modelo"] == tag]
            return np.array([float(r["iou_forma"] or 0) for r in rows])
    return None


def save(fig, stem: str, lang: str) -> None:
    if lang == "es":
        pf.comma_ticks(fig)
    out = SLIDES / f"{stem}{'' if lang == 'es' else '_en'}.pdf"
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"  {out.name}")


def fig_val(runs: dict, lang: str) -> None:
    t = pf.TEXT[lang]
    fig, ax = plt.subplots(figsize=(3.1, 2.25), layout="constrained")
    for i, (k, r) in enumerate(runs.items()):
        _, ev = pf.history(r["log"])
        ev = ev[ev[:, 2] > 0]  # sin la evaluación del paso 0 que guarda MLX
        ax.plot(
            ev[:, 0],
            ev[:, 1],
            ls="--" if pf.is_m5(k) else "-",
            marker=MARKERS[i],
            ms=2.8,
            color=COLORS[i],
            label=f"{r['meta'].get('n_train')} {t['smp']}",
        )
    ax.set(xlabel=t["epoch"], ylabel=t["ce"], ylim=(0, None))
    ax.legend(
        loc="upper right", ncols=2, fontsize=6, handlelength=1.6, columnspacing=0.8
    )
    save(fig, "fig1b_val_loss_runs", lang)


def fig_iou(runs: dict, lang: str) -> None:
    """IoU de forma media: el modelo original y LoRA en cada corrida."""
    t, s = pf.TEXT[lang], TXT[lang]
    base = shape_iou(runs[BASE_RUN], "base")
    bars = [(t["base"], base, C_BASE)]
    for r in runs.values():
        star = "*" if (r["dir"] / GGUF).exists() else ""
        bars.append((f"{name(r)}{star}", shape_iou(r), pf.C_LORA))
    fig, ax = plt.subplots(figsize=(4.8, 1.85), layout="constrained")
    for x, (_, v, c) in enumerate(bars):
        m = v.mean()
        lo, hi = bootstrap_ci(v)
        ax.bar(
            x,
            m,
            0.6,
            color=c,
            yerr=[[m - lo], [hi - m]],
            capsize=2,
            error_kw={"lw": 0.7},
        )
        ax.text(x, hi + 0.015, pf.dec(m, 2), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(
        range(len(bars)),
        [b[0] for b in bars],
        fontsize=8,
    )
    ax.set(ylim=(0, 1), ylabel=t["aligned"])
    ax.text(0.01, 0.97, s["gguf"], transform=ax.transAxes, fontsize=6, va="top")
    save(fig, "fig2b_iou_runs", lang)


def fig_outcome(runs: dict, lang: str) -> None:
    """Código válido o falla: el modelo original y la corrida con todo el dataset."""
    t, s = pf.TEXT[lang], TXT[lang]
    top = max(r["meta"].get("n_train") or 0 for r in runs.values())
    full = [k for k, r in runs.items() if r["meta"].get("n_train") == top]
    rows = [(t["base"], runs[full[-1]]["metrics"], "base")]
    rows += [(name(runs[k]), runs[k]["metrics"], "lora") for k in full]
    fig, ax = plt.subplots(figsize=(3.5, 1.2), layout="constrained")
    for y, (_, m, tag) in enumerate(rows):
        ok = float(np.mean([x[f"ejecuta_{tag}"] == "1" for x in m]))
        for left, f, c in (
            (0, ok, pf.FIG4_COLORS["exec"]),
            (ok, 1 - ok, pf.FIG4_COLORS["fail"]),
        ):
            ax.barh(y, f, left=left, color=c, height=0.72, edgecolor="white", lw=0.5)
            ax.text(
                left + f / 2,
                y,
                f"{100 * f:.0f}%",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white",
            )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel=t["share"])
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in pf.FIG4_COLORS.values()],
        [s["valid"], s["fail"]],
        loc="outside upper center",
        ncols=2,
        handlelength=1,
    )
    save(fig, "fig5_outcome", lang)


def crop(path: Path, pad: float = 0.1) -> np.ndarray:
    """Quita el margen vacío del render (la vista ortográfica deja aire alrededor de la pieza)."""
    img = plt.imread(path)
    n = int(img.shape[0] * pad)
    return img[n:-n, n:-n]


def fig_renders(rdir: Path, lang: str) -> None:
    """Las piezas en las que el modelo original genera un sólido: referencia, original, LoRA y superposición.

    La superposición junta la referencia sólida con las dos predicciones translúcidas en la pose de su IoU de forma.
    """
    t, s = pf.TEXT[lang], TXT[lang]
    sel = json.loads((rdir / "selected_pieces.json").read_text(encoding="utf-8"))
    rows = (
        ("gt", t["ref"], None),
        ("base", t["base"], "iou_base_aligned"),
        ("lora", t["lora"], "iou_aligned"),
        ("overlay_all", s["overlay"], None),
    )
    fig, axs = plt.subplots(
        len(rows), len(sel["pieces"]), figsize=(6.2, 4.9), layout="constrained"
    )
    for i, p in enumerate(sel["pieces"]):
        for j, (k, title, key) in enumerate(rows):
            ax = axs[j, i]
            ax.set_axis_off()
            ax.imshow(crop(rdir / f"{p['uid']}_{k}.png"))
            if j == 0:
                ax.set_title(f"#{p['uid']}", fontsize=9)
            if key:
                ax.text(
                    0.5,
                    0.0,
                    f"IoU = {pf.dec(p[key], 2)}",
                    ha="center",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=10,
                )
            if i == 0:
                ax.text(
                    -0.04,
                    0.5,
                    title.replace(" ", "\n", 1),
                    rotation=90,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=9.5,
                    multialignment="center",
                )
    save(fig, "fig8_blender_renders", lang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--renders", type=Path, help="carpeta con los renders y su selected_pieces.json"
    )
    args = ap.parse_args()
    pf.style()
    runs = {k: r for k, r in pf.load_runs(False).items() if k not in OMIT}
    for lang in TXT:
        pf.LANG = lang
        print(f"[{lang}]")
        fig_val(runs, lang)
        fig_iou(runs, lang)
        fig_outcome(runs, lang)
        if args.renders:
            fig_renders(args.renders, lang)


if __name__ == "__main__":
    main()
