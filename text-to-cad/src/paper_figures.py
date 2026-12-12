"""
Figuras para el artículo, a partir de las corridas archivadas en results/runs/.

  python paper_figures.py                  # figuras 2D y 3D de matplotlib + selección de piezas
  python paper_figures.py --lang es        # textos de las figuras en español (por defecto, inglés)
  blender -b -P paper_render.py            # renders de las piezas elegidas (ver paper_render.py)
  python paper_figures.py --montage        # junta los renders de Blender en una figura

Salida en results/paper/: cada figura en PDF (vectorial, fuentes incrustadas) y PNG a 300 dpi, con
anchos de una columna (3.5 in) y de dos columnas (7.16 in). Las mallas se leen de outputs/stl/ y solo se
usan las de la corrida principal: un STL más viejo que esa corrida es de otra y se descarta.
"""

import argparse
import csv
import json
import os
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patheffects
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import trimesh
from matplotlib.colors import LightSource, to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from common import OUTPUTS, RESULTS, read_jsonl
from evaluate import bootstrap_ci

OUT = (
    RESULTS / "paper"
)  # selected_pieces.json y renders/ (sin texto, comunes a los idiomas)
DEST = OUT / "en"  # figuras del idioma en curso: results/paper/<lang>/
LANG = "en"


def dec(x: float, d: int) -> str:
    """Número con la coma decimal en español y el punto en inglés."""
    s = f"{x:.{d}f}"
    return s.replace(".", ",") if LANG == "es" else s


ONE_COL, TWO_COL = 3.5, 7.16

# Okabe-Ito: distinguible con daltonismo y en escala de grises
C_BASE, C_LORA, C_REF = "#D55E00", "#0072B2", "#7F7F7F"
C_RUNS = [
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#CC79A7",
    "#0072B2",
    "#D55E00",
    "#000000",
    "#8C8C8C",
]

BW = 0.08  # ancho del suavizado de la figura 5, en log10(tokens)

TEXT = {
    "en": {
        "base": "Base model",
        "lora": "LoRA fine-tuned",
        "ref": "Reference",
        "epoch": "Epoch",
        "step": "Optimizer step",
        "ce": "Cross-entropy (code tokens)",
        "train": "train",
        "val": "validation",
        "best": "best val.",
        "val_runs": "Validation loss per run",
        "lr": "Learning rate",
        "grad": "Gradient norm",
        "exec": "Execution rate",
        "iou": "Mean IoU",
        "iou_ax": "IoU",
        "run": "Run",
        "run_smp": "Run (test samples)",
        "iou_base": "IoU, base model",
        "iou_lora": "IoU, LoRA",
        "improves": "LoRA better",
        "worse": "LoRA worse",
        "tie": "tie",
        "ecdf": "Fraction of test parts",
        "thr": r"IoU threshold $\tau$",
        "share": "Share of test parts",
        "tokens": "Generated tokens",
        "roll": "executes: smoothed mean IoU",
        "iter": "Iteration",
        "smp": "samples",
        "executes": "executes",
        "fails": "fails",
        "frac": "Fraction",
        "no_exec": "code\nerror",
        "overlay": "Overlay",
        "lora_short": "LoRA",
        "overlay_aligned": "Overlay, shape-IoU pose",
        "raw": "Direct IoU",
        "centered": "Centered IoU",
        "aligned": "Shape IoU",
        "null": "Shape IoU, null (other part)",
        "turned": "better after a 90° turn",
        "same": "other parts",
        "cat": {
            "exec": "Valid code: builds a solid",
            "exec_hi": "Executes, IoU ≥ 0.5",
            "exec_lo": "Executes, IoU < 0.5",
            "fail": "Fails (any error)",
            "api": "Non-existent API (AttributeError)",
            "args": "Invalid API usage (Type/ValueError)",
            "syntax": "Unclosed code (truncated output)",
            "geom": "Modeling kernel failure (OCC)",
            "timeout": "Timeout",
            "other": "Other error",
        },
    },
    "es": {
        "base": "Modelo original",
        "lora": "Ajustado con LoRA",
        "ref": "Referencia",
        "epoch": "Época",
        "step": "Paso del optimizador",
        "ce": "Entropía cruzada (tokens del código)",
        "train": "entrenamiento",
        "val": "validación",
        "best": "mejor val.",
        "val_runs": "Pérdida de validación por corrida",
        "lr": "Tasa de aprendizaje",
        "grad": "Norma del gradiente",
        "exec": "Tasa de ejecución",
        "iou": "IoU media",
        "iou_ax": "IoU",
        "run": "Corrida",
        "run_smp": "Corrida (muestras de test)",
        "iou_base": "IoU, modelo original",
        "iou_lora": "IoU, LoRA",
        "improves": "LoRA mejor",
        "worse": "LoRA peor",
        "tie": "empate",
        "ecdf": "Fracción de piezas de test",
        "thr": r"Umbral de IoU $\tau$",
        "share": "Fracción de piezas de test",
        "tokens": "Tokens generados",
        "roll": "ejecuta: IoU media suavizada",
        "iter": "Iteración",
        "smp": "muestras",
        "executes": "ejecuta",
        "fails": "falla",
        "frac": "Fracción",
        "no_exec": "error en\nel código",
        "overlay": "Superposición",
        "lora_short": "LoRA",
        "overlay_aligned": "Superposición, pose de forma",
        "raw": "IoU directa",
        "centered": "IoU centrada",
        "aligned": "IoU de forma",
        "null": "De forma, nula (otra pieza)",
        "turned": "mejora al girar 90°",
        "same": "resto de piezas",
        "cat": {
            "exec": "Código válido: genera un sólido",
            "exec_hi": "Ejecuta, IoU ≥ 0,5",
            "exec_lo": "Ejecuta, IoU < 0,5",
            "fail": "Falla (cualquier error)",
            "api": "API inexistente (AttributeError)",
            "args": "Uso inválido de la API (Type/ValueError)",
            "syntax": "Código sin cerrar (salida truncada)",
            "geom": "Falla del kernel de modelado (OCC)",
            "timeout": "Tiempo agotado",
            "other": "Otro error",
        },
    },
}
CAT_COLORS = {
    "exec_hi": "#009E73",
    "exec_lo": "#8FD1B9",
    "api": "#D55E00",
    "args": "#E69F00",
    "syntax": "#CC79A7",
    "geom": "#56B4E9",
    "timeout": "#999999",
    "other": "#4D4D4D",
}


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.1,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


class _CommaScalar(matplotlib.ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


class _CommaPercent(matplotlib.ticker.PercentFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_ticks(fig) -> None:
    """Coma decimal en las marcas de los ejes (figuras en español)."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is None:
                continue
            old = axis.get_major_formatter()
            if type(old) is matplotlib.ticker.ScalarFormatter:
                new = _CommaScalar()
                new.set_scientific(old._scientific)
                new.set_powerlimits(old._powerlimits)
                axis.set_major_formatter(new)
            elif type(old) is matplotlib.ticker.PercentFormatter:
                axis.set_major_formatter(_CommaPercent(old.xmax, old.decimals))


def save(fig, name: str) -> None:
    if LANG == "es":
        comma_ticks(fig)
    DEST.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST / f"{name}.pdf")
    fig.savefig(DEST / f"{name}.png", dpi=300)
    # para la hoja de contacto: todas con el ancho en píxeles de una figura de dos columnas a 300 dpi
    (DEST / "hires").mkdir(exist_ok=True)
    fig.savefig(DEST / "hires" / f"{name}.png", dpi=300 * TWO_COL / fig.get_figwidth())
    plt.close(fig)
    print(f"  {name}.pdf / .png")


def save_panel(fig, ax, name: str, pad: float = 0.04) -> None:
    """Guarda un panel suelto (recorte vectorial de la figura) en results/paper/slides/<idioma>/, para diapositivas."""
    if LANG == "es":
        comma_ticks(fig)
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
        fig.dpi_scale_trans.inverted()
    )
    d = OUT / "slides" / LANG
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches=bb.padded(pad), dpi=300)
    print(f"  slides/{LANG}/{name}.pdf / .png")


def panel(ax, letter: str) -> None:
    ax.text(
        -0.02,
        1.04,
        f"({letter})",
        transform=ax.transAxes,
        fontweight="bold",
        ha="right",
    )


# --------------------------------------------------------------------------- datos


def is_m5(run: str) -> bool:
    return run.startswith("m5-")


def is_molab(run: str) -> bool:
    return "-molab-" in run


def n_train_of(d: Path) -> int:
    try:
        return int(
            json.loads((d / "run.json").read_text(encoding="utf-8")).get("n_train") or 0
        )
    except (OSError, ValueError):
        return 0


def short(run: str) -> str:
    """Etiqueta corta: it1…it4 (A100), M5-<muestras> (Mac M5) y molab-<muestras> (RTX PRO 6000 en molab)."""
    if is_m5(run):
        return "M5-" + run.rsplit("-n", 1)[-1]
    if is_molab(run):
        n = n_train_of(RESULTS / "runs" / run)
        return f"molab-{n // 1000}k" if n >= 10000 else f"molab-{n}"
    return run.split("-", 1)[-1]


def run_order(d: Path) -> tuple:
    # A100 por fecha, después las réplicas de la M5 y las corridas de molab, cada grupo por tamaño
    if is_m5(d.name):
        return (1, n_train_of(d), d.name)
    if is_molab(d.name):
        return (2, n_train_of(d), d.name)
    return (0, 0, d.name)


def has_pieces(run: dict) -> bool:
    """Trae salidas generadas (test_*.jsonl, fuera de git) o la IoU alineada que se calcula con ellas."""
    return bool(run["gen"]["lora"]) or (run["dir"] / "iou_alineada.csv").exists()


def default_main(runs: dict) -> str | None:
    """La corrida principal: la de más muestras entre las que tienen datos por pieza (salidas e IoU alineada).

    Las corridas de A100 y molab solo archivan métricas, así que todas las figuras se arman con la misma
    corrida (M5-3500) y las de A100 y molab entran en las que comparan corridas.
    """
    if not runs:  # --montage no carga corridas
        return None
    full = [k for k, r in runs.items() if has_pieces(r)]
    if not full:
        return list(runs)[-1] if runs else None
    return max(full, key=lambda k: runs[k]["meta"].get("n_train") or 0)


def outcome_run(runs: dict) -> str:
    """La corrida de la figura de resultados por pieza: la de más muestras de entrenamiento (molab-93k)."""
    return max(runs, key=lambda k: runs[k]["meta"].get("n_train") or 0)


def default_gen(runs: dict, main: str) -> str:
    """La corrida de las figuras que necesitan salidas generadas y mallas (5, 7 y 8).

    Es la principal si trae sus test_*.jsonl. Si no (las carpetas de molab no los traen), la corrida con
    salidas que comparte más piezas de test con la principal y, entre esas, la de más muestras.
    """
    if runs[main]["gen"]["lora"]:
        return main
    uids = {x["uid"] for x in runs[main]["metrics"]}
    with_gen = [k for k, r in runs.items() if r["gen"]["lora"]]
    if not with_gen:
        return main
    return max(
        with_gen,
        key=lambda k: (
            len(uids & {x["uid"] for x in runs[k]["metrics"]}),
            runs[k]["meta"].get("n_train") or 0,
        ),
    )


def load_runs(include_smoke: bool) -> dict[str, dict]:
    runs = {}
    for d in sorted(
        (p for p in (RESULTS / "runs").iterdir() if p.is_dir()), key=run_order
    ):
        if "smoke" in d.name and not include_smoke:
            continue
        log = json.loads((d / "train_log.json").read_text(encoding="utf-8"))
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        with open(d / "metrics_test.csv", encoding="utf-8") as f:
            metrics = list(csv.DictReader(f))
        gen = {}
        for tag in ("base", "lora"):
            p = d / f"test_{tag}.jsonl"
            gen[tag] = {r["uid"]: r for r in read_jsonl(p)} if p.exists() else {}
        runs[d.name] = {
            "dir": d,
            "log": log,
            "meta": meta,
            "metrics": metrics,
            "gen": gen,
        }
    return runs


def history(log: dict) -> tuple[np.ndarray, np.ndarray]:
    tr = np.array(
        [
            (
                h["epoch"],
                h["loss"],
                h.get("grad_norm", np.nan),
                h.get("learning_rate", np.nan),
                h["step"],
            )
            for h in log["log_history"]
            if "loss" in h
        ],
        dtype=float,
    )
    lr0 = log.get("args", {}).get("lr")
    if len(tr) and np.isnan(tr[:, 3]).all() and lr0:
        # MLX no registra la tasa por paso: se reconstruye el calendario configurado, igual al de la A100
        # (calentamiento lineal del 5 % de los pasos y decaimiento coseno hasta 0).
        total = tr[:, 4].max()
        warm = np.ceil(0.05 * total)
        st = tr[:, 4]
        cos = 0.5 * (
            1 + np.cos(np.pi * np.clip(st - warm, 0, None) / max(total - warm, 1))
        )
        tr[:, 3] = np.where(st < warm, lr0 * st / warm, lr0 * cos)
    ev = np.array(
        [
            (h["epoch"], h["eval_loss"], h["step"])
            for h in log["log_history"]
            if "eval_loss" in h
        ],
        dtype=float,
    )
    return tr, ev


def col(metrics: list[dict], key: str) -> np.ndarray:
    return np.array([float(m[key] or 0) for m in metrics])


def categoria(ok: bool, err: str, iou: float) -> str:
    if ok:
        return "exec_hi" if iou >= 0.5 else "exec_lo"
    e = err or ""
    if e.startswith("AttributeError"):
        return "api"
    if e.startswith(("SyntaxError", "IndentationError")):
        return "syntax"
    kernel = ("StdFail", "Standard_", "No pending wires", "Null TopoDS")
    if (
        e.startswith(kernel[:2])
        or any(k in e for k in kernel[2:])
        or re.search(r"s.{1,2}lido inv", e)
    ):
        return "geom"
    if e.startswith(("TypeError", "ValueError")):
        return "args"
    if "tiempo" in e.lower() or "timeout" in e.lower():
        return "timeout"
    return "other"


# --------------------------------------------------------------------------- figuras 2D


def fig_training(runs: dict, main: str, t: dict) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(TWO_COL, 2.1), layout="constrained")
    tr, ev = history(runs[main]["log"])
    ax = axs[0]
    ax.plot(tr[:, 0], tr[:, 1], color=C_LORA, alpha=0.45, lw=0.8, label=t["train"])
    ax.plot(ev[:, 0], ev[:, 1], "o-", color=C_BASE, ms=3, label=t["val"])
    b = ev[np.argmin(ev[:, 1])]
    ax.axvline(b[0], color=C_REF, ls="--", lw=0.7)
    ax.annotate(
        f"{t['best']} {dec(b[1], 3)}",
        (b[0], b[1]),
        xytext=(-4, 14),
        textcoords="offset points",
        ha="right",
        fontsize=7,
    )
    ax.set(xlabel=t["epoch"], ylabel=t["ce"], title=short(main))
    ax.legend(loc="upper right")
    panel(ax, "a")

    ax = axs[1]
    for i, (name, r) in enumerate(runs.items()):
        _, ev = history(r["log"])
        ev = ev[ev[:, 2] > 0]  # sin la evaluación del paso 0 que guarda MLX
        n = r["meta"].get("n_train")
        ax.plot(
            ev[:, 0],
            ev[:, 1],
            ls="--" if is_m5(name) else "-",
            marker="osD^vPX*"[i % 8],
            ms=2.8,
            color=C_RUNS[i % len(C_RUNS)],
            label=f"{n} {t['smp']}",
        )
    ax.set(xlabel=t["epoch"], ylabel=t["ce"], title=t["val_runs"])
    ax.legend(
        loc="upper right", ncols=2, fontsize=5.5, handlelength=1.6, columnspacing=0.8
    )
    panel(ax, "b")

    ax = axs[2]
    ax.plot(tr[:, 4], tr[:, 2], color=C_REF, lw=0.8)
    ax.set(xlabel=t["step"], ylabel=t["grad"], ylim=(0, None), title=short(main))
    if np.isnan(
        tr[:, 2]
    ).all():  # MLX no registra la norma del gradiente: el eje queda solo para la tasa
        ax.set_ylabel("")
        ax.set_yticks([])
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(tr[:, 4], tr[:, 3], color=C_LORA, lw=1.2)
    ax2.set_ylabel(t["lr"], color=C_LORA)
    ax2.tick_params(axis="y", colors=C_LORA)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax2.set_ylim(0, None)
    panel(ax, "c")
    save_panel(fig, axs[1], "fig1b_val_loss_runs")
    save(fig, "fig1_training")


def fig_runs(runs: dict, t: dict) -> None:
    names = list(runs)
    x = np.arange(len(names))
    w = 0.38
    fig, axs = plt.subplots(1, 2, figsize=(TWO_COL, 2.1), layout="constrained")
    for k, (ax, kind) in enumerate(zip(axs, ("ejecuta", "iou"))):
        for j, (tag, c) in enumerate((("base", C_BASE), ("lora", C_LORA))):
            means, lo, hi = [], [], []
            for name in names:
                v = col(runs[name]["metrics"], f"{kind}_{tag}")
                a, b = bootstrap_ci(v)
                means.append(v.mean())
                lo.append(v.mean() - a)
                hi.append(b - v.mean())
            pos = x + (j - 0.5) * w
            ax.bar(
                pos,
                means,
                w,
                color=c,
                label=t[tag],
                yerr=[lo, hi],
                capsize=2,
                error_kw={"lw": 0.6},
            )
            for p, m, h in zip(pos, means, hi):
                ax.text(
                    p, m + h + 0.015, dec(m, 2), ha="center", va="bottom", fontsize=6
                )
        ax.set_xticks(
            x,
            [f"{short(n)} ({len(runs[n]['metrics'])})" for n in names],
            fontsize=6.5,
            rotation=30,
            ha="right",
            rotation_mode="anchor",
        )
        ax.set(
            ylim=(0, 1.08),
            ylabel=t["exec"] if kind == "ejecuta" else t["iou"],
            xlabel=t["run_smp"],
        )
        panel(ax, "ab"[k])
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    save_panel(fig, axs[1], "fig2b_iou_runs")
    save(fig, "fig2_runs_summary")


def fig_iou_paired(runs: dict, main: str, t: dict) -> None:
    m = runs[main]["metrics"]
    ib, il = col(m, "iou_base"), col(m, "iou_lora")
    fig, axs = plt.subplots(1, 2, figsize=(TWO_COL, 2.6), layout="constrained")
    ax = axs[0]
    rng = np.random.default_rng(0)
    jit = lambda v: np.clip(v + rng.uniform(-0.008, 0.008, len(v)), 0, 1)
    for mask, c, lab in (
        (il > ib, C_LORA, t["improves"]),
        (il < ib, C_BASE, t["worse"]),
        (il == ib, C_REF, t["tie"]),
    ):
        ax.scatter(
            jit(ib[mask]),
            jit(il[mask]),
            s=9,
            color=c,
            alpha=0.75,
            lw=0,
            label=f"{lab} ({mask.sum()})",
        )
    ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        xlabel=t["iou_base"],
        ylabel=t["iou_lora"],
        aspect="equal",
    )
    ax.legend(loc="center right", handletextpad=0.2)
    panel(ax, "a")

    ax = axs[1]
    grid = np.linspace(0, 1, 401)
    for v, c, lab in ((ib, C_BASE, t["base"]), (il, C_LORA, t["lora"])):
        ax.plot(
            grid,
            [(v >= g).mean() for g in grid],
            color=c,
            lw=1.4,
            label=lab,
            drawstyle="steps-post",
        )
    ax.set_xlabel(t["thr"])
    ax.set_ylabel(r"$P(\mathrm{IoU} \geq \tau)$")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right")
    panel(ax, "b")
    save(fig, "fig3_iou_paired")


def load_aligned(run: dict) -> list[dict] | None:
    p = run["dir"] / "iou_alineada.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_aligned(runs: dict, main: str, t: dict) -> None:
    """IoU directa, centrada y de forma (align_iou.py, como en la presentación): por pieza y por corrida."""
    rows = load_aligned(runs[main])
    if rows is None:
        return

    def v(rs, k, tag):
        return np.array([float(x[k] or 0) for x in rs if x["modelo"] == tag])

    fig, axs = plt.subplots(
        1, 2, figsize=(TWO_COL, 2.6), layout="constrained", width_ratios=(1, 1.35)
    )
    ax = axs[0]
    raw, ali = v(rows, "iou_cruda", "lora"), v(rows, "iou_forma", "lora")
    turned = np.array(
        [x["giro_forma"] == "1" for x in rows if x["modelo"] == "lora"]
    ) & (ali - raw > 0.1)
    for mask, c, lab in ((turned, C_BASE, t["turned"]), (~turned, C_LORA, t["same"])):
        ax.scatter(
            raw[mask],
            ali[mask],
            s=10,
            color=c,
            alpha=0.8,
            lw=0,
            label=f"{lab} ({mask.sum()})",
        )
    ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls="--")
    ax.set(
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.03),
        xlabel=t["raw"],
        ylabel=t["aligned"],
        aspect="equal",
        title=f"LoRA {short(main)}",
    )
    ax.legend(loc="lower right", handletextpad=0.2)
    panel(ax, "a")

    ax = axs[1]
    groups = [(f"{t['base']}\n{short(main)}", rows, "base")] + [
        (f"LoRA\n{short(k)}", r_a, "lora")
        for k, r in runs.items()
        if (r_a := load_aligned(r)) is not None
    ]
    x = np.arange(len(groups))
    w = 0.2
    for j, (key, c, lab) in enumerate(
        (
            ("iou_cruda", C_REF, t["raw"]),
            ("iou_centrada", "#90A4AE", t["centered"]),
            ("iou_forma", C_LORA, t["aligned"]),
            ("iou_forma_nula", "#D6D6D6", t["null"]),
        )
    ):
        means, lo, hi = [], [], []
        for _, rs, tag in groups:
            vv = v(rs, key, tag)
            a, b = bootstrap_ci(vv)
            means.append(vv.mean())
            lo.append(vv.mean() - a)
            hi.append(b - vv.mean())
        pos = x + (j - 1.5) * w
        ax.bar(
            pos,
            means,
            w,
            color=c,
            label=lab,
            yerr=[lo, hi],
            capsize=2,
            error_kw={"lw": 0.6},
        )
        for p_, m_, h_ in zip(pos, means, hi):
            ax.text(
                p_, m_ + h_ + 0.015, dec(m_, 2), ha="center", va="bottom", fontsize=5
            )
    ax.set_xticks(x, [g[0] for g in groups], fontsize=6.5)
    ax.set(ylim=(0, 1.0), ylabel=t["iou"])
    ax.legend(loc="upper left", fontsize=6)
    panel(ax, "b")
    save(fig, "fig3b_iou_aligned")


C_FAIL = "#616161"  # fallas: x de la figura 5

FIG4_COLORS = {"exec": CAT_COLORS["exec_hi"], "fail": "#9E9E9E"}


def fig_errors(runs: dict, main: str, t: dict) -> None:
    """Resultado por pieza: código válido (genera un sólido) o falla (cualquier error).

    Solo dos barras: el modelo original y LoRA en la corrida `main` (la de más datos, molab-93k).
    """
    rows = [
        (t["base"], runs[main]["metrics"], "base"),
        (f"LoRA {short(main)}", runs[main]["metrics"], "lora"),
    ]
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.3), layout="constrained")
    for y, (_, m, tag) in enumerate(rows):
        ok = np.mean([x[f"ejecuta_{tag}"] == "1" for x in m])
        left = 0.0
        for c, f in (("exec", ok), ("fail", 1 - ok)):
            if f == 0:
                continue
            ax.barh(
                y,
                f,
                left=left,
                color=FIG4_COLORS[c],
                height=0.7,
                edgecolor="white",
                lw=0.5,
            )
            if f >= 0.06:
                ax.text(
                    left + f / 2,
                    y,
                    f"{100 * f:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
            left += f
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.5)
    ax.invert_yaxis()  # el original arriba, después las corridas en orden
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel(t["share"])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in FIG4_COLORS.values()],
        [t["cat"]["exec"], t["cat"]["fail"]],
        loc="outside lower center",
        ncols=2,
        fontsize=6.5,
        handlelength=1,
        columnspacing=1,
    )
    if LANG == "es":
        comma_ticks(fig)
    d = OUT / "slides" / LANG
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):  # la figura entera, para la diapositiva de resultados
        fig.savefig(d / f"fig5_outcome.{ext}", dpi=300)
    save(fig, "fig4_error_taxonomy")


def token_curve(run: dict, bw: float = BW) -> dict:
    """IoU de LoRA contra tokens generados, para la figura 5 y su análisis en paper_sheet.py.

    Para los prompts que ejecutan, media de la IoU suavizada con un núcleo gaussiano de ancho `bw` en
    log10(tokens), evaluada en una malla regular; los que fallan se devuelven aparte, solo con sus tokens.
    """
    m = run["metrics"]
    gen = run["gen"]["lora"]
    tok = np.array([float(gen.get(x["uid"], {}).get("n_tokens") or np.nan) for x in m])
    il = col(m, "iou_lora")
    has = ~np.isnan(tok)
    ok = np.array([x["ejecuta_lora"] == "1" for x in m]) & has
    fail = ~np.array([x["ejecuta_lora"] == "1" for x in m]) & has
    t_ok, i_ok = tok[ok], il[ok]
    lx = np.log10(t_ok)
    grid = np.linspace(lx.min(), lx.max(), 120)
    w = np.exp(-0.5 * ((grid[:, None] - lx[None, :]) / bw) ** 2)
    smooth = (w * i_ok).sum(1) / w.sum(1)
    return {
        "tok": t_ok,
        "iou": i_ok,
        "grid": 10**grid,
        "smooth": smooth,
        "fail": np.sort(tok[fail]),
        "cap": float(np.nanmax(tok)),
    }


def fig_tokens(runs: dict, main: str, t: dict) -> None:
    c = token_curve(runs[main])
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.2), layout="constrained")
    ax.scatter(c["tok"], c["iou"], s=5, color=C_LORA, alpha=0.25, lw=0)
    ax.plot(c["grid"], c["smooth"], color=C_LORA, lw=1.6, label=t["roll"])
    y_fail = -0.1
    xs, cnt = np.unique(c["fail"], return_counts=True)
    ax.scatter(
        xs,
        np.full(len(xs), y_fail),
        marker="x",
        s=14,
        lw=0.9,
        color=C_FAIL,
        label=t["fails"],
    )
    for x, k in zip(xs, cnt):
        if k > 1:
            ax.text(
                x,
                y_fail + 0.04,
                f"×{k}",
                ha="center",
                va="bottom",
                fontsize=5.5,
                color=C_FAIL,
            )
    ax.axhline(-0.05, color="#CCCCCC", lw=0.5)
    ax.set_xscale("log")
    ax.set(xlabel=t["tokens"] + " (log)", ylabel=t["iou_lora"], ylim=(-0.15, 1.02))
    ax.set_yticks(
        [y_fail, 0, 0.2, 0.4, 0.6, 0.8, 1.0],
        [t["fails"], *(dec(v, 1) for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0))],
    )
    ax.get_yticklabels()[0].set_color(C_FAIL)
    ax.legend(loc="upper right")
    save(fig, "fig5_iou_vs_tokens")


# --------------------------------------------------------------------------- figuras 3D


def fig_hist3d(runs: dict, t: dict) -> None:
    names = list(runs)
    bins = np.linspace(0, 1, 11)
    fig = plt.figure(figsize=(ONE_COL, 2.9))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    dx, dy = 0.08, 0.5
    for i, name in reversed(list(enumerate(names))):
        v = col(runs[name]["metrics"], "iou_lora")
        h, _ = np.histogram(v, bins=bins)
        h = h / len(v)
        c = C_RUNS[i % len(C_RUNS)]
        ax.bar3d(
            bins[:-1] + 0.01,
            np.full(10, i) - dy / 2,
            np.zeros(10),
            dx,
            dy,
            h,
            color=c,
            shade=True,
            alpha=0.95,
            edgecolor="k",
            linewidth=0.15,
        )
    ax.set_yticks(range(len(names)), [str(i + 1) for i in range(len(names))])
    ax.set_ylabel(t["iter"], labelpad=-2)
    ax.set_xlabel(t["iou_lora"], labelpad=-2)
    ax.tick_params(pad=-2, labelsize=6)
    ax.view_init(elev=24, azim=-58)
    ax.set_box_aspect((1.4, 1.0, 0.7), zoom=0.86)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0))
        a.pane.set_edgecolor("#BBBBBB")
        a._axinfo["grid"]["linewidth"] = 0.3
    fig.subplots_adjust(left=0, right=0.9, bottom=0.03, top=1)
    fig.text(0.97, 0.56, t["frac"], rotation=90, ha="center", va="center")
    save(fig, "fig6_iou_hist3d")


BATCH_WINDOW = 15 * 60  # una evaluación escribe todos sus STL en pocos minutos


def last_batch(kind: str) -> float:
    """Inicio del último lote de STL escrito en outputs/stl/<kind>/.

    outputs/ se reescribe en cada corrida y un STL que la nueva no reemplaza (porque su programa ya no
    ejecuta) se queda de la anterior. Solo el último lote es de la corrida que evaluó al final.
    """
    times = [p.stat().st_mtime for p in (OUTPUTS / "stl" / kind).glob("*.stl")]
    return max(times) - BATCH_WINDOW if times else float("inf")


def stl_path(kind: str, uid: str, since: float | None) -> Path | None:
    p = OUTPUTS / "stl" / kind / f"{uid}.stl"
    if not p.exists():
        return None
    if since is not None and p.stat().st_mtime < since:
        return None  # STL de otra corrida
    return p


def select_pieces(
    runs: dict, main: str, since: float | None, targets=(1.0, 0.9, 0.65, 0.35)
) -> list[dict]:
    r = runs[main]
    ali = {
        x["uid"]: float(x["iou_forma"] or 0)
        for x in (load_aligned(r) or [])
        if x["modelo"] == "lora"
    }
    cand = []
    for m in r["metrics"]:
        if m["ejecuta_lora"] != "1":
            continue
        gt = stl_path("gt_test", m["uid"], None)
        lo = stl_path("test_lora", m["uid"], since or last_batch("test_lora"))
        if not (gt and lo):
            continue
        faces = len(trimesh.load_mesh(gt).faces)
        cand.append(
            {
                "uid": m["uid"],
                "iou_lora": float(m["iou_lora"]),
                "iou_base": float(m["iou_base"] or 0),
                "error_base": m["error_base"],
                "error_lora": m["error_lora"],
                "faces": faces,
                "gt": gt,
                "lora": lo,
                "base": stl_path(
                    "test_base", m["uid"], since or last_batch("test_base")
                )
                if m["ejecuta_base"] == "1"
                else None,
                "lora_aligned": al
                if (
                    al := OUTPUTS / "stl" / "test_lora_alineada" / f"{m['uid']}.stl"
                ).exists()
                else None,
                "iou_aligned": ali.get(m["uid"]),
            }
        )
    con_base = [c for c in cand if c["base"]]
    if con_base:  # piezas en las que el modelo original también ejecuta: las tres mallas se comparan
        chosen = sorted(con_base, key=lambda c: -c["iou_lora"])[:5]
        targets = ()
    else:
        chosen = []
    for tgt in targets:
        pool = [
            c for c in cand if c not in chosen and abs(c["iou_lora"] - tgt) <= 0.06
        ] or [
            min(
                (c for c in cand if c not in chosen),
                key=lambda c: abs(c["iou_lora"] - tgt),
            )
        ]
        chosen.append(
            max(pool, key=lambda c: c["faces"])
        )  # la pieza más compleja dentro del rango
    both = [c for c in cand if c["base"] and c not in chosen]
    if (
        both and targets
    ):  # la que mejor le sale al modelo original, para que su fila no quede vacía
        chosen.append(max(both, key=lambda c: (c["iou_base"], c["faces"])))
    sel = [
        {
            k: (v.relative_to(OUTPUTS.parent).as_posix() if isinstance(v, Path) else v)
            for k, v in c.items()
        }
        for c in chosen
    ]
    (OUT / "selected_pieces.json").write_text(
        json.dumps({"run": main, "pieces": sel}, indent=2), encoding="utf-8"
    )
    print(f"  selected_pieces.json: {[c['uid'] for c in sel]}")
    return chosen


def frame(paths: list[Path | None]) -> tuple[np.ndarray, float]:
    """Centro y escala comunes a todas las mallas de una pieza.

    Se usa la caja que encierra a la referencia y a las predicciones, así un error de escala o de
    posición se ve en la figura en vez de quedar oculto al normalizar cada malla por separado.
    """
    b = np.array([trimesh.load_mesh(p).bounds for p in paths if p is not None])
    lo, hi = b[:, 0].min(axis=0), b[:, 1].max(axis=0)
    return (lo + hi) / 2, float((hi - lo).max())


def draw_mesh(ax, path: Path | None, color: str, label: str, fr) -> None:
    ax.set_axis_off()
    if path is None:
        # x roja detrás y el texto negro encima, con un halo blanco fino para que se lea
        for xs in ((0.36, 0.64), (0.64, 0.36)):
            ax.add_artist(
                matplotlib.lines.Line2D(
                    xs,
                    (0.34, 0.66),
                    transform=ax.transAxes,
                    color="#D62728",
                    lw=3.2,
                    solid_capstyle="round",
                    zorder=1,
                )
            )
        ax.text2D(
            0.5,
            0.5,
            label,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=7.5,
            fontweight="bold",
            color="black",
            zorder=2,
            path_effects=[
                matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")
            ],
        )
        return
    mesh = trimesh.load_mesh(path)
    tris = ((mesh.vertices - fr[0]) / fr[1])[mesh.faces]
    ls = LightSource(azdeg=315, altdeg=50)
    shade = ls.shade_normals(mesh.face_normals, fraction=1.0)
    rgb = np.array(to_rgb(color))
    fc = np.clip(0.06 + (0.4 + 0.6 * shade[:, None]) * rgb, 0, 1)
    # el borde del mismo color tapa las costuras claras entre triángulos vecinos
    ax.add_collection3d(
        Poly3DCollection(tris, facecolors=fc, edgecolors=fc, linewidths=0.15)
    )
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-0.5, 0.5)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(elev=28, azim=-55)


def fig_meshes(pieces: list[dict], t: dict) -> None:
    fig = plt.figure(figsize=(TWO_COL, 4.3))
    cols = (
        ("gt", C_REF, t["ref"]),
        ("base", C_BASE, t["base"]),
        ("lora", C_LORA, t["lora"]),
    )
    n = len(pieces)
    for i, p in enumerate(pieces):
        fr = frame([p["gt"], p["base"], p["lora"]])
        for j, (k, c, title) in enumerate(cols):
            ax = fig.add_subplot(len(cols), n, j * n + i + 1, projection="3d")
            draw_mesh(ax, p[k], c, t["no_exec"], fr)
            if i == 0:
                ax.text2D(
                    -0.08,
                    0.5,
                    title,
                    rotation=90,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
            if k == "gt":
                ax.set_title(f"#{p['uid']}", fontsize=7, pad=-4)
            if k != "gt":
                iou = p[f"iou_{k}"]
                ok = p[k] is not None
                ax.text2D(
                    0.5,
                    -0.02,
                    f"IoU = {dec(iou, 2)}" if ok else "",
                    ha="center",
                    transform=ax.transAxes,
                    fontsize=7,
                )
    fig.subplots_adjust(
        left=0.03, right=1, bottom=0.05, top=0.95, wspace=-0.1, hspace=0.05
    )
    save(fig, "fig7_meshes_mpl3d")


# --------------------------------------------------------------------------- montaje de Blender


def montage(t: dict, kind: str = "lora") -> None:
    """Renders de Blender: referencia, salida del modelo y superposición.

    kind="lora" arma la figura 8 (modelo ajustado) y kind="base" la 7 (modelo original), con las mismas piezas.
    """
    sel = json.loads((OUT / "selected_pieces.json").read_text(encoding="utf-8"))[
        "pieces"
    ]
    rdir = OUT / "renders"
    ov = "overlay" if kind == "lora" else "overlay_base"
    rows = (("gt", t["ref"]), (kind, t[kind]), (ov, t["overlay"]))
    if kind == "lora" and any(p.get("lora_aligned") for p in sel):
        rows += (("overlay_aligned", t["overlay_aligned"]),)
    fig, axs = plt.subplots(
        len(rows), len(sel), figsize=(TWO_COL, 1.55 * len(rows)), layout="constrained"
    )
    for i, p in enumerate(sel):
        for j, (k, title) in enumerate(rows):
            ax = axs[j, i]
            ax.set_axis_off()
            img = rdir / f"{p['uid']}_{k}.png"
            if img.exists():
                ax.imshow(plt.imread(img))
            if j == 0:
                ax.set_title(f"#{p['uid']}", fontsize=7.5)
            elif k in (kind, "overlay_aligned"):
                iou_k = p["iou_aligned"] if k == "overlay_aligned" else p[f"iou_{kind}"]
                ax.text(
                    0.5,
                    -0.04,
                    f"IoU = {dec(iou_k, 2)}" if iou_k is not None else "",
                    ha="center",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=7.5,
                )
            if i == 0:
                ax.text(
                    -0.04,
                    0.5,
                    title,
                    rotation=90,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
    save(fig, "fig8_blender_renders" if kind == "lora" else "fig7_blender_base")


CMP_DIR = (
    OUT / "a100_vs_m5"
)  # mismas piezas renderizadas con la A100 (it4) y con la Mac M5 (M5-3500)


def fig_a100_vs_m5(t: dict) -> None:
    """Las piezas de los renders de it4 en la A100, generadas también por M5-3500 en la Mac M5.

    Filas: referencia, LoRA y superposición de la A100; LoRA y superposición de la M5. Cada máquina tiene su
    propio marco (la caja que encierra la referencia y su predicción).
    """
    sel = json.loads(
        (CMP_DIR / "renders_a100" / "selected_pieces.json").read_text(encoding="utf-8")
    )["pieces"]
    with open(CMP_DIR / "piezas.csv", encoding="utf-8") as f:
        iou = {r["uid"]: r for r in csv.DictReader(f)}
    a, m = CMP_DIR / "renders_a100", CMP_DIR / "renders_m5"
    rows = (
        (a, "gt", t["ref"], None),
        (a, "lora", f"{t['lora_short']}\nA100 (it4)", "iou_lora_a100"),
        (a, "overlay", f"{t['overlay']}\nA100", None),
        (m, "lora", f"{t['lora_short']}\nMac M5 (M5-3500)", "iou_lora_m5"),
        (m, "overlay", f"{t['overlay']}\nMac M5", None),
        (m, "overlay_aligned", f"{t['overlay_aligned']}\nMac M5", "iou_forma_m5"),
    )
    fig, axs = plt.subplots(
        len(rows), len(sel), figsize=(TWO_COL, 8.6), layout="constrained"
    )
    for i, p in enumerate(sel):
        for j, (d, k, title, key) in enumerate(rows):
            ax = axs[j, i]
            ax.set_axis_off()
            img = d / f"{p['uid']}_{k}.png"
            if img.exists():
                ax.imshow(plt.imread(img))
            if j == 0:
                ax.set_title(f"#{p['uid']}", fontsize=7.5)
            if key:
                ax.text(
                    0.5,
                    -0.04,
                    f"IoU = {dec(float(iou[p['uid']][key]), 2)}",
                    ha="center",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=7.5,
                )
            if i == 0:
                ax.text(
                    -0.04,
                    0.5,
                    title,
                    rotation=90,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=7.5,
                )
    save(fig, "fig9_a100_vs_m5")


def renders_ready() -> bool:
    sel = OUT / "selected_pieces.json"
    if not sel.exists():
        return False
    uids = [p["uid"] for p in json.loads(sel.read_text(encoding="utf-8"))["pieces"]]
    return all(
        (OUT / "renders" / f"{u}_{k}.png").exists()
        for u in uids
        for k in ("gt", "lora", "overlay", "base", "overlay_base")
    ) and all(
        (OUT / "renders" / f"{p['uid']}_overlay_aligned.png").exists()
        for p in json.loads(sel.read_text(encoding="utf-8"))["pieces"]
        if p.get("lora_aligned")
    )


def main():
    global DEST, LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=[*TEXT, "all"], default="all")
    ap.add_argument(
        "--run", help="corrida principal (por defecto, la última que no es smoke)"
    )
    ap.add_argument(
        "--gen-run",
        help="corrida de las figuras 5, 7 y 8, que necesitan salidas generadas y mallas "
        "(por defecto, la principal si las trae; si no, la más cercana que las trae)",
    )
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument(
        "--since",
        help="fecha ISO desde la que un STL de outputs/ cuenta como de la corrida principal "
        "(por defecto, el último lote escrito)",
    )
    ap.add_argument(
        "--montage", action="store_true", help="solo junta los renders de Blender"
    )
    ap.add_argument(
        "--no-sheet", action="store_true", help="no arma las hojas de contacto"
    )
    ap.add_argument(
        "--open", action="store_true", help="abre las hojas en el visor del sistema"
    )
    args = ap.parse_args()
    style()
    langs = list(TEXT) if args.lang == "all" else [args.lang]
    runs = None if args.montage else load_runs(args.include_smoke)
    main_run = args.run or default_main(runs)
    gen_run = args.gen_run or (default_gen(runs, main_run) if runs else None)
    since = datetime.fromisoformat(args.since).timestamp() if args.since else None
    for lang in langs:
        t = TEXT[lang]
        DEST = OUT / lang
        LANG = lang
        if not args.montage:
            print(
                f"[{lang}] corridas: {list(runs)}; principal: {main_run}; "
                f"figuras 5, 7 y 8: {gen_run} -> {DEST}"
            )
            fig_training(runs, main_run, t)
            fig_runs(runs, t)
            fig_iou_paired(runs, main_run, t)
            fig_aligned(runs, main_run, t)
            fig_errors(runs, outcome_run(runs), t)
            fig_tokens(runs, gen_run, t)
            # la figura 6 (histograma 3D) ya no va en el artículo; la 7 son los renders del original
            select_pieces(runs, gen_run, since)
        if args.montage or renders_ready():
            montage(t, "base")
            montage(t, "lora")
        if (CMP_DIR / "piezas.csv").exists():
            fig_a100_vs_m5(t)
        else:
            print(
                "  (faltan renders de Blender: fig8 queda pendiente; ver paper_render.py)"
            )
    if not args.no_sheet:
        import paper_sheet

        for lang in langs:
            path = paper_sheet.build(lang, args.run, args.include_smoke, args.gen_run)
            if args.open and hasattr(os, "startfile"):
                os.startfile(path)


if __name__ == "__main__":
    main()
