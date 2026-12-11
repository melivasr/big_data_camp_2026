"""Artifacts de resultados, con el mismo formato que text-to-cad/ (pipeline de la A100).

  resultados/train_log.json                pérdidas de train y val por iteración (sacadas del log de mlx_lm)
  resultados/metrics_test.csv              una fila por pieza: ejecuta, IoU y error de cada brazo
  resultados/resumen_test.md               tabla con IC 95 %, McNemar y diferencia pareada de IoU
  resultados/entropia_vs_iteraciones.pdf   pérdida (entropía cruzada) de train y val contra iteraciones
  resultados/iou_comparado.pdf             IoU por brazo, pareado pieza por pieza y distribución acumulada
  (cada figura también en .png)

Uso:
    python figuras.py                                         # usa resultados/train_log.json
    python figuras.py --log adapters/qwen3-1.7b-cad/entrenamiento.log   # lo regenera desde el log
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / "resultados"

# Mismos colores que text-to-cad/src/figures.py
GRIS, NARANJA, AZUL, VERDE = "#8C8C8C", "#DD8452", "#4C72B0", "#55A868"
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)

BRAZOS = {  # brazo -> (nombre en las figuras, color)
    "A_cero": ("Qwen3-1.7B original", GRIS),
    "B_ejemplos": ("Original + 2 ejemplos", AZUL),
    "C_ajustado": ("Qwen3-1.7B + LoRA", NARANJA),
}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def bootstrap_ci(x: np.ndarray, b: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    medias = x[rng.integers(0, len(x), (b, len(x)))].mean(axis=1)
    lo, hi = np.percentile(medias, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    p = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * p)


# --------------------------------------------------------------------------- #
# Entrenamiento
# --------------------------------------------------------------------------- #
def leer_log_mlx(ruta: Path, batch: int = 4) -> dict:
    """Convierte la salida de `mlx_lm.lora` en {"train": [(iter, loss)], "val": [...], ...}."""
    train, val, tokens = [], [], 0
    for linea in ANSI.sub("", ruta.read_text(encoding="utf-8")).splitlines():
        m = re.match(r"\s+(\d+)\s+val\s+([\d.]+)", linea)
        if m:
            val.append((int(m[1]), float(m[2])))
            continue
        m = re.match(r"\s+(\d+)\s+([\d.]+)\s+[▲▼]?\s+\d+\s+([\d.]+)k", linea)
        if m:
            train.append((int(m[1]), float(m[2])))
            tokens = float(m[3]) * 1000
    iters = max(i for i, _ in train)
    return {
        "train": train,
        "val": val,
        "iters": iters,
        "n_ejemplos": iters * batch,
        "tokens": tokens,
    }


def entropia_vs_iteraciones(log: dict, minutos: float | None) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(*zip(*log["train"]), color=NARANJA, lw=1, label="entrenamiento")
    ax.plot(*zip(*log["val"]), "o-", color=AZUL, ms=4, label="validación")
    mejor = min(log["val"], key=lambda p: p[1])
    ax.axvline(mejor[0], color=VERDE, ls="--", lw=1)
    ax.annotate(
        f"mejor: {mejor[1]:.3f}",
        mejor,
        xytext=(8, 12),
        textcoords="offset points",
        color=VERDE,
    )
    duracion = f", {minutos:.0f} min en M5" if minutos else ""
    ax.set(
        xlabel="iteración (lote de 4)",
        ylabel="entropía cruzada (tokens del código)",
        title=f"Qwen3-1.7B + LoRA (MLX), ~{log['n_ejemplos']} ejemplos{duracion}",
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "entropia_vs_iteraciones.pdf")
    fig.savefig(RESULTADOS / "entropia_vs_iteraciones.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Evaluación
# --------------------------------------------------------------------------- #
def cargar_brazos(nombre: str) -> tuple[list[int], dict[str, dict[int, dict]]]:
    datos = {}
    for brazo in BRAZOS:
        ruta = RESULTADOS / f"{nombre}_{brazo}.jsonl"
        with open(ruta, encoding="utf-8") as f:
            datos[brazo] = {r["fila_test"]: r for r in map(json.loads, f)}
    filas = sorted(set.intersection(*(set(d) for d in datos.values())))
    return filas, datos


def metrics_csv(filas: list[int], datos: dict) -> None:
    cols = ["fila_test"] + [
        f"{k}_{b}"
        for b in BRAZOS
        for k in ("ejecuta", "estricto", "iou", "iou_forma", "error")
    ]
    with open(RESULTADOS / "metrics_test.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fila in filas:
            reg = {"fila_test": fila}
            for b in BRAZOS:
                r = datos[b][fila]
                reg |= {
                    f"ejecuta_{b}": int(r["valido"]),
                    f"estricto_{b}": int(r["estricto"]),
                    f"iou_{b}": r["iou"],
                    f"iou_forma_{b}": r["iou_rotaciones"],
                    f"error_{b}": r.get("error") or "",
                }
            w.writerow(reg)


def resumen_md(filas: list[int], datos: dict, titulo: str) -> str:
    def col(b, k):
        return np.array([float(datos[b][f][k]) for f in filas])

    lineas = [
        f"# Resumen (test, {titulo}, n = {len(filas)})",
        "",
        "| Modelo | Ejecuta | Estricto | IoU medio (IC 95 %) | IoU forma medio (IC 95 %) |",
        "|---|---|---|---|---|",
    ]
    for b, (nombre, _) in BRAZOS.items():
        iou, forma = col(b, "iou"), col(b, "iou_rotaciones")
        (lo, hi), (flo, fhi) = bootstrap_ci(iou), bootstrap_ci(forma)
        lineas.append(
            f"| {nombre} (`{b}`) | {col(b, 'valido').mean() * 100:.1f} % "
            f"| {col(b, 'estricto').mean() * 100:.1f} % "
            f"| {iou.mean():.3f} ({lo:.3f}–{hi:.3f}) | {forma.mean():.3f} ({flo:.3f}–{fhi:.3f}) |"
        )
    for ref in ("A_cero", "B_ejemplos"):
        lineas += [
            "",
            f"**LoRA contra {BRAZOS[ref][0]} (`{ref}`), pareado:**",
            "",
        ]
        for k, nombre in (("valido", "ejecuta"), ("estricto", "estricto")):
            a, c = col(ref, k), col("C_ajustado", k)
            solo_a, solo_c = (
                int(((a == 1) & (c == 0)).sum()),
                int(((a == 0) & (c == 1)).sum()),
            )
            lineas.append(
                f"- McNemar ({nombre}): solo {ref} {solo_a}, solo LoRA {solo_c}, "
                f"p = {mcnemar_exact(solo_a, solo_c):.2g}"
            )
        for k, nombre in (("iou", "IoU"), ("iou_rotaciones", "IoU forma")):
            d = col("C_ajustado", k) - col(ref, k)
            lo, hi = bootstrap_ci(d)
            lineas.append(
                f"- Diferencia pareada de {nombre} (LoRA − {ref}): {d.mean():+.3f} "
                f"(IC 95 % {lo:+.3f} a {hi:+.3f})"
            )
        d = col("C_ajustado", "iou") - col(ref, "iou")
        lineas.append(
            f"- Piezas donde LoRA mejora / empeora / empata (IoU): "
            f"{(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()}"
        )
    return "\n".join(lineas) + "\n"


def iou_comparado(filas: list[int], datos: dict, titulo: str) -> None:
    def col(b, k):
        return np.array([float(datos[b][f][k]) for f in filas])

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))

    a = axs[0]
    x = np.arange(3)
    ancho = 0.27
    for k, (b, (nombre, color)) in enumerate(BRAZOS.items()):
        series = [col(b, "valido"), col(b, "iou"), col(b, "iou_rotaciones")]
        vals = [s.mean() for s in series]
        cis = [bootstrap_ci(s) for s in series]
        err = np.array(
            [
                [v - lo for v, (lo, _) in zip(vals, cis)],
                [hi - v for v, (_, hi) in zip(vals, cis)],
            ]
        )
        a.bar(
            x + (k - 1) * ancho,
            vals,
            ancho,
            yerr=err,
            capsize=3,
            color=color,
            label=nombre,
        )
    a.set_xticks(x, ["ejecuta", "IoU medio", "IoU forma"])
    a.set(ylim=(0, 1), title=f"(a) Tasas por modelo (n = {len(filas)}, IC 95 %)")
    a.legend(frameon=False, fontsize=8)

    a = axs[1]
    base, lora = col("B_ejemplos", "iou"), col("C_ajustado", "iou")
    a.scatter(base, lora, s=14, alpha=0.6, color=AZUL)
    a.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    d = lora - base
    a.text(
        0.62,
        0.42,
        f"mejora: {(d > 0).sum()}\nempeora: {(d < 0).sum()}\nempata: {(d == 0).sum()}",
        va="top",
        fontsize=8,
    )
    a.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="IoU original + 2 ejemplos",
        ylabel="IoU con LoRA",
        title="(b) Pareado por pieza (LoRA contra la mejor línea base)",
    )

    a = axs[2]
    for b, (nombre, color) in BRAZOS.items():
        s = np.sort(col(b, "iou"))
        a.step(
            s,
            np.arange(1, len(s) + 1) / len(s),
            where="post",
            color=color,
            label=nombre,
        )
    a.set(
        xlabel="IoU",
        ylabel="fracción de piezas ≤ IoU",
        title="(c) Distribución acumulada",
    )
    a.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle(f"Text-to-CadQuery en M5 · {titulo}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "iou_comparado.pdf")
    fig.savefig(RESULTADOS / "iou_comparado.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--log", type=Path, help="Log de mlx_lm.lora (regenera train_log.json)"
    )
    ap.add_argument(
        "--minutos", type=float, default=45, help="Duración del entrenamiento"
    )
    ap.add_argument(
        "--nombre", default="Qwen3-1.7B_nuevas", help="Prefijo de los resultados"
    )
    ap.add_argument("--titulo", default="piezas sin gemelo en train")
    args = ap.parse_args()

    ruta_log = RESULTADOS / "train_log.json"
    if args.log:
        log = leer_log_mlx(args.log) | {"minutos": args.minutos}
        ruta_log.write_text(json.dumps(log, indent=1), encoding="utf-8")
    log = json.loads(ruta_log.read_text(encoding="utf-8"))
    entropia_vs_iteraciones(log, log.get("minutos"))

    filas, datos = cargar_brazos(args.nombre)
    metrics_csv(filas, datos)
    md = resumen_md(filas, datos, args.titulo)
    (RESULTADOS / "resumen_test.md").write_text(md, encoding="utf-8")
    iou_comparado(filas, datos, args.titulo)
    print(md)
    print(f"artifacts en {RESULTADOS}")


if __name__ == "__main__":
    main()
