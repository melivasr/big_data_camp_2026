"""
Paso 6: ejecutar las salidas de cada modelo y medir la IoU contra la referencia de la misma pieza.

  python evaluate.py --split test --tags base lora     # comparación pareada
  python evaluate.py --split val  --tags lora          # control del modelo ajustado

Por cada pieza se ejecuta el programa generado (subproceso con límite de tiempo), se exporta su STL y
se calcula la IoU exacta contra la referencia. Un programa que no ejecuta cuenta como IoU 0 y sigue en
el denominador. Se excluyen solo las piezas cuya referencia falla (gt_<split>_status.csv).

Salida: results/metrics_<split>.csv (una fila por pieza) y results/resumen_<split>.md.
"""

import argparse
import csv
import math
import time

import numpy as np

from cad_exec import extract_code, run_many
from common import DATA, OUTPUTS, RESULTS, load_split, read_jsonl, reference_code


def mcnemar_exact(b: int, c: int) -> float:
    """p bilateral exacto sobre los pares discordantes (b: solo A acierta, c: solo B acierta)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def bootstrap_ci(x: np.ndarray, b: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (b, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--tags", nargs="+", default=["base", "lora"])
    ap.add_argument("--data_dir", default=str(DATA))
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    refs = {r["uid"]: reference_code(r) for r in load_split(args.split, args.data_dir)}
    with open(OUTPUTS / f"gt_{args.split}_status.csv", encoding="utf-8") as f:
        gt_ok = {r["uid"] for r in csv.DictReader(f) if r["ok"] == "1"}
    uids = [u for u in refs if u in gt_ok]
    print(f"{len(uids)} piezas con referencia válida (de {len(refs)})")

    table = {u: {"uid": u} for u in uids}
    t0 = time.time()
    for tag in args.tags:
        gen = {
            g["uid"]: g["output"]
            for g in read_jsonl(OUTPUTS / "gen" / f"{args.split}_{tag}.jsonl")
        }
        stl_dir = OUTPUTS / "stl" / f"{args.split}_{tag}"
        jobs = [
            {
                "code": extract_code(gen.get(u, "")),
                "ref_code": refs[u],
                "stl": stl_dir / f"{u}.stl",
            }
            for u in uids
        ]
        for u, o in zip(uids, run_many(jobs, n_jobs=args.n_jobs, timeout=args.timeout)):
            table[u][f"ejecuta_{tag}"] = int(o["ok"])
            table[u][f"iou_{tag}"] = (
                0.0 if not o["ok"] else (o["iou"] if o["iou"] is not None else "")
            )
            table[u][f"error_{tag}"] = o["error"] or ""
        print(f"{tag}: listo ({time.time() - t0:.0f} s)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"metrics_{args.split}.csv"
    cols = ["uid"] + [
        f"{k}_{t}" for t in args.tags for k in ("ejecuta", "iou", "error")
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table.values())

    # ---- resumen
    rows = list(table.values())
    lines = [
        f"# Resumen ({args.split}, n = {len(rows)})",
        "",
        "| Modelo | Ejecuta | IoU medio (IC 95 %) |",
        "|---|---|---|",
    ]
    ious = {}
    for t in args.tags:
        ex = np.array([r[f"ejecuta_{t}"] for r in rows])
        iou = np.array(
            [r[f"iou_{t}"] if r[f"iou_{t}"] != "" else 0.0 for r in rows], dtype=float
        )
        ious[t] = iou
        lo, hi = bootstrap_ci(iou)
        lines.append(
            f"| {t} | {ex.mean() * 100:.1f} % | {iou.mean():.3f} ({lo:.3f}–{hi:.3f}) |"
        )
    if {"base", "lora"} <= set(args.tags):
        eb = np.array([r["ejecuta_base"] for r in rows])
        el = np.array([r["ejecuta_lora"] for r in rows])
        b, c = int(((eb == 1) & (el == 0)).sum()), int(((eb == 0) & (el == 1)).sum())
        d = ious["lora"] - ious["base"]
        lo, hi = bootstrap_ci(d)
        lines += [
            "",
            f"- McNemar (ejecuta): solo base {b}, solo LoRA {c}, p = {mcnemar_exact(b, c):.2g}",
            f"- Diferencia pareada de IoU (LoRA − base): {d.mean():+.3f} (IC 95 % {lo:+.3f} a {hi:+.3f})",
            f"- Piezas donde LoRA mejora / empeora / empata: {(d > 0).sum()} / {(d < 0).sum()} / {(d == 0).sum()}",
        ]
    md = "\n".join(lines) + "\n"
    (RESULTS / f"resumen_{args.split}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
