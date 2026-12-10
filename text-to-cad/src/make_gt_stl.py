"""
Paso 2: STL de referencia (ground truth) de un split.

Ejecuta el código de referencia de cada pieza y guarda outputs/stl/gt_<split>/<uid>.stl y un CSV con el
estado. Las piezas cuya referencia falla se excluyen de la evaluación.

Uso: python make_gt_stl.py --split test --n_jobs 8
"""

import argparse
import csv
import time

from cad_exec import run_many
from common import DATA, OUTPUTS, load_split, reference_code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--data_dir", default=str(DATA))
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    rows = load_split(args.split, args.data_dir)
    out_dir = OUTPUTS / "stl" / f"gt_{args.split}"
    jobs = [
        {"code": reference_code(r), "stl": out_dir / f"{r['uid']}.stl"} for r in rows
    ]

    t0 = time.time()
    res = run_many(jobs, n_jobs=args.n_jobs, timeout=args.timeout)
    secs = time.time() - t0

    status = OUTPUTS / f"gt_{args.split}_status.csv"
    with open(status, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "ok", "volume", "error"])
        for r, o in zip(rows, res):
            w.writerow([r["uid"], int(o["ok"]), o["volume"], o["error"] or ""])

    n_ok = sum(o["ok"] for o in res)
    print(
        f"{args.split}: {n_ok}/{len(res)} referencias ejecutan ({secs:.0f} s) -> {status}"
    )


if __name__ == "__main__":
    main()
