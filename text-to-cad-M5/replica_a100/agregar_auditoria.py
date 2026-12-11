"""
Agrega las corridas del M5 (results/runs/m5-*) a los CSV de auditoría de text-to-cad sin regenerarlos.

export_audit.py arma los CSV desde cero con los .jsonl de cada corrida, pero esos archivos no se
versionan: en otra máquina se perdería el código generado de las corridas de la A100. Este script
reutiliza las funciones de export_audit.py solo para las corridas indicadas, reemplaza sus filas si ya
estaban y conserva el resto tal cual.

  python agregar_auditoria.py              # todas las carpetas results/runs/m5-*
  python agregar_auditoria.py m5-it2-n3500 # solo esa corrida
"""

import csv
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "text-to-cad" / "src"
sys.path.insert(0, str(SRC))
from common import RESULTS
from export_audit import corrida, iteraciones, piezas


def leer(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def escribir(rows: list[dict], path: Path) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")  # como en el repo
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    runs = RESULTS / "runs"
    nombres = sys.argv[1:] or sorted(p.name for p in runs.glob("m5-*") if p.is_dir())
    nuevas = {"corridas": [], "iteraciones": [], "piezas": []}
    for n in nombres:
        d = runs / n
        its, pzs = iteraciones(n, d), piezas(n, d)
        nuevas["corridas"].append(corrida(n, d, its, pzs))
        nuevas["iteraciones"] += its
        nuevas["piezas"] += pzs
    for nombre, filas in nuevas.items():
        path = RESULTS / "audit" / f"{nombre}.csv"
        viejas = [r for r in leer(path) if r["corrida"] not in nombres]
        escribir(viejas + filas, path)
        print(f"{nombre}.csv: {len(viejas)} filas conservadas + {len(filas)} del M5")


if __name__ == "__main__":
    main()
