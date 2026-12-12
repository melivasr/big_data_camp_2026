"""Tabla resumen: una fila por pieza y, por cada brazo, si ejecutó, el IoU y el IoU de forma.

Uso:
    python tabla_resumen.py
    python tabla_resumen.py --brazos A_cero B_ejemplos
"""

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).parent
BRAZOS = ("A_cero", "A_reglas", "B_ejemplos", "B_reintento", "C_ajustado")

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default="Qwen3-1.7B")
parser.add_argument("--brazos", nargs="+", default=list(BRAZOS))
args = parser.parse_args()

datos = {}
for brazo in args.brazos:
    ruta = RAIZ / "resultados" / f"{args.modelo}_{brazo}.jsonl"
    if ruta.exists():
        datos[brazo] = {
            r["fila_test"]: r for r in map(json.loads, ruta.open(encoding="utf-8"))
        }
    else:
        print(f"(falta {ruta.name}, se omite)")
brazos = list(datos)
filas = sorted(set().union(*(d.keys() for d in datos.values())))


def celda(r: dict | None) -> str:
    if r is None:
        return f"{'-':^17}"
    if not r["valido"]:
        return f"{'✗ no ejecuta':^17}"
    marca = "★" if r["estricto"] else "✓"
    return f"{marca + ' ' + format(r['iou'], '.2f') + ' / ' + format(r['iou_rotaciones'], '.2f'):^17}"


ancho = 17
print(
    f"\nComparación por pieza · {args.modelo} · celda = ejecuta  IoU / IoU forma"
    "   (✓ ejecuta, ★ paso estricto, ✗ no ejecuta)\n"
)
print(
    f"{'#':>3} {'fila':>7} │ "
    + " │ ".join(f"{b:^{ancho}}" for b in brazos)
    + " │ mejor brazo (forma)"
)
print("─" * 12 + "┼" + "┼".join("─" * (ancho + 2) for _ in brazos) + "┼" + "─" * 20)
for k, fila in enumerate(filas, 1):
    rs = [datos[b].get(fila) for b in brazos]
    formas = [(r["iou_rotaciones"] if r else 0.0) for r in rs]
    if max(formas) <= 0:
        mejor = "ninguno"
    elif formas.count(max(formas)) > 1:
        mejor = "empate: " + ", ".join(
            b for b, f in zip(brazos, formas) if f == max(formas)
        )
    else:
        mejor = brazos[formas.index(max(formas))]
    print(f"{k:>3} {fila:>7} │ " + " │ ".join(celda(r) for r in rs) + f" │ {mejor}")

print("─" * 12 + "┴" + "┴".join("─" * (ancho + 2) for _ in brazos) + "┴" + "─" * 20)
for etiqueta, fn in [
    ("ejecuta", lambda rs: f"{sum(r['valido'] for r in rs)}/{len(rs)}"),
    ("estricto", lambda rs: f"{sum(r['estricto'] for r in rs)}/{len(rs)}"),
    ("IoU medio", lambda rs: f"{sum(r['iou'] for r in rs) / len(rs):.3f}"),
    ("forma medio", lambda rs: f"{sum(r['iou_rotaciones'] for r in rs) / len(rs):.3f}"),
    (
        "forma ≥ 0.7",
        lambda rs: f"{sum(r['iou_rotaciones'] >= 0.7 for r in rs)}/{len(rs)}",
    ),
]:
    print(
        f"{etiqueta:>11} │ "
        + " │ ".join(f"{fn(list(datos[b].values())):^{ancho}}" for b in brazos)
        + " │"
    )
print()
