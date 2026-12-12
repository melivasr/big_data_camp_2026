"""Pruebas pareadas entre dos brazos sobre las mismas piezas.

Métricas sí/no: prueba exacta de McNemar (bilateral) sobre los pares discordantes.
Métricas continuas (IoU): diferencia media con intervalo bootstrap pareado del 95 % (10 000 remuestreos).

Uso:
    python estadistica.py --modelo Qwen3-1.7B_nuevas --a B_ejemplos --b C_ajustado
"""

import argparse
import json
import random
from math import comb
from pathlib import Path

RAIZ = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default="Qwen3-1.7B_nuevas")
parser.add_argument("--a", default="B_ejemplos", help="Brazo de referencia")
parser.add_argument("--b", default="C_ajustado", help="Brazo que se compara")
parser.add_argument("--remuestreos", type=int, default=10_000)
args = parser.parse_args()


def cargar(brazo: str) -> dict[int, dict]:
    ruta = RAIZ / "resultados" / f"{args.modelo}_{brazo}.jsonl"
    with open(ruta, encoding="utf-8") as f:
        return {r["fila_test"]: r for r in map(json.loads, f)}


A, B = cargar(args.a), cargar(args.b)
piezas = sorted(set(A) & set(B))
print(f"{args.b} contra {args.a} · {args.modelo} · {len(piezas)} piezas pareadas\n")

print(
    f"{'métrica':10s} {'solo ' + args.b:>18s} {'solo ' + args.a:>18s} {'p McNemar':>10s}"
)
for m in ("valido", "dims_ok", "vol_ok", "centro_ok", "estricto"):
    gana_b = sum(B[k][m] and not A[k][m] for k in piezas)
    gana_a = sum(A[k][m] and not B[k][m] for k in piezas)
    n = gana_a + gana_b
    cola = sum(comb(n, i) for i in range(min(gana_a, gana_b) + 1))
    p = min(1.0, 2 * cola / 2**n) if n else 1.0
    print(f"{m:10s} {gana_b:>18d} {gana_a:>18d} {p:>10.3f}")

print(f"\n{'métrica':16s} {'diferencia media':>17s} {'IC 95 %':>20s}")
rng = random.Random(0)
for m in ("iou", "iou_centrado", "iou_rotaciones"):
    dif = [B[k][m] - A[k][m] for k in piezas]
    medias = sorted(
        sum(rng.choice(dif) for _ in dif) / len(dif) for _ in range(args.remuestreos)
    )
    bajo, alto = medias[int(0.025 * len(medias))], medias[int(0.975 * len(medias)) - 1]
    print(f"{m:16s} {sum(dif) / len(dif):>+17.3f}   [{bajo:+.3f}, {alto:+.3f}]")
