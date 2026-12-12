"""Muestra, pieza por pieza, el código esperado junto al de Qwen y sus métricas.

Lee lo que ya guardó experimento_base.py (no vuelve a correr el modelo).

Uso:
    python ver_resultados.py                       # brazo B_ejemplos, todas las piezas
    python ver_resultados.py --brazo A_cero
    python ver_resultados.py --pieza 19            # solo la pieza 19 de la corrida (1 a n)
    python ver_resultados.py --solo-validos        # solo las piezas cuyo código ejecutó
    python ver_resultados.py | less                # para avanzar con espacio y salir con q
"""

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--brazo", default="B_ejemplos")
parser.add_argument("--modelo", default="Qwen3-1.7B")
parser.add_argument(
    "--pieza", type=int, help="Número de pieza dentro de la corrida (1 a n)"
)
parser.add_argument("--solo-validos", action="store_true")
args = parser.parse_args()

ruta = RAIZ / "resultados" / f"{args.modelo}_{args.brazo}.jsonl"
if not ruta.exists():
    parser.error(f"no existe {ruta}; corre antes experimento_base.py con ese brazo")
resultados = [json.loads(linea) for linea in ruta.open(encoding="utf-8")]
with open(RAIZ / "data" / "test.jsonl", encoding="utf-8") as f:
    test = [json.loads(linea) for linea in f]


def si(b: bool) -> str:
    return "sí" if b else "no"


linea = "=" * 78

for k, r in enumerate(resultados, 1):
    if args.pieza is not None and k != args.pieza:
        continue
    if args.solo_validos and not r["valido"]:
        continue
    item = test[r["fila_test"]]
    print(
        f"\n{linea}\nPIEZA {k}/{len(resultados)}  ·  fila {r['fila_test']} de test  ·  brazo {args.brazo}\n{linea}"
    )
    print("\n--- DESCRIPCIÓN ---")
    print(item["prompt"])
    print("\n--- ESPERADO ---")
    print(item["completion"].rstrip())
    print(f"\n--- QWEN ({r['intentos']} intento{'s' if r['intentos'] > 1 else ''}) ---")
    print(r["codigo"].rstrip())
    print("\n--- MÉTRICAS ---")
    print(
        f"  ejecuta: {si(r['valido'])}"
        + (f"   error: {r['error']}" if r.get("error") else "")
    )
    print(
        f"  medidas ±5 %: {si(r['dims_ok'])}   volumen ±10 %: {si(r['vol_ok'])}   "
        f"centro: {si(r['centro_ok'])}   estricto: {si(r['estricto'])}"
    )
    print(
        f"  IoU: {r['iou']:.3f}   IoU centrado: {r['iou_centrado']:.3f}   "
        f"IoU solo forma: {r['iou_rotaciones']:.3f}"
    )

n = len(resultados)
print(
    f"\n{linea}\nRESUMEN {args.brazo} ({n} piezas): ejecuta {sum(r['valido'] for r in resultados)}/{n}"
    f" · estricto {sum(r['estricto'] for r in resultados)}/{n}"
    f" · IoU forma promedio {sum(r['iou_rotaciones'] for r in resultados) / n:.3f}"
)
