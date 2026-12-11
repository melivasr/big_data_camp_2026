"""Marca las piezas de test que tienen un gemelo en entrenamiento, para evaluar solo con piezas nuevas.

Dos piezas se consideran gemelas si su código es igual después de normalizarlo:
    exacto     mismo código, ignorando comentarios, espacios y la línea de exportación
    parecido   misma secuencia de operaciones y todos los números iguales al redondear a 0.01
               (por ejemplo, un bloque de 0.7500 x 0.3353 y otro de 0.7500 x 0.3349)

Se compara contra TODO el split de entrenamiento (158 276 piezas), no solo contra las que vio el
modelo en sus 600 iteraciones: así el filtro es más estricto.

Uso:
    python filtrar_duplicados.py
Escribe data/test_sin_duplicados.txt (una fila de test por línea) y muestra un resumen.
"""

import json
import re
from pathlib import Path

DATA = Path(__file__).parent / "data"
NUM = re.compile(r"-?\d+\.?\d*(?:e-?\d+)?")


def lineas_codigo(codigo: str) -> list[str]:
    salida = []
    for linea in codigo.splitlines():
        linea = linea.split("#", 1)[0].strip()
        if linea and not linea.startswith("cq.exporters.export"):
            salida.append(linea)
    return salida


def firma_exacta(codigo: str) -> str:
    return "".join("".join(lineas_codigo(codigo)).split())


def firma_parecida(codigo: str) -> str:
    texto = "".join("".join(lineas_codigo(codigo)).split())
    return NUM.sub(lambda m: f"{round(float(m.group()), 2):.2f}", texto)


def leer(split: str) -> list[dict]:
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f]


train, test = leer("train"), leer("test")
exactas = {firma_exacta(t["completion"]) for t in train}
parecidas = {firma_parecida(t["completion"]) for t in train}

limpias, n_exacto, n_parecido = [], 0, 0
for i, t in enumerate(test):
    if firma_exacta(t["completion"]) in exactas:
        n_exacto += 1
    elif firma_parecida(t["completion"]) in parecidas:
        n_parecido += 1
    else:
        limpias.append(i)

(DATA / "test_sin_duplicados.txt").write_text(
    "\n".join(map(str, limpias)) + "\n", encoding="utf-8"
)
n = len(test)
print(f"Test: {n} piezas")
print(f"  gemelo exacto en train   : {n_exacto:5d} ({n_exacto / n:.1%})")
print(f"  gemelo parecido en train : {n_parecido:5d} ({n_parecido / n:.1%})")
print(f"  sin gemelo (nuevas)      : {len(limpias):5d} ({len(limpias) / n:.1%})")
print(f"Guardado en {DATA / 'test_sin_duplicados.txt'}")
