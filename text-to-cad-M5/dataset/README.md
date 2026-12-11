# Dataset de las corridas del M5

Los datos con los que se entrenó y evaluó **M5-3500** (`replica_a100/`, adaptador en
https://huggingface.co/melivasr/text-to-cad). Salen de
[`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery) con
`text-to-cad/src/preprocessing.py` (commit `51ae78b`):

```bash
python preprocessing.py --model Qwen/Qwen3-1.7B --out data --n_train 3500 --n_val 50 --n_test 50
```

| Archivo | Ejemplos | Uso |
|---|---|---|
| `train.jsonl` | 3500 | ajuste fino con LoRA |
| `validation.jsonl` | 50 | pérdida de validación y elección del mejor checkpoint |
| `test.jsonl` | 50 | evaluación (IoU y ejecución) |

Cada línea es una pieza: `uid`, `messages` (system, user con la descripción en inglés y assistant con el
código CadQuery de referencia), `n_prompt` y `n_resp` (tokens del prompt y de la respuesta con el tokenizador
de Qwen3-1.7B; ninguna pasa de 1112 en total).

La muestra es con semilla 42 sobre cada split oficial ya filtrado (sin gemelos entre train y test y con el
tope de tokens). Por eso las 50 piezas de test son las mismas de `it2`, de M5-400, de molab-3500 y de
molab-93k, y están todas dentro del test de 100 de `it4`: las comparaciones entre esas corridas son pieza por
pieza. Como la muestra es un prefijo de la misma mezcla, las primeras 400 líneas de `train.jsonl` son el
train de `it2` y de M5-400.
