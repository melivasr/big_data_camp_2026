# Figuras del artículo con las corridas de molab

La hoja reducida de figuras del artículo (la misma versión que `text-to-cad-M5/replica_a100/paper/`) con las
corridas hechas en molab con `notebooks/03_text2cadquery_lora.ipynb` (RTX PRO 6000, CUDA + PEFT). La
**corrida principal es la del dataset completo** (`20261211-0618-molab-completo`, rotulada `molab-93064`).
Las corridas comparadas son it1–it4 (A100), `molab-3500` (`20261211-0525-molab-m5`) y `molab-93064`. La hoja
completa está en [`contact_sheet_es.png`](contact_sheet_es.png) y también en PDF.

| | molab-3500 | molab-93064 |
|---|---|---|
| Ejemplos de entrenamiento / épocas | 3500 / 2 | 93 064 / 1 |
| Mejor pérdida de validación | 0.101 | 0.062 |
| Ejecuta con LoRA | 90 % | 94 % |
| IoU medio con LoRA (IC 95 %) | 0.544 | 0.612 (0.496–0.726) |
| Piezas: LoRA mejora / empeora / empata | — | 43 / 1 / 6 |
| Ejecuta con IoU ≥ 0.5 / ejecuta con IoU < 0.5 / falla | — | 60 % / 34 % / 6 % |

Las dos corridas usan las mismas 50 piezas de test que `m5-it2-n3500`, así que se comparan pieza por pieza
con la M5.

## Qué falta

La hoja tiene las figuras 1 a 4. Faltan la de IoU según los tokens generados y la de mallas, porque el
notebook solo archiva métricas y logs: las salidas de la generación (`test_*.jsonl`) y los STL de la
corrida en molab no están en el repo. Por la misma razón, el glosario no trae las entradas de tokens.

## Cómo se generó

Copia de `text-to-cad` en `bde59aa` con las corridas `20261211-*-molab-*` renombradas a `molab-n03500` y
`molab-n93064` (para el orden y los rótulos), sin las corridas `m5-*`, y con `cambios_molab.patch` aplicado
(los cambios de la hoja reducida, más los que permiten armarla sin `test_*.jsonl` ni STL):

```bash
cd text-to-cad/src && python paper_figures.py --run molab-n93064 --lang es
```
