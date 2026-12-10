# Text-to-CadQuery con Qwen3-1.7B + LoRA

Comparación pareada entre Qwen3-1.7B **sin ajustar** y **ajustado con LoRA**, generando código CadQuery a
partir de descripciones de piezas del dataset `ricemonster/Text-to-CadQuery`. Corre en la A100 de 40 GB.

## Datos
5000 muestras, 70/15/15, tomadas de cada split oficial (que ya separa por modelo CAD):
3500 de train, 750 de val y 750 de test. Semilla 42.

## Pasos
| # | Script | Salida |
|---|---|---|
| 1 | `src/preprocessing.py` | `data/{train,validation,test}.jsonl` con `{uid, messages}` |
| 2 | `src/make_gt_stl.py --split test` (y `val`) | `outputs/stl/gt_test/<uid>.stl` y `outputs/gt_test_status.csv` |
| 3 | `src/generate.py --split test --tag base` | `outputs/gen/test_base.jsonl` |
| 4 | `src/train_lora.py` | `outputs/lora/` (mejor adaptador) y `results/train_log.json` |
| 5 | `src/generate.py --split test\|val --tag lora --adapter ../outputs/lora` | `outputs/gen/test_lora.jsonl`, `val_lora.jsonl` |
| 6 | `src/evaluate.py --split test --tags base lora` (y `--split val --tags lora`) | `results/metrics_test.csv` y `results/resumen_test.md` |
| 7 | `src/figures.py` | `results/entropia_vs_epocas.pdf` y `results/iou_comparado.pdf` |

La **comparación pareada** usa solo el test: original contra LoRA, con el mismo prompt. El val con
LoRA sirve de control. El val sin ajustar no se genera, porque no aporta nada.

**Métrica:** IoU volumétrica exacta, vol(A∩B)/vol(A∪B), calculada con los booleanos de OpenCascade contra el
sólido de referencia de la misma pieza. Si el programa no ejecuta, la IoU vale 0 y la pieza sigue en
el denominador.

**Estadística:** McNemar exacto sobre "ejecuta" e IC 95 % por bootstrap pareado de la diferencia de IoU.

## Cómo correr en la A100
```bash
ssh exta100sesm           # desde WSL, por el jumper
tmux new -s t2cq
conda create -n t2cq python=3.11 -y && conda activate t2cq
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r text-to-cad/requirements.txt
SMOKE=1 bash text-to-cad/scripts/run_a100.sh    # prueba de humo: 40/10/10, 1 época
bash text-to-cad/scripts/run_a100.sh            # corrida completa
```
`run_a100.sh` anota la duración de cada paso en `results/duraciones.md`.

En `/` de la A100 quedan unos 25 GB. Si hace falta más espacio, se pone `HF_HOME` en
`/mnt/qtreeIA01`.

## Paralelismo
- La ejecución de CadQuery (pasos 2 y 6) usa `n_jobs` hilos, que lanzan subprocesos independientes.
  Así aprovecha los 8 núcleos y aísla cada programa con su límite de tiempo.
- En la GPU (pasos 3 a 5), el paralelismo lo dan los lotes (`--batch_size`), no los hilos.

## Qué se versiona
Se versionan `results/` (duraciones, CSV de métricas y figuras) y el código. No se versionan `data/` ni
`outputs/` (JSONL, STL, adaptador y checkpoints).
