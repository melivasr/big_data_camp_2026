# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Contexto

Repositorio de un equipo del **Costa Rica Big Data School 2026** (CeNAT / CNCA, 7–11 de diciembre de 2026),
un taller de cinco días sobre IA generativa. Los módulos de los días 1 y 2 (prompts, grafo de conocimiento,
tokenización, embeddings, atención y una red pequeña) están en `src/` y `notebooks/00`–`02`. El jueves el
equipo eligió el proyecto final, un **motor de predicción**: generar código CadQuery a partir de la
descripción de una pieza. El viernes se presenta.

## Proyecto final: Text-to-CadQuery con Qwen3-1.7B + LoRA

Comparación pareada entre **Qwen3-1.7B original** y **Qwen3-1.7B ajustado con LoRA** (r = 16, siete capas
lineales, pérdida solo sobre el código, `enable_thinking=False`) sobre las mismas piezas del dataset
oficial `ricemonster/Text-to-CadQuery` (licencia heredada de Text2CAD: CC BY-NC-SA 4.0). El estudio de
viabilidad (`docs/viabilidad_text2cadquery_qwen3.md`) proponía Qwen3-0.6B en el contenedor CPU; al tener
acceso a la A100 se pasó a 1.7B (ver `docs/slides_text2cadquery/tabla_modelos_vs_muestras.md`).

- **Métrica principal:** IoU volumétrica exacta (booleanos de OpenCascade) contra el sólido de referencia.
  Un programa que no ejecuta cuenta con IoU 0 y sigue en el denominador.
- **Estadística:** McNemar exacto sobre "ejecuta" e IC 95 % por bootstrap pareado de la diferencia de IoU.
- **Corrida principal del artículo:** `20261210-it4` (800 de entrenamiento, n = 99 en test). La mejor:
  `20261211-0618-molab-completo` (93 064 ejemplos, 1 época, IoU 0.612 contra 0.004 del original).
  La tabla de todas las corridas está en `text-to-cad/results/audit/corridas.csv`.

### Dónde está cada cosa

| Ruta | Qué es | Dónde corre |
|---|---|---|
| `text-to-cad/` | Pipeline principal (transformers 5 + peft) | A100 de 40 GB por SSH (`exta100sesm`), en tmux |
| `text-to-cad/src/` | `preprocessing` → `make_gt_stl` → `generate` → `train_lora` → `evaluate` → `figures`; `cad_exec.py` ejecuta CadQuery en subprocesos con límite de tiempo; `paper_*.py` hace las figuras del artículo | |
| `text-to-cad/results/` | Métricas, figuras y auditoría. Cada corrida queda archivada en `results/runs/<id>/` con su `run.json` | Se versiona |
| `text-to-cad-M5/` | Versión local con MLX (brazos A sin ejemplos, B con 2 ejemplos, C con LoRA), réplica de la A100 en `replica_a100/` y prueba cualitativa en `prueba_fractal/` | Mac Apple Silicon (M5, 16 GB) |
| `notebooks/03_text2cadquery_lora.ipynb` | Todo el pipeline en un solo notebook, con modos `resultados` (solo figuras, por defecto), `humo`, `it4`, `m5`, `completo` y `a100` | molab (RTX PRO 6000) o Jupyter |
| `docs/` | Estudio de viabilidad, slides (`slides_text2cadquery/`), notas de LoRA y material del día 1 | |
| `dataset/Text-to-CadQuery/` | Clon del repo oficial del paper (otro `.git`); solo de referencia, **no se versiona** | |

### Comandos

```bash
# A100 (entorno conda t2cq, Python 3.11; torch para CUDA 12 primero)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r text-to-cad/requirements.txt
SMOKE=1 bash text-to-cad/scripts/run_a100.sh   # prueba de humo: 40/10/10, 1 época
bash text-to-cad/scripts/run_a100.sh           # corrida completa; MODEL, N_TRAIN, EPOCHS, LR, RANK... por variable de entorno

# Figuras del artículo (desde text-to-cad/src)
blender -b --factory-startup -P paper_render.py   # solo si cambian las piezas elegidas
python paper_figures.py

# Mac M5: ver text-to-cad-M5/README.md (preparar_datos.py, entrenar.sh, experimento_base.py, estadistica.py)
```

`run_a100.sh` exporta `USE_HUB_KERNELS=NO` y **no** debe usar `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`:
la vGPU de la A100 no lo soporta. Cada corrida sobrescribe `outputs/` y se archiva sola en `results/runs/`.

No hay pruebas automáticas; la verificación es la prueba de humo y la evaluación pareada.

## Flujo de Git (detalle en CONTRIBUTING.md)

- Nunca hacer commit directo en `main` ni en `develop`. Las ramas `feature/`, `fix/`, `docs/` y `chore/` salen de `develop`.
- No se usan pull requests. Cada rama se integra en local a `develop` con `git merge --no-ff` y luego se borra. `develop` pasa a `main` al cierre de cada día, también con `--no-ff` y con la etiqueta `v0.N-diaN`.
- El viernes a las 12:00 se congela `main` con `v1.0-final`. Después de eso solo entran ramas `fix/` críticas.
- Commits en inglés con Conventional Commits: `tipo(alcance): descripción` (en imperativo y minúscula, sin punto final, ≤ 72 caracteres). Alcances: `tokenizer`, `embeddings`, `nn`, `attention`, `graph`, `search`, `extraction`, `rag`, `eval`, `app`, `slurm`, `data`.
- Nunca usar `git push --force` en ramas compartidas. Para deshacer una integración, usar `git revert -m 1`.

## Convenciones del código

- La lógica reutilizable va en módulos `.py` (`src/` para los módulos del taller, `text-to-cad/src/` para el proyecto final) y la exploración va en `notebooks/`.
- Los notebooks se suben sin salidas (`nbstripout`).
- No se versionan datos (salvo muestras < 1 MB en `data/sample/`), pesos (`*.pt`, `*.bin`, `*.safetensors`, `*.ckpt`), adaptadores LoRA, modelos fusionados, STL, `text-to-cad/data/`, `text-to-cad/outputs/`, salidas `slurm-*.out` ni `.env`.
- Python con `ruff check . && ruff format .`. Las semillas se fijan en los experimentos (42 por defecto). Las dependencias nuevas se agregan al `requirements.txt` que corresponda en la misma rama.
- El código generado por el modelo se ejecuta siempre en un subproceso con límite de tiempo, nunca con `exec` en el proceso principal.
