# Réplica en la Mac M5 del experimento de `text-to-cad` (A100)

Repite en una Mac M5 (16 GB) la corrida `20261210-it2` de `text-to-cad/scripts/run_a100.sh`. Usa los mismos
datos, los mismos scripts de preprocesamiento, generación y evaluación, y los mismos hiperparámetros de
LoRA. Lo único que cambia es la librería de entrenamiento: MLX en lugar de PEFT con CUDA. Después agrega una
corrida con más datos (3500 ejemplos).

## Resultados (test, las mismas 50 piezas)

![Comparación A100 contra M5](comparacion_a100_m5.png)

| Corrida | n train | n test | Ejecuta | IoU medio (IC 95 %) | Mejor loss val | Min. de ajuste |
|---|---|---|---|---|---|---|
| 20261210-it1 (A100) | 400 | 50 | 76% | 0.226 (0.147–0.310) | 0.216 | 4.3 |
| 20261210-it2 (A100) | 400 | 50 | 94% | 0.320 (0.225–0.418) | 0.180 | 3.5 |
| 20261210-it3 (A100) | 400 | 50 | 94% | 0.302 (0.211–0.402) | 0.181 | 3.5 |
| 20261210-it4 (A100) | 800 | 99 | 83% | 0.357 (0.282–0.432) | 0.151 | 6.9 |
| **m5-it2-n400** (M5) | 400 | 50 | 92% | **0.319** (0.226–0.421) | 0.234 | 15.2 |
| **m5-it2-n3500** (M5) | 3500 | 50 | 90% | **0.535** (0.411–0.656) | 0.114 | 153.7 ¹ |

¹ Incluye unos 18 minutos con la Mac suspendida; el ajuste efectivo fue de unos 135 minutos.

- **La réplica coincide con la A100.** IoU 0.319 contra 0.320. La diferencia pareada M5 − A100 es −0.001
  (IC 95 % −0.062 a +0.058), con correlación por pieza de 0.81. El ajuste es unas 4.2 veces más lento:
  15 minutos contra 3.5.
- **Más datos mejoran la geometría.** Con 3500 ejemplos el IoU sube +0.216 frente a 400 (IC 95 % +0.106 a
  +0.324), y las piezas con IoU ≥ 0.9 pasan de 8 a 19. El porcentaje de código que ejecuta casi no cambia
  (McNemar p = 1.0).
- **Pendiente:** la pérdida de validación del M5 baja más lento que la de la A100 con los mismos 400
  ejemplos (0.234 contra 0.180). Aun así el IoU final es el mismo. Todavía no está explicado.
- **Comparabilidad del evaluador.** Las corridas del M5 se evaluaron con el `cad_exec.py` del commit
  `51ae78b`, sin la reparación de sólidos de `97d0e99`, igual que `it1` e `it2`. Las corridas `it3` e
  `it4` sí la usan.

## Qué es igual y qué cambia frente a la A100

| | A100 (`train_lora.py`, PEFT) | M5 (`lora_m5.yaml`, MLX) |
|---|---|---|
| Datos | `preprocessing.py`, semilla 42 | Lo mismo: las 50 piezas de val y de test son idénticas y van en el mismo orden |
| LoRA | r 16, alfa 32, dropout 0.05, 7 proyecciones, 28 capas: 17.4 M parámetros | Lo mismo (`scale` = alfa/r = 2.0) |
| Optimizador | AdamW, lr 2e-4, coseno, 5 % de calentamiento, sin decaimiento de pesos | Lo mismo (`bias_correction: true`, `weight_decay: 0`) |
| Lote | 2 × acumulación 8 = 16, 2 épocas | Lo mismo: cada iteración de MLX es un microlote |
| Checkpoint | El de menor pérdida de validación | Lo mismo: lo elige `run_m5.sh` |
| Recorte de gradiente | `max_grad_norm` 1.0 | MLX no lo tiene |
| Máscara del prompt | Termina después de `<think>\n\n</think>\n\n` | MLX también entrena esos 4 tokens |
| Generación | CUDA, lotes de 32 | MPS, lotes de 8, desde el modelo fusionado |

## Cómo correrlo

```bash
# Carpeta de trabajo con los scripts de text-to-cad del commit de it2
mkdir -p ~/replica_a100 && cd big_data_camp_2026
git archive 51ae78b text-to-cad/src | tar -x -C ~/replica_a100 --strip-components=1
cp text-to-cad-M5/replica_a100/{run_m5.sh,lora_m5.yaml} ~/replica_a100/
cp text-to-cad-M5/replica_a100/{generate_m5.py,mlx_a_train_log.py} ~/replica_a100/src/
cd ~/replica_a100 && mkdir -p data_mlx && ln -s ../data/train.jsonl data_mlx/train.jsonl \
  && ln -s ../data/validation.jsonl data_mlx/valid.jsonl
# Ajustar PY= en run_m5.sh al python del entorno (con mlx-lm, transformers, datasets y cadquery)

bash run_m5.sh                    # 400 ejemplos, ~21 minutos
N_TRAIN=3500 bash run_m5.sh       # 3500 ejemplos, ~2 h 20 min (deja la Mac despierta: caffeinate)
```

Al final de cada corrida, el paso 8 guarda los pesos en `modelos/<corrida>/`:

```
adaptador/     ~70 MB   solo LoRA (17.4 M parámetros en float32), el mejor checkpoint
fusionado/     ~3.4 GB  modelo completo en bf16, listo para transformers
lora_m5.yaml            configuración exacta del ajuste
run.json                tamaño de los datos, pasos y mejor iteración
resultados/             métricas, figuras, log de MLX, tiempos y salidas generadas
```

Los pesos no se versionan. Para sumar una corrida a la auditoría de `text-to-cad/results/audit`, se copian
sus resultados a `text-to-cad/results/runs/<corrida>/` y se corre:

```bash
python text-to-cad-M5/replica_a100/agregar_auditoria.py   # agrega las carpetas m5-* sin tocar las de la A100
python text-to-cad-M5/replica_a100/comparar_corridas.py   # regenera la figura y la tabla de arriba
```

`agregar_auditoria.py` no regenera los CSV desde cero. Los `.jsonl` de las corridas de la A100 no están en
el repo, y `export_audit.py` borraría el código generado que guardan los CSV.

## Archivos

| Archivo | Qué hace |
|---|---|
| `run_m5.sh` | Pipeline completo: preprocesamiento → STL → generación → LoRA → fusión → generación → evaluación → figuras → guardar pesos |
| `lora_m5.yaml` | Configuración de MLX equivalente a `train_lora.py`. `run_m5.sh` le ajusta el calendario según `N_TRAIN` |
| `generate_m5.py` | El `generate.py` de text-to-cad, en MPS (`.to("mps")`) y con lotes de 8 |
| `mlx_a_train_log.py` | Convierte el log de MLX al `train_log.json` (formato `log_history`) que leen `figures.py` y la auditoría |
| `agregar_auditoria.py` | Agrega las corridas `m5-*` a `text-to-cad/results/audit/*.csv` |
| `comparar_corridas.py` | Figura y tabla de comparación A100 contra M5 |

## Más resultados

- [`paper/`](paper/README.md): las figuras del artículo de `text-to-cad` con M5-3500 como corrida principal
  (hoja de contacto con 7 de las 8 figuras).
- [`../prueba_fractal/`](../prueba_fractal/README.md): prueba cualitativa en la que se le pide un fractal al
  modelo ajustado y a Claude Opus, con el mismo prompt.
