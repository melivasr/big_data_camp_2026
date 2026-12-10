# Duraciones en la A100 (2026-12-10 16:53)

Modelo: Qwen/Qwen3-1.7B · train/val/test: 800/100/100 · épocas: 2 · GPU: GRID A100D-3-40C

| Paso | Duración |
|---|---|
| 1. Preprocesamiento | 0 min 10 s |
| 2. STL de referencia (test) | 0 min 31 s |
| 3. Generación test, original | 1 min 38 s |
| 4. Ajuste LoRA | 7 min 03 s |
| 5. Generación test, LoRA | 2 min 45 s |
| 6. Evaluación test (pareada) | 1 min 02 s |
| 7. Figuras | 0 min 01 s |

Estimación previa para el ajuste (tabla_modelos_vs_muestras.md, 1.7B): ~12 min con 5000 muestras y 2 épocas.
