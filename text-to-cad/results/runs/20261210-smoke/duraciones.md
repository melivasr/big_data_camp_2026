# Duraciones en la A100 (2026-12-10 15:05)

Modelo: Qwen/Qwen3-1.7B · train/val/test: 40/10/10 · épocas: 1 · GPU: GRID A100D-3-40C

| Paso | Duración |
|---|---|
| 1. Preprocesamiento | 0 min 12 s |
| 2a. STL de referencia (test) | 0 min 04 s |
| 2b. STL de referencia (val) | 0 min 04 s |
| 3. Generación test, original | 0 min 47 s |
| 4. Ajuste LoRA | 0 min 26 s |
| 5a. Generación test, LoRA | 0 min 38 s |
| 5b. Generación val, LoRA | 0 min 17 s |
| 6a. Evaluación test (pareada) | 0 min 08 s |
| 6b. Evaluación val (LoRA) | 0 min 04 s |
| 7. Figuras | 0 min 02 s |

Estimación previa para el ajuste (tabla_modelos_vs_muestras.md, 1.7B): ~12 min con 5000 muestras y 2 épocas.
