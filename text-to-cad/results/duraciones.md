# Duraciones en la A100 (2026-12-10 15:20)

Modelo: Qwen/Qwen3-1.7B · train/val/test: 400/50/50 · épocas: 2 · GPU: GRID A100D-3-40C

| Paso | Duración |
|---|---|
| 1. Preprocesamiento | 0 min 14 s |
| 2a. STL de referencia (test) | 0 min 16 s |
| 2b. STL de referencia (val) | 0 min 16 s |
| 3. Generación test, original | 0 min 54 s |
| 4. Ajuste LoRA | 4 min 24 s |
| 5a. Generación test, LoRA | 0 min 50 s |
| 5b. Generación val, LoRA | 1 min 01 s |
| 6a. Evaluación test (pareada) | 0 min 33 s |
| 6b. Evaluación val (LoRA) | 0 min 16 s |
| 7. Figuras | 0 min 01 s |

Estimación previa para el ajuste (tabla_modelos_vs_muestras.md, 1.7B): ~12 min con 5000 muestras y 2 épocas.
