# Figuras del artículo con la corrida principal M5-3500

Las mismas figuras de `text-to-cad/results/paper/`, generadas con los scripts de Aaron (`paper_figures.py` y
`paper_sheet.py`, en `develop` desde `4fa1d79`). Aquí la **corrida principal es `m5-it2-n3500`**: 3500
ejemplos, entrenada en la Mac M5 con MLX y evaluada sobre las 50 piezas de test de it2. La hoja completa está
en [`contact_sheet_es.png`](contact_sheet_es.png) y también en PDF.

| Figura | M5-3500 | it4 (A100), como referencia |
|---|---|---|
| 1. Mejor pérdida de validación | 0.114 (época 1.73) | 0.151 |
| 2. Ejecuta / IoU medio con LoRA | 90 % / 0.535 (IC 95 % 0.411–0.655) | 83 % / 0.357 |
| 3. Piezas: LoRA mejora / empeora / empata | 42 / 0 / 8 | 75 / 2 / 22 (de 99) |
| 4. Ejecuta con IoU ≥ 0.5 / ejecuta con IoU < 0.5 / falla | 54 % / 36 % / 10 % | 32 % / 51 % / 17 % |
| 5. IoU máximo según la longitud de la salida | 0.93, hacia 126 tokens | 0.73, hacia 107 tokens |
| 6. Piezas con IoU ≥ 0.9 (de it1 a M5-3500) | de 2 % a 38 % | — |

La **figura 8** (renders de Blender) no está: Blender no está instalado en el M5. Se genera con
`blender -b --factory-startup -P paper_render.py` a partir de `selected_pieces.json`.

## Cómo se generó

```bash
# Copia de develop con las corridas del M5 y las mallas STL de la última evaluación (m5-it2-n3500)
git archive origin/develop text-to-cad | tar -x -C ~/paper_m5
cp -R text-to-cad/results/runs/m5-it2-n* ~/paper_m5/text-to-cad/results/runs/   # con sus test_*.jsonl locales
mv ~/paper_m5/text-to-cad/results/runs/m5-it2-n400 ~/paper_m5/text-to-cad/results/runs/m5-it2-n0400  # orden 400 < 3500
cp -R ~/replica_a100/outputs/stl ~/paper_m5/text-to-cad/outputs/
cd ~/paper_m5/text-to-cad && patch -p1 < .../cambios_m5.patch && cd src
python paper_figures.py --run m5-it2-n3500 --lang es
```

Hay que hacer tres ajustes, que van en `cambios_m5.patch` y en la copia de trabajo:

- `short()`: las corridas `m5-*` se rotulan `M5-400` y `M5-3500`.
- MLX no registra la norma del gradiente. El pie de la figura 1 lo dice, en vez de imprimir «nan». La tasa de
  aprendizaje del panel 1(c) se agregó al `train_log.json` de la copia, calculada a partir del calendario de
  `lora_m5.yaml` (calentamiento lineal de 22 pasos y coseno en los 416 restantes).
- El pie de la figura 1 decía «la mejor corrida con la mitad de datos»; ahora dice «con menos datos».

Igual que en `it1`, `it2` y la réplica, el IoU se midió **sin** la reparación de sólidos que usan `it3` e
`it4`.
