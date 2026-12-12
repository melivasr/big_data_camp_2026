# Figuras del artículo con la corrida principal M5-3500

Las mismas figuras de `text-to-cad/results/paper/`, generadas con los scripts de Aaron (`paper_figures.py` y
`paper_sheet.py`, en `develop` desde `4fa1d79`). Aquí la **corrida principal es `m5-it2-n3500`**: 3500
ejemplos, entrenada en la Mac M5 con MLX y evaluada sobre las 50 piezas de test de it2. La hoja completa está
en [`contact_sheet_es.png`](contact_sheet_es.png) y también en PDF.

La hoja es una versión reducida de la del artículo: se quitaron la figura 1(c) (norma del gradiente y tasa
de aprendizaje), la 2(a) (tasa de ejecución), la 3(b) (fracción de piezas por umbral) y la 6 (histograma
3D), y las figuras se renumeraron. El glosario se mantiene.

| Figura | M5-3500 | it4 (A100), como referencia |
|---|---|---|
| 1. Mejor pérdida de validación | 0.114 (época 1.73) | 0.151 |
| 2. IoU medio con LoRA | 0.535 (IC 95 % 0.411–0.655) | 0.357 |
| 3. Piezas: LoRA mejora / empeora / empata | 42 / 0 / 8 | 75 / 2 / 22 (de 99) |
| 4. Ejecuta con IoU ≥ 0.5 / ejecuta con IoU < 0.5 / falla | 54 % / 36 % / 10 % | 32 % / 51 % / 17 % |
| 5. IoU máximo según la longitud de la salida | 0.93, hacia 126 tokens | 0.73, hacia 107 tokens |

**Figura 6 (mallas):** muestra las 4 piezas de test en las que el modelo original sí ejecuta, cada una con
sus tres mallas (referencia, original y LoRA). IoU del original: 0.12 / 0.06 / 0.01 / 0.00; con LoRA:
0.62 / 0.23 / 0.08 / 0.03. Los archivos conservan el nombre `fig7_meshes_mpl3d.*` del script.

**Ojo al comparar con it4:** M5-3500 usó 3500 ejemplos y it4, 800. La diferencia viene de los datos, no del
hardware: con los mismos 400 ejemplos, el M5 y la A100 dan 0.319 y 0.320, y la misma corrida de 3500 en
molab da 0.544 (ver `text-to-cad/results/paper_molab/`).

La figura de renders de Blender no está: Blender no está instalado en el M5.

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

Los cambios a los scripts van en `cambios_m5.patch`, que se aplica sobre `bde59aa` (con `develop` más nuevo puede
haber que ajustarlo):

- `short()`: las corridas `m5-*` se rotulan `M5-400` y `M5-3500`.
- MLX no registra la norma del gradiente. El pie de la figura 1 lo dice, en vez de imprimir «nan». La tasa de
  aprendizaje del panel 1(c) se agregó al `train_log.json` de la copia, calculada a partir del calendario de
  `lora_m5.yaml` (calentamiento lineal de 22 pasos y coseno en los 416 restantes).
- El pie de la figura 1 decía «la mejor corrida con la mitad de datos»; ahora dice «con menos datos».
- Se quitan los paneles y la figura de la versión reducida, y la hoja numera solo las figuras presentes.
- `select_pieces()`: si el original ejecuta en alguna pieza, se eligen esas (hasta 5), ordenadas por IoU de LoRA.

Igual que en `it1`, `it2` y la réplica, el IoU se midió **sin** la reparación de sólidos que usan `it3` e
`it4`.
