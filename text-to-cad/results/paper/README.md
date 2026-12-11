# Figuras del artículo

Generadas con `src/paper_figures.py` (matplotlib) y `src/paper_render.py` (Blender 5.2, Cycles) a partir de
las corridas de `results/runs/` (it1–it4; el smoke se excluye) y de las mallas STL de la última evaluación
en `outputs/stl/`, que es la de **it4**. Cada figura está en PDF vectorial con fuentes incrustadas y en PNG
a 300 dpi. Los anchos son los de IEEE: 3.5 in a una columna y 7.16 in a dos.

## Estructura

- `en/`, `es/`: las 8 figuras en inglés y en español (PDF + PNG a 300 dpi) y la hoja de contacto del idioma,
  `contact_sheet_<lang>.png` (sin pérdida, ~4500 × 6600 px) y `.pdf`. Cada figura lleva debajo su título y un
  análisis breve cuyas cifras se calculan de las corridas (`src/paper_sheet.py`). Bajo el título, un glosario
  (muestras, it1–it4, IoU, LoRA, IC 95 %, McNemar, ρ, τ…).
- `renders/`: los renders de Blender (sin texto, comunes a los dos idiomas).
- `selected_pieces.json`: las piezas de las figuras 7 y 8 y sus STL.
- `*/hires/` (fuera de git): las figuras al ancho en píxeles de una figura de dos columnas, para la hoja.

## Cómo regenerarlas

```
cd text-to-cad/src
blender -b --factory-startup -P paper_render.py   # renders (~30 min en CPU; -- --gpu, --samples, --size)
python paper_figures.py --open                    # figuras 1–8 en en/ y es/ y las dos hojas, que abre
python paper_sheet.py --lang es --open            # solo rehace una hoja
```

Blender va primero solo cuando cambian las piezas elegidas: `paper_figures.py` escribe `selected_pieces.json` y
deja la figura 8 pendiente si faltan renders.

`outputs/` se reescribe en cada corrida, y un STL que la corrida nueva no reemplaza se queda de la anterior.
Por eso solo se toman los STL del último lote que escribió la evaluación. Con `--since 2026-12-10T17:00` se
fija la fecha a mano. Si it5 se archiva, hay que volver a correr todo: pasa a ser la corrida principal.

## Figuras y borradores de pie

| Archivo | Ancho | Pie (borrador) |
|---|---|---|
| `fig1_training` | 2 col | (a) Pérdida de entrenamiento y de validación de it4 (entropía cruzada sobre los tokens del código); la línea discontinua marca la mejor validación (0.151). (b) Pérdida de validación de cada corrida; con el doble de ejemplos (it4, n = 800) baja de 0.18 a 0.15. (c) Norma del gradiente y tasa de aprendizaje (calentamiento del 5 % y decaimiento coseno). |
| `fig2_runs_summary` | 2 col | Tasa de ejecución (a) e IoU media (b) en test por corrida, modelo original contra LoRA, con IC 95 % por bootstrap (10 000 remuestreos). Un programa que no ejecuta cuenta con IoU 0. |
| `fig3_iou_paired` | 2 col | it4, n = 99. (a) IoU de cada pieza con los dos modelos: LoRA mejora 75, empeora 2 y empata 22 (las dos en 0). (b) Fracción de piezas con IoU ≥ τ. |
| `fig4_error_taxonomy` | 1 col | Resultado de cada pieza de test en it4. El modelo original falla sobre todo por llamar a API de CadQuery que no existen (60 %); el ajustado ejecuta el 83 % y sus fallas restantes son código sin cerrar (salida truncada) y fallas del kernel OCC. |
| `fig5_iou_vs_tokens` | 1 col | Salidas de LoRA (it4) en quintiles de tokens generados: fracción que falla o cae en cada rango de IoU. Casi todas las reconstrucciones con IoU ≥ 0,9 están en los dos quintiles más cortos (76–156 tokens: 40 % y 55 %); en el más largo (536–1024) falla el 63 % y ninguna llega a 0,5. |
| `fig6_iou_hist3d` | 1 col | Distribución de la IoU del modelo ajustado en cada corrida (eje "Iteración": 1–4 = it1–it4). |
| `fig7_meshes_mpl3d` | 2 col | Piezas de test de it4 elegidas por su IoU (1.00, 0.95, 0.67, 0.33) y la única en que el modelo original da una forma útil (IoU 0.07). Las tres mallas de cada pieza comparten centro y escala. |
| `fig8_blender_renders` | 2 col | Las mismas piezas renderizadas en Blender: referencia, salida del modelo ajustado y superposición (referencia sólida dentro de la predicción translúcida). |

Ejecuta en test (it4): original 11.1 %, LoRA 82.8 % (McNemar exacto, p = 1.5e-19). IoU media: 0.004
(IC 95 % 0.002–0.008) contra 0.357 (0.282–0.434); diferencia pareada +0.353 (+0.278 a +0.429). Fuente:
`results/runs/20261210-it4/resumen_test.md`.
