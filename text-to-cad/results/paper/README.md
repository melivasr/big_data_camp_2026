# Figuras del artículo

Generadas con `src/paper_figures.py` (matplotlib) y `src/paper_render.py` (Blender 5.2, Cycles) a partir de
las corridas de `results/runs/` y de las mallas STL de la última evaluación en `outputs/stl/`, que es la de
**it4**. Las corridas son it1–it4 (A100) y las réplicas de Dylan en la Mac M5, M5-400 y M5-3500
(`m5-it2-n400`, `m5-it2-n3500`, de la rama `feature/M5`, commit bb5872e) y las de Alejandro en molab
(RTX PRO 6000, PEFT), molab-3500 y molab-93k (`20261211-0525-molab-m5` y `20261211-0618-molab-completo`, todo
el train filtrado en 1 época); el smoke se excluye. La **corrida principal es M5-3500**: es la única con todos los datos por pieza (salidas generadas, mallas e IoU
alineada), así que todas las figuras por pieza salen de ella. Las corridas de la A100 y de molab solo archivan
métricas y entran en las figuras que comparan corridas (2 y la de resultados por pieza en todas las corridas).
La figura de **IoU directa, centrada y de forma** usa las variantes de la presentación, calculadas con
`src/align_iou.py`: centrada lleva el centro de la caja envolvente de la pieza generada al de la referencia;
de forma toma la mejor de las 24 rotaciones propias del cubo, cada una centrada así, sin escalar y nunca menos
que la directa ni la centrada. La línea nula hace lo mismo contra la referencia de otra pieza. La IoU directa
sigue siendo la métrica principal. La última figura compara la A100 (it4) y la Mac M5 en las mismas 5
piezas (`a100_vs_m5/`). Cada figura está en PDF vectorial con fuentes incrustadas y en PNG
a 300 dpi. Los anchos son los de IEEE: 3.5 in a una columna y 7.16 in a dos.

## Estructura

- `en/`, `es/`: las 8 figuras en inglés y en español (PDF + PNG a 300 dpi) y la hoja de contacto del idioma,
  `contact_sheet_<lang>.png` (sin pérdida, ~4500 × 8100 px) y `.pdf`. Cada figura lleva debajo su título y un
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
| `fig1_training` | 2 col | (a) Pérdida de entrenamiento y de validación de it4 (entropía cruzada sobre los tokens del código); la línea discontinua marca la mejor validación (0.151). (b) Pérdida de validación de cada corrida, rotulada por muestras de entrenamiento; con el doble de ejemplos (it4, 800 muestras) baja de 0.18 a 0.15 y M5-3500 llega a 0.114 (líneas discontinuas: Mac M5 con MLX, pérdida no del todo comparable). (c) Norma del gradiente y tasa de aprendizaje (calentamiento del 5 % y decaimiento coseno). |
| `fig2_runs_summary` | 2 col | Tasa de ejecución (a) e IoU media (b) en test por corrida, modelo original contra LoRA, con IC 95 % por bootstrap (10 000 remuestreos). Un programa que no ejecuta cuenta con IoU 0. La réplica M5-400 iguala a it2 (diferencia pareada −0.001) y M5-3500 sube a 0.535 (+0.216 frente a M5-400, IC 95 % +0.11 a +0.32). molab-3500 iguala a M5-3500 (+0.009) y molab-93k llega a 0.612, la más alta (+0.068 frente a molab-3500, IC 95 % −0.002 a +0.137, no significativa). |
| `fig3_iou_paired` | 2 col | it4, 99 muestras de test. (a) IoU de cada pieza con los dos modelos: LoRA mejora 75, empeora 2 y empata 22 (las dos en 0). (b) Fracción de piezas con IoU ≥ τ. |
| `fig4_error_taxonomy` | 1 col | Resultado de cada pieza de test: código válido (el programa genera un sólido) o falla (cualquier error), para el modelo original de molab-93k (8 %) y LoRA en cada corrida (it1 76 %, it2 94 %, it3 94 %, it4 83 %, M5-400 92 %, M5-3500 90 %, molab-3500 88 %, molab-93k 94 %). El desglose por tipo de error va en el texto. |
| `fig5_iou_vs_tokens` | 1 col | IoU de LoRA (it4) contra tokens generados: línea = IoU media suavizada (núcleo gaussiano en log10 tokens) de los 82 prompts que ejecutan, puntos tenues = cada prompt; x = los 17 que fallan (10 en el tope de 1024). Máximo 0,73 hacia 107 tokens; por encima de 300 no pasa de 0,28. |
| `fig6_iou_hist3d` | 1 col | Distribución de la IoU del modelo ajustado en cada corrida (eje "Iteración": 1–4 = it1–it4, 5 = M5-400, 6 = M5-3500, 7 = molab-3500, 8 = molab-93k). |
| `fig7_meshes_mpl3d` | 2 col | Piezas de test de it4 elegidas por su IoU (1.00, 0.95, 0.67, 0.33) y la única en que el modelo original da una forma útil (IoU 0.07). Las tres mallas de cada pieza comparten centro y escala. |
| `fig8_blender_renders` | 2 col | Las mismas piezas renderizadas en Blender: referencia, salida del modelo ajustado y superposición (referencia sólida dentro de la predicción translúcida). |

Ejecuta en test (it4): original 11.1 %, LoRA 82.8 % (McNemar exacto, p = 1.5e-19). IoU media: 0.004
(IC 95 % 0.002–0.008) contra 0.357 (0.282–0.434); diferencia pareada +0.353 (+0.278 a +0.429). Fuente:
`results/runs/20261210-it4/resumen_test.md`.
