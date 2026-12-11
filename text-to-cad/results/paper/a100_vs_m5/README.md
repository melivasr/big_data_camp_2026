# A100 contra Mac M5 en las mismas piezas

Las 5 piezas que se renderizaron para la corrida it4 en la A100 (`renders_a100/`, con su
`selected_pieces.json`) generadas también con **M5-3500** en la Mac M5 (`renders_m5/`). Mismo system prompt,
decodificación greedy con tope de 1024 tokens y el evaluador sin reparación de sólidos de las corridas del M5.
Las 5 están en el test de it4 (100 piezas, semilla 42); 3 de ellas no están en el test de 50 del M5 y se
generaron solo para esta comparación. `piezas.csv` trae la IoU de cada pieza en las dos máquinas.

| Pieza | Original | LoRA A100 (it4, 800) | LoRA Mac M5 (M5-3500, 3500) |
|---|---|---|---|
| #00905684 | 0.00 | 1.00 | 1.00 |
| #00045423 | 0.00 | 0.95 | 0.99 |
| #00719412 | 0.00 | 0.67 | 0.09 |
| #00518341 | 0.00 | 0.33 | 1.00 |
| #00041100 | 0.07 | 0.22 | 0.12 |

El modelo original falla igual en las dos máquinas (solo ejecuta en #00041100, con IoU 0.07). Los renders
de la A100 son los de it4 hechos por Aaron; los del M5 se hicieron con `paper_render.py` en Blender 5.3 (GPU
Metal). Cada máquina tiene su propio marco: el tamaño aparente puede cambiar entre filas. Figura:
`../<idioma>/fig9_a100_vs_m5.png`.
