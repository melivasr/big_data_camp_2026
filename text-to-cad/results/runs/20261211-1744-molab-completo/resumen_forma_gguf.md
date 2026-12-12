# IoU alineada (20261211-1744-molab-completo, réplica con el GGUF, test n = 50, sin reparación de sólidos)

Las salidas originales de esta corrida no están guardadas. Se volvieron a generar con el modelo publicado
(craav/qwen3-1.7b-text2cadquery-gguf, Q8_0) en llama.cpp: greedy, sin penalización, sin thinking, 1024 tokens.
Ejecutan 46 de 50, igual que la corrida original, y en 43 de 50 piezas la IoU directa es la misma; la media
directa da 0.595 contra 0.569, casi todo por la pieza 00329527.

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| lora | 0.595 (0.477–0.707) | 0.640 | 0.701 | 0.718 | **0.720** (0.624–0.811) | 0.128 | +0.592 (+0.502 a +0.680) | 29 → 40 | 12 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| lora | 0.595 (0.477–0.707) | 0.627 | **0.726** (0.631–0.814) | 0.121 | +0.604 (+0.513 a +0.693) | 29 → 38 | 17 |
