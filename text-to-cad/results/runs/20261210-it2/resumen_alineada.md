# IoU alineada (20261210-it2, test n = 50, sin reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.032 | 0.046 | 0.046 | **0.046** (0.006–0.096) | 0.009 | +0.037 (+0.002 a +0.082) | 0 → 3 | 2 |
| lora | 0.320 (0.229–0.419) | 0.416 | 0.576 | 0.584 | **0.591** (0.495–0.686) | 0.130 | +0.460 (+0.358 a +0.561) | 11 → 27 | 25 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.031 | **0.047** (0.009–0.096) | 0.009 | +0.038 (+0.005 a +0.080) | 0 → 3 | 3 |
| lora | 0.320 (0.229–0.419) | 0.414 | **0.580** (0.480–0.680) | 0.116 | +0.464 (+0.360 a +0.566) | 11 → 26 | 33 |
