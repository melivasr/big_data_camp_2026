# IoU alineada (20261210-it3, test n = 50, con reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.032 | 0.046 | 0.046 | **0.046** (0.006–0.096) | 0.009 | +0.037 (+0.002 a +0.082) | 0 → 3 | 2 |
| lora | 0.302 (0.211–0.402) | 0.399 | 0.560 | 0.589 | **0.594** (0.496–0.690) | 0.135 | +0.459 (+0.352 a +0.564) | 10 → 25 | 28 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.031 | **0.047** (0.009–0.096) | 0.009 | +0.038 (+0.005 a +0.080) | 0 → 3 | 3 |
| lora | 0.302 (0.211–0.402) | 0.394 | **0.565** (0.463–0.666) | 0.111 | +0.454 (+0.353 a +0.555) | 10 → 24 | 35 |
