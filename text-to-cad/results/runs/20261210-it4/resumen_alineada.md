# IoU alineada (20261210-it4, test n = 99, con reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.002–0.008) | 0.041 | 0.056 | 0.056 | **0.056** (0.024–0.094) | 0.020 | +0.036 (+0.009 a +0.069) | 0 → 6 | 7 |
| lora | 0.357 (0.282–0.434) | 0.390 | 0.532 | 0.545 | **0.548** (0.470–0.625) | 0.132 | +0.416 (+0.347 a +0.486) | 32 → 55 | 36 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| base | 0.004 (0.002–0.008) | 0.035 | **0.050** (0.021–0.084) | 0.019 | +0.030 (+0.007 a +0.059) | 0 → 5 | 8 |
| lora | 0.357 (0.282–0.434) | 0.383 | **0.536** (0.457–0.614) | 0.126 | +0.410 (+0.341 a +0.480) | 32 → 52 | 52 |
