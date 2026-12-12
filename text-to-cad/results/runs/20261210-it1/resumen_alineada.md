# IoU alineada (20261210-it1, test n = 50, sin reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.005 (0.001–0.010) | 0.059 | 0.082 | 0.083 | **0.083** (0.023–0.156) | 0.023 | +0.060 (+0.010 a +0.121) | 0 → 4 | 6 |
| lora | 0.226 (0.147–0.310) | 0.303 | 0.471 | 0.480 | **0.482** (0.378–0.585) | 0.100 | +0.381 (+0.287 a +0.476) | 11 → 26 | 20 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| base | 0.005 (0.001–0.010) | 0.057 | **0.081** (0.023–0.153) | 0.021 | +0.061 (+0.011 a +0.123) | 0 → 4 | 6 |
| lora | 0.226 (0.147–0.310) | 0.302 | **0.484** (0.378–0.589) | 0.099 | +0.385 (+0.288 a +0.483) | 11 → 28 | 26 |
