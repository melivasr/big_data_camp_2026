# IoU alineada (m5-it2-n3500, test n = 50, sin reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.030 | 0.044 | 0.044 | **0.044** (0.004–0.093) | 0.009 | +0.035 (+0.000 a +0.081) | 0 → 3 | 4 |
| lora | 0.535 (0.411–0.655) | 0.557 | 0.622 | 0.645 | **0.647** (0.541–0.749) | 0.133 | +0.514 (+0.414 a +0.612) | 27 → 34 | 13 |

## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)

| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |
|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.029 | **0.045** (0.007–0.094) | 0.009 | +0.036 (+0.003 a +0.079) | 0 → 3 | 2 |
| lora | 0.535 (0.411–0.655) | 0.551 | **0.635** (0.527–0.741) | 0.121 | +0.514 (+0.411 a +0.616) | 27 → 32 | 21 |
