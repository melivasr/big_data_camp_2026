# IoU alineada (m5-it2-n3500, test n = 50, sin reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.030 | 0.044 | 0.044 | **0.044** (0.004–0.093) | 0.009 | +0.035 (+0.000 a +0.081) | 0 → 3 | 4 |
| lora | 0.535 (0.411–0.655) | 0.557 | 0.622 | 0.645 | **0.647** (0.541–0.749) | 0.133 | +0.514 (+0.414 a +0.612) | 27 → 34 | 13 |
