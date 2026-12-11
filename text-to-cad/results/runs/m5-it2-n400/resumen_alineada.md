# IoU alineada (m5-it2-n400, test n = 50, sin reparación de sólidos)

Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.

| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.004 (0.000–0.010) | 0.030 | 0.044 | 0.044 | **0.044** (0.004–0.093) | 0.009 | +0.035 (+0.000 a +0.081) | 0 → 3 | 4 |
| lora | 0.319 (0.226–0.419) | 0.396 | 0.569 | 0.586 | **0.589** (0.489–0.688) | 0.135 | +0.454 (+0.358 a +0.550) | 13 → 31 | 21 |
