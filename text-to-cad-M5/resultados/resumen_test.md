# Resumen (test, piezas sin gemelo en train, n = 30)

| Modelo | Ejecuta | Estricto | IoU medio (IC 95 %) | IoU forma medio (IC 95 %) |
|---|---|---|---|---|
| Qwen3-1.7B original (`A_cero`) | 13.3 % | 0.0 % | 0.006 (0.000–0.016) | 0.064 (0.000–0.153) |
| Original + 2 ejemplos (`B_ejemplos`) | 66.7 % | 0.0 % | 0.082 (0.026–0.151) | 0.299 (0.173–0.436) |
| Qwen3-1.7B + LoRA (`C_ajustado`) | 83.3 % | 20.0 % | 0.274 (0.156–0.401) | 0.400 (0.271–0.534) |

**LoRA contra Qwen3-1.7B original (`A_cero`), pareado:**

- McNemar (ejecuta): solo A_cero 0, solo LoRA 21, p = 9.5e-07
- McNemar (estricto): solo A_cero 0, solo LoRA 6, p = 0.031
- Diferencia pareada de IoU (LoRA − A_cero): +0.268 (IC 95 % +0.150 a +0.396)
- Diferencia pareada de IoU forma (LoRA − A_cero): +0.335 (IC 95 % +0.178 a +0.493)
- Piezas donde LoRA mejora / empeora / empata (IoU): 21 / 0 / 9

**LoRA contra Original + 2 ejemplos (`B_ejemplos`), pareado:**

- McNemar (ejecuta): solo B_ejemplos 4, solo LoRA 9, p = 0.27
- McNemar (estricto): solo B_ejemplos 0, solo LoRA 6, p = 0.031
- Diferencia pareada de IoU (LoRA − B_ejemplos): +0.192 (IC 95 % +0.054 a +0.337)
- Diferencia pareada de IoU forma (LoRA − B_ejemplos): +0.101 (IC 95 % -0.060 a +0.266)
- Piezas donde LoRA mejora / empeora / empata (IoU): 14 / 11 / 5
