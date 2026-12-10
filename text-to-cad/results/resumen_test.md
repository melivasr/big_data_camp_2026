# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 10.0 % | 0.004 (0.000–0.010) |
| lora | 94.0 % | 0.302 (0.211–0.402) |

- McNemar (ejecuta): solo base 0, solo LoRA 42, p = 4.5e-13
- Diferencia pareada de IoU (LoRA − base): +0.298 (IC 95 % +0.206 a +0.398)
- Piezas donde LoRA mejora / empeora / empata: 43 / 1 / 6
