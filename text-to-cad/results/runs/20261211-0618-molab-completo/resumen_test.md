# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 8.0 % | 0.004 (0.000–0.010) |
| lora | 94.0 % | 0.612 (0.496–0.726) |

- McNemar (ejecuta): solo base 1, solo LoRA 44, p = 2.6e-12
- Diferencia pareada de IoU (LoRA − base): +0.608 (IC 95 % +0.490 a +0.721)
- Piezas donde LoRA mejora / empeora / empata: 43 / 1 / 6
