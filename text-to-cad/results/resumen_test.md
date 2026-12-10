# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 10.0 % | 0.004 (0.000–0.010) |
| lora | 94.0 % | 0.320 (0.229–0.419) |

- McNemar (ejecuta): solo base 0, solo LoRA 42, p = 4.5e-13
- Diferencia pareada de IoU (LoRA − base): +0.315 (IC 95 % +0.224 a +0.415)
- Piezas donde LoRA mejora / empeora / empata: 42 / 1 / 7
