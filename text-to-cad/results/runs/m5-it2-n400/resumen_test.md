# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 8.0 % | 0.004 (0.000–0.010) |
| lora | 92.0 % | 0.319 (0.226–0.419) |

- McNemar (ejecuta): solo base 1, solo LoRA 43, p = 5.1e-12
- Diferencia pareada de IoU (LoRA − base): +0.315 (IC 95 % +0.222 a +0.416)
- Piezas donde LoRA mejora / empeora / empata: 42 / 2 / 6
