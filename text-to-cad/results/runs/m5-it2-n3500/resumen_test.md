# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 8.0 % | 0.004 (0.000–0.010) |
| lora | 90.0 % | 0.535 (0.411–0.655) |

- McNemar (ejecuta): solo base 0, solo LoRA 41, p = 9.1e-13
- Diferencia pareada de IoU (LoRA − base): +0.531 (IC 95 % +0.407 a +0.652)
- Piezas donde LoRA mejora / empeora / empata: 42 / 0 / 8
