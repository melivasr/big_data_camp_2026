# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 8.0 % | 0.004 (0.000–0.010) |
| lora | 92.0 % | 0.569 (0.449–0.683) |

- McNemar (ejecuta): solo base 1, solo LoRA 43, p = 5.1e-12
- Diferencia pareada de IoU (LoRA − base): +0.565 (IC 95 % +0.444 a +0.680)
- Piezas donde LoRA mejora / empeora / empata: 42 / 1 / 7
