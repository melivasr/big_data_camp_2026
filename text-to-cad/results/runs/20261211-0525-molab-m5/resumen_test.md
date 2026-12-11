# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 8.0 % | 0.004 (0.000–0.010) |
| lora | 88.0 % | 0.544 (0.423–0.664) |

- McNemar (ejecuta): solo base 1, solo LoRA 41, p = 2e-11
- Diferencia pareada de IoU (LoRA − base): +0.540 (IC 95 % +0.418 a +0.661)
- Piezas donde LoRA mejora / empeora / empata: 43 / 1 / 6
