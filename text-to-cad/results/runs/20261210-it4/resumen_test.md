# Resumen (test, n = 99)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 11.1 % | 0.004 (0.002–0.008) |
| lora | 82.8 % | 0.357 (0.282–0.434) |

- McNemar (ejecuta): solo base 2, solo LoRA 73, p = 1.5e-19
- Diferencia pareada de IoU (LoRA − base): +0.353 (IC 95 % +0.278 a +0.429)
- Piezas donde LoRA mejora / empeora / empata: 75 / 2 / 22
