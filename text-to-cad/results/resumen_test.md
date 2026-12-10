# Resumen (test, n = 50)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 16.0 % | 0.005 (0.001–0.010) |
| lora | 76.0 % | 0.226 (0.147–0.310) |

- McNemar (ejecuta): solo base 1, solo LoRA 31, p = 1.5e-08
- Diferencia pareada de IoU (LoRA − base): +0.221 (IC 95 % +0.142 a +0.305)
- Piezas donde LoRA mejora / empeora / empata: 34 / 1 / 15
