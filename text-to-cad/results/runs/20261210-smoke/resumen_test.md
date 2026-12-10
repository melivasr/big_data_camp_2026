# Resumen (test, n = 10)

| Modelo | Ejecuta | IoU medio (IC 95 %) |
|---|---|---|
| base | 10.0 % | 0.016 (0.000–0.047) |
| lora | 0.0 % | 0.000 (0.000–0.000) |

- McNemar (ejecuta): solo base 1, solo LoRA 0, p = 1
- Diferencia pareada de IoU (LoRA − base): -0.016 (IC 95 % -0.047 a +0.000)
- Piezas donde LoRA mejora / empeora / empata: 0 / 1 / 9
