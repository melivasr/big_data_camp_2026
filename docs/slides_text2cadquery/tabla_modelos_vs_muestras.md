# Tiempo de ajuste fino según número de muestras y tamaño del modelo (Qwen3)

Cada celda da el **tiempo estimado de entrenamiento en la A100 de 40 GB** (`a100sesm`) y un semáforo que
indica **si N alcanza para ese tamaño de modelo**.

Supuestos: LoRA r = 16 en las siete capas lineales (q, k, v, o, gate, up, down), 2 épocas y ~430 tokens
por muestra (media del dataset Text-to-CadQuery). El 14B va con QLoRA, porque en bf16 no cabe.

| N muestras ↓ / modelo → | 0.6B | 1.7B | 4B | 8B | 14B (QLoRA) |
|---|---|---|---|---|---|
| 100 | 🔴 < 1 min | 🔴 < 1 min | 🔴 < 1 min | 🔴 1 min | 🔴 3 min |
| 300 | 🔴 < 1 min | 🔴 < 1 min | 🟡 2 min | 🟡 4 min | 🟡 8 min |
| 500 | 🟡 < 1 min | 🟡 1 min | 🟡 3 min | 🟡 6 min | 🟡 14 min |
| 1000 | 🟡 < 1 min | 🟡 2 min | 🟡 6 min | 🟡 12 min | 🟡 28 min |
| 2000 | 🟢 2 min | 🟢 5 min | 🟢 11 min | 🟢 24 min | 🟢 55 min |
| 5000 | 🟢 4 min | 🟢 12 min | 🟢 29 min | 🟢 1,0 h | 🟢 2,3 h |
| 10 000 | 🟢 9 min | 🟢 24 min | 🟢 57 min | 🟢 2,0 h | 🟢 4,6 h |
| 50 000 | 🟢 43 min | 🟢 2,0 h | 🟢 4,8 h | 🟢 9,8 h | 🟢 23 h |
| 158 276 (todo) | 🟢 2,3 h | 🟢 6,4 h | 🟢 15 h | 🟢 31 h | 🟢 73 h |
| *Parámetros LoRA r = 16* | 10,1 M | 17,4 M | 33,0 M | 43,6 M | 64,2 M |
| *Memoria de GPU* | ~5 GB | ~8 GB | ~15 GB | ~25–32 GB | ~12–15 GB (4 bits) |
| *Disco (modelo bf16)* | 1,2 GB | 3,4 GB | 8 GB | 16 GB | 30 GB ❌ en `/` |

## Semáforo

Umbrales del *Fine-Tuning Conversation Estimator* de la escuela, para LoRA en una tarea de dominio:

- Hasta 3B (0.6B y 1.7B): 🔴 menos de 500 · 🟡 de 500 a 1999 · 🟢 2000 o más.
- De 3B a 15B (4B, 8B y 14B): 🔴 menos de 300 · 🟡 de 300 a 1499 · 🟢 1500 o más.
- Si la tarea se considera una "habilidad nueva", los umbrales se duplican.

## Cómo se calculó

- **Modelos:** Qwen3 densos de la primera generación (`Qwen/Qwen3-0.6B` a `Qwen/Qwen3-14B`, abril de
  2025). Los parámetros LoRA salen de su `config.json` en Hugging Face: r · (entrada + salida) por cada
  capa lineal, por el número de bloques.
- **Tiempo:** fórmula del estimador, épocas × tokens × parámetros × 4 FLOP, con ~40 TFLOPS efectivos para
  la porción virtual de A100 (`GRID A100D-3-40C`) y un 30 % más para QLoRA. Puede fallar por un factor de
  2–3: una corrida de 20 pasos da la velocidad real.
- **Tamaño usado en el tiempo:** el del nombre del modelo. Los pesos reales son algo mayores (0,75 B en
  el 0.6B y 2,03 B en el 1.7B, por la tabla de embeddings), así que esos dos tiempos quedan un 20–25 %
  cortos. No cambia ninguna recomendación.
- **Disco:** en `/` de `a100sesm` quedan 25 GB libres. Para 8B (con copia fusionada) o 14B hay que trabajar
  en `/mnt/qtreeIA01`.

## Recomendación

- Experimento principal: **0.6B con 2000 muestras** 🟢. Es comparable con el modelo publicado de 0.5B y
  tarda minutos.
- Puntos para la curva de escala: 0.6B con 10 000 muestras y 1.7B con 2000.
- 4B en adelante solo como extra: se aleja del modelo del curso.
