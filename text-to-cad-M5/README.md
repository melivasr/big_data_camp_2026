# text-to-cad-M5

Fine-tuning de **Qwen3-1.7B** para generar código **CadQuery** a partir de una descripción en texto,
entrenado y evaluado **localmente en una Mac con Apple Silicon** (M5, 16 GB) con MLX.
Es la versión local del estudio en `docs/viabilidad_text2cadquery_qwen3.md`; el pipeline para la
A100 está en `text-to-cad/`.

**Pregunta:** ¿un Qwen3-1.7B ajustado con una parte del dataset Text-to-CadQuery genera piezas CAD
mejores que el modelo original, comparando sobre las mismas piezas?

> **Réplica del experimento de la A100:** [`replica_a100/`](replica_a100/README.md) repite en el M5 la
> corrida `20261210-it2` de `text-to-cad` con los mismos datos y los mismos hiperparámetros. Da el mismo
> IoU (0.319 contra 0.320) en unas 4 veces más tiempo de ajuste. Con 3500 ejemplos sube a 0.535. Las dos
> corridas están en la auditoría `text-to-cad/results/audit/` como `m5-it2-n400` y `m5-it2-n3500`.
> El experimento de esta carpeta es otro: usa otros datos, otros hiperparámetros y otras métricas.

## Datos

[`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery):
175 764 pares `{"input": descripción, "output": programa CadQuery}` (158 276 train / 8744 val / 8744 test).
Licencia heredada de Text2CAD: CC BY-NC-SA 4.0 (uso académico). **No se versiona** (ver `.gitignore`).

`preparar_datos.py` convierte cada fila al formato de `mlx_lm` (`{"prompt", "completion"}`) y quita la
línea `cq.exporters.export(...)`, cuyo ID no se puede deducir del texto.

## Uso

```bash
cd text-to-cad-M5
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. Datos
mkdir -p data/raw && for s in train val test; do
  curl -L -o data/raw/data_$s.jsonl \
    "https://huggingface.co/datasets/ricemonster/Text-to-CadQuery/resolve/main/data/data_$s.jsonl"
done
.venv/bin/python preparar_datos.py        # -> data/{train,valid,test}.jsonl
.venv/bin/python filtrar_duplicados.py    # -> data/test_sin_duplicados.txt

# 2. Línea base sin fine-tuning (brazos A y B)
.venv/bin/python experimento_base.py --n 20

# 3. Fine-tuning LoRA (~45 min en M5) y fusión del adaptador
PATH=".venv/bin:$PATH" bash entrenar.sh

# 4. Brazo C: modelo ajustado sobre las mismas piezas
.venv/bin/python experimento_base.py --n 20 --brazos C_ajustado \
  --modelo modelos/qwen3-1.7b-cad --nombre Qwen3-1.7B

# 5. Ver resultados
.venv/bin/python tabla_resumen.py                              # tabla por pieza
.venv/bin/python ver_resultados.py --brazo C_ajustado --pieza 11   # esperado vs. generado

# 6. Prueba honesta: solo piezas sin gemelo en train, y pruebas pareadas
.venv/bin/python experimento_base.py --n 30 --semilla 1 --sin-duplicados \
  --brazos A_cero B_ejemplos --nombre Qwen3-1.7B_nuevas
.venv/bin/python experimento_base.py --n 30 --semilla 1 --sin-duplicados \
  --brazos C_ajustado --modelo modelos/qwen3-1.7b-cad --nombre Qwen3-1.7B_nuevas
.venv/bin/python tabla_resumen.py --modelo Qwen3-1.7B_nuevas --brazos A_cero B_ejemplos C_ajustado
.venv/bin/python estadistica.py --modelo Qwen3-1.7B_nuevas --a B_ejemplos --b C_ajustado
```

Otros: `probar_qwen.py` (una pieza suelta, con métricas), `chat_qwen.py` (chat local con cualquier
modelo, incluido `modelos/qwen3-1.7b-cad`), `evaluar_cad.py --pred a.py --gt b.py` (comparar dos programas).

## Archivos

| Archivo | Qué hace |
|---|---|
| `preparar_datos.py` | Convierte el dataset al formato de `mlx_lm` |
| `filtrar_duplicados.py` | Marca las piezas de test con gemelo en train (exacto o con números iguales a 0.01) |
| `evaluar_cad.py` | Métricas geométricas: ejecuta ambos programas en un subproceso con timeout y compara los sólidos |
| `experimento_base.py` | Corre los brazos A, B y C sobre las mismas piezas y guarda `resultados/` |
| `entrenar.sh` | Fine-tuning LoRA con MLX y fusión del adaptador |
| `probar_qwen.py`, `chat_qwen.py` | Pruebas interactivas |
| `tabla_resumen.py`, `ver_resultados.py` | Lectura de resultados |
| `estadistica.py` | Pruebas pareadas entre dos brazos: McNemar y bootstrap del IoU |
| `figuras.py` | Artifacts de resultados con el formato de `text-to-cad/`: resumen, CSV y figuras |

## Métricas (`evaluar_cad.py`)

Un programa que no ejecuta cuenta 0 en todo.

| Métrica | Qué mide |
|---|---|
| ejecuta | El código corre y deja un sólido en `result` |
| medidas ±5 % | Largo, ancho y alto de la caja envolvente |
| volumen ±10 % | Volumen del sólido |
| centro | Centro de la caja a menos del 5 % de la diagonal |
| estricto | Medidas, volumen y centro a la vez |
| IoU | Volumen(A ∩ B) / volumen(A ∪ B), en la posición generada |
| IoU forma | Mejor IoU entre las 24 rotaciones de 90° tras centrar: la orientación casi nunca está en el texto |

## Brazos

Mismas piezas, decodificación greedy, sin modo thinking.

| Brazo | Prompt |
|---|---|
| A_cero | Instrucción mínima |
| A_reglas | + reglas de la API de CadQuery |
| B_ejemplos | + reglas + 2 ejemplos de train (few-shot) |
| B_reintento | B + devolverle el error hasta 2 veces |
| C_ajustado | Modelo con fine-tuning, solo la descripción (formato del entrenamiento) |

## Entrenamiento

LoRA rango 8 en 16 capas (5 M parámetros entrenables, 0,29 %), 600 iteraciones × lote 4 ≈ 2400 ejemplos
(1,5 % de train), lr 1e-5, `--mask-prompt`, `--max-seq-length 1024`, `--grad-checkpoint` (pico 10,7 GB;
sin él, *out of memory*). 45 min en M5.

| Iteración | 0 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---|---|---|---|---|---|
| Pérdida de validación | 1,461 | 0,245 | 0,200 | 0,189 | 0,223 | 0,179 | 0,187 |

## Artifacts (`resultados/`)

Mismo formato que el pipeline de la A100 (`text-to-cad/results/`), generados con
`python figuras.py` a partir de la prueba de 30 piezas nunca vistas:

| Archivo | Contenido |
|---|---|
| `resumen_test.md` | Tabla por modelo con IC 95 %, McNemar y diferencias pareadas de IoU |
| `metrics_test.csv` | Una fila por pieza: ejecuta, estricto, IoU, IoU forma y error de cada brazo |
| `entropia_vs_iteraciones.{pdf,png}` | Pérdida de train y val del fine-tuning |
| `iou_comparado.{pdf,png}` | (a) tasas por modelo, (b) LoRA contra la mejor línea base pieza por pieza, (c) distribución acumulada del IoU |
| `train_log.json` | Pérdidas extraídas del log de `mlx_lm` (para regenerar la curva sin el log) |

![IoU comparado](resultados/iou_comparado.png)

![Entropía contra iteraciones](resultados/entropia_vs_iteraciones.png)

## Resultado principal: 30 piezas nunca vistas

30 piezas de test (semilla 1) **sin gemelo** en ninguna de las 158 276 de train
(`filtrar_duplicados.py`), distintas de las de la prueba de 20.

| | A_cero (original) | B_ejemplos (mejor prompt) | **C_ajustado (fine-tuning)** |
|---|---|---|---|
| Ejecuta | 13 % | 67 % | **83 %** |
| Medidas ±5 % | 3 % | 10 % | **30 %** |
| Volumen ±10 % | 3 % | 17 % | **30 %** |
| Centro | 0 % | 7 % | **33 %** |
| Estricto | 0 % | 0 % | **20 %** |
| IoU medio | 0,006 | 0,082 | **0,274** |
| IoU forma medio | 0,064 | 0,299 | **0,400** |
| Forma ≥ 0,7 | 2/30 | 5/30 | **8/30** |

**C contra B, pareado pieza por pieza** (`estadistica.py`):

| Métrica | Solo C acierta | Solo B acierta | p (McNemar) |
|---|---|---|---|
| Ejecuta | 9 | 4 | 0,267 |
| Medidas ±5 % | 7 | 1 | 0,070 |
| Volumen ±10 % | 8 | 4 | 0,388 |
| Centro | 10 | 2 | **0,039** |
| Estricto | 6 | 0 | **0,031** |

| Métrica | Diferencia media (C − B) | IC 95 % bootstrap |
|---|---|---|
| IoU | +0,192 | **[+0,054; +0,338]** |
| IoU centrado | +0,190 | **[+0,062; +0,325]** |
| IoU forma | +0,101 | [−0,057; +0,266] |

**Lectura:** el fine-tuning produce piezas correctas que el mejor prompt no logra (6 pasan el criterio
estricto contra 0) y, sobre todo, aprende la convención del dataset para **ubicar y orientar** la pieza:
gana con claridad en IoU real y en centro. En forma pura la ventaja (+0,10) aún no es significativa con
30 piezas: B a veces acierta la forma pero la deja mal puesta. Para afinar: más piezas (≥ 100), más
iteraciones (solo se usó el 1,5 % de train) o un learning rate mayor (1e-4 es lo habitual en LoRA).

## Prueba inicial: 20 piezas de test (semilla 0)

Primera corrida, **sin filtrar gemelos**: sirve para ver los cuatro brazos de prompt, pero sobreestima a C.
(Se corrió antes de que "IoU forma" tomara el máximo con el IoU real; solo cambia la pieza 17 de C.)

| | A_cero | A_reglas | B_ejemplos | B_reintento | **C_ajustado** |
|---|---|---|---|---|---|
| Ejecuta | 15 % | 25 % | 70 % | 75 % | **90 %** |
| Medidas ±5 % | 0 % | 0 % | 10 % | 10 % | **35 %** |
| Volumen ±10 % | 10 % | 10 % | 10 % | 10 % | **35 %** |
| Estricto | 0 % | 0 % | 0 % | 0 % | **20 %** |
| IoU medio | 0,009 | 0,010 | 0,057 | 0,057 | **0,343** |
| IoU forma medio | 0,089 | 0,122 | 0,147 | 0,147 | **0,520** |

**Ojo:** 8 de estas 20 piezas tienen un gemelo en train (en todo test, el 45,8 %). En las 12 sin gemelo,
C tiene IoU medio 0,201 (contra 0,556 en las 8 con gemelo), así que esta tabla **sobreestima** a C.
La comparación honesta es la de las 30 piezas nunca vistas, arriba.

**Por qué falla el modelo original:** traduce literalmente los pasos del texto a funciones que no existen.
El 63 % de los prompts de test dice "scale" y Qwen escribe `.scale()`; también inventa `cq.Euler`,
`.hexagon()` y `cq.Circle`, o se queda repitiendo una línea hasta el límite de tokens. Los ejemplos (B)
arreglan el formato pero no la geometría; el fine-tuning aprende además la convención de orientación
del dataset.

## Dataset

[`dataset/`](dataset/README.md): los 3500/50/50 ejemplos con los que se entrenó y evaluó M5-3500.
