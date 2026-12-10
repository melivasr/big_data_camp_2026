# text-to-cad-M5

Fine-tuning de **Qwen3-1.7B** para generar código **CadQuery** a partir de una descripción en texto,
entrenado y evaluado **localmente en una Mac con Apple Silicon** (M5, 16 GB) con MLX.
Es la versión local del estudio en `docs/viabilidad_text2cadquery_qwen3.md`; el pipeline para la
A100 está en `text-to-cad/`.

**Pregunta:** ¿un Qwen3-1.7B ajustado con una parte del dataset Text-to-CadQuery genera piezas CAD
mejores que el modelo original, comparando sobre las mismas piezas?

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

## Resultados: 20 piezas de test (semilla 0)

| | A_cero | A_reglas | B_ejemplos | B_reintento | **C_ajustado** |
|---|---|---|---|---|---|
| Ejecuta | 15 % | 25 % | 70 % | 75 % | **90 %** |
| Medidas ±5 % | 0 % | 0 % | 10 % | 10 % | **35 %** |
| Volumen ±10 % | 10 % | 10 % | 10 % | 10 % | **35 %** |
| Estricto | 0 % | 0 % | 0 % | 0 % | **20 %** |
| IoU medio | 0,009 | 0,010 | 0,057 | 0,057 | **0,343** |
| IoU forma medio | 0,089 | 0,122 | 0,147 | 0,147 | **0,520** |

**Ojo:** 8 de estas 20 piezas tienen un gemelo en train (en todo test, el 45,8 %). En las 12 sin gemelo,
C tiene IoU medio 0,201 (contra 0,556 en las 8 con gemelo), así que la tabla de arriba **sobreestima** a C.
La comparación honesta es sobre piezas sin gemelo (`--sin-duplicados`).

**Por qué falla el modelo original:** traduce literalmente los pasos del texto a funciones que no existen.
El 63 % de los prompts de test dice "scale" y Qwen escribe `.scale()`; también inventa `cq.Euler`,
`.hexagon()` y `cq.Circle`, o se queda repitiendo una línea hasta el límite de tokens. Los ejemplos (B)
arreglan el formato pero no la geometría; el fine-tuning aprende además la convención de orientación
del dataset.
