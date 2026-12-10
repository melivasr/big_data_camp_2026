# Viabilidad: ajuste fino de Qwen3-0.6B para generar CadQuery con el dataset Text-to-CadQuery

**Pregunta.** ¿Se puede ajustar Qwen3-0.6B con una parte del dataset de Text-to-CadQuery (que nace de
Text2CAD) y mostrar, con una comparación pareada sobre los mismos prompts, que genera piezas CAD mejores
que el modelo original? ¿Conviene hacerlo en una A100 por SSH desde WSL o en la laptop?

**Respuesta corta.** Sí, es viable y es un buen experimento. En la A100 todo el ciclo (preparar datos,
entrenar, generar y evaluar) cabe en un día. En la laptop solo cabe un piloto pequeño. La
diferencia esperada entre el modelo original y el ajustado es grande y fácil de demostrar estadísticamente.

Fuentes: Xie y Ju, *Text-to-CadQuery* (IEEE T-ASE 2026, arXiv:2505.06507v2), su
[repositorio oficial](https://github.com/Text-to-CadQuery/Text-to-CadQuery) y Khan et al., *Text2CAD*
(NeurIPS 2024, arXiv:2409.17106).

---

## 1. Qué dice la evidencia

### El dataset
- **Text2CAD** anota unos 170 000 modelos de DeepCAD con unas 660 000 descripciones en cuatro niveles:
  abstracto (L0), principiante (L1), intermedio (L2) y experto (L3). Los textos los generaron LLaVA-NeXT
  y Mixtral.
- **Text-to-CadQuery** agrega a cada modelo un programa CadQuery equivalente. La versión oficial,
  enlazada desde el GitHub, es [`ricemonster/Text-to-CadQuery`](https://huggingface.co/datasets/ricemonster/Text-to-CadQuery)
  en Hugging Face: **175 764 pares** (158 276 train / 8744 val / 8744 test), en JSONL
  `{"input", "output"}` más un `CadQuery.zip` con los `.py`. La traducción es **determinista** y está
  **validada geométricamente**: el 99,64 % de los programas ejecuta y el 98,71 % pasa los controles de
  caja envolvente, centro y volumen. Los splits ya separan por modelo CAD.
- **Longitud.** Con el tokenizador de Qwen2.5, cada ejemplo tiene una media de 428 tokens y una mediana de
  331; el máximo es 2343 y el 96 % queda por debajo de 1024. El tokenizador de Qwen3 es de la
  misma familia, así que las longitudes serán parecidas.
- **Cómo son los programas.** Son de bajo nivel: `moveTo`, `circle`, `lineTo` y `extrude` con
  coordenadas literales de 4 decimales, y varias piezas combinadas con `union` o `cut`. Cada uno termina
  con `cq.exporters.export(result, "./stlcq/<shard>/<uid>.stl")`. Los textos dan las medidas
  (por ejemplo, 0.3 × 0.3 × 0.375), pero muchas veces **no** la rotación ni la traslación de cada pieza.

### Qué versión del dataset usar
Hay dos copias en Hugging Face con los **mismos textos** y distinto código:

| | Oficial: `ricemonster/Text-to-CadQuery` | Vieja: `ricemonster/IEEE-T-ASE` (antes `NeurIPS11092`) |
|---|---|---|
| Cómo se hizo el código | Traducción determinista del vector CAD, sin LLM | Generado por Gemini 2.0 Flash (v1 del paper) |
| Verificación | 98,7 % pasa caja, centro y volumen | Ninguna |
| Tamaño | 175 764 | ~170 000 |
| Estilo | Bajo nivel, coordenadas literales | Más legible (variables con nombre, `.rect()`), pero en las muestras revisadas calcula radios y rotaciones distintos a la referencia |
| Fecha | noviembre de 2026 | mayo de 2025 |

**Se usa la oficial**: es la que mide el paper y cada programa reproduce la pieza. Ninguna ficha
declara licencia, así que rige la de Text2CAD (CC BY-NC-SA 4.0).

### El resultado más cercano a nuestro caso: Qwen2.5-0.5B
El paper ajustó Qwen2.5-Instruct de 0.5B, 1.5B, 3B y 7B con **todo** el dataset: unos 153 000 ejemplos
de entrenamiento, ajuste completo (no LoRA), 2 épocas, una A100 de 80 GB. El de 0.5B tardó 3 h 13 min.

| Qwen2.5-0.5B ajustado (todo el dataset) | Test completo (n = 8744) | Test sin duplicados (n = 4923) |
|---|---|---|
| Programas inválidos (no ejecutan) | 4,65 % | 6,90 % |
| F1 de forma (media) | 0,668 | 0,566 |
| IoU volumétrico (media) | 0,689 | 0,589 |
| Dimensiones dentro de ±5 % | 69,5 % | 60,0 % |
| Volumen dentro de ±10 % | 59,1 % | 46,4 % |
| Paso estricto (todo correcto) | 43,1 % | 26,6 % |

Observaciones que importan para nosotros:
- De 0.5B a 1.5B casi no hubo mejora significativa. Un modelo de 0.6B está en el régimen donde la tarea
  ya se aprende razonablemente.
- El **43,7 %** de los ítems de prueba tiene un gemelo en entrenamiento (DeepCAD repite muchas piezas
  simples). Por eso los números del test completo están inflados, y la columna honesta es la de sin
  duplicados.
- Los autores **publicaron los cuatro modelos ajustados**, entre ellos
  [`ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`](https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B).
  Se puede medir sobre los mismos ítems que nuestros brazos (brazo D).
- El paper **no publica** cifras del modelo original sin ajustar. Solo comenta que los modelos base
  conocen la sintaxis de CadQuery pero producen código que en general **no ejecuta**. Nuestra
  comparación pareada llenaría justo ese hueco.
- No hay resultados publicados para Qwen3-0.6B ni para entrenar con pocos datos. Todo lo que sigue sobre
  esos dos puntos es **estimación nuestra**.

---

## 2. Diseño del experimento

### Brazos de la comparación (mismos prompts, mismo system prompt)
| Brazo | Modelo | Para qué |
|---|---|---|
| A | Qwen3-0.6B original, sin ejemplos | Línea base "tal cual" |
| B | Qwen3-0.6B original, con 2 ejemplos en el prompt (few-shot) | Línea base justa: separa lo que aporta un buen prompt de lo que aporta el ajuste |
| C | Qwen3-0.6B + LoRA, entrenado con N ejemplos | El modelo ajustado |
| D | `ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`, publicado por los autores | Techo real: todo el dataset y ajuste completo. Usa su propio formato de prompt (`### Instruction / ### Response`) |

A, B y C con `enable_thinking=False`; los cuatro con decodificación greedy y el mismo límite de tokens. Si se deja el modo
thinking encendido en el original, gasta tokens en `<think>` y la comparación no es justa.

### Datos
- **Entrenamiento:** N ejemplos del split de entrenamiento oficial. Valores sugeridos: N = 2000 como experimento principal y, si sobra tiempo,
  N = 500 y N = 10 000 para dibujar la curva de datos contra calidad.
- **Prueba:** 200–250 ítems del split de prueba, **sin duplicados**. Se descarta todo ítem cuyo programa,
  o cuya caja envolvente y volumen, coincida con algún ejemplo de entrenamiento. Se estratifica por
  número de extrusiones (1, 2, 3 o más).
- **Antes de usarlo:** ejecutar cada programa de referencia y descartar los que fallen.
- **Quitar la línea de exportación** de cada respuesta. La ruta trae el `uid` (se guarda como metadato),
  que el modelo no puede deducir del texto. El modelo aprende a dejar la pieza en `result` y el
  evaluador la exporta.
- **Pérdida solo sobre el código**, con la plantilla de chat de Qwen3. Ojo: el repo oficial
  (`train_qwen25_sft.py`) calcula la pérdida sobre todo el texto (`labels = input_ids`). Es una
  diferencia de método que hay que mencionar al comparar C con D.

### Métricas (todas automáticas, todas pareadas)
1. **Validez:** ¿el programa ejecuta y produce un sólido? Es una métrica binaria, así que se usa la prueba de
   **McNemar** sobre los pares discordantes.
2. **Dimensiones ±5 %** y **volumen ±10 %** en coordenadas originales: binarias, también con McNemar.
3. **IoU volumétrico** tras normalizar las piezas (voxelización con `trimesh`): continua, con **bootstrap
   pareado** de 10 000 remuestreos, igual que el paper, o con Wilcoxon.
4. Un programa inválido cuenta como 0 en todo. Se queda en el denominador, como en el paper.

Cada programa generado se ejecuta en un subproceso con límite de tiempo, porque es código generado y
puede colgarse.

---

## 3. Dónde correrlo

### Opción recomendada: A100 por SSH desde WSL
| Etapa | Estimación | Base |
|---|---|---|
| Entrenamiento LoRA, N = 2000, 2 épocas | 2–5 min | El paper procesó unos 26 ejemplos/s en ajuste completo con 0.5B |
| Entrenamiento LoRA, N = 10 000, 2 épocas | 10–20 min | Ídem |
| (Opcional) todo el dataset, ajuste completo | ~3,5 h | El paper: 3 h 13 min con 0.5B |
| Generación, 250 ítems × 4 brazos | 5–20 min con `generate` por lotes | Modelos de 0.5–0.6B en bf16 caben de sobra en la A100 |
| Ejecución y evaluación CadQuery | 20–40 min en CPU del servidor | ~1000 programas con límite de tiempo |

**Memoria:** el ajuste completo de 0.6B con AdamW en bf16 ocupa unos 10–15 GB, y LoRA bastante menos.
Cabe incluso en una A100 de 40 GB.

**Logística:**
1. Desde WSL: `ssh` con clave y trabajo dentro de `tmux`, para que el entrenamiento sobreviva si se cae
   la conexión.
2. En el servidor: venv con `torch`, `transformers`, `peft`, `datasets`, `cadquery` y `trimesh`.
   CadQuery se instala con pip en Python 3.10–3.12.
3. Descargar Qwen3-0.6B, el modelo publicado y el dataset en el servidor, no en la laptop.
4. Traer a la laptop solo los resultados (CSV y figuras) y, si se quiere demo, el adaptador LoRA (~40 MB).

**Viabilidad: alta.** El cuello de botella no es el cómputo, sino preparar los datos y escribir el
evaluador.

### Opción local (laptop)
Hardware medido: 12 hilos, **7,35 GB de RAM** y gráfica AMD integrada, **sin CUDA**.

| Etapa | Estimación |
|---|---|
| Entrenamiento LoRA en CPU, N = 500, 2 épocas | 3–6 h, con riesgo de quedarse sin memoria |
| Generación, 50 ítems × 3 brazos | 1–2 h |

- En fp32 los pesos ocupan ~2,4 GB. Con activaciones de secuencias de 400–1000 tokens y Windows
  abierto, 7,35 GB queda muy justo: haría falta batch 1, *gradient checkpointing* y MAX_LEN ≤ 1024.
- La GPU AMD no sirve para PyTorch en Windows.

**Viabilidad: baja.** Sirve solo como piloto para depurar los scripts con 20–50 ejemplos antes de usar la
A100.

---

## 4. Qué resultado esperar de la comparación pareada

Las columnas A, B y C son estimaciones razonadas, no mediciones. La columna D trae las cifras reales del paper; en nuestro subconjunto se vuelven a medir.

| Métrica (test sin duplicados) | A: original sin ejemplos | B: original few-shot | C: LoRA, N = 2000 | D: publicado (paper, 0.5B, todo el dataset) |
|---|---|---|---|---|
| Programas inválidos | 40–80 % | 20–50 % | 10–25 % | 6,9 % |
| Dimensiones ±5 % | < 5 % | 5–15 % | 30–50 % | 60,0 % |
| IoU medio | 0,05–0,20 | 0,15–0,35 | 0,40–0,55 | 0,59 |

Por qué espero eso:
- **El modelo original falla sobre todo por convención, no por geometría.** No sabe que el dataset ubica
  las piezas con `moveTo` y `translate` en un sistema normalizado, ni que el resultado debe ir en
  `result`. Además suele inventar métodos de la API, y un solo método inexistente invalida el programa
  entero. Los ejemplos en el prompt (brazo B) arreglan parte del formato, pero no las coordenadas.
- **El ajuste enseña justo lo que un 0.6B aprende bien: formato y estructura.** Los números casi siempre
  están en el enunciado, así que el modelo solo tiene que copiarlos al lugar correcto. Coincide con lo
  que dice la guía del taller sobre modelos chicos.
- **La distancia entre C y D** dice cuánto aportarían más datos y el ajuste completo. Si C queda cerca
  de D con solo 2000 ejemplos, el resultado ya es interesante por sí mismo.
- **Ubicación sin información en el texto:** como muchos prompts no dan la rotación ni la traslación,
  hay que esperar fallas en la métrica de centro incluso en C y D, con dimensiones y forma correctas.
- **Dónde va a seguir fallando el ajustado:** piezas de 3 o más extrusiones, perfiles con arcos
  (`threePointArc`) y rotaciones del plano de trabajo. Hay que estratificar por complejidad para
  mostrarlo, porque es el "dónde se equivoca" que pide la rúbrica.
- **Significancia:** con 200–250 ítems y una diferencia de validez de este tamaño, habrá decenas de pares
  discordantes a favor de C. McNemar dará p muy por debajo de 0,001, y los intervalos del bootstrap del
  IoU no van a tocar el cero. **El riesgo no es "no ver diferencia", sino inflarla** con duplicados o con
  una línea base débil: por eso existen el brazo B y el filtro de duplicados.
- **LoRA frente a ajuste completo:** con r = 16 en las siete capas lineales debería quedar cerca del
  ajuste completo con los mismos datos. Si sobra tiempo en la A100, una corrida de ajuste completo con el
  mismo N sirve como control.

---

## 5. Riesgos y cómo cubrirlos

| # | Riesgo | Mitigación |
|---|---|---|
| 1 | **Licencia.** El dataset oficial no declara licencia y es de descarga libre; hereda la de Text2CAD (CC BY-NC-SA 4.0) | Uso académico sin fines comerciales está permitido. Citar, no vender, y compartir lo derivado con la misma licencia |
| 2 | **Versión de los programas** (resuelto). La copia vieja (`ricemonster/IEEE-T-ASE`) tiene código de Gemini sin verificar | Usar `ricemonster/Text-to-CadQuery`, que enlaza el GitHub oficial, y aun así ejecutar todas las referencias |
| 3 | **Duplicados entre entrenamiento y prueba** (43,7 % en el paper) | Filtro propio de duplicados en los ítems de prueba |
| 4 | **Modo thinking de Qwen3** | `enable_thinking=False` en el entrenamiento y en los brazos A, B y C |
| 5 | **Código generado que se cuelga o hace algo raro** | Ejecutar en un subproceso con límite de tiempo, sin red, en una carpeta temporal |
| 6 | **Acceso a la A100** (cola, cuota, versión de CUDA) | Pilotear en la laptop con 20 ejemplos y llegar a la A100 con todo probado |

---

## 6. Plan de trabajo (1 día en la A100)

1. **Datos (2–3 h):** descargar, verificar la ejecución de las referencias, armar `train.jsonl` con N
   ejemplos en formato `messages` y `test.jsonl` sin duplicados.
2. **Piloto local (1 h):** correr entrenamiento, generación y evaluación con 20 ejemplos en la laptop.
3. **A100 (1–2 h):** entrenar con N = 2000 (y la curva con 500 y 10 000 si se puede) y generar los
   cuatro brazos.
4. **Evaluación (2 h):** ejecutar los programas, calcular las métricas y las pruebas pareadas, armar las
   figuras (barras por brazo, curva N contra calidad, desglose por número de extrusiones) y elegir 3
   ejemplos renderizados: el mejor, el peor y el más sorprendente.

---

## Referencias
- H. Xie y F. Ju, "Text-to-CadQuery: Automating CAD Model Generation from Text with Scalable Large
  Language Models", IEEE T-ASE, 2026, arXiv:2505.06507v2. Proyecto: https://github.com/Text-to-CadQuery/Text-to-CadQuery
- Dataset oficial: https://huggingface.co/datasets/ricemonster/Text-to-CadQuery
- Modelo publicado de 0.5B: https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B
- M. S. Khan et al., "Text2CAD: Generating Sequential CAD Designs from Beginner-to-Expert Level Text
  Prompts", NeurIPS 2024, arXiv:2409.17106. Datos: https://huggingface.co/datasets/SadilKhan/Text2CAD
- Versión vieja, generada con Gemini (no usar): https://huggingface.co/ricemonster/IEEE-T-ASE
