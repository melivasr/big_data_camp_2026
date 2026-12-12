# Viabilidad: ajuste fino de Qwen3-0.6B para generar CadQuery con el dataset Text-to-CadQuery

**Pregunta.** ¿Se puede ajustar Qwen3-0.6B con una parte del dataset de Text-to-CadQuery (que nace de
Text2CAD) y mostrar, con una comparación pareada sobre los mismos prompts, que genera piezas CAD mejores
que el modelo original, con el contenedor CPU que da la escuela para el ajuste fino?

**Respuesta corta.** Sí, pero en versión chica. La escuela da un contenedor CPU (3 núcleos, 90 GB de
RAM, 52 GB de disco, menos de 3 h) y el *Fine-Tuning Conversation Estimator* para planificar el
ajuste. Con ese presupuesto caben **unos 300 ejemplos en 1 época** y **50 ítems de prueba**. La
diferencia entre el original sin ejemplos y el ajustado debería verse igual; diferencias más finas, no.
Si aparece una A100, el mismo pipeline escala a miles de ejemplos (sección 3.3).

Fuentes: Xie y Ju, *Text-to-CadQuery* (IEEE T-ASE 2026, arXiv:2505.06507v2), su
[repositorio oficial](https://github.com/Text-to-CadQuery/Text-to-CadQuery), Khan et al., *Text2CAD*
(NeurIPS 2024, arXiv:2409.17106) y el
[Fine-Tuning Conversation Estimator](https://github.com/abundantfrontier/finetuningconversations).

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
| C | Qwen3-0.6B + LoRA, entrenado con N ≈ 300 ejemplos en el contenedor CPU | El modelo ajustado |
| D | `ricemonster/Text-to-CadQuery-Qwen2.5-0.5B`, publicado por los autores | Techo real: todo el dataset y ajuste completo. Usa su propio formato de prompt (`### Instruction / ### Response`) |

A, B y C con `enable_thinking=False`; los cuatro con decodificación greedy y el mismo límite de tokens. Si se deja el modo
thinking encendido en el original, gasta tokens en `<think>` y la comparación no es justa.

### Datos
- **Entrenamiento:** N ≈ 300 ejemplos del split de entrenamiento oficial, de **512 tokens o menos** y de
  1–2 extrusiones, en 1 época. Si sobra tiempo, N = 100 y 200 para la curva de datos contra calidad.
- **Prueba:** 50 ítems del split de prueba, **sin duplicados** (la generación también corre en CPU). Se descarta todo ítem cuyo programa,
  o cuya caja envolvente y volumen, coincida con algún ejemplo de entrenamiento. Se estratifica por
  número de extrusiones (1, 2, 3 o más).
- **Antes de usarlo:** ejecutar cada programa de referencia y descartar los que fallen.
- **Quitar la línea de exportación** de cada respuesta. La ruta trae el `uid` (se guarda como metadato),
  que el modelo no puede deducir del texto. El modelo aprende a dejar la pieza en `result` y el
  evaluador la exporta.
- **Revisar `train.jsonl` en el estimador** antes de entrenar (sección 3.1).
- **Pérdida solo sobre el código**, con la plantilla de chat de Qwen3. Ojo: el repo oficial
  (`train_qwen25_sft.py`) calcula la pérdida sobre todo el texto (`labels = input_ids`). Es una
  diferencia de método que hay que mencionar al comparar C con D.

### Métricas (todas automáticas, todas pareadas)
1. **Validez:** ¿el programa ejecuta y produce un sólido? Es una métrica binaria, así que se usa la prueba de
   **McNemar** sobre los pares discordantes.
2. **Dimensiones ±5 %** y **volumen ±10 %** en coordenadas originales: binarias, también con McNemar.
3. **IoU volumétrico** tras normalizar las piezas (voxelización con `trimesh`): continua, con **bootstrap
   pareado** de 10 000 remuestreos, igual que el paper, o con Wilcoxon.
5. **Durante el entrenamiento:** ejecución e IoU en 20 ítems de validación por checkpoint.
4. Un programa inválido cuenta como 0 en todo. Se queda en el denominador, como en el paper.

Cada programa generado se ejecuta en un subproceso con límite de tiempo, porque es código generado y
puede colgarse.

---

## 3. Dónde correrlo

### 3.1 La herramienta de la escuela: Fine-Tuning Conversation Estimator
Es una página que lee el dataset en el navegador (no lo sube) y responde tres preguntas:

1. **Cuántas conversaciones sirven.** Acepta JSONL con `messages`, ShareGPT, instruction/output o CSV.
   Cuenta las que tienen un `user` seguido de un `assistant`, filtra por largo mínimo y máximo y quita
   duplicados exactos. Nuestro `train.jsonl` ya está en ese formato.
2. **Si son suficientes.** Para LoRA en un modelo de menos de 3B y una tarea de dominio, los umbrales son
   menos de 500 = pocos, 500–1999 = trabajable, 2000 o más = suficiente (`thresholds.json`). Si se marca
   como "habilidad nueva", se duplican.
3. **Si caben en el hardware y el tiempo.** Con la fórmula de `hardware.json`,
   *t = épocas × tokens × P × 4 FLOP / (núcleos × 10¹⁰ FLOP/s)*, calibrada con el sprint de la escuela:
   8 núcleos, 8 conversaciones (~2000 tokens) por paso, ~60 s por paso. Avisa que puede fallar por un
   factor de 2–3.

Cuenta los tokens con el tokenizador `o200k`. El de Qwen da un 10–20 % distinto, así que las medianas del
estimador no coinciden exactamente con las del paper.

### 3.2 Opción principal: el contenedor CPU de la escuela
Hardware del sprint: **3 núcleos, 90 GB de RAM, 52 GB de disco, menos de 3 h**, LoRA sobre Qwen3-0.6B.

| Escenario (3 núcleos, 3 h) | Conversaciones que caben |
|---|---|
| 250 tokens por conversación (supuesto del estimador), 1 época | ≈ 540 |
| Piezas simples, ≤ 512 tokens (~300 de media), 1 época | **≈ 450** |
| Dataset completo (428 de media), 2 épocas | ≈ 160 |

Plan: **N ≈ 300 piezas simples en 1 época, unas 2 h**, para dejar 1 h de margen. Esto queda por debajo
del umbral "pocos" del estimador (500) y hay que decirlo en la presentación.

| Etapa | Estimación |
|---|---|
| Prueba corta (5 pasos) para medir s/paso | 5–10 min |
| Entrenamiento LoRA, N ≈ 300, 1 época, lote de 8 | ≈ 2 h (≈ 38 pasos) |
| Generación, 50 ítems × 4 brazos | 1–2 h; puede ir en otra sesión o con menos tokens máximos |
| Ejecución y evaluación CadQuery | 10–20 min |

- **Memoria y disco sobran:** LoRA en CPU necesita unos 4,8 bytes por parámetro (~3 GB) y el disco unos
  5 GB con el modelo, la copia fusionada y la exportación.
- **El flujo:** preparar el JSONL en la laptop → revisarlo en el estimador → prueba corta en el
  contenedor → fijar N para que quepa en 2 h → entrenar con checkpoint cada 10 pasos → generar y evaluar.
  Si la prueba corta sale más lenta de lo estimado, se baja N o `MAX_LEN`.

**Viabilidad: media.** Alcanza para mostrar el efecto grande (original sin ejemplos contra ajustado), no
para separar bien el 2-shot del ajustado ni para la curva de datos.

### 3.3 Para escalar: A100 por SSH desde WSL
Con la misma fórmula, una A100 (90 TFLOPS sostenidos) entrena ~0,5 M conversaciones en 3 h: cabe todo el
dataset. Si el equipo consigue acceso:

| Etapa | Estimación |
|---|---|
| LoRA, N = 2000 y N = 10 000, 2 épocas | 2–20 min |
| (Opcional) todo el dataset, ajuste completo | ~3,5 h (el paper: 3 h 13 min con 0.5B) |
| Generación, 250 ítems × 4 brazos | 5–20 min |

Logística: `ssh` con clave y `tmux`; venv con `torch`, `transformers`, `peft`, `datasets`, `cadquery` y
`trimesh`; descargar modelos y datos en el servidor; traer solo resultados y el adaptador (~40 MB).

### La laptop
12 hilos, 7,35 GB de RAM y gráfica AMD sin CUDA: solo para depurar los scripts con 20 ejemplos antes de
usar el contenedor.

---

## 4. Qué resultado esperar de la comparación pareada

Las columnas A, B y C son estimaciones razonadas, no mediciones; C supone el plan de la sección 3.2. La columna D trae las cifras reales del paper; en nuestro subconjunto se vuelven a medir.

| Métrica (test sin duplicados) | A: original sin ejemplos | B: original few-shot | C: LoRA, N ≈ 300, CPU | D: publicado (paper, 0.5B, todo el dataset) |
|---|---|---|---|---|
| Programas inválidos | 40–80 % | 20–50 % | 15–35 % | 6,9 % |
| Dimensiones ±5 % | < 5 % | 5–15 % | 15–35 % | 60,0 % |
| IoU medio | 0,05–0,20 | 0,15–0,35 | 0,30–0,45 | 0,59 |

Por qué espero eso:
- **El modelo original falla sobre todo por convención, no por geometría.** No sabe que el dataset ubica
  las piezas con `moveTo` y `translate` en un sistema normalizado, ni que el resultado debe ir en
  `result`. Además suele inventar métodos de la API, y un solo método inexistente invalida el programa
  entero. Los ejemplos en el prompt (brazo B) arreglan parte del formato, pero no las coordenadas.
- **El ajuste enseña justo lo que un 0.6B aprende bien: formato y estructura.** Los números casi siempre
  están en el enunciado, así que el modelo solo tiene que copiarlos al lugar correcto. Coincide con lo
  que dice la guía del taller sobre modelos chicos.
- **La distancia entre C y D** dice cuánto aportarían más datos y el ajuste completo. Si C queda cerca
  de D con solo 300 ejemplos, el resultado ya es interesante por sí mismo. Con N ≈ 300 lo esperable es
  que quede lejos, sobre todo en piezas de 3 o más extrusiones, que ni siquiera entran al entrenamiento.
- **Ubicación sin información en el texto:** como muchos prompts no dan la rotación ni la traslación,
  hay que esperar fallas en la métrica de centro incluso en C y D, con dimensiones y forma correctas.
- **Dónde va a seguir fallando el ajustado:** piezas de 3 o más extrusiones, perfiles con arcos
  (`threePointArc`) y rotaciones del plano de trabajo. Hay que estratificar por complejidad para
  mostrarlo, porque es el "dónde se equivoca" que pide la rúbrica.
- **Significancia:** con 50 ítems, la diferencia entre A y C (30–40 puntos de validez) deja unos 15–20
  pares discordantes a favor de C, y McNemar debería dar p < 0,01. La diferencia entre B y C es más chica
  y probablemente **no** sea significativa con 50 ítems: se reporta con su intervalo, sin forzar la
  conclusión. **El riesgo no es "no ver diferencia", sino inflarla** con duplicados o con
  una línea base débil: por eso existen el brazo B y el filtro de duplicados.
- **LoRA frente a ajuste completo:** con r = 16 en las siete capas lineales debería quedar cerca del
  ajuste completo con los mismos datos. Comprobarlo requiere la A100.

---

## 5. Riesgos y cómo cubrirlos

| # | Riesgo | Mitigación |
|---|---|---|
| 1 | **Licencia.** El dataset oficial no declara licencia y es de descarga libre; hereda la de Text2CAD (CC BY-NC-SA 4.0) | Uso académico sin fines comerciales está permitido. Citar, no vender, y compartir lo derivado con la misma licencia |
| 2 | **Versión de los programas** (resuelto). La copia vieja (`ricemonster/IEEE-T-ASE`) tiene código de Gemini sin verificar | Usar `ricemonster/Text-to-CadQuery`, que enlaza el GitHub oficial, y aun así ejecutar todas las referencias |
| 3 | **Duplicados entre entrenamiento y prueba** (43,7 % en el paper) | Filtro propio de duplicados en los ítems de prueba |
| 4 | **Modo thinking de Qwen3** | `enable_thinking=False` en el entrenamiento y en los brazos A, B y C |
| 5 | **Código generado que se cuelga o hace algo raro** | Ejecutar en un subproceso con límite de tiempo, sin red, en una carpeta temporal |
| 6 | **El entrenamiento no cabe en 3 h** (la estimación puede fallar ×2–3) | Prueba corta de 5 pasos antes de fijar N; checkpoint cada 10 pasos para presentar el último si se corta |
| 7 | **Pocos datos** (N ≈ 300, debajo del umbral del estimador) | Piezas simples para que la tarea sea más estrecha; decirlo en la presentación; escalar en la A100 si hay acceso |
| 8 | **Generación lenta en CPU** | 50 ítems, límite de tokens de salida, brazos en sesiones separadas si hace falta |

---

## 6. Plan de trabajo (contenedor de la escuela)

1. **Datos (2–3 h, laptop):** descargar, verificar la ejecución de las referencias, quitar la exportación,
   filtrar a ≤ 512 tokens, armar `train.jsonl` (N ≈ 300, formato `messages`) y `test.jsonl` (50 ítems sin
   duplicados).
2. **Estimador (15 min):** cargar `train.jsonl` con la configuración de la escuela (0.6B, LoRA, 3 núcleos,
   3 h, 1 época) y anotar el conteo útil y el tiempo estimado.
3. **Piloto local (1 h):** entrenamiento, generación y evaluación con 20 ejemplos en la laptop.
4. **Contenedor (≈ 3 h):** prueba corta de 5 pasos, fijar N, entrenar ~2 h con checkpoints.
5. **Generación y evaluación (2–3 h):** los cuatro brazos sobre los 50 ítems, métricas y pruebas
   pareadas, figuras y 3 ejemplos renderizados: el mejor, el peor y el más sorprendente.

---

## Referencias
- H. Xie y F. Ju, "Text-to-CadQuery: Automating CAD Model Generation from Text with Scalable Large
  Language Models", IEEE T-ASE, 2026, arXiv:2505.06507v2. Proyecto: https://github.com/Text-to-CadQuery/Text-to-CadQuery
- Dataset oficial: https://huggingface.co/datasets/ricemonster/Text-to-CadQuery
- Modelo publicado de 0.5B: https://huggingface.co/ricemonster/Text-to-CadQuery-Qwen2.5-0.5B
- M. S. Khan et al., "Text2CAD: Generating Sequential CAD Designs from Beginner-to-Expert Level Text
  Prompts", NeurIPS 2024, arXiv:2409.17106. Datos: https://huggingface.co/datasets/SadilKhan/Text2CAD
- Versión vieja, generada con Gemini (no usar): https://huggingface.co/ricemonster/IEEE-T-ASE
- Abundant Frontier Institute, *Fine-Tuning Conversation Estimator*: https://github.com/abundantfrontier/finetuningconversations
