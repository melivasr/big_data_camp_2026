# Prueba aislada: «haz un fractal», Qwen3-1.7B + LoRA contra Claude Opus

Prueba cualitativa, fuera del test. Al modelo ajustado de la réplica (`m5-it2-n400`, IoU 0.319 en test) se le
pide una alfombra de Sierpinski de nivel 2. A Claude Opus se le pide lo mismo, con el **mismo system prompt**
y el **mismo pedido**, en un solo intento y sin herramientas.

![Qwen contra Opus](fractal_opus_vs_qwen.png)

## Prompts

System (el mismo del entrenamiento en `text-to-cad`):

> Eres un asistente experto en CadQuery. Dada la descripción de una pieza, devuelve únicamente un script de
> Python que use `import cadquery as cq` y deje el sólido final en la variable `result`.

1. **Conceptual:** «Create a fractal part based on the Sierpinski carpet. Start with a square plate with a side
   length of 0.75 units and a thickness of 0.05 units. Divide the square into a 3 by 3 grid and cut out the
   central square… so the plate has one large square hole and eight smaller square holes arranged around it.»
2. **Estilo dataset**, con las medidas y los centros de cada agujero: «Create a square plate with a side length
   of 0.75 units and a thickness of 0.05 units, centered at the origin. Cut a central square hole with a side
   length of 0.25 units… eight smaller square holes with a side length of 0.0833 units… centered at (-0.25,
   -0.25), (0, -0.25)… The final shape is a Sierpinski carpet fractal of level two.»

## Resultado

| | Qwen3-1.7B + LoRA (M5) | Claude Opus |
|---|---|---|
| ¿Ejecuta? | No, en ninguno de los dos | Sí, en los dos |
| Largo de la salida | Más de 1024 tokens, cortada a mitad de una línea | ~200 tokens |
| Qué hizo | Repitió la misma placa (`part_1`, `part_2`…) y **sumó** cuadros en vez de cortarlos | `box` + `rect().cutThruAll()` + `pushPoints` con los 8 centros |
| IoU con el esperado (centrado) | 0.023 / 0.017 | **1.000 / 1.000** |

El IoU de Opus sin centrar da 0.333 porque `box()` centra la placa en z y la pieza esperada va de z = 0 a 0.05.
La forma es idéntica.

**Por qué falla nuestro modelo:** en las 158 276 respuestas de entrenamiento del dataset hay **0 %** con
`pushPoints`, `cutThruAll`, `box` o bucles `for`. Todas las piezas se escriben como `part_N` con `lineTo`
punto por punto. El modelo no conoce otra forma de repetir y, con 9 agujeros, la respuesta no cabe en 1024
tokens: se encicla.

## Archivos

| Archivo | Qué es |
|---|---|
| `fractal.py` | Le pide la pieza al modelo fusionado (`MODELO=…/fusionado`) con el prompt 2 y la renderiza con `render.py` |
| `qwen_prompt{1,2}_salida.txt` | Salida textual de nuestro modelo, cortada y sin ejecutar |
| `qwen_prompt{1,2}_rescatado.py` | Las partes completas de esa salida unidas en `result`. **La última línea la agregamos nosotros** solo para poder renderizar |
| `opus_prompt{1,2}.py` | Respuesta de Claude Opus, sin cambios |
| `esperado.py` | El fractal escrito a mano |
| `comparar3.py` | Arma `fractal_opus_vs_qwen.png` y calcula los IoU |

Las salidas de Opus sirven solo para esta comparación cualitativa. No se usan para entrenar, porque los términos
de uso de Anthropic restringen usarlas para desarrollar modelos que compitan con los suyos.
