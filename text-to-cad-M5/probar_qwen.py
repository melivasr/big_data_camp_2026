"""Prueba rápida: darle un prompt a Qwen (sin ajuste fino) y ver qué genera.

Uso:
    # con un ejemplo del dataset (fila 11 de data/test.jsonl, por ejemplo)
    python probar_qwen.py --fila 11 --split test

    # con tu propio prompt y, si quieres, la respuesta esperada
    python probar_qwen.py --prompt "Create a cylinder ..." --esperado esperado.py

    # otro modelo
    python probar_qwen.py --fila 11 --modelo Qwen/Qwen3-0.6B
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = (
    "You write CadQuery (Python) code. Given a description of a CAD part, "
    "return only the Python code that builds it. Start with `import cadquery as cq` "
    "and store the final solid in a variable named `result`."
)

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default="Qwen/Qwen3-1.7B")
parser.add_argument("--prompt", help="Texto de la pieza (o ruta a un .txt)")
parser.add_argument("--esperado", help="Código esperado (o ruta a un .py)")
parser.add_argument(
    "--fila",
    type=int,
    help="Tomar prompt y esperado de esta fila de data/<split>.jsonl",
)
parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
parser.add_argument("--max-tokens", type=int, default=1024)
args = parser.parse_args()


def texto(valor: str | None) -> str | None:
    """Acepta el texto directo o la ruta a un archivo que lo contiene."""
    if valor and Path(valor).is_file():
        return Path(valor).read_text(encoding="utf-8")
    return valor


if args.fila is not None:
    ruta = Path(__file__).parent / "data" / f"{args.split}.jsonl"
    with open(ruta, encoding="utf-8") as f:
        for i, linea in enumerate(f):
            if i == args.fila:
                ejemplo = json.loads(linea)
                break
    prompt, esperado = ejemplo["prompt"], ejemplo["completion"]
else:
    prompt, esperado = texto(args.prompt), texto(args.esperado)
    if not prompt:
        parser.error("da --prompt o --fila")

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(
    f"Cargando {args.modelo} en {device} (la primera vez lo descarga de Hugging Face)..."
)
tokenizer = AutoTokenizer.from_pretrained(args.modelo)
model = AutoModelForCausalLM.from_pretrained(args.modelo, dtype=torch.bfloat16).to(
    device
)

messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
entrada = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,  # sin <think>, como en el estudio de viabilidad
    return_tensors="pt",
    return_dict=True,
).to(device)

t0 = time.time()
with torch.no_grad():
    salida = model.generate(**entrada, max_new_tokens=args.max_tokens, do_sample=False)
nuevos = salida[0, entrada["input_ids"].shape[1] :]
respuesta = tokenizer.decode(nuevos, skip_special_tokens=True)

print("\n" + "=" * 25 + " PROMPT " + "=" * 25)
print(prompt)
print("\n" + "=" * 25 + " QWEN " + "=" * 27)
print(respuesta)
if esperado:
    print("\n" + "=" * 25 + " ESPERADO " + "=" * 23)
    print(esperado)
print(f"\n({len(nuevos)} tokens en {time.time() - t0:.1f} s)")

if esperado:
    from evaluar_cad import evaluar, mostrar

    print("\n" + "=" * 25 + " MÉTRICAS " + "=" * 23)
    mostrar(evaluar(respuesta, esperado))
