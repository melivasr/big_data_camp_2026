"""Chat local con Qwen en la terminal (corre en tu Mac, sin internet después de la primera descarga).

Uso:
    python chat_qwen.py                          # Qwen3-1.7B, sin modo thinking
    python chat_qwen.py --pensar                 # muestra el razonamiento <think> antes de responder
    python chat_qwen.py --modelo Qwen/Qwen3-0.6B

Comandos dentro del chat:
    /nuevo    borra la conversación y empieza de cero
    /salir    termina (también Ctrl+D o Ctrl+C)
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

parser = argparse.ArgumentParser()
parser.add_argument("--modelo", default="Qwen/Qwen3-1.7B")
parser.add_argument(
    "--pensar", action="store_true", help="Activa el modo thinking de Qwen3"
)
parser.add_argument("--max-tokens", type=int, default=1024)
parser.add_argument(
    "--sistema", default="You are a helpful assistant.", help="Instrucción de sistema"
)
args = parser.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Cargando {args.modelo} en {device}...")
tokenizer = AutoTokenizer.from_pretrained(args.modelo)
model = AutoModelForCausalLM.from_pretrained(args.modelo, dtype=torch.bfloat16).to(
    device
)
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

historial = [{"role": "system", "content": args.sistema}]
print("Listo. Escribe tu pregunta (/nuevo para reiniciar, /salir para terminar).\n")

while True:
    try:
        pregunta = input("Tú: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not pregunta:
        continue
    if pregunta == "/salir":
        break
    if pregunta == "/nuevo":
        historial = historial[:1]
        print("(conversación reiniciada)\n")
        continue

    historial.append({"role": "user", "content": pregunta})
    entrada = tokenizer.apply_chat_template(
        historial,
        add_generation_prompt=True,
        enable_thinking=args.pensar,
        return_tensors="pt",
        return_dict=True,
    ).to(device)

    print("Qwen: ", end="", flush=True)
    with torch.no_grad():
        salida = model.generate(
            **entrada,
            max_new_tokens=args.max_tokens,
            do_sample=True,  # valores recomendados por Qwen para conversar
            temperature=0.6 if args.pensar else 0.7,
            top_p=0.95 if args.pensar else 0.8,
            top_k=20,
            streamer=streamer,  # imprime la respuesta mientras se genera
        )
    respuesta = tokenizer.decode(
        salida[0, entrada["input_ids"].shape[1] :], skip_special_tokens=True
    )
    # En el historial se guarda solo la respuesta final, sin el bloque <think>.
    final = respuesta.split("</think>")[-1].strip()
    historial.append({"role": "assistant", "content": final})
    print()
