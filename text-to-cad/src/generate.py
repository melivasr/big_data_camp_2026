"""
Pasos 3 y 5: generar código CadQuery para un split, con el modelo original o con el adaptador LoRA.

  python generate.py --split test --tag base
  python generate.py --split test --tag lora --adapter ../outputs/lora
  python generate.py --split val  --tag lora --adapter ../outputs/lora

Salida: outputs/gen/<split>_<tag>.jsonl con {uid, output, n_tokens, corte_por_bucle}. Mismo system
prompt que el entrenamiento, sin modo thinking y con decodificación greedy, para que la comparación sea
justa. Contra los bucles de repetición (p. ej. `.moveTo(...)` / `.circle(...)` repetidos hasta agotar
max_new_tokens) se usa una penalización por repetición suave y se corta la respuesta que entra en bucle.
"""

import argparse
import os

# transformers 5 descarga kernels del Hub al entrenar; sin token falla con 429. Se usan los de PyTorch.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

from common import DATA, OUTPUTS, load_split, prompt_messages, write_jsonl


def en_bucle(texto: str, reps: int = 4, max_periodo: int = 6) -> bool:
    """True si las últimas líneas completas son un mismo bloque de k líneas repetido `reps` veces.

    Para k = 1 se exigen 6 repeticiones: una línea idéntica seguida varias veces es rara pero posible.
    """
    lineas = [ln.strip() for ln in texto.splitlines() if ln.strip()][
        :-1
    ]  # la última puede ir a medias
    for k in range(1, max_periodo + 1):
        n = (6 if k == 1 else reps) * k
        if len(lineas) < n:
            break
        cola = lineas[-n:]
        if all(cola[i] == cola[i % k] for i in range(n)):
            return True
    return False


class CorteBucle(StoppingCriteria):
    """Detiene cada secuencia del lote que entra en bucle; las demás siguen generando."""

    def __init__(self, tok, prompt_len: int, cada: int = 16, ventana: int = 256):
        self.tok, self.prompt_len, self.cada, self.ventana = (
            tok,
            prompt_len,
            cada,
            ventana,
        )
        self.cortadas: set[int] = set()

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(
            input_ids.shape[0], dtype=torch.bool, device=input_ids.device
        )
        n = input_ids.shape[1] - self.prompt_len
        if n < 64 or n % self.cada:
            return done
        desde = max(self.prompt_len, input_ids.shape[1] - self.ventana)
        textos = self.tok.batch_decode(input_ids[:, desde:], skip_special_tokens=True)
        for i, t in enumerate(textos):
            if i not in self.cortadas and en_bucle(t):
                self.cortadas.add(i)
                done[i] = True
        return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None, help="carpeta del adaptador LoRA")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--tag", required=True, help="base | lora")
    ap.add_argument("--data_dir", default=str(DATA))
    # 16 y no 32: con 32 y respuestas largas la iteración 4 llegó a 36,8 de 40 GB al generar
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--repetition_penalty", type=float, default=1.05)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = load_split(args.split, args.data_dir)[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()  # más rápido al generar
    model.eval()

    prompts = [
        tok.apply_chat_template(
            prompt_messages(r),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for r in rows
    ]
    # Ordenar por largo reduce el relleno dentro de cada lote
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outputs: dict[int, dict] = {}
    t0 = time.time()
    for b in range(0, len(order), args.batch_size):
        idx = order[b : b + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(
            "cuda"
        )
        corte = CorteBucle(tok, enc["input_ids"].shape[1])
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                repetition_penalty=args.repetition_penalty,
                stopping_criteria=[corte],
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1] :]
        for j, (i, seq) in enumerate(zip(idx, new)):
            n = int((seq != tok.pad_token_id).sum())
            outputs[i] = {
                "uid": rows[i]["uid"],
                "output": tok.decode(seq, skip_special_tokens=True),
                "n_tokens": n,
                "corte_por_bucle": j in corte.cortadas,
            }
        print(
            f"{min(b + args.batch_size, len(order))}/{len(order)}  {time.time() - t0:.0f} s",
            flush=True,
        )

    out = OUTPUTS / "gen" / f"{args.split}_{args.tag}.jsonl"
    write_jsonl([outputs[i] for i in range(len(rows))], out)
    n_bucle = sum(o["corte_por_bucle"] for o in outputs.values())
    print(
        f"{len(rows)} salidas en {time.time() - t0:.0f} s ({n_bucle} cortadas por bucle) -> {out}"
    )


if __name__ == "__main__":
    main()
