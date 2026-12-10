"""
Preprocesamiento de ricemonster/Text-to-CadQuery para SFT de Qwen (chat format).

Pasos:
  1. Limpia el código: quita la línea de export a STL y deja el sólido final en `result`.
  2. (Opcional) Valida ejecutando cada script con timeout y descarta los que fallan.
  3. Deduplica por código normalizado.
  4. Filtra por longitud en tokens: prompt <= 384, respuesta <= 768 y total <= 2048.
  5. Convierte a formato `messages` (system / user / assistant), conserva el `uid` de cada pieza
     y guarda en JSONL.
  6. (Opcional) Muestrea n_train / n_val / n_test de cada split oficial (70/15/15 = 3500/750/750).

Uso:
  python preprocessing.py --model Qwen/Qwen3-1.7B --out data --n_train 3500 --n_val 750 --n_test 750
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import re

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer

SYSTEM_PROMPT = (
    "Eres un asistente experto en CadQuery. Dada la descripción de una pieza, "
    "devuelve únicamente un script de Python que use `import cadquery as cq` "
    "y deje el sólido final en la variable `result`."
)

EXPORT_RE = re.compile(r"^\s*cq\.exporters\.export\(\s*([A-Za-z_]\w*)\s*,.*\)\s*$")
ANY_EXPORT_RE = re.compile(r"exporters\.export|\.stl['\"]")
UID_RE = re.compile(r"(\d{8})\.stl")


def extract_uid(code: str) -> str | None:
    """El uid de la pieza viene en la ruta del export: ./stlcq/0038/00380995.stl -> 00380995."""
    m = UID_RE.search(code)
    return m.group(1) if m else None


def clean_code(code: str) -> str | None:
    """Quita el export a STL (con su ruta ./stlcq/xxxx/ID.stl) y asigna el sólido a `result`."""
    lines = code.rstrip().splitlines()
    exported_var = None
    kept = []
    for line in lines:
        m = EXPORT_RE.match(line)
        if m:
            exported_var = m.group(1)
            continue
        if ANY_EXPORT_RE.search(line):
            # export con otro formato: lo quitamos igual
            continue
        kept.append(line)

    # Quita líneas vacías finales
    while kept and not kept[-1].strip():
        kept.pop()
    if not kept:
        return None

    body = "\n".join(kept)
    if re.search(r"^result\s*=", body, flags=re.MULTILINE):
        return body + "\n"
    if exported_var is None:
        # Fallback: última variable asignada a nivel superior
        assigns = re.findall(r"^([A-Za-z_]\w*)\s*=", body, flags=re.MULTILINE)
        if not assigns:
            return None
        exported_var = assigns[-1]
    if exported_var != "result":
        body += f"\n\nresult = {exported_var}"
    return body + "\n"


def normalize_for_hash(code: str) -> str:
    code = re.sub(r"#.*", "", code)
    return re.sub(r"\s+", "", code)


# ---------- Validación por ejecución (opcional, lenta: ~158k scripts) ----------
def _run(code, q):
    try:
        ns = {}
        exec(code, ns)  # noqa: S102 - validar ejecutando el script es el objetivo
        r = ns["result"]
        shape = r.val() if hasattr(r, "val") else r
        q.put(bool(shape.isValid()) and shape.Volume() > 1e-9)
    except Exception:  # noqa: BLE001 - cualquier fallo invalida el script
        q.put(False)


def executes_ok(code: str, timeout: float = 20.0) -> bool:
    q = mp.Queue()
    p = mp.Process(target=_run, args=(code, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        return False
    return (not q.empty()) and q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", default="data_sft")
    ap.add_argument(
        "--max_tokens", type=int, default=2048, help="tope de prompt + respuesta"
    )
    # Topes elegidos con la distribución del dataset completo (tokenizador de Qwen3, prompt con la
    # plantilla de chat): conservan ~92 % de cada split. La respuesta de referencia cabe con 33 %
    # de holgura en max_new_tokens = 1024 de generate.py, y el tope del prompt deja fuera menos del 1 %.
    ap.add_argument("--max_prompt_tokens", type=int, default=384)
    ap.add_argument("--max_response_tokens", type=int, default=768)
    ap.add_argument(
        "--validate",
        action="store_true",
        help="ejecuta cada script (requiere cadquery)",
    )
    ap.add_argument("--num_proc", type=int, default=8)
    ap.add_argument(
        "--n_train", type=int, default=None, help="muestras de train (None = todas)"
    )
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("ricemonster/Text-to-CadQuery")  # train / validation / test

    def prep(ex):
        code = clean_code(ex["output"])
        uid = extract_uid(ex["output"])
        return {"code": code, "uid": uid, "ok": code is not None and uid is not None}

    ds = ds.map(prep, num_proc=args.num_proc).filter(lambda ex: ex["ok"])

    # Dedup dentro de train y quitar de train lo que aparece en val/test (evita fuga)
    def h(ex):
        return {"h": hashlib.md5(normalize_for_hash(ex["code"]).encode()).hexdigest()}

    ds = ds.map(h, num_proc=args.num_proc)
    eval_hashes = set(ds["validation"]["h"]) | set(ds["test"]["h"])
    seen = set()

    def keep_train(ex):
        if ex["h"] in eval_hashes or ex["h"] in seen:
            return False
        seen.add(ex["h"])
        return True

    ds["train"] = ds["train"].filter(keep_train)  # sin num_proc: usa el set compartido

    def to_messages(ex):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["input"].strip()},
            {"role": "assistant", "content": ex["code"]},
        ]
        # En transformers 5, apply_chat_template(tokenize=True) devuelve un BatchEncoding (dict):
        # len() daría el número de claves. Se cuenta sobre el texto renderizado.
        text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
        prompt = tok.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        n_resp = len(tok(ex["code"], add_special_tokens=False)["input_ids"])
        return {
            "messages": msgs,
            "n_tok": n_tok,
            "n_prompt": n_prompt,
            "n_resp": n_resp,
        }

    ds = ds.map(to_messages, num_proc=args.num_proc)
    antes = {k: len(v) for k, v in ds.items()}
    ds = ds.filter(
        lambda ex: (
            ex["n_tok"] <= args.max_tokens
            and ex["n_prompt"] <= args.max_prompt_tokens
            and ex["n_resp"] <= args.max_response_tokens
        )
    )
    for k, v in ds.items():
        print(f"filtro de tokens {k}: {len(v)} de {antes[k]} ({len(v) / antes[k]:.1%})")

    # Muestreo por split. Con --validate se sobremuestrea un 10 % para reponer los que fallan,
    # así no hay que ejecutar los ~158k scripts.
    sizes = {"train": args.n_train, "validation": args.n_val, "test": args.n_test}
    for split, n in sizes.items():
        if n is None:
            continue
        d = ds[split].shuffle(seed=args.seed)
        extra = int(n * 1.1) + 1 if args.validate else n
        ds[split] = d.select(range(min(extra, len(d))))

    if args.validate:
        ds = ds.filter(lambda ex: executes_ok(ex["code"]), num_proc=args.num_proc)

    for split, n in sizes.items():
        if n is not None and len(ds[split]) > n:
            ds[split] = ds[split].select(range(n))

    ds = DatasetDict(
        {
            k: v.select_columns(["uid", "n_prompt", "n_resp", "messages"])
            for k, v in ds.items()
        }
    )
    os.makedirs(args.out, exist_ok=True)
    for split, d in ds.items():
        d.to_json(f"{args.out}/{split}.jsonl", force_ascii=False)
        print(split, len(d))


if __name__ == "__main__":
    main()
