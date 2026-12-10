"""
Preprocesamiento de ricemonster/Text-to-CadQuery para SFT de Qwen (chat format).

Pasos:
  1. Limpia el código: quita la línea de export a STL y deja el sólido final en `result`.
  2. (Opcional) Valida ejecutando cada script con timeout y descarta los que fallan.
  3. Deduplica por código normalizado.
  4. Filtra por longitud en tokens.
  5. Convierte a formato `messages` (system / user / assistant) y guarda en JSONL.

Uso:
  python preprocess_text2cadquery.py --model Qwen/Qwen2.5-Coder-7B-Instruct --out data_sft --validate
"""
import argparse
import hashlib
import multiprocessing as mp
import re

from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

SYSTEM_PROMPT = (
    "Eres un asistente experto en CadQuery. Dada la descripción de una pieza, "
    "devuelve únicamente un script de Python que use `import cadquery as cq` "
    "y deje el sólido final en la variable `result`."
)

EXPORT_RE = re.compile(r"^\s*cq\.exporters\.export\(\s*([A-Za-z_]\w*)\s*,.*\)\s*$")
ANY_EXPORT_RE = re.compile(r"exporters\.export|\.stl['\"]")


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
    if re.search(r"^result\s*=", body, flags=re.M):
        return body + "\n"
    if exported_var is None:
        # Fallback: última variable asignada a nivel superior
        assigns = re.findall(r"^([A-Za-z_]\w*)\s*=", body, flags=re.M)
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
        exec(code, ns)
        r = ns["result"]
        shape = r.val() if hasattr(r, "val") else r
        q.put(bool(shape.isValid()) and shape.Volume() > 1e-9)
    except Exception:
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
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--out", default="data_sft")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--validate", action="store_true", help="ejecuta cada script (requiere cadquery)")
    ap.add_argument("--num_proc", type=int, default=8)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("ricemonster/Text-to-CadQuery")  # train / validation / test

    def prep(ex):
        code = clean_code(ex["output"])
        return {"code": code, "ok": code is not None}

    ds = ds.map(prep, num_proc=args.num_proc).filter(lambda ex: ex["ok"])

    if args.validate:
        ds = ds.filter(lambda ex: executes_ok(ex["code"]), num_proc=args.num_proc)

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
        n_tok = len(tok.apply_chat_template(msgs, tokenize=True))
        return {"messages": msgs, "n_tok": n_tok}

    ds = ds.map(to_messages, num_proc=args.num_proc)
    ds = ds.filter(lambda ex: ex["n_tok"] <= args.max_tokens)

    ds = DatasetDict({k: v.select_columns(["messages"]) for k, v in ds.items()})
    for split, d in ds.items():
        d.to_json(f"{args.out}/{split}.jsonl", force_ascii=False)
        print(split, len(d))


if __name__ == "__main__":
    main()