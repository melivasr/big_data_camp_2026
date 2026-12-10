"""Línea base antes del fine-tuning: compara varias formas de pedirle CadQuery a Qwen sin ajustar.

Brazos (todos con los mismos ítems de test, decodificación greedy y sin modo thinking):
    A_cero      instrucción mínima, sin ejemplos
    A_reglas    instrucción con las reglas de la API de CadQuery que Qwen suele romper
    B_ejemplos  reglas + 2 ejemplos del split de entrenamiento (few-shot)
    B_reintento B_ejemplos, y si el código falla se le devuelve el error a Qwen (hasta 2 veces)
    C_ajustado  modelo con fine-tuning: solo la descripción, sin sistema ni ejemplos (como se entrenó).
                Se usa con --modelo <carpeta del modelo fusionado> --nombre Qwen3-1.7B

Uso:
    python experimento_base.py --n 20
    python experimento_base.py --n 50 --brazos A_cero B_ejemplos --modelo Qwen/Qwen3-0.6B

Guarda cada respuesta y sus métricas en resultados/<modelo>_<brazo>.jsonl y un resumen en
resultados/resumen.csv.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluar_cad import evaluar, limpiar_codigo

RAIZ = Path(__file__).parent
DATA = RAIZ / "data"

SISTEMA_CERO = (
    "You write CadQuery (Python) code. Given a description of a CAD part, "
    "return only the Python code that builds it. Start with `import cadquery as cq` "
    "and store the final solid in a variable named `result`."
)

SISTEMA_REGLAS = (
    SISTEMA_CERO
    + """

Rules (CadQuery API):
- Build 2D profiles on cq.Workplane("XY") with .moveTo(x, y), .lineTo(x, y), .close(), .circle(r), .rect(w, h).
- Turn a profile into a solid with .extrude(distance) BEFORE any boolean operation.
- Combine solids with a.union(b) or a.cut(b). Do not use +, -, * on workplanes.
- Rotate with .rotate((0, 0, 0), (ax, ay, az), degrees) and move with .translate((x, y, z)).
- There is no .scale(), cq.Euler or cq.Angle. Write the final (already scaled) dimensions directly.
- Use only the numbers given in the description. Return plain code, no explanations."""
)

FILAS_EJEMPLO = (0, 2)  # filas de train usadas como ejemplos en los brazos B
BRAZOS = ("A_cero", "A_reglas", "B_ejemplos", "B_reintento", "C_ajustado")
METRICAS = (
    "valido",
    "dims_ok",
    "vol_ok",
    "centro_ok",
    "estricto",
    "iou",
    "iou_rotaciones",
)


def leer(split: str) -> list[dict]:
    with open(DATA / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f]


def mensajes(brazo: str, prompt: str, ejemplos: list[dict]) -> list[dict]:
    if brazo == "C_ajustado":  # mismo formato que el entrenamiento de mlx_lm
        return [{"role": "user", "content": prompt}]
    sistema = SISTEMA_CERO if brazo == "A_cero" else SISTEMA_REGLAS
    msgs = [{"role": "system", "content": sistema}]
    if brazo.startswith("B"):
        for ej in ejemplos:
            msgs += [
                {"role": "user", "content": ej["prompt"]},
                {"role": "assistant", "content": ej["completion"]},
            ]
    return msgs + [{"role": "user", "content": prompt}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--n", type=int, default=20, help="Número de ítems de test")
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument(
        "--sin-duplicados",
        action="store_true",
        help="Elegir solo piezas sin gemelo en train (data/test_sin_duplicados.txt)",
    )
    parser.add_argument("--brazos", nargs="+", default=list(BRAZOS[:4]), choices=BRAZOS)
    parser.add_argument(
        "--nombre",
        help="Nombre para los archivos de resultados (por defecto, el del modelo)",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reintentos", type=int, default=2)
    args = parser.parse_args()

    test = leer("test")
    ejemplos = [leer("train")[i] for i in FILAS_EJEMPLO]
    candidatas = range(len(test))
    if args.sin_duplicados:
        candidatas = [
            int(x) for x in (DATA / "test_sin_duplicados.txt").read_text().split()
        ]
    filas = sorted(random.Random(args.semilla).sample(candidatas, args.n))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(
        f"Cargando {args.modelo} en {device} | {args.n} ítems de test | brazos: {args.brazos}"
    )
    tok = AutoTokenizer.from_pretrained(args.modelo)
    model = AutoModelForCausalLM.from_pretrained(args.modelo, dtype=torch.bfloat16).to(
        device
    )

    def generar(msgs: list[dict]) -> str:
        entrada = tok.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **entrada, max_new_tokens=args.max_tokens, do_sample=False
            )
        return tok.decode(
            out[0, entrada["input_ids"].shape[1] :], skip_special_tokens=True
        )

    salida = RAIZ / "resultados"
    salida.mkdir(exist_ok=True)
    nombre_modelo = args.nombre or args.modelo.rstrip("/").split("/")[-1]
    resumen = []

    for brazo in args.brazos:
        t0, registros = time.time(), []
        ruta = salida / f"{nombre_modelo}_{brazo}.jsonl"
        parcial = ruta.with_suffix(
            ".parcial.jsonl"
        )  # si se corta con Ctrl+C, el anterior queda intacto
        with open(parcial, "w", encoding="utf-8") as f:
            for k, fila in enumerate(filas, 1):
                item = test[fila]
                msgs = mensajes(brazo, item["prompt"], ejemplos)
                respuesta = generar(msgs)
                m = evaluar(respuesta, item["completion"])
                intentos = 1
                if brazo == "B_reintento":
                    while (
                        not m["valido"]
                        and "error_gt" not in m
                        and intentos <= args.reintentos
                    ):
                        msgs += [
                            {"role": "assistant", "content": respuesta},
                            {
                                "role": "user",
                                "content": (
                                    f"That code fails with: {m.get('error', 'unknown error')}\n"
                                    "Fix it and return the full corrected code only."
                                ),
                            },
                        ]
                        respuesta = generar(msgs)
                        m = evaluar(respuesta, item["completion"])
                        intentos += 1
                if "error_gt" in m:
                    print(f"  fila {fila}: el ground truth no ejecuta, se omite")
                    continue
                registros.append(m)
                f.write(
                    json.dumps(
                        {
                            "fila_test": fila,
                            "intentos": intentos,
                            "codigo": limpiar_codigo(respuesta),
                            **{k_: v for k_, v in m.items() if k_ != "detalle"},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                print(
                    f"  [{brazo}] {k:3d}/{len(filas)} fila {fila:5d}  válido={'sí' if m['valido'] else 'no'}"
                    f"  IoU={m['iou']:.2f}  forma={m['iou_rotaciones']:.2f}"
                    + (f"  ({m['error'][:70]})" if m.get("error") else ""),
                    flush=True,
                )

        parcial.replace(ruta)
        n = len(registros)
        fila_res = {"modelo": nombre_modelo, "brazo": brazo, "n": n}
        for met in METRICAS:
            fila_res[met] = (
                round(sum(float(r[met]) for r in registros) / n, 3) if n else 0.0
            )
        fila_res["minutos"] = round((time.time() - t0) / 60, 1)
        resumen.append(fila_res)
        print(
            f"== {brazo}: "
            + "  ".join(f"{k_}={v}" for k_, v in fila_res.items() if k_ in METRICAS),
            flush=True,
        )

    ruta_csv = salida / "resumen.csv"
    nuevo = not ruta_csv.exists()
    with open(ruta_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resumen[0]))
        if nuevo:
            w.writeheader()
        w.writerows(resumen)

    print("\nRESUMEN (proporción de ítems; IoU = promedio)")
    print(f"{'brazo':12s} {'n':>3s} " + " ".join(f"{m_:>14s}" for m_ in METRICAS))
    for r in resumen:
        print(
            f"{r['brazo']:12s} {r['n']:3d} "
            + " ".join(f"{r[m_]:14.3f}" for m_ in METRICAS)
        )


if __name__ == "__main__":
    main()
