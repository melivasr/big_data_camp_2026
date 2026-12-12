"""Demo en vivo: escribes la descripción de una pieza y el modelo genera el código CadQuery y la pieza 3D.

Usa el modelo M5-3500 (Qwen3-1.7B + LoRA, fusionado) con los mismos ajustes que la evaluación:
prompt de sistema del entrenamiento, sin modo thinking, decodificación greedy, 1024 tokens como máximo.

Uso:
    python demo_vivo.py                       # modo interactivo: escribes descripciones una tras otra
    python demo_vivo.py --pieza 00905684      # una pieza del test: muestra también la referencia y la IoU
    python demo_vivo.py --texto "A cylinder with a diameter of 0.5 and a height of 0.2."
    python demo_vivo.py --base                # el modelo original, sin ajuste, para comparar

Todo pasa en la terminal: el código sale token a token y la pieza se dibuja con caracteres (con la
referencia al lado si es una pieza del test). Cada pieza se guarda en demo_salidas/<hora>/ (código .py y
malla .stl); --abrir la muestra además en Vista Rápida, donde se puede girar con el ratón.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "text-to-cad" / "src"))
from cad_exec import extract_code, run

MODELO_LORA = Path(
    "/Users/dynav/BigData_CENAT/replica_a100/modelos/m5-it2-n3500/fusionado"
)
MODELO_BASE = "Qwen/Qwen3-1.7B"
TEST = AQUI / "dataset" / "test.jsonl"
SYSTEM = (
    "Eres un asistente experto en CadQuery. Dada la descripción de una pieza, "
    "devuelve únicamente un script de Python que use `import cadquery as cq` "
    "y deje el sólido final en la variable `result`."
)


def cargar(nombre):
    print(f"Cargando {nombre} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(nombre)
    model = (
        AutoModelForCausalLM.from_pretrained(nombre, dtype=torch.bfloat16)
        .to("mps")
        .eval()
    )
    return tok, model


def generar(tok, model, descripcion: str, max_tokens: int) -> str:
    texto = tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": descripcion},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tok(texto, return_tensors="pt").to("mps")
    t0 = time.time()
    with torch.no_grad():
        gen = model.generate(
            **enc,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            streamer=TextStreamer(tok, skip_prompt=True, skip_special_tokens=True),
        )
    n = gen.shape[1] - enc["input_ids"].shape[1]
    print(f"\n[{n} tokens en {time.time() - t0:.1f} s]")
    return tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True)


def referencia(uid: str) -> tuple[str, str]:
    for linea in TEST.open(encoding="utf-8"):
        fila = json.loads(linea)
        if fila["uid"] == uid:
            msgs = {m["role"]: m["content"] for m in fila["messages"]}
            return msgs["user"], extract_code(msgs["assistant"])
    sys.exit(f"La pieza {uid} no está en {TEST}")


RAMPA = " .:-=+*#%@"
COLOR = {"lora": 33, "base": 208, "ref": 250}  # ANSI 256: azul, naranja, gris


def dibujar(stls: list[tuple[str, Path, str]], ancho: int = 46, alto: int = 22) -> None:
    """Dibuja mallas STL en la terminal, en vista isométrica, una al lado de la otra y a la misma escala."""
    import trimesh

    ojo = np.array([1.0, -1.3, 1.0]) / np.linalg.norm(
        [1.0, -1.3, 1.0]
    )  # CadQuery: Z hacia arriba
    der = np.cross([0.0, 0.0, 1.0], ojo)
    der /= np.linalg.norm(der)
    arriba = np.cross(ojo, der)
    luz = ojo + 0.6 * arriba + 0.3 * der
    luz /= np.linalg.norm(luz)
    nubes = []
    for _, stl, _ in stls:
        m = trimesh.load_mesh(stl)
        pts, caras = trimesh.sample.sample_surface_even(m, 80_000, seed=0)
        if len(pts) < 1000:
            pts, caras = trimesh.sample.sample_surface(m, 80_000, seed=0)
        pts = pts - m.bounds.mean(axis=0)
        frente = (
            m.face_normals[caras] @ ojo > -0.05
        )  # sin las caras de atrás: menos ruido
        pts, n = pts[frente], m.face_normals[caras][frente]
        nubes.append((pts @ der, pts @ arriba, pts @ ojo, n @ luz))
    esc = max(max(np.ptp(x), 2 * np.ptp(y)) for x, y, _, _ in nubes) or 1.0
    paneles = []
    for x, y, z, luzp in nubes:
        c = np.clip(((x / esc) + 0.5) * (ancho - 1), 0, ancho - 1).astype(int)
        f = np.clip(((-y / esc) * 2 + 0.5) * (alto - 1), 0, alto - 1).astype(int)
        prof = np.full((alto, ancho), -np.inf)
        brillo = np.zeros((alto, ancho))
        for i in np.argsort(z):  # los más cercanos al final pisan a los de atrás
            prof[f[i], c[i]] = z[i]
            brillo[f[i], c[i]] = luzp[i]
        b = np.clip(0.25 + 0.75 * brillo, 0, 1)
        idx = np.where(
            np.isfinite(prof), 1 + (b * (len(RAMPA) - 2)).round().astype(int), 0
        )
        paneles.append(["".join(RAMPA[k] for k in fila) for fila in idx])
    print("  " + "  ".join(f"{t:^{ancho}}" for t, _, _ in stls))
    for k in range(alto):
        print(
            "  "
            + "  ".join(
                f"\033[38;5;{COLOR[tipo]}m{p[k]}\033[0m"
                for p, (_, _, tipo) in zip(paneles, stls)
            )
        )


def probar(
    tok, model, descripcion: str, ref_code: str | None, args, carpeta: Path
) -> None:
    salida = generar(tok, model, descripcion, args.max_tokens)
    code = extract_code(salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / "prediccion.py").write_text(code, encoding="utf-8")
    stl = carpeta / "prediccion.stl"
    r = run(code, ref_code=ref_code, stl=stl, timeout=60)
    if not r["ok"]:
        print(f"\n✗ El código no genera un sólido: {r['error']}")
        return
    print(f"\n✓ Sólido válido, volumen {r['volume']:.4f}", end="")
    tipo = "base" if args.base else "lora"
    vistas = [("Generada por el modelo", stl, tipo)]
    if ref_code:
        ref_stl = carpeta / "referencia.stl"
        run(ref_code, stl=ref_stl, timeout=60)
        vistas.insert(0, ("Referencia", ref_stl, "ref"))
        print(f"  ·  IoU con la referencia = {r['iou']:.2f}", end="")
    print(f"\n  Guardado en {carpeta}\n")
    dibujar(vistas)
    if args.abrir:
        abrir = [v[1] for v in vistas]
        subprocess.run(
            ["qlmanage", "-p", *map(str, abrir)], capture_output=True, check=False
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--texto", help="descripción de la pieza, en inglés como el dataset"
    )
    ap.add_argument(
        "--pieza",
        help="uid de una pieza de dataset/test.jsonl (usa su descripción y referencia)",
    )
    ap.add_argument(
        "--base", action="store_true", help="usar el modelo original sin ajuste"
    )
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument(
        "--abrir", action="store_true", help="abrir también la pieza en Vista Rápida"
    )
    args = ap.parse_args()

    tok, model = cargar(MODELO_BASE if args.base else str(MODELO_LORA))
    raiz = AQUI / "demo_salidas"
    nombre = lambda: time.strftime("%H%M%S") + ("_base" if args.base else "_lora")

    if args.pieza:
        desc, ref = referencia(args.pieza)
        print(f"\nDescripción de #{args.pieza}:\n{desc}\n\nCódigo generado:")
        probar(tok, model, desc, ref, args, raiz / f"{args.pieza}_{nombre()}")
        return
    if args.texto:
        probar(tok, model, args.texto, None, args, raiz / nombre())
        return
    print(
        "\nEscribe la descripción de una pieza (en inglés). Línea vacía o Ctrl+D para salir."
    )
    while True:
        try:
            desc = input("\nPieza> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not desc:
            break
        probar(tok, model, desc, None, args, raiz / nombre())


if __name__ == "__main__":
    main()
