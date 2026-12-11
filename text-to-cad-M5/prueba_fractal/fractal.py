"""Prueba aislada: pedirle un fractal al Qwen3-1.7B ajustado (réplica M5) y renderizar la pieza."""

import os
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

AQUI = Path(__file__).parent
# Modelo fusionado de la réplica (run_m5.sh lo guarda en modelos/<corrida>/fusionado)
MODELO = os.environ.get("MODELO", "modelos/m5-it2-n400/fusionado")
SISTEMA = (
    "Eres un asistente experto en CadQuery. Dada la descripción de una pieza, "
    "devuelve únicamente un script de Python que use `import cadquery as cq` "
    "y deje el sólido final en la variable `result`."
)
PEDIDO = (
    "Create a square plate with a side length of 0.75 units and a thickness of 0.05 units, "
    "centered at the origin. Cut a central square hole with a side length of 0.25 units through "
    "the plate. Then cut eight smaller square holes with a side length of 0.0833 units through the "
    "plate, centered at (-0.25, -0.25), (0, -0.25), (0.25, -0.25), (-0.25, 0), (0.25, 0), "
    "(-0.25, 0.25), (0, 0.25) and (0.25, 0.25). The final shape is a Sierpinski carpet fractal "
    "of level two."
)

tok = AutoTokenizer.from_pretrained(MODELO)
model = (
    AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.bfloat16).to("mps").eval()
)
msgs = [{"role": "system", "content": SISTEMA}, {"role": "user", "content": PEDIDO}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
enc = tok(prompt, return_tensors="pt").to("mps")
with torch.no_grad():
    out = model.generate(
        **enc,
        max_new_tokens=1024,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
    )
codigo = tok.decode(
    out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
).strip()
if codigo.startswith("```"):
    codigo = codigo.split("\n", 1)[1].rsplit("```", 1)[0]
(AQUI / "pieza_generada.py").write_text(codigo + "\n", encoding="utf-8")
print("=== Código generado ===\n" + codigo)

# Ejecutar aislado y exportar la malla
r = subprocess.run(
    [
        sys.executable,
        str(AQUI / "render.py"),
        str(AQUI / "pieza_generada.py"),
        str(AQUI / "fractal.png"),
    ],
    capture_output=True,
    text=True,
    timeout=120,
    check=False,
)
print(r.stdout[-2000:], r.stderr[-2000:])
