"""
Ejecución aislada de código CadQuery.

Cada programa corre en un subproceso nuevo de Python con límite de tiempo: es código generado por un
modelo y puede colgarse, gastar memoria o romper el intérprete. El subproceso:

  1. ejecuta el código y toma el sólido de la variable `result`;
  2. (opcional) exporta el sólido a STL;
  3. (opcional) ejecuta un código de referencia y calcula la IoU volumétrica exacta
     vol(A ∩ B) / vol(A ∪ B) con los booleanos de OpenCascade.

Uso como librería:
    from cad_exec import run, extract_code
    r = run(code, ref_code=ref, stl="pieza.stl")   # {"ok", "error", "volume", "iou"}

Uso como subproceso (interno): python cad_exec.py  < {"code": ..., "ref_code": ..., "stl": ...}
"""

import json
import re
import subprocess
import sys
from pathlib import Path

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL)


def extract_code(text: str) -> str:
    """Quita el bloque <think> y, si el modelo envolvió el código en ```, toma el primer bloque.

    Si la salida se cortó por max_new_tokens, el bloque queda sin cerrar: se toma desde la apertura.
    """
    text = THINK_RE.sub("", text)
    m = FENCE_RE.search(text) or OPEN_FENCE_RE.search(text)
    return (m.group(1) if m else text).strip() + "\n"


def run(
    code: str,
    ref_code: str | None = None,
    stl: str | Path | None = None,
    timeout: float = 30.0,
) -> dict:
    """Ejecuta `code` en un subproceso. Nunca lanza excepción: los fallos van en `error`."""
    payload = json.dumps(
        {"code": code, "ref_code": ref_code, "stl": str(stl) if stl else None}
    )
    try:
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            check=False,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout", "volume": None, "iou": 0.0}
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        err = (p.stderr.strip().splitlines() or ["sin salida"])[-1][:300]
        return {"ok": False, "error": f"crash: {err}", "volume": None, "iou": 0.0}
    return json.loads(lines[-1])


def run_many(jobs: list[dict], n_jobs: int = 8, timeout: float = 30.0) -> list[dict]:
    """Ejecuta muchos trabajos {code, ref_code, stl} en paralelo, conservando el orden.

    Hilos que lanzan subprocesos: el GIL no estorba porque el trabajo pesado (OpenCascade) ocurre
    en procesos separados, así que se aprovechan los n_jobs núcleos.
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(lambda j: run(timeout=timeout, **j), jobs))


# ------------------------------------------------------------------ lado del subproceso
def _solid(code: str):
    import cadquery as cq

    ns = {"__name__": "__cad__"}
    exec(code, ns)  # noqa: S102 - ejecutar el programa es el objetivo; va aislado en un subproceso
    if "result" not in ns:
        raise ValueError("el código no define `result`")
    r = ns["result"]
    if isinstance(r, cq.Workplane):
        r = r.findSolid()  # junta todos los sólidos de la pila
    if r is not None and not r.isValid():
        # Repara tolerancias, caras mal orientadas y aristas sueltas (ShapeFix de OCC) antes de
        # descartarlo: muchas piezas generadas tienen la forma correcta pero fallan esta revisión.
        r = r.fix()
    if r is None or not r.isValid():
        raise ValueError("sólido inválido")
    if r.Volume() <= 1e-9:
        raise ValueError("volumen nulo")
    return r


def _iou(a, b) -> float:
    va, vb = a.Volume(), b.Volume()
    try:
        inter = a.intersect(b).Volume()
    except Exception:  # noqa: BLE001 - OCC lanza tipos variados; se reintenta con fix()
        inter = a.fix().intersect(b.fix()).Volume()
    union = va + vb - inter
    return max(0.0, min(1.0, inter / union)) if union > 0 else 0.0


def _main() -> None:
    import cadquery as cq

    job = json.loads(sys.stdin.read())
    out = {"ok": False, "error": None, "volume": None, "iou": 0.0}
    try:
        shape = _solid(job["code"])
        out["ok"], out["volume"] = True, shape.Volume()
        if job.get("stl"):
            Path(job["stl"]).parent.mkdir(parents=True, exist_ok=True)
            cq.exporters.export(cq.Workplane().add(shape), job["stl"])
        if job.get("ref_code"):
            try:
                out["iou"] = _iou(shape, _solid(job["ref_code"]))
            except Exception as e:  # noqa: BLE001 - corre, pero la IoU no se pudo calcular
                out["iou"], out["error"] = None, f"iou: {type(e).__name__}: {e}"[:300]
    except Exception as e:  # noqa: BLE001 - cualquier fallo del programa generado se reporta
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    print(json.dumps(out))


if __name__ == "__main__":
    _main()
