"""Métricas geométricas: compara la pieza que construye el código del modelo con la del ground truth.

Ejecuta ambos programas CadQuery (en un subproceso con límite de tiempo, porque el código
generado puede fallar o colgarse) y compara los sólidos resultantes.

Métricas (un programa inválido cuenta como 0 en todas):
    valido       el código ejecuta y deja un sólido con volumen > 0 en `result`
    dims_ok      las tres medidas de la caja envolvente (x, y, z) dentro de ±5 %
    vol_ok       volumen dentro de ±10 %
    centro_ok    centro de la caja a menos del 5 % de la diagonal de la pieza real
    estricto     dims_ok y vol_ok y centro_ok a la vez
    iou          volumen(A ∩ B) / volumen(A ∪ B), en la posición en que quedaron (0 a 1)
    iou_centrado igual, pero moviendo la pieza generada al centro de la real
    iou_rotaciones el mejor iou_centrado entre las 24 rotaciones de 90°: mide solo la forma,
                 sin castigar la orientación (que el texto casi nunca dice)

Uso:
    python evaluar_cad.py --pred salida_qwen.py --gt esperado.py
    # o desde Python:  from evaluar_cad import evaluar;  evaluar(codigo_pred, codigo_gt)
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT_S = 30
EXPORT_RE = re.compile(r"^\s*cq\.exporters\.export\(.*\)\s*$", re.MULTILINE)
FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

TOL_DIMS, TOL_VOL, TOL_CENTRO = 0.05, 0.10, 0.05

METRICAS_CERO = {
    "valido": False,
    "dims_ok": False,
    "vol_ok": False,
    "centro_ok": False,
    "estricto": False,
    "iou": 0.0,
    "iou_centrado": 0.0,
    "iou_rotaciones": 0.0,
}


def limpiar_codigo(texto: str) -> str:
    """Saca el código de un bloque ```python``` si lo hay y quita las líneas de exportación."""
    bloques = FENCE_RE.findall(texto)
    codigo = max(bloques, key=len) if bloques else texto
    return EXPORT_RE.sub("", codigo)


# --------------------------------------------------------------------------- #
# Lo que corre dentro del subproceso
# --------------------------------------------------------------------------- #
def _a_solido(result):
    import cadquery as cq

    if isinstance(result, cq.Workplane):
        objetos = [o for o in result.vals() if isinstance(o, cq.Shape)]
        if not objetos:
            raise ValueError("`result` no contiene ningún sólido")
        return objetos[0] if len(objetos) == 1 else cq.Compound.makeCompound(objetos)
    if isinstance(result, cq.Shape):
        return result
    raise TypeError(f"`result` es {type(result).__name__}, no una pieza de CadQuery")


def _ejecutar(codigo: str):
    espacio: dict = {"__name__": "__cad__"}
    # Ejecutar el código generado es el objetivo; corre aislado en un subproceso con timeout.
    exec(compile(codigo, "<codigo>", "exec"), espacio)  # noqa: S102
    if "result" not in espacio:
        raise NameError("el código no define `result`")
    solido = _a_solido(espacio["result"])
    if solido.Volume() <= 1e-12:
        raise ValueError("la pieza tiene volumen 0")
    return solido


def _iou(a, b) -> float:
    try:
        inter = a.intersect(b).Volume()
    except Exception:  # noqa: BLE001 - una operación booleana fallida cuenta como 0
        return 0.0
    union = a.Volume() + b.Volume() - inter
    return max(0.0, min(1.0, inter / union)) if union > 0 else 0.0


def _rotaciones_90():
    """Las 24 orientaciones de un cubo, como listas de (eje, ángulo) que se aplican en orden."""
    caras = [
        [],
        [((0, 1, 0), 90)],
        [((0, 1, 0), 180)],
        [((0, 1, 0), 270)],
        [((1, 0, 0), 90)],
        [((1, 0, 0), 270)],
    ]  # qué cara queda arriba
    return [cara + [((0, 0, 1), giro)] for cara in caras for giro in (0, 90, 180, 270)]


def _iou_sin_orientacion(pred, gt) -> float:
    """Mejor IoU entre las 24 rotaciones de 90° de `pred`, centrada sobre `gt`: mide solo la forma."""
    import cadquery as cq

    cg = gt.BoundingBox().center
    mejor = 0.0
    for pasos in _rotaciones_90():
        pieza = pred
        for eje, angulo in pasos:
            if angulo:
                pieza = pieza.rotate(cq.Vector(0, 0, 0), cq.Vector(*eje), angulo)
        cp = pieza.BoundingBox().center
        mejor = max(mejor, _iou(pieza.translate(cg - cp), gt))
        if mejor > 0.999:
            break
    return mejor


def _comparar(pred, gt) -> dict:
    import cadquery as cq

    bp, bg = pred.BoundingBox(), gt.BoundingBox()
    dims_p, dims_g = (bp.xlen, bp.ylen, bp.zlen), (bg.xlen, bg.ylen, bg.zlen)
    vp, vg = pred.Volume(), gt.Volume()
    cp, cg = bp.center, bg.center
    dist_centro = (cp - cg).Length
    diagonal = bg.DiagonalLength

    dims_ok = all(abs(p - g) <= TOL_DIMS * max(g, 1e-6) for p, g in zip(dims_p, dims_g))
    vol_ok = abs(vp - vg) <= TOL_VOL * vg
    centro_ok = dist_centro <= TOL_CENTRO * diagonal
    centrado = pred.translate(cq.Vector(cg.x - cp.x, cg.y - cp.y, cg.z - cp.z))
    m = {
        "iou_rotaciones": None,  # se completa abajo
        "valido": True,
        "dims_ok": dims_ok,
        "vol_ok": vol_ok,
        "centro_ok": centro_ok,
        "estricto": dims_ok and vol_ok and centro_ok,
        "iou": round(_iou(pred, gt), 4),
        "iou_centrado": round(_iou(centrado, gt), 4),
        "detalle": {
            "dims_pred": [round(x, 4) for x in dims_p],
            "dims_gt": [round(x, 4) for x in dims_g],
            "vol_pred": round(vp, 6),
            "vol_gt": round(vg, 6),
            "dist_centro": round(dist_centro, 4),
        },
    }
    # La forma nunca puede valer menos que el solapamiento real ni que el centrado.
    m["iou_rotaciones"] = max(
        m["iou"], m["iou_centrado"], round(_iou_sin_orientacion(pred, gt), 4)
    )
    return m


def _trabajador() -> None:
    datos = json.loads(sys.stdin.read())
    try:
        gt = _ejecutar(datos["gt"])
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error_gt": f"{type(exc).__name__}: {exc}"}))
        return
    try:
        pred = _ejecutar(datos["pred"])
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({**METRICAS_CERO, "error": f"{type(exc).__name__}: {exc}"}))
        return
    print(json.dumps(_comparar(pred, gt)))


# --------------------------------------------------------------------------- #
# API pública
# --------------------------------------------------------------------------- #
def evaluar(pred: str, gt: str, timeout: float = TIMEOUT_S) -> dict:
    """Compara el código generado `pred` con el de referencia `gt` y devuelve las métricas."""
    entrada = json.dumps({"pred": limpiar_codigo(pred), "gt": limpiar_codigo(gt)})
    with (
        tempfile.TemporaryDirectory() as tmp
    ):  # el código corre en una carpeta temporal
        try:
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--trabajador"],
                check=False,
                input=entrada,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return {**METRICAS_CERO, "error": f"tardó más de {timeout:.0f} s"}
    lineas = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if not lineas:
        error = (
            proc.stderr.strip().splitlines() or ["el proceso terminó sin resultado"]
        )[-1]
        return {**METRICAS_CERO, "error": error}
    return json.loads(lineas[-1])


def _si(b: bool) -> str:
    return "sí" if b else "no"


def mostrar(m: dict) -> None:
    """Imprime las métricas en forma legible."""
    if "error_gt" in m:
        print("El ground truth no ejecuta:", m["error_gt"])
        return
    print(f"  ejecuta (válido)      : {_si(m['valido'])}")
    if m.get("error"):
        print(f"    error               : {m['error']}")
    print(f"  dimensiones ±5 %      : {_si(m['dims_ok'])}")
    print(f"  volumen ±10 %         : {_si(m['vol_ok'])}")
    print(f"  centro (5 % diagonal) : {_si(m['centro_ok'])}")
    print(f"  paso estricto         : {_si(m['estricto'])}")
    print(f"  IoU                   : {m['iou']:.3f}")
    print(f"  IoU centrado          : {m['iou_centrado']:.3f}")
    print(
        f"  IoU solo forma        : {m['iou_rotaciones']:.3f}  (mejor de 24 rotaciones)"
    )
    if "detalle" in m:
        d = m["detalle"]
        print(f"  medidas x,y,z pred/gt : {d['dims_pred']} / {d['dims_gt']}")
        print(f"  volumen pred/gt       : {d['vol_pred']} / {d['vol_gt']}")


if __name__ == "__main__":
    if "--trabajador" in sys.argv:
        _trabajador()
        sys.exit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred", required=True, help="Archivo con el código del modelo"
    )
    parser.add_argument(
        "--gt", required=True, help="Archivo con el código de referencia"
    )
    args = parser.parse_args()
    mostrar(
        evaluar(Path(args.pred).read_text("utf-8"), Path(args.gt).read_text("utf-8"))
    )
