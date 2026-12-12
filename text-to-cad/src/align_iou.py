"""
IoU alineada: la IoU de cada pieza después de mover y girar la predicción sobre la referencia.

Las descripciones del dataset no dicen la orientación de la pieza («transforming it into three-dimensional
space»), pero el código de referencia sí la gira. La IoU cruda castiga entonces una pieza con la forma correcta
y otra orientación. Esta métrica es un diagnóstico que va al lado de la IoU cruda, que sigue siendo la
principal: no cambia el modelo ni el evaluador, y no se usa para entrenar ni para elegir checkpoints.

Reglas fijas, iguales para toda corrida y todo modelo:

- Se traslada la predicción para que su centro de masa coincida con el de la referencia.
- Se prueban 28 orientaciones alrededor de ese centro: las 24 rotaciones de 90° del cubo y las 4 que llevan
  los ejes principales de inercia de la predicción a los de la referencia (los signos de los ejes son
  ambiguos). La IoU alineada es la mayor de las 28.
- No se escala: las medidas vienen en la descripción, así que un error de tamaño es del modelo.

Además calcula las variantes de la presentación (como text-to-cad-M5/evaluar_cad.py): iou_centrada, con el
centro de la caja envolvente en vez del de masa, e iou_forma, la mejor de las 24 rotaciones del cubo centradas
así, nunca menos que la cruda ni la centrada. Las figuras del artículo usan esas; --export guarda esa pose.

Elegir la mejor de 28 orientaciones siempre sube un poco la IoU, aunque la forma no tenga nada que ver. Para
medirlo, la línea nula alinea cada predicción contra la referencia de otra pieza (una permutación sin puntos
fijos, semilla 42): lo que la IoU alineada supere a la nula es acierto de forma.

Uso:
  python align_iou.py --run m5-it2-n3500 --data_dir ../../text-to-cad-M5/dataset --no-repair
  python align_iou.py --run 20261210-it4 --data_dir ../data            # con la reparación de sólidos

Lee results/runs/<run>/test_{base,lora}.jsonl y escribe ahí iou_alineada.csv y resumen_alineada.md.
"""

import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cad_exec import extract_code
from common import RESULTS, load_split, read_jsonl, reference_code

KEYS = (
    "iou_cruda",
    "iou_centro",
    "iou_inercia",
    "iou_rot24",
    "iou_alineada",
    "iou_centrada",
    "iou_forma",
)


# ------------------------------------------------------------------ geometría (en el subproceso)
def cube_rotations() -> list[np.ndarray]:
    """Las 24 rotaciones propias que llevan los ejes a los ejes (matrices de permutación con signo, det = +1)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            r = np.zeros((3, 3))
            for i, (j, s) in enumerate(zip(perm, signs)):
                r[i, j] = s
            if np.linalg.det(r) > 0:
                out.append(r)
    return out


def mass_props(shape) -> tuple[np.ndarray, np.ndarray]:
    """Centro de masa y tensor de inercia respecto de él."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, g)
    c, m = g.CentreOfMass(), g.MatrixOfInertia()
    tensor = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return np.array([c.X(), c.Y(), c.Z()]), tensor


def rigid(shape, rot: np.ndarray, c_from: np.ndarray, c_to: np.ndarray):
    """x -> rot (x - c_from) + c_to, sin escalar."""
    import cadquery as cq
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf

    t = c_to - rot @ c_from
    tr = gp_Trsf()
    tr.SetValues(*(float(x) for x in (*rot[0], t[0], *rot[1], t[1], *rot[2], t[2])))
    return cq.Shape.cast(BRepBuilderAPI_Transform(shape.wrapped, tr, True).Shape())


def bbox_center(shape) -> np.ndarray:
    c = shape.BoundingBox().center
    return np.array([c.x, c.y, c.z])


def shape_ious(pred, ref) -> tuple[dict, object]:
    """Las variantes de la presentación (text-to-cad-M5/evaluar_cad.py), con el centro de la caja envolvente.

    Directa = iou_cruda; centrada: el centro de la caja de la predicción sobre el de la referencia; de forma:
    la mejor de las 24 rotaciones del cubo, cada una centrada así, y nunca menos que la directa ni la
    centrada. Devuelve también la predicción en la pose que da la IoU de forma.
    """
    from cad_exec import _iou

    z, eye = np.zeros(3), np.eye(3)
    cr = bbox_center(ref)
    cruda = _iou(pred, ref)
    centrada_s = rigid(pred, eye, bbox_center(pred), cr)
    poses = [(cruda, pred, 0), (_iou(centrada_s, ref), centrada_s, 0)]
    for r in cube_rotations():
        if np.allclose(r, eye):
            continue
        g = rigid(pred, r, z, z)
        g = rigid(g, eye, bbox_center(g), cr)
        poses.append((_iou(g, ref), g, 1))
    forma, best, girada = max(poses, key=lambda x: x[0])
    return {"iou_centrada": poses[1][0], "iou_forma": forma, "giro_forma": girada}, best


def aligned_ious(pred, ref, export: str | None = None) -> dict:
    """IoU cruda, con centro de masa y alineada. Con export, guarda en ese STL la predicción alineada."""
    from cad_exec import _iou

    cp, ip = mass_props(pred)
    cr, ir = mass_props(ref)
    out = {
        "iou_cruda": _iou(pred, ref),
        "iou_centro": _iou(rigid(pred, np.eye(3), cp, cr), ref),
    }
    rot24 = [(_iou(rigid(pred, r, cp, cr), ref), r) for r in cube_rotations()]
    best24, r24 = max(rot24, key=lambda x: x[0])
    _, ep = np.linalg.eigh(ip)
    _, er = np.linalg.eigh(ir)
    inertia = [
        (_iou(rigid(pred, r, cp, cr), ref), r)
        for s in itertools.product((1, -1), repeat=3)
        if np.linalg.det(r := er @ np.diag(s) @ ep.T) > 0
    ]
    best_in, _ = max(inertia, key=lambda x: x[0])
    out["iou_rot24"] = best24
    out["iou_inercia"] = best_in
    out["iou_alineada"] = max(best24, best_in)
    out["giro_90"] = int(not np.allclose(r24, np.eye(3)))
    forma, pose = shape_ious(pred, ref)
    out.update(forma)
    if export:  # la pose de la IoU de forma, para dibujarla (paper_render.py)
        import cadquery as cq

        Path(export).parent.mkdir(parents=True, exist_ok=True)
        cq.exporters.export(cq.Workplane().add(pose), export)
    return out


def _worker() -> None:
    job = json.loads(sys.stdin.read())
    import cad_exec

    if job[
        "no_repair"
    ]:  # como el evaluador de 51ae78b, con el que se midieron it1, it2 y las corridas M5

        def solid(code):
            import cadquery as cq

            ns = {"__name__": "__cad__"}
            exec(code, ns)  # noqa: S102 - ejecutar el programa es el objetivo; va aislado en un subproceso
            r = ns["result"]
            if isinstance(r, cq.Workplane):
                r = r.findSolid()
            if r is None or not r.isValid() or r.Volume() <= 1e-9:
                raise ValueError("sólido inválido")
            return r
    else:
        solid = cad_exec._solid
    out = {}
    try:
        pred = solid(job["code"])
    except Exception as e:  # noqa: BLE001 - la predicción no ejecuta: no hay nada que alinear
        print(json.dumps({"ok": 0, "error": f"{type(e).__name__}: {e}"[:200]}))
        return
    for name in ("ref", "null"):
        if not job.get(name):
            continue
        try:
            r = aligned_ious(
                pred, solid(job[name]), job.get("export") if name == "ref" else None
            )
            out.update({k if name == "ref" else f"{k}_nula": v for k, v in r.items()})
        except Exception as e:  # noqa: BLE001 - OCC puede fallar en la intersección
            out[f"error_{name}"] = f"{type(e).__name__}: {e}"[:200]
    print(json.dumps({"ok": 1, **out}))


# ------------------------------------------------------------------ orquestación
def derangement(n: int, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or not (p == np.arange(n)).any():
            return p.tolist()


def run_job(job: dict, timeout: float) -> dict:
    try:
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            input=json.dumps(job),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
        if lines:
            return json.loads(lines[-1])
        return {
            "ok": 0,
            "error": (p.stderr.strip().splitlines() or ["sin salida"])[-1][:200],
        }
    except subprocess.TimeoutExpired:
        return {"ok": 0, "error": "timeout"}


def mean_ci(
    v: np.ndarray, b: int = 10_000, seed: int = 42
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), (b, len(v)))].mean(1)
    return (
        float(v.mean()),
        float(np.percentile(boots, 2.5)),
        float(np.percentile(boots, 97.5)),
    )


def export_aligned(args) -> None:
    rows = {r["uid"]: r for r in load_split("test", args.data_dir)}
    src = (
        Path(args.gen) if args.gen else RESULTS / "runs" / args.run / "test_lora.jsonl"
    )
    gen = {g["uid"]: g for g in read_jsonl(src)}
    out_dir = Path(args.export_dir)
    jobs = [
        {
            "code": extract_code(gen[u]["output"]),
            "ref": reference_code(rows[u]),
            "no_repair": args.no_repair,
            "export": str((out_dir / f"{u}.stl").resolve()),
        }
        for u in args.export
    ]
    with ThreadPoolExecutor(args.n_jobs) as ex:
        res = list(ex.map(lambda j: run_job(j, args.timeout), jobs))
    summary = {u: round(o.get("iou_forma", 0.0), 4) for u, o in zip(args.export, res)}
    (out_dir / "iou_alineada.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8"
    )
    print(summary)


def main():
    if "--worker" in sys.argv:
        return _worker()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        required=True,
        help="carpeta en results/runs/ con test_{base,lora}.jsonl",
    )
    ap.add_argument(
        "--data_dir", required=True, help="carpeta con el test.jsonl de esa corrida"
    )
    ap.add_argument("--tags", nargs="+", default=["base", "lora"])
    ap.add_argument(
        "--no-repair",
        action="store_true",
        help="sin ShapeFix, como el evaluador de 51ae78b",
    )
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument(
        "--gen",
        help="jsonl de salidas a usar en vez de results/runs/<run>/test_<tag>.jsonl",
    )
    ap.add_argument(
        "--export",
        nargs="+",
        metavar="UID",
        help="solo exporta la predicción alineada de esas piezas (LoRA) a --export_dir/<uid>.stl",
    )
    ap.add_argument("--export_dir", default=None)
    args = ap.parse_args()
    if args.export:
        return export_aligned(args)

    d = RESULTS / "runs" / args.run
    rows = load_split("test", args.data_dir)
    refs = [reference_code(r) for r in rows]
    perm = derangement(len(rows))
    out, t0 = [], time.time()
    for tag in args.tags:
        gen = {g["uid"]: g for g in read_jsonl(d / f"test_{tag}.jsonl")}
        jobs = [
            {
                "code": extract_code(gen[r["uid"]]["output"]),
                "ref": refs[i],
                "null": refs[perm[i]],
                "no_repair": args.no_repair,
            }
            for i, r in enumerate(rows)
        ]
        with ThreadPoolExecutor(args.n_jobs) as ex:
            res = list(ex.map(lambda j: run_job(j, args.timeout), jobs))
        for r, o in zip(rows, res):
            out.append({"uid": r["uid"], "modelo": tag, **o})
        print(
            f"{tag}: {sum(o['ok'] for o in res)}/{len(res)} ejecutan ({time.time() - t0:.0f} s)"
        )

    cols = [
        "uid",
        "modelo",
        "ok",
        *KEYS,
        "giro_90",
        "giro_forma",
        *(f"{k}_nula" for k in KEYS),
        "error",
    ]
    with open(d / "iou_alineada.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=cols, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        for o in out:
            err = o.get("error") or o.get("error_ref") or o.get("error_null") or ""
            w.writerow({**{k: o.get(k, "") for k in cols}, "error": err})

    lines = [
        f"# IoU alineada ({args.run}, test n = {len(rows)}, {'sin' if args.no_repair else 'con'} reparación de sólidos)",
        "",
        "Las que no ejecutan cuentan como 0. Nula: la misma alineación contra la referencia de otra pieza.",
        "",
        "| Modelo | IoU cruda | Solo centro | Ejes de inercia | 24 rotaciones | **Alineada** | Alineada nula | Alineada − nula | IoU ≥ 0.5 cruda → alineada | Giro de 90° mejora |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in args.tags:
        o = [x for x in out if x["modelo"] == tag]

        def v(k, o=o):
            return np.array([float(x.get(k) or 0.0) for x in o])

        a, c, nul = (
            mean_ci(v("iou_alineada")),
            mean_ci(v("iou_cruda")),
            mean_ci(v("iou_alineada_nula")),
        )
        gain = mean_ci(v("iou_alineada") - v("iou_alineada_nula"))
        turned = sum(
            1
            for x in o
            if x.get("giro_90")
            and float(x.get("iou_rot24") or 0) - float(x.get("iou_cruda") or 0) > 0.1
        )
        lines.append(
            f"| {tag} | {c[0]:.3f} ({c[1]:.3f}–{c[2]:.3f}) | {v('iou_centro').mean():.3f} | {v('iou_inercia').mean():.3f} | "
            f"{v('iou_rot24').mean():.3f} | **{a[0]:.3f}** ({a[1]:.3f}–{a[2]:.3f}) | {nul[0]:.3f} | "
            f"{gain[0]:+.3f} ({gain[1]:+.3f} a {gain[2]:+.3f}) | {(v('iou_cruda') >= 0.5).sum()} → "
            f"{(v('iou_alineada') >= 0.5).sum()} | {turned} |"
        )
    lines += [
        "",
        "## IoU de la presentación (centro de la caja envolvente, 24 rotaciones del cubo)",
        "",
        "| Modelo | Directa | Centrada | **De forma** | De forma nula | Forma − nula | IoU ≥ 0.5 directa → forma | Mejor girada |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag in args.tags:
        o = [x for x in out if x["modelo"] == tag]

        def v(k, o=o):
            return np.array([float(x.get(k) or 0.0) for x in o])

        c, fo, nul = (
            mean_ci(v("iou_cruda")),
            mean_ci(v("iou_forma")),
            mean_ci(v("iou_forma_nula")),
        )
        gain = mean_ci(v("iou_forma") - v("iou_forma_nula"))
        lines.append(
            f"| {tag} | {c[0]:.3f} ({c[1]:.3f}–{c[2]:.3f}) | {v('iou_centrada').mean():.3f} | "
            f"**{fo[0]:.3f}** ({fo[1]:.3f}–{fo[2]:.3f}) | {nul[0]:.3f} | "
            f"{gain[0]:+.3f} ({gain[1]:+.3f} a {gain[2]:+.3f}) | {(v('iou_cruda') >= 0.5).sum()} → "
            f"{(v('iou_forma') >= 0.5).sum()} | {int(v('giro_forma').sum())} |"
        )
    (d / "resumen_alineada.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
