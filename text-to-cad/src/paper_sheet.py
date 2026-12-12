"""
Hoja de contacto de las figuras del artículo, una por idioma, a la resolución nativa de las figuras.

  python paper_sheet.py --lang es --open    # la arma paper_figures.py al final; esto la rehace sola

Toma results/paper/<lang>/fig*.png (300 dpi) y las pone en una tabla de dos columnas, cada una sin
reescalar y con su título ("Figura N.") y un análisis breve debajo. Las cifras del análisis se calculan de
las corridas, así siguen siendo ciertas si cambia la corrida principal. Escribe
results/paper/<lang>/contact_sheet_<lang>.png (sin pérdida) y .pdf (300 dpi).
"""

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from evaluate import bootstrap_ci, mcnemar_exact
from paper_figures import (
    OUT,
    categoria,
    col,
    default_gen,
    default_main,
    history,
    is_molab,
    load_aligned,
    load_runs,
    outcome_run,
    short,
    token_curve,
)

FIGS = [
    "fig1_training",
    "fig2_runs_summary",
    "fig3_iou_paired",
    "fig3b_iou_aligned",
    "fig4_error_taxonomy",
    "fig5_iou_vs_tokens",
    "fig6_iou_hist3d",
    "fig7_blender_base",
    "fig8_blender_renders",
    "fig9_a100_vs_m5",
]

# lo que se ve en piezas concretas; si la selección cambia, el análisis omite estas notas
PIECE_NOTES = {
    "00719412": {
        "en": "#00719412 (rounded slot with two holes) becomes a box whose two holes are in the wrong place",
        "es": "#00719412 (colisa redondeada con dos agujeros) sale como una caja con los dos agujeros en otro lugar",
    },
    "00518341": {
        "en": "#00518341 comes out as a taller, narrower block shifted upwards",
        "es": "#00518341 sale como un bloque más alto y angosto, desplazado hacia arriba",
    },
    "00041100": {
        "en": "in #00041100 the base model's plate is displaced from the reference (IoU 0.07)",
        "es": "en #00041100 la placa del modelo original queda desplazada respecto de la referencia (IoU 0,07)",
    },
}


# --------------------------------------------------------------------------- cifras


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = (np.argsort(np.argsort(v)).astype(float) for v in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


def num_es(x: int) -> str:
    """Enteros con espacio de miles solo desde 10 000, como pide la norma para el español."""
    return f"{x:,}".replace(",", " ") if x >= 10000 else str(x)


def num_en(x: int) -> str:
    return f"{x:,}" if x >= 10000 else str(x)


def paired(runs: dict, a: str, b: str) -> dict | None:
    """IoU de LoRA de b menos la de a sobre las piezas de test que comparten (IC 95 % por bootstrap)."""
    if a not in runs or b not in runs:
        return None
    ia = {x["uid"]: float(x["iou_lora"] or 0) for x in runs[a]["metrics"]}
    ib = {x["uid"]: float(x["iou_lora"] or 0) for x in runs[b]["metrics"]}
    uids = sorted(set(ia) & set(ib))
    d = np.array([ib[u] - ia[u] for u in uids])
    return {
        "n": len(uids),
        "diff": d.mean(),
        "ci": bootstrap_ci(d),
        "a": a,
        "b": b,
        "hi_a": sum(ia[u] >= 0.9 for u in uids),
        "hi_b": sum(ib[u] >= 0.9 for u in uids),
    }


def aligned_stats(runs: dict, main: str) -> dict | None:
    """Cifras de la figura de IoU alineada: por corrida y la diferencia pareada entre las dos del M5."""
    al = {k: rs for k, r in runs.items() if (rs := load_aligned(r)) is not None}
    if main not in al:
        return None

    def v(rs, k, tag="lora"):
        return {x["uid"]: float(x[k] or 0) for x in rs if x["modelo"] == tag}

    per = {
        k: {
            key: np.mean(list(v(rs, key).values()))
            for key in ("iou_cruda", "iou_centrada", "iou_forma", "iou_forma_nula")
        }
        for k, rs in al.items()
    }
    rows = al[main]
    turned = sum(
        1
        for x in rows
        if x["modelo"] == "lora"
        and x["giro_forma"] == "1"
        and float(x["iou_forma"] or 0) - float(x["iou_cruda"] or 0) > 0.1
    )
    base = v(rows, "iou_forma", "base")
    out = {
        "per": per,
        "turned": turned,
        "base_ali": np.mean(list(base.values())),
        "pair": None,
    }
    others = [k for k in al if k != main]
    if others:
        a = others[0]
        d = {}
        for key in ("iou_cruda", "iou_forma"):
            x, y = v(al[a], key), v(rows, key)
            diff = np.array([y[u] - x[u] for u in x if u in y])
            d[key] = (diff.mean(), bootstrap_ci(diff))
        out["pair"] = (a, d)
    return out


def outcome_stats(runs: dict) -> dict:
    """Cifras de la figura de resultados por pieza (código válido o falla), en la corrida de más datos."""
    k = outcome_run(runs)
    m = runs[k]["metrics"]
    eb, el = col(m, "ejecuta_base"), col(m, "ejecuta_lora")
    share = {}
    for tag in ("base", "lora"):
        cats = [
            categoria(
                x[f"ejecuta_{tag}"] == "1",
                x[f"error_{tag}"],
                float(x[f"iou_{tag}"] or 0),
            )
            for x in m
        ]
        share[tag] = {c: cats.count(c) / len(m) for c in set(cats)}
    only_b = int(((eb == 1) & (el == 0)).sum())
    only_l = int(((eb == 0) & (el == 1)).sum())
    return {
        "run": short(k),
        "n": len(m),
        "n_train": runs[k]["meta"].get("n_train"),
        "exec_b": eb.mean(),
        "exec_l": el.mean(),
        "share": share,
        "only_b": only_b,
        "only_l": only_l,
        "p": mcnemar_exact(only_b, only_l),
    }


def stats(runs: dict, main: str, gen: str | None = None) -> dict:
    gen = gen or main
    r = runs[main]
    m = r["metrics"]
    ib, il = col(m, "iou_base"), col(m, "iou_lora")
    eb, el = col(m, "ejecuta_base"), col(m, "ejecuta_lora")
    cats = {
        tag: [
            categoria(
                x[f"ejecuta_{tag}"] == "1",
                x[f"error_{tag}"],
                float(x[f"iou_{tag}"] or 0),
            )
            for x in m
        ]
        for tag in ("base", "lora")
    }
    share = {
        tag: {c: cats[tag].count(c) / len(m) for c in set(cats[tag])} for tag in cats
    }
    # figuras 5, 7 y 8: la corrida con salidas generadas (puede no ser la principal)
    rg = runs[gen]
    mg = rg["metrics"]
    ilg, elg = col(mg, "iou_lora"), col(mg, "ejecuta_lora")
    tok = np.array(
        [
            float(rg["gen"]["lora"].get(x["uid"], {}).get("n_tokens") or np.nan)
            for x in mg
        ]
    )
    ok = (elg == 1) & ~np.isnan(tok)
    tr, ev = history(r["log"])
    after = tr[len(tr) // 10 :, 2]
    b = ev[np.argmin(ev[:, 1])]
    sel = json.loads((OUT / "selected_pieces.json").read_text(encoding="utf-8"))[
        "pieces"
    ]
    per_run = {}
    for name, rr in runs.items():
        v = col(rr["metrics"], "iou_lora")
        per_run[name] = {
            "best_val": rr["log"].get("best_eval_loss"),
            "n_train": rr["meta"].get("n_train"),
            "lo": (v < 0.1).mean(),
            "hi": (v >= 0.9).mean(),
            "exec": col(rr["metrics"], "ejecuta_lora").mean(),
            "iou": v.mean(),
        }
    only_b = int(((eb == 1) & (el == 0)).sum())
    only_l = int(((eb == 0) & (el == 1)).sum())
    return {
        "main": short(main),
        "gen": short(gen),
        "n": len(m),
        "n_train": r["meta"].get("n_train"),
        "exec_b": eb.mean(),
        "exec_l": el.mean(),
        "only_b": only_b,
        "only_l": only_l,
        "p": mcnemar_exact(only_b, only_l),
        "iou_b": ib.mean(),
        "iou_l": il.mean(),
        "ci_l": bootstrap_ci(il),
        "rep": paired(runs, "20261210-it2", "m5-it2-n400"),
        "more": paired(runs, "m5-it2-n400", "m5-it2-n3500"),
        "hw": paired(
            runs,
            "m5-it2-n3500",
            next(
                (
                    k
                    for k in runs
                    if is_molab(k) and runs[k]["meta"].get("n_train") == 3500
                ),
                "",
            ),
        ),
        "full": paired(
            runs,
            next(
                (
                    k
                    for k in runs
                    if is_molab(k) and runs[k]["meta"].get("n_train") == 3500
                ),
                "",
            ),
            max(
                (k for k in runs if is_molab(k)),
                key=lambda k: runs[k]["meta"].get("n_train") or 0,
                default="",
            ),
        ),
        "molab": [k for k in runs if is_molab(k)],
        "m5": [k for k in runs if k.startswith("m5-")],
        "diff": (il - ib).mean(),
        "ci_d": bootstrap_ci(il - ib),
        "better": int((il > ib).sum()),
        "worse": int((il < ib).sum()),
        "tie": int((il == ib).sum()),
        "tie0": int(((il == ib) & (il == 0)).sum()),
        "ge50": (il >= 0.5).mean(),
        "ge90": (il >= 0.9).mean(),
        "ge50_b": int((ib >= 0.5).sum()),
        "max_b": ib.max(),
        "share": share,
        "rho": spearman(tok[ok], ilg[ok]),
        "tok_ok": float(np.median(tok[ok])),
        "tok_fail": float(np.nanmedian(tok[elg == 0]))
        if (elg == 0).any()
        else float("nan"),
        "tr0": tr[0, 1],
        "tr_end": tr[-10:, 1].mean(),
        "best_val": b[1],
        "best_epoch": b[0],
        "epochs": tr[-1, 0],
        "lr_max": np.nanmax(tr[:, 3]),
        "grad_max": np.nanmax(tr[:, 2]),
        "grad_med": float(np.nanmedian(after)),
        "runs": per_run,
        "tc": token_curve(rg),
        "model": r["meta"].get("modelo"),
        "rank": r["log"].get("args", {}).get("rank"),
        "eff_batch": (r["log"].get("args", {}).get("batch_size") or 0)
        * (r["log"].get("args", {}).get("grad_accum") or 0),
        "tr_q": float(np.mean(tr[(tr[:, 0] >= 0.2) & (tr[:, 0] <= 0.3), 1])),
        "best_small": min(
            (
                v["best_val"]
                for v in per_run.values()
                if (v["n_train"] or 0) < (r["meta"].get("n_train") or 0)
            ),
            default=None,
        ),
        "n_exact": int(((ilg >= 0.9) & ok).sum()),
        "n_exact_short": int(((ilg >= 0.9) & ok & (tok <= np.median(tok[ok]))).sum()),
        "hi_long": int(((ilg >= 0.5) & ok & (tok > np.median(tok[ok]))).sum()),
        "n_long": int((ok & (tok > np.median(tok[ok]))).sum()),
        "fail_at_cap": float(np.mean(tok[elg == 0] >= np.nanmax(tok)))
        if (elg == 0).any()
        else 0.0,
        "tok_cap": float(np.nanmax(tok)),
        "pieces": sel,
        "ali": aligned_stats(runs, main),
        "oc": outcome_stats(runs),
    }


# --------------------------------------------------------------------------- textos


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def num(x: float, d: int, lang: str) -> str:
    s = f"{x:.{d}f}".replace("-", "−")  # signo menos tipográfico
    return s.replace(".", ",") if lang == "es" else s


def pct(x: float, lang: str, d: int = 1) -> str:
    return f"{num(100 * x, d, lang)} %" if lang == "es" else f"{100 * x:.{d}f}%"


def pval(p: float, lang: str) -> str:
    m, e = f"{p:.1e}".split("e")
    return f"{num(float(m), 1, lang)}·10{str(int(e)).translate(SUP)}"


def strength(rho: float, lang: str) -> str:
    a = abs(rho)
    word = {
        "en": ("negligible", "weak", "moderate", "strong"),
        "es": ("despreciable", "débil", "moderada", "fuerte"),
    }[lang][(a >= 0.1) + (a >= 0.3) + (a >= 0.5)]
    if a < 0.1:
        return word
    sign = ("negative", "positive") if lang == "en" else ("negativa", "positiva")
    return f"{word} {sign[rho > 0]}" if lang == "en" else f"{sign[rho > 0]} {word}"


def captions(S: dict, lang: str) -> list[tuple[str, str]]:
    def n(x, d=3):
        return num(x, d, lang)

    def f(x, d=1):
        return pct(x, lang, d)

    es = lang == "es"

    runs = S["runs"]
    names = list(runs)
    first, last = names[0], names[-1]
    R0, R1 = runs[first], runs[last]
    vals = ", ".join(
        f"{short(k)} {n(v['best_val'])} ({v['n_train']} {'muestras' if es else 'samples'})"
        for k, v in runs.items()
    )
    ci_l = f"{n(S['ci_l'][0])}–{n(S['ci_l'][1])}"
    ci_d = f"{n(S['ci_d'][0])} {'a' if es else 'to'} {n(S['ci_d'][1])}"
    lr = pval(S["lr_max"], lang)
    tie = (
        ("todas con IoU = 0 en los dos" if es else "all with IoU = 0 for both")
        if S["tie0"] == S["tie"]
        else (
            f"{S['tie0']} con IoU = 0 en los dos"
            if es
            else f"{S['tie0']} with IoU = 0 for both"
        )
    )
    small = S["best_small"]
    rep_, more = S["rep"], S["more"]

    def ci2(c):
        return f"{'+' if c[0] >= 0 else ''}{n(c[0])} {'a' if es else 'to'} {'+' if c[1] >= 0 else ''}{n(c[1])}"

    def sg(x):
        return ("+" if x >= 0 else "") + n(x)

    m5_fig1 = m5_fig2 = ""
    if S["m5"]:
        m5_fig1 = (
            " Las líneas discontinuas son las réplicas en una Mac M5 con MLX; su pérdida también cuenta 4 tokens de "
            "la plantilla (<think>), así que no se compara directamente con la de la A100."
            if es
            else " Dashed lines are the replicas on a Mac M5 with MLX; their loss also counts 4 template tokens "
            "(<think>), so it is not directly comparable with the A100 loss."
        )
    if rep_ and more:
        m5_fig2 = (
            f" La réplica de it2 en la Mac M5 da la misma IoU (diferencia pareada {sg(rep_['diff'])}, IC 95 % "
            f"{ci2(rep_['ci'])}, {rep_['n']} piezas); con 3500 muestras sube {sg(more['diff'])} ({ci2(more['ci'])}) y "
            f"las piezas con IoU ≥ 0,9 pasan de {more['hi_a']} a {more['hi_b']}. Las corridas M5, it1 e it2 se "
            "evaluaron sin la reparación de sólidos que usan it3 e it4; todas salvo it4 usan las mismas 50 piezas."
            if es
            else f" The M5 replica of it2 gives the same IoU (paired difference {sg(rep_['diff'])}, 95% CI "
            f"{ci2(rep_['ci'])}, {rep_['n']} parts); with 3500 samples it rises by {sg(more['diff'])} "
            f"({ci2(more['ci'])}) and parts with IoU ≥ 0.9 go from {more['hi_a']} to {more['hi_b']}. The M5 runs, "
            "it1 and it2 were scored without the solid repair used by it3 and it4; all but it4 share the same 50 parts."
        )
    hw, full = S["hw"], S["full"]
    if hw and full and full["b"] != full["a"]:
        nf = S["runs"][full["b"]]["n_train"]
        nf_s = num_es(nf) if es else num_en(nf)
        m5_fig2 += (
            f" En molab (RTX PRO 6000, PEFT) la misma corrida de 3500 muestras da {sg(hw['diff'])} frente a la M5 "
            f"({ci2(hw['ci'])}): el resultado no depende del hardware. Con todo el conjunto de entrenamiento "
            f"({nf_s} muestras, 1 época) la IoU llega a {n(S['runs'][full['b']]['iou'])}, la más alta, aunque la "
            f"ganancia pareada frente a 3500 muestras ({sg(full['diff'])}, {ci2(full['ci'])}) no es significativa al "
            f"95 %; las piezas con IoU ≥ 0,9 pasan de {full['hi_a']} a {full['hi_b']}. Las corridas de molab también "
            "se evaluaron sin reparación de sólidos."
            if es
            else f" On molab (RTX PRO 6000, PEFT) the same 3500-sample run gives {sg(hw['diff'])} against the M5 "
            f"({ci2(hw['ci'])}): the result does not depend on the hardware. With the whole training set "
            f"({nf_s} samples, 1 epoch) IoU reaches {n(S['runs'][full['b']]['iou'])}, the highest, although the "
            f"paired gain over 3500 samples ({sg(full['diff'])}, {ci2(full['ci'])}) is not significant at 95%; parts "
            f"with IoU ≥ 0.9 go from {full['hi_a']} to {full['hi_b']}. The molab runs were also scored without solid "
            "repair."
        )
    cmp_csv = OUT / "a100_vs_m5" / "piezas.csv"
    cmp = (
        list(csv.DictReader(cmp_csv.open(encoding="utf-8"))) if cmp_csv.exists() else []
    )
    cmp_a = ", ".join(n(float(x["iou_lora_a100"]), 2) for x in cmp)
    cmp_m = ", ".join(n(float(x["iou_lora_m5"]), 2) for x in cmp)
    cmp_ma = np.mean([float(x["iou_lora_a100"]) for x in cmp]) if cmp else 0.0
    cmp_mm = np.mean([float(x["iou_lora_m5"]) for x in cmp]) if cmp else 0.0
    cmp_ex = sum(x["ejecuta_lora_m5"] == "1" for x in cmp)
    slot = next((x for x in cmp if x["uid"] == "00719412"), None)
    slot_es = slot_en = ""
    if slot and slot.get("iou_forma_m5"):
        a_, b_ = float(slot["iou_lora_m5"]), float(slot["iou_forma_m5"])
        slot_es = (
            " La última fila es la predicción de la M5 en la pose de la IoU de forma (figura 4): la colisa pasa "
            f"de IoU directa {n(a_, 2)} a {n(b_, 2)} de forma, porque solo estaba acostada."
        )
        slot_en = (
            " The last row is the M5 prediction in the pose of the shape IoU (figure 4): the slot goes from "
            f"direct IoU {n(a_, 2)} to {n(b_, 2)} shape IoU, because it was only lying flat."
        )
    ali_es = ali_en = ""
    if S["ali"]:
        A = S["ali"]
        nul = np.mean([x["iou_forma_nula"] for x in A["per"].values()])

        def per(sep):
            return "; ".join(
                f"{short(k)} {n(x['iou_cruda'], 2)} {sep} {n(x['iou_centrada'], 2)} {sep} {n(x['iou_forma'], 2)}"
                for k, x in A["per"].items()
            )

        ali_es = (
            "Las tres variantes de IoU de la presentación, con volúmenes exactos por booleanas de OpenCascade. "
            "Directa: sin mover la pieza. Centrada: el centro de la caja envolvente de la pieza generada se lleva "
            "al de la referencia. De forma: la mejor de las 24 rotaciones propias del cubo, cada una centrada "
            "así, sin reflexiones ni escala, y nunca menos que la directa ni que la centrada; las descripciones "
            f"del dataset casi nunca dicen la pose. (a) En {S['main']}, {A['turned']} piezas suben más de 0,1 al "
            "girarlas; las que ya estaban en su pose quedan sobre la diagonal. (b) IoU media con LoRA, directa → "
            f"centrada → de forma: {per('→')}. El modelo original apenas sube (de forma {n(A['base_ali'], 2)}): "
            "su problema es que el código no corre. Hacer lo mismo contra la referencia de otra pieza (barra "
            f"nula) da ≈{n(nul, 2)}: es lo que las rotaciones suben sin acertar la forma."
        )
        ali_en = (
            "The three IoU variants of the presentation, with exact volumes from OpenCascade booleans. Direct: "
            "the part is not moved. Centered: the bounding-box center of the generated part is moved onto the "
            "reference's. Shape: the best of the 24 proper rotations of the cube, each centered that way, with "
            "no reflections or scaling, and never below direct or centered; the dataset descriptions almost "
            f"never state the pose. (a) In {S['main']}, {A['turned']} parts gain more than 0.1 after a turn; "
            "parts already in their pose stay on the diagonal. (b) Mean LoRA IoU, direct → centered → shape: "
            f"{per('→')}. The base model barely moves (shape {n(A['base_ali'], 2)}): its problem is code that "
            "does not run. Doing the same against another part's reference (null bar) gives "
            f"≈{n(nul, 2)}: what the rotations add without getting the shape right."
        )
        if A["pair"]:
            a, d = A["pair"]
            (dr, cr), (da, ca) = d["iou_cruda"], d["iou_forma"]
            ali_es += (
                f" Frente a {short(a)}, {S['main']} sube {sg(dr)} en IoU directa ({ci2(cr)}) y {sg(da)} en la "
                f"de forma ({ci2(ca)}): buena parte de lo que mejora con más datos es la pose. La IoU directa "
                "sigue siendo la métrica principal."
            )
            ali_en += (
                f" Against {short(a)}, {S['main']} gains {sg(dr)} in direct IoU ({ci2(cr)}) and {sg(da)} in shape "
                f"IoU ({ci2(ca)}): much of what improves with more data is the pose. Direct IoU stays the main "
                "metric."
            )
    gen_es = gen_en = ""
    if S["gen"] != S["main"]:
        gen_es = (
            f" Es la corrida {S['gen']}, con las mismas piezas de test que {S['main']}: las corridas de molab no "
            "archivan sus salidas generadas ni sus mallas."
        )
        gen_en = (
            f" This is run {S['gen']}, on the same test parts as {S['main']}: the molab runs do not archive their "
            "generated outputs or meshes."
        )
    tc = S["tc"]
    tok, iou, roll, grid = tc["tok"], tc["iou"], tc["smooth"], tc["grid"]
    peak = int(np.argmax(roll))
    hi90 = tok[iou >= 0.9]
    lo_tail = roll[grid > 300].max() if (grid > 300).any() else float("nan")
    n_cap = int((tc["fail"] >= tc["cap"]).sum())
    n_fail = len(tc["fail"])
    if es:
        data_s = (
            f" Con {S['n_train']} ejemplos ({S['main']}) baja a {n(S['best_val'])}, frente a {n(small)} de la mejor "
            "corrida con menos datos."
            if small is not None
            else ""
        )
        return [
            (
                "Dinámica del entrenamiento.",
                (
                    f"En {S['main']} la entropía cruzada de entrenamiento cae de {n(S['tr0'], 2)} a cerca de {n(S['tr_q'], 2)} "
                    f"en el primer cuarto de época y termina en torno a {n(S['tr_end'], 2)}. La de validación sigue bajando "
                    f"hasta el final y su mínimo ({n(S['best_val'])}) cae en la época {n(S['best_epoch'], 2)} de "
                    f"{n(S['epochs'], 0)}: no hay señales de sobreajuste. Mejor pérdida de validación por corrida: {vals}."
                    f"{data_s}"
                    + (
                        f" La norma del gradiente llega a {n(S['grad_max'], 1)} en el calentamiento y luego se queda "
                        f"cerca de {n(S['grad_med'], 2)};"
                        if np.isfinite(S["grad_max"])
                        else " MLX no registra la norma del gradiente ni la tasa por paso: (c) muestra la tasa del "
                        "calendario configurado;"
                    )
                    + f" la tasa de aprendizaje sigue el calentamiento del 5 % hasta {lr} y el "
                    "decaimiento coseno configurados." + m5_fig1
                ),
            ),
            (
                "Tasa de ejecución e IoU media por corrida.",
                (
                    f"El ajuste convierte un modelo cuyos programas casi nunca corren (ejecuta el {f(S['exec_b'])} en "
                    f"{S['main']}) en uno que ejecuta el {f(S['exec_l'])} de las piezas de test. La IoU media con LoRA sube "
                    f"de {n(R0['iou'])} en {short(first)} a {n(R1['iou'])} en {short(last)}, mientras el modelo original se "
                    "queda en ≈0 en todas. Barras de error: intervalos bootstrap del 95 %; las muestras bajo cada corrida "
                    "son las piezas de test cuya referencia ejecuta. Entre it1 e it4 los intervalos de corridas consecutivas se traslapan, así "
                    "que cada mejora por separado no es significativa; la del ajuste frente al original sí lo es en todas."
                    + m5_fig2
                ),
            ),
            (
                "IoU pareada por pieza de test.",
                (
                    f"En {S['main']} ({S['n']} muestras de test) LoRA mejora {S['better']} piezas, empeora {S['worse']} y empata "
                    f"{S['tie']} ({tie}). La IoU media pasa de {n(S['iou_b'])} a {n(S['iou_l'])} (IC 95 % {ci_l}) y la "
                    f"diferencia pareada es +{n(S['diff'])} ({ci_d}). En (b), la fracción de piezas que alcanza cada umbral: "
                    f"con LoRA el {f(S['ge50'], 0)} llega a 0,5 y el {f(S['ge90'], 0)} a 0,9; el modelo original nunca pasa "
                    f"de {n(S['max_b'], 2)}."
                ),
            ),
            (
                "IoU directa, centrada y de forma.",
                ali_es,
            ),
            (
                f"Resultado de cada pieza de test en {S['oc']['run']}: código válido o falla.",
                (
                    "Cada pieza da código válido (el programa corre y genera un sólido) o falla (todos los errores "
                    f"juntos), en la corrida con todo el conjunto de entrenamiento ({S['oc']['run']}, "
                    f"{num_es(S['oc']['n_train'])} muestras, {S['oc']['n']} piezas de test). El modelo original da "
                    f"código válido solo en el {f(S['oc']['exec_b'], 0)} de las piezas; sus fallas son sobre todo "
                    "llamadas a funciones de CadQuery que no existen "
                    f"({f(S['oc']['share']['base'].get('api', 0), 0)} de las piezas, AttributeError) o mal usadas "
                    f"({f(S['oc']['share']['base'].get('args', 0), 0)}). Con LoRA da código válido en el "
                    f"{f(S['oc']['exec_l'], 0)}; el {f(1 - S['oc']['exec_l'], 0)} que falla son código sin cerrar "
                    f"porque la salida se cortó ({f(S['oc']['share']['lora'].get('syntax', 0), 0)}) y fallas del "
                    f"kernel de OpenCascade ({f(S['oc']['share']['lora'].get('geom', 0), 0)}). McNemar sobre la "
                    f"ejecución: solo el original {S['oc']['only_b']}, solo LoRA {S['oc']['only_l']}, "
                    f"p = {pval(S['oc']['p'], lang)}. Que el código sea válido no quiere decir que la forma sea la "
                    "correcta: eso lo miden las figuras de IoU."
                ),
            ),
            (
                "IoU según la longitud de la salida.",
                (
                    f"En {S['gen']}, la línea es la IoU media, suavizada en escala logarítmica, de los {len(tok)} prompts cuyo "
                    f"programa ejecuta (puntos tenues); las x marcan los {n_fail} que fallan. La IoU "
                    f"llega a su máximo ({n(roll[peak], 2)}) hacia los {n(grid[peak], 0)} tokens y por encima de 300 no "
                    f"pasa de {n(lo_tail, 2)}: las {len(hi90)} reconstrucciones con IoU ≥ 0,9 usan entre "
                    f"{n(hi90.min(), 0)} y {n(hi90.max(), 0)} tokens. Las fallas se agrupan a la derecha y {n_cap} de "
                    f"ellas llegan al tope de {int(tc['cap'])} tokens: salidas truncadas o en bucle. ρ de Spearman entre "
                    f"tokens e IoU de los que ejecutan = {n(S['rho'], 2)}." + gen_es
                ),
            ),
            (
                "Distribución de la IoU de LoRA por corrida (histograma 3D).",
                (
                    f"De {short(first)} a {short(last)} la fracción de piezas con IoU ≥ 0,9 crece de {f(R0['hi'], 0)} a "
                    f"{f(R1['hi'], 0)} y la de IoU < 0,1 baja de {f(R0['lo'], 0)} a {f(R1['lo'], 0)}; entre ambos extremos "
                    "las barras son bajas y parejas. A medida que mejora, el modelo acierta más piezas casi exactas, pero "
                    f"en {short(last)} todavía el {f(R1['lo'], 0)} de las piezas no se parece a la referencia (IoU < 0,1)."
                ),
            ),
            (
                "Renders de Blender: referencia, modelo original y superposición.",
                f"Las {len(S['pieces'])} piezas de test de {S['gen']} en las que el modelo original también "
                "ejecuta, renderizadas con Cycles igual que en la figura siguiente: en la superposición la referencia "
                "es el sólido gris dentro de la salida del original, translúcida (naranja). IoU del original: "
                + ", ".join(n(x["iou_base"], 2) for x in S["pieces"])
                + "; con LoRA: "
                + ", ".join(n(x["iou_lora"], 2) for x in S["pieces"])
                + " (figura siguiente). Las mallas de cada pieza comparten centro y escala, así se ven los errores "
                "de tamaño y de posición. Aun cuando ejecuta, el original no se parece a la referencia; LoRA acierta "
                "mejor la forma, aunque no siempre el tamaño." + gen_es,
            ),
            (
                "Renders de Blender: referencia, LoRA y superposición.",
                (
                    "Las mismas piezas renderizadas con Cycles (cámara ortográfica, marco común). En la superposición la "
                    "referencia es el sólido gris dentro de la predicción de LoRA, translúcida: el azul fuera del gris es "
                    "material de más y el gris que asoma sin azul es material que falta. Con IoU alta las dos coinciden; "
                    "en los casos intermedios la forma general se parece, pero faltan detalles del perfil o cambian el "
                    "tamaño y la posición. La última fila es la misma predicción en la pose de la IoU de "
                    "forma (figura 4), con su valor: la forma coincide con la referencia aunque el modelo la giró."
                    + gen_es
                ),
            ),
            (
                "A100 contra Mac M5 en las mismas piezas (Blender).",
                (
                    f"Las {len(cmp)} piezas que se renderizaron con it4 en la A100 (800 muestras), generadas también "
                    f"con M5-3500 en la Mac M5 (3500 muestras), con el mismo prompt, decodificación greedy y "
                    f"evaluador. IoU con LoRA en la A100: {cmp_a} (media {n(cmp_ma, 2)}); en la M5: {cmp_m} "
                    f"(media {n(cmp_mm, 2)}); la M5 ejecuta en {cmp_ex} de {len(cmp)}. Las dos aciertan el cilindro; "
                    "la M5 corrige el bloque que la A100 pone de canto; en la colisa con dos agujeros acierta el perfil, "
                    "pero la acuesta y la IoU cae. El "
                    "modelo original falla en las mismas piezas en las dos máquinas. Cada máquina tiene su propio "
                    "marco, así que el tamaño aparente puede variar entre filas. Son pocas piezas: la comparación "
                    "con todas las piezas está en las figuras de corridas, al principio de la hoja."
                    + slot_es
                ),
            ),
        ]
    data_s = (
        f" With {S['n_train']} examples ({S['main']}) it drops to {n(S['best_val'])}, against {n(small)} for the best "
        "run with less data."
        if small is not None
        else ""
    )
    return [
        (
            "Training dynamics.",
            (
                f"In {S['main']} the training cross-entropy falls from {n(S['tr0'], 2)} to about {n(S['tr_q'], 2)} within the "
                f"first quarter epoch and ends around {n(S['tr_end'], 2)}. Validation loss keeps decreasing to the end, with "
                f"its minimum ({n(S['best_val'])}) at epoch {n(S['best_epoch'], 2)} of {n(S['epochs'], 0)}: no sign of "
                f"overfitting. Best validation loss per run: {vals}.{data_s}"
                + (
                    f" The gradient norm peaks at {n(S['grad_max'], 1)} during warm-up and then stays near "
                    f"{n(S['grad_med'], 2)};"
                    if np.isfinite(S["grad_max"])
                    else " MLX logs neither the gradient norm nor the per-step learning rate: (c) shows the configured "
                    "schedule;"
                )
                + f" the learning rate follows the configured 5% warm-up to {lr} and cosine decay."
                + m5_fig1
            ),
        ),
        (
            "Execution rate and mean IoU per run.",
            (
                f"Fine-tuning turns a model whose programs almost never run (execution {f(S['exec_b'])} in {S['main']}) "
                f"into one that executes {f(S['exec_l'])} of the test parts. LoRA mean IoU rises from {n(R0['iou'])} in "
                f"{short(first)} to {n(R1['iou'])} in {short(last)}, while the base model stays at ≈0 in every run. Error "
                "bars: 95% bootstrap intervals; the samples under each run are the test parts whose reference executes. From it1 to it4 the "
                "intervals of consecutive runs overlap, so each step on its own is not significant; the gap to the base model is "
                "significant in every run." + m5_fig2
            ),
        ),
        (
            "Paired IoU per test part.",
            (
                f"In {S['main']} ({S['n']} test samples) LoRA is better on {S['better']} parts, worse on {S['worse']} and ties on "
                f"{S['tie']} ({tie}). Mean IoU goes from {n(S['iou_b'])} to {n(S['iou_l'])} (95% CI {ci_l}); the paired "
                f"difference is +{n(S['diff'])} ({ci_d}). Panel (b) gives the share of parts reaching each threshold: "
                f"{f(S['ge50'], 0)} reach 0.5 and {f(S['ge90'], 0)} reach 0.9 with LoRA, while the base model never "
                f"exceeds {n(S['max_b'], 2)}."
            ),
        ),
        (
            "Direct, centered and shape IoU.",
            ali_en,
        ),
        (
            f"Outcome of every test part in {S['oc']['run']}: valid code or failure.",
            (
                "Each part yields valid code (the program runs and builds a solid) or fails (all errors together), "
                f"in the run with the whole training set ({S['oc']['run']}, {num_en(S['oc']['n_train'])} samples, "
                f"{S['oc']['n']} test parts). The base model yields valid code on only {f(S['oc']['exec_b'], 0)} of "
                "the parts; its failures are mostly calls to CadQuery functions that do not exist "
                f"({f(S['oc']['share']['base'].get('api', 0), 0)} of the parts, AttributeError) or misused ones "
                f"({f(S['oc']['share']['base'].get('args', 0), 0)}). With LoRA {f(S['oc']['exec_l'], 0)} yield valid "
                f"code; the {f(1 - S['oc']['exec_l'], 0)} that fail are unclosed code from truncated outputs "
                f"({f(S['oc']['share']['lora'].get('syntax', 0), 0)}) and OpenCascade kernel failures "
                f"({f(S['oc']['share']['lora'].get('geom', 0), 0)}). McNemar on execution: only base "
                f"{S['oc']['only_b']}, only LoRA {S['oc']['only_l']}, p = {pval(S['oc']['p'], lang)}. Valid code "
                "does not mean the right shape: that is what the IoU figures measure."
            ),
        ),
        (
            "IoU by output length.",
            (
                f"In {S['gen']}, the line is the mean IoU, smoothed on a log scale, of the {len(tok)} prompts whose "
                f"program executes (faint dots); the crosses mark the {n_fail} that fail. IoU peaks "
                f"({n(roll[peak], 2)}) around {n(grid[peak], 0)} tokens and above 300 it stays below {n(lo_tail, 2)}: "
                f"the {len(hi90)} reconstructions with IoU ≥ 0.9 use between {n(hi90.min(), 0)} and "
                f"{n(hi90.max(), 0)} tokens. Failures cluster on the right and {n_cap} of them hit the "
                f"{int(tc['cap'])}-token cap: truncated or looping outputs. Spearman ρ between tokens and IoU of "
                f"executing programs = {n(S['rho'], 2)}." + gen_en
            ),
        ),
        (
            "Distribution of LoRA IoU per run (3D histogram).",
            (
                f"From {short(first)} to {short(last)} the share of parts with IoU ≥ 0.9 grows from {f(R0['hi'], 0)} to "
                f"{f(R1['hi'], 0)} and the share with IoU < 0.1 falls from {f(R0['lo'], 0)} to {f(R1['lo'], 0)}; between "
                "the extremes the bars are low and even. As it improves the model gets more parts almost exactly right, "
                f"but in {short(last)} {f(R1['lo'], 0)} of the parts still bear no resemblance to the reference (IoU < 0.1)."
            ),
        ),
        (
            "Blender renders: reference, base model and overlay.",
            f"The {len(S['pieces'])} test parts of {S['gen']} on which the base model also executes, to compare "
            "rendered with Cycles as in the next figure: in the overlay the reference is the solid gray inside the "
            "translucent (orange) base output. Base IoU: "
            + ", ".join(n(x["iou_base"], 2) for x in S["pieces"])
            + "; LoRA: "
            + ", ".join(n(x["iou_lora"], 2) for x in S["pieces"])
            + " (next figure). The meshes of each part share centre and scale, so size and position errors are "
            "visible. Even when it executes, the base model does not resemble the reference; LoRA gets the shape "
            "closer, though not always the size." + gen_en,
        ),
        (
            "Blender renders: reference, LoRA and overlay.",
            (
                "Same parts rendered with Cycles (orthographic camera, shared frame). In the overlay the reference is the "
                "solid gray inside the translucent LoRA prediction: blue outside the gray is extra material, and gray "
                "showing without blue is missing material. At high IoU both coincide; in the intermediate cases the "
                "overall shape is similar, but profile details are missing or size and position change. The last "
                "row is the same prediction in the pose of the shape IoU (figure 4), with its value: the shape "
                "matches the reference although the model turned it." + gen_en
            ),
        ),
        (
            "A100 versus Mac M5 on the same parts (Blender).",
            (
                f"The {len(cmp)} parts rendered for it4 on the A100 (800 samples), also generated by M5-3500 on the "
                "Mac M5 (3500 samples), with the same prompt, greedy decoding and evaluator. LoRA IoU on the A100: "
                f"{cmp_a} (mean {n(cmp_ma, 2)}); on the M5: {cmp_m} (mean {n(cmp_mm, 2)}); the M5 executes on "
                f"{cmp_ex} of {len(cmp)}. Both get the cylinder right; the M5 fixes the block the A100 lays on its "
                "side; on the slot with two holes it gets the profile but lays it flat, so IoU drops. The base model fails on the same parts on both machines. "
                "Each machine has its own frame, so apparent size may differ between rows. These are few parts: "
                "the comparison over all parts is in the per-run figures at the top of the sheet."
                + slot_en
            ),
        ),
    ]


# --------------------------------------------------------------------------- composición


def font(
    bold: bool = False, italic: bool = False, size: int = 40
) -> ImageFont.FreeTypeFont:
    names = {
        (False, False): ["times.ttf", "STIXGeneral.ttf"],
        (True, False): ["timesbd.ttf", "STIXGeneralBol.ttf"],
        (False, True): ["timesi.ttf", "STIXGeneralItalic.ttf"],
    }[(bold, italic)]
    for n in names:
        for d in (
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            Path(matplotlib.get_data_path()) / "fonts/ttf",
        ):
            if (d / n).exists():
                return ImageFont.truetype(str(d / n), size)
    return ImageFont.truetype(font_manager.findfont("serif"), size)


def caption_block(head: str, body: str, width: int) -> Image.Image:
    """Pie de figura: la cabecera en negrita y el análisis en redonda, cortados al ancho dado.

    Cada palabra se mide con su propia fuente, así la negrita no desborda la primera línea.
    """
    f_bold, f_body = font(True, size=46), font(size=42)
    meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    words = [(w, f_bold) for w in head.split()] + [(w, f_body) for w in body.split()]
    lines, cur, x = [], [], 0.0
    for w, fnt in words:
        wl = meas.textlength(w, font=fnt)
        sp = meas.textlength(" ", font=fnt) if cur else 0
        if cur and x + sp + wl > width:
            lines.append(cur)
            cur, x, sp = [], 0.0, 0
        cur.append((x + sp, w, fnt))
        x += sp + wl
    lines.append(cur)
    lh = 58
    img = Image.new("RGB", (width, lh * len(lines) + 16), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        for x0, w, fnt in line:
            d.text(
                (x0, 6 + i * lh),
                w,
                font=fnt,
                fill="black" if fnt is f_bold else "#222222",
            )
    return img


def glossary(S: dict, lang: str) -> list[tuple[str, str]]:
    names = list(S["runs"])
    a100 = [k for k in names if not k.startswith("m5-") and not is_molab(k)]
    ml = [k for k in names if is_molab(k)]
    m5 = [k for k in names if k.startswith("m5-")]
    k = len(a100)
    sizes = ", ".join(f"{short(r)}: {S['runs'][r]['n_train']}" for r in a100)
    m5_es = m5_en = None
    if m5:
        m5_es = (
            f"{', '.join(short(r) for r in m5)}:",
            (
                f"réplicas de it2 en una Mac M5 con MLX, mismos datos e hiperparámetros, con "
                f"{' y '.join(str(S['runs'][r]['n_train']) for r in m5)} muestras de entrenamiento."
            ),
        )
        m5_en = (
            f"{', '.join(short(r) for r in m5)}:",
            (
                f"replicas of it2 on a Mac M5 with MLX, same data and hyperparameters, with "
                f"{' and '.join(str(S['runs'][r]['n_train']) for r in m5)} training samples."
            ),
        )
    if lang == "es":
        return [
            (
                "Muestras:",
                (
                    "piezas (pares descripción–código CadQuery) de un conjunto. En test solo cuentan las piezas "
                    "cuya referencia ejecuta; en entrenamiento, los ejemplos usados en el ajuste."
                ),
            ),
            (
                f"it1–it{k}:",
                (
                    f"corridas sucesivas del pipeline en la A100. Muestras de "
                    f"entrenamiento: {sizes}. {S['main']} es la corrida principal."
                ),
            ),
            *([m5_es] if m5_es else []),
            *(
                [
                    (
                        f"{', '.join(short(r) for r in ml)}:",
                        "corridas en molab (GPU RTX PRO 6000, PEFT como la A100) con "
                        + " y ".join(
                            f"{S['runs'][r]['n_train']:,}".replace(",", " ") for r in ml
                        )
                        + " muestras; la mayor es todo el conjunto de entrenamiento filtrado, 1 época.",
                    )
                ]
                if ml
                else []
            ),
            ("Modelo original:", f"{S['model']} sin ajustar."),
            (
                "LoRA:",
                f"ajuste fino de bajo rango (r = {S['rank']}, α = 2r) sobre las proyecciones de atención y MLP.",
            ),
            (
                "Ejecuta:",
                "el programa generado corre sin error y produce un sólido válido.",
            ),
            (
                "IoU:",
                (
                    "intersección sobre unión volumétrica entre el sólido generado y el de referencia; 1 = idénticos, "
                    "0 = sin solape. Un programa que no ejecuta cuenta como 0."
                ),
            ),
            (
                "Entropía cruzada:",
                "pérdida media por token, calculada solo sobre los tokens del código.",
            ),
            (
                "Época / paso:",
                (
                    f"época, una pasada por todas las muestras de entrenamiento; paso, una actualización del "
                    f"optimizador (lote efectivo de {S['eff_batch']})."
                ),
            ),
            (
                "Tokens generados:",
                f"longitud de la salida del modelo; tope de generación de {int(S['tc']['cap'])}.",
            ),
            (
                "IoU media suavizada:",
                (
                    "promedio ponderado de la IoU de los prompts cercanos en número de tokens (núcleo gaussiano en "
                    "escala logarítmica); es la línea de la figura 5."
                ),
            ),
            (
                "IC 95 %:",
                "intervalo de confianza del 95 % por bootstrap (10 000 remuestreos).",
            ),
            (
                "McNemar:",
                "prueba exacta sobre las piezas en que solo uno de los dos modelos ejecuta.",
            ),
            ("ρ de Spearman:", "correlación de rangos entre dos variables, de −1 a 1."),
            ("τ:", "umbral de IoU de la figura 3(b)."),
            ("OCC:", "OpenCascade, el kernel geométrico sobre el que corre CadQuery."),
        ]
    return [
        (
            "Samples:",
            (
                "parts (description–CadQuery code pairs) in a set. In test only parts whose reference executes "
                "count; in training, the examples used for fine-tuning."
            ),
        ),
        (
            f"it1–it{k}:",
            (
                f"successive pipeline runs on the A100. Training samples: {sizes}. "
                f"{S['main']} is the main run."
            ),
        ),
        *([m5_en] if m5_en else []),
        *(
            [
                (
                    f"{', '.join(short(r) for r in ml)}:",
                    "runs on molab (RTX PRO 6000 GPU, PEFT as on the A100) with "
                    + " and ".join(num_en(S["runs"][r]["n_train"]) for r in ml)
                    + " samples; the largest is the whole filtered training set, 1 epoch.",
                )
            ]
            if ml
            else []
        ),
        ("Base model:", f"{S['model']} without fine-tuning."),
        (
            "LoRA:",
            f"low-rank fine-tuning (r = {S['rank']}, α = 2r) of the attention and MLP projections.",
        ),
        (
            "Executes:",
            "the generated program runs without error and yields a valid solid.",
        ),
        (
            "IoU:",
            (
                "volumetric intersection over union between the generated and the reference solid; 1 = identical, "
                "0 = no overlap. A program that does not execute counts as 0."
            ),
        ),
        ("Cross-entropy:", "mean loss per token, computed on the code tokens only."),
        (
            "Epoch / step:",
            (
                f"epoch, one pass over all training samples; step, one optimizer update (effective batch "
                f"of {S['eff_batch']})."
            ),
        ),
        (
            "Generated tokens:",
            f"length of the model output; generation cap of {int(S['tc']['cap'])}.",
        ),
        (
            "Smoothed mean IoU:",
            (
                "weighted average of the IoU of prompts with a similar token count (Gaussian kernel on a log scale); "
                "the line in figure 5."
            ),
        ),
        ("95% CI:", "95% bootstrap confidence interval (10,000 resamples)."),
        (
            "McNemar:",
            "exact test on the parts where only one of the two models executes.",
        ),
        ("Spearman ρ:", "rank correlation between two variables, from −1 to 1."),
        ("τ:", "IoU threshold in figure 3(b)."),
        ("OCC:", "OpenCascade, the geometry kernel underneath CadQuery."),
    ]


def glossary_block(S: dict, lang: str, width: int, gap: int) -> Image.Image:
    """Glosario en dos columnas, término en negrita y definición en redonda."""
    entries = glossary(S, lang)
    colw = (width - gap) // 2
    blocks = [caption_block(term, desc, colw) for term, desc in entries]
    half = (len(blocks) + 1) // 2
    cols = [blocks[:half], blocks[half:]]
    title_h = 90
    h = title_h + max(sum(b.height + 6 for b in c) for c in cols)
    img = Image.new("RGB", (width, h), "white")
    d = ImageDraw.Draw(img)
    d.text(
        (0, 0),
        "Glosario" if lang == "es" else "Glossary",
        font=font(True, size=56),
        fill="black",
    )
    for ci, c in enumerate(cols):
        y = title_h
        for b in c:
            img.paste(b, (ci * (colw + gap), y))
            y += b.height + 6
    return img


def build(
    lang: str,
    run: str | None = None,
    include_smoke: bool = False,
    gen: str | None = None,
) -> Path:
    runs = load_runs(include_smoke)
    main = run or default_main(runs)
    gen = gen or default_gen(runs, main)
    S = stats(runs, main, gen)
    caps = captions(S, lang)
    src = OUT / lang
    items = [(i, name) for i, name in enumerate(FIGS) if (src / f"{name}.png").exists()]

    def best(name: str) -> Path:  # la versión de alta resolución si existe
        hi = src / "hires" / f"{name}.png"
        return hi if hi.exists() else src / f"{name}.png"

    imgs = {name: Image.open(best(name)).convert("RGB") for _, name in items}
    cell = max(im.width for im in imgs.values())
    pad, gap = 70, 90
    label = "Figure" if lang == "en" else "Figura"
    blocks = []
    for k, (i, name) in enumerate(items):
        title, body = caps[i]
        cap = caption_block(f"{label} {k + 1}. {title}", body, cell)
        blocks.append((imgs[name], cap))
    rows = [blocks[k : k + 2] for k in range(0, len(blocks), 2)]
    row_h = [max(im.height + 40 + cap.height for im, cap in r) for r in rows]
    W = 2 * cell + 2 * pad + gap
    gloss = glossary_block(S, lang, W - 2 * pad, gap)
    head_h = 200 + gloss.height + 80
    H = head_h + sum(row_h) + gap * (len(rows) - 1) + 2 * pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    title = (
        "Text-to-CadQuery: figures for the paper"
        if lang == "en"
        else "Text-to-CadQuery: figuras del artículo"
    )
    sub = (
        f"Main run {S['main']} ({S['n']} test samples, {S['n_train']} training samples)"
        + (f"; figures 5, 7 and 8: {S['gen']}" if S["gen"] != S["main"] else "")
        + "; runs: "
        f"{', '.join(short(k) for k in runs)}. Generated {datetime.now():%Y-%m-%d %H:%M}. Two-column figures at "
        "300 dpi; one-column ones exported at the same pixel width (≈610 dpi). No rescaling."
        if lang == "en"
        else f"Corrida principal {S['main']} ({S['n']} muestras de test, {S['n_train']} de entrenamiento)"
        + (f"; figuras 5, 7 y 8: {S['gen']}" if S["gen"] != S["main"] else "")
        + "; corridas: "
        f"{', '.join(short(k) for k in runs)}. Generada {datetime.now():%Y-%m-%d %H:%M}. Figuras de dos columnas a "
        "300 dpi; las de una columna, exportadas al mismo ancho en píxeles (≈610 dpi). Sin reescalar."
    )
    d.text((pad, pad), title, font=font(True, size=72), fill="black")
    d.text((pad, pad + 100), sub, font=font(size=42), fill="#555555")
    sheet.paste(gloss, (pad, pad + 200))
    y = head_h + pad
    for r, h in zip(rows, row_h):
        for c, (im, cap) in enumerate(r):
            x0 = pad + c * (cell + gap)
            d.rectangle(
                [x0 - 20, y - 20, x0 + cell + 20, y + h + 10],
                outline="#D0D0D0",
                width=3,
            )
            sheet.paste(
                im,
                (
                    x0 + (cell - im.width) // 2,
                    y + (h - 40 - cap.height - im.height) // 2,
                ),
            )
            sheet.paste(cap, (x0, y + h - cap.height))
        y += h + gap
    png = src / f"contact_sheet_{lang}.png"
    sheet.save(png, optimize=True)
    sheet.save(src / f"contact_sheet_{lang}.pdf", resolution=300)
    print(f"  {png.name} ({W}×{H} px) y .pdf")
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("en", "es", "all"), default="all")
    ap.add_argument("--run")
    ap.add_argument("--gen-run", help="corrida de las figuras 5, 7 y 8")
    ap.add_argument("--include-smoke", action="store_true")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    for lang in ("en", "es") if args.lang == "all" else (args.lang,):
        path = build(lang, args.run, args.include_smoke, args.gen_run)
        if args.open and hasattr(os, "startfile"):
            os.startfile(path)


if __name__ == "__main__":
    main()
