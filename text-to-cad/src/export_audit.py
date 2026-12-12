"""
Junta todas las corridas archivadas en results/runs/<corrida>/ en tres CSV para el tablero de auditoría:

  results/audit/corridas.csv     una fila por corrida: configuración, duraciones y resumen
  results/audit/iteraciones.csv  una fila por iteración de entrenamiento: loss, eval_loss, grad_norm, lr
  results/audit/piezas.csv       una fila por pieza evaluada y modelo: ejecuta, IoU, error, código generado

  python export_audit.py
"""

import csv
import json
from pathlib import Path

from common import RESULTS, read_jsonl

MAX_CODE = 1500  # caracteres del código generado que se guardan por pieza


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def iteraciones(run: str, d: Path) -> list[dict]:
    f = d / "train_log.json"
    if not f.exists():
        return []
    by_step: dict[int, dict] = {}
    for h in json.loads(f.read_text(encoding="utf-8"))["log_history"]:
        if "step" not in h:
            continue
        r = by_step.setdefault(h["step"], {"corrida": run, "paso": h["step"]})
        r["epoca"] = round(h.get("epoch", r.get("epoca", 0)), 4)
        for src, dst in (
            ("loss", "loss_train"),
            ("eval_loss", "loss_val"),
            ("grad_norm", "grad_norm"),
            ("learning_rate", "lr"),
        ):
            if src in h:
                r[dst] = h[src]
    keys = (
        "loss_train",
        "loss_val",
    )  # descarta el resumen final de Trainer, que no es una iteración
    return [by_step[k] for k in sorted(by_step) if any(x in by_step[k] for x in keys)]


def piezas(run: str, d: Path) -> list[dict]:
    rows = []
    for split in ("test", "val"):
        f = d / f"metrics_{split}.csv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            metrics = list(csv.DictReader(fh))
        tags = (
            sorted({k.split("_", 1)[1] for k in metrics[0] if k.startswith("ejecuta_")})
            if metrics
            else []
        )
        for tag in tags:
            g = d / f"{split}_{tag}.jsonl"
            gen = {x["uid"]: x for x in read_jsonl(g)} if g.exists() else {}
            for m in metrics:
                out = gen.get(m["uid"], {})
                rows.append(
                    {
                        "corrida": run,
                        "split": split,
                        "modelo": tag,
                        "uid": m["uid"],
                        "ejecuta": int(m[f"ejecuta_{tag}"]),
                        "iou": _num(m[f"iou_{tag}"]),
                        "error": m[f"error_{tag}"],
                        "tokens": out.get("n_tokens"),
                        "codigo": (out.get("output") or "")[:MAX_CODE],
                    }
                )
    return rows


def corrida(run: str, d: Path, its: list[dict], pzs: list[dict]) -> dict:
    meta = (
        json.loads((d / "run.json").read_text(encoding="utf-8"))
        if (d / "run.json").exists()
        else {}
    )
    log = (
        json.loads((d / "train_log.json").read_text(encoding="utf-8"))
        if (d / "train_log.json").exists()
        else {}
    )
    dur = {}
    if (d / "duraciones.csv").exists():
        with open(d / "duraciones.csv", encoding="utf-8") as fh:
            dur = {r["paso"]: int(r["segundos"]) for r in csv.DictReader(fh)}
    row = {
        "corrida": run,
        "modelo": meta.get("modelo"),
        "commit": meta.get("commit"),
        "n_train": meta.get("n_train", log.get("n_train")),
        "n_val": meta.get("n_val", log.get("n_val")),
        "n_test": meta.get("n_test"),
        "epocas": meta.get("epocas"),
        "iteraciones": len(its),
        "mejor_loss_val": log.get("best_eval_loss"),
        "min_entrenamiento": round(log["train_seconds"] / 60, 2)
        if "train_seconds" in log
        else None,
        "min_total": round(sum(dur.values()) / 60, 2) if dur else None,
    }
    for tag in ("base", "lora"):
        sel = [p for p in pzs if p["split"] == "test" and p["modelo"] == tag]
        if sel:
            row[f"ejecuta_{tag}"] = round(sum(p["ejecuta"] for p in sel) / len(sel), 4)
            row[f"iou_{tag}"] = round(sum(p["iou"] or 0.0 for p in sel) / len(sel), 4)
    return row


def write(rows: list[dict], path: Path) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    runs_dir = RESULTS / "runs"
    out = RESULTS / "audit"
    out.mkdir(parents=True, exist_ok=True)
    all_c, all_i, all_p = [], [], []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        its, pzs = iteraciones(d.name, d), piezas(d.name, d)
        all_i += its
        all_p += pzs
        all_c.append(corrida(d.name, d, its, pzs))
    write(all_c, out / "corridas.csv")
    write(all_i, out / "iteraciones.csv")
    write(all_p, out / "piezas.csv")
    print(
        f"{len(all_c)} corridas, {len(all_i)} iteraciones, {len(all_p)} piezas -> {out}"
    )


if __name__ == "__main__":
    main()
