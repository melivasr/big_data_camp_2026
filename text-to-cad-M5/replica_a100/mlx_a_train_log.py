"""Convierte el log de mlx_lm.lora al train_log.json que lee figures.py (formato log_history de HF)."""

import json
import re
import sys
from pathlib import Path

log, salida, segundos = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
N_TRAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 400
STEPS_EPOCH = int(sys.argv[5]) if len(sys.argv) > 5 else 25
BATCH, ACCUM = 2, 8
txt = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="ignore")).replace("\r", "\n")
hist = []
for it, val in re.findall(r"^\s*(\d+)\s+val\s+([\d.]+)", txt, flags=re.MULTILINE):
    hist.append(
        {
            "step": int(it) // ACCUM,
            "iter": int(it),
            "epoch": int(it) * BATCH / N_TRAIN,
            "eval_loss": float(val),
        }
    )
for it, loss in re.findall(
    r"^\s*(\d+)\s+([\d.]+)\s+[▲▼=]?\s*\d", txt, flags=re.MULTILINE
):
    hist.append(
        {
            "step": int(it) // ACCUM,
            "epoch": int(it) * BATCH / N_TRAIN,
            "loss": float(loss),
        }
    )
hist.sort(key=lambda h: (h["epoch"], "eval_loss" in h))
ev = [h for h in hist if "eval_loss" in h and h["iter"] > 1]
best = min(ev, key=lambda h: h["eval_loss"])
salida.write_text(
    json.dumps(
        {
            "train_seconds": segundos,
            "n_train": N_TRAIN,
            "n_val": 50,
            "steps_per_epoch": STEPS_EPOCH,
            "best_checkpoint": f"iter {best['iter']}",
            "best_eval_loss": best["eval_loss"],
            "args": {
                "backend": "mlx",
                "epochs": 2,
                "lr": 2e-4,
                "batch_size": BATCH,
                "grad_accum": ACCUM,
                "rank": 16,
            },
            "log_history": hist,
        },
        indent=1,
    ),
    encoding="utf-8",
)
print(
    f"{len(hist)} registros; mejor val {best['eval_loss']:.4f} en la iteración {best['iter']}"
)
