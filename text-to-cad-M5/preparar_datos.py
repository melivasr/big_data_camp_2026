"""Convierte Text-to-CadQuery (input/output) al formato de completions de mlx_lm.

Uso:
    python preparar_datos.py                 # lee data/raw/ y escribe data/{train,valid,test}.jsonl
    python preparar_datos.py <dir_raw> <dir_salida>
"""

import json
import re
import sys
from pathlib import Path

EXPORT_RE = re.compile(
    r'^\s*cq\.exporters\.export\(result,\s*"\./stlcq/(\d+)/(\d+)\.stl"\)\s*$'
)
SPLITS = {
    "train": "train",
    "val": "valid",
    "test": "test",
}  # nombre HF -> nombre mlx_lm


def clean(code: str) -> tuple[str, str | None]:
    """Quita la línea de exportación; devuelve (código, uid o None)."""
    uid, kept = None, []
    for line in code.splitlines():
        m = EXPORT_RE.match(line)
        if m:
            uid = f"{m.group(1)}/{m.group(2)}"
        else:
            kept.append(line)
    return "\n".join(kept).strip() + "\n", uid


BASE = Path(__file__).parent / "data"
raw = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "raw"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else BASE
out.mkdir(parents=True, exist_ok=True)
for hf_name, mlx_name in SPLITS.items():
    n = no_export = empty = 0
    uids = []
    with (
        open(raw / f"data_{hf_name}.jsonl", encoding="utf-8") as src,
        open(out / f"{mlx_name}.jsonl", "w", encoding="utf-8") as dst,
    ):
        for line in src:
            row = json.loads(line)
            prompt, code = row["input"].strip(), row["output"]
            completion, uid = clean(code)
            if not prompt or "result" not in completion:
                empty += 1
                continue
            no_export += uid is None
            uids.append(uid or "")
            dst.write(
                json.dumps(
                    {"prompt": prompt, "completion": completion}, ensure_ascii=False
                )
                + "\n"
            )
            n += 1
    (out / f"{mlx_name}_uids.txt").write_text("\n".join(uids) + "\n", encoding="utf-8")
    print(
        f"{mlx_name:6s} filas={n:7d}  sin_linea_export={no_export}  descartadas={empty}"
    )
