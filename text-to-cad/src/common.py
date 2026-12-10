"""Utilidades compartidas: rutas, lectura y escritura de JSONL."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # text-to-cad/
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"

SPLIT_FILES = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_split(split: str, data_dir: str | Path = DATA) -> list[dict]:
    """Filas {uid, messages} que escribe preprocessing.py."""
    return read_jsonl(Path(data_dir) / SPLIT_FILES[split])


def reference_code(row: dict) -> str:
    return next(m["content"] for m in row["messages"] if m["role"] == "assistant")


def prompt_messages(row: dict) -> list[dict]:
    """System + user, sin la respuesta."""
    return [m for m in row["messages"] if m["role"] != "assistant"]
