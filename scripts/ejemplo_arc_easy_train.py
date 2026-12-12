"""Arma el .jsonl de ejemplo para el selector: ARC-Easy (split train) con el formato de las tareas.

Uso:
    python scripts/ejemplo_arc_easy_train.py data/selector/arc_easy_train.jsonl
    python -m comandos agregar candidata arc_easy_train data/selector/arc_easy_train.jsonl

El split train no se usó en el TP científico (las tareas usan test/validation); los textos que
compartan 13-gramas con las tareas de evaluación se descartan al agregar la candidata.
"""
import json
import sys
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tareas_v3 import FMT  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/selector/arc_easy_train.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
n = 0
with open(out, "w", encoding="utf-8") as f:
    for r in ds:
        try:
            p, a = FMT["arc_easy"](r)
        except (KeyError, ValueError, IndexError):
            continue
        f.write(json.dumps({"prompt": p, "answer": a}, ensure_ascii=False) + "\n")
        n += 1
print(f"{n} ejemplos en {out}")
