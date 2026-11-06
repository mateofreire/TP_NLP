"""Genera los sets de evaluación fijos (correr una sola vez y commitear eval_sets/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tasks import build_all  # noqa: E402

if __name__ == "__main__":
    sets = build_all()
    for name, ex in sets.items():
        e = ex[0]
        print(f"\n--- {name} (ejemplo) ---\n{e['prompt']}  ->  {e['answer']!r}   distractores: {e['distractors']}")
