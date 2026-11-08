"""Descarga y formatea las 10 tareas a task_sets/<tarea>.jsonl.

Uso:
    python scripts/fetch_tasks.py              # descarga las que falten
    python scripts/fetch_tasks.py --show       # solo muestra un ejemplo de cada una

IMPORTANTE: revisá el ejemplo que imprime cada tarea. El prompt y la respuesta
tienen que tener sentido; la pérdida se calcula solo sobre la respuesta.
task_sets/ se commitea (son variables fijas del experimento).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tasks import TASK_DIR, TASKS, build_task, load_task, save_task  # noqa: E402


def show(name):
    ex = load_task(name)
    e = ex[0]
    n_a = sum(x["half"] == "A" for x in ex)
    print(f"\n{'=' * 70}\n{name}: {len(ex)} ejemplos (A={n_a}, B={len(ex) - n_a})\n{'-' * 70}")
    print(f"PROMPT (últimos 400 caracteres):\n{e['prompt'][-400:]}")
    print(f"{'-' * 70}\nRESPUESTA (primeros 300 caracteres):\n{e['answer'][:300]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=TASKS, choices=TASKS)
    ap.add_argument("--n-max", type=int, default=500)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    for name in args.only:
        path = TASK_DIR / f"{name}.jsonl"
        if not args.show and not path.exists():
            print(f"{name}: descargando...")
            save_task(name, build_task(name, n_max=args.n_max))
        if path.exists():
            show(name)
        else:
            print(f"{name}: no existe todavía (correr sin --show)")
