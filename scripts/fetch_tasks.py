"""Descarga y formatea las 10 tareas a task_sets/<tarea>.jsonl.

Uso:
    python scripts/fetch_tasks.py              # descarga las que falten
    python scripts/fetch_tasks.py --show       # solo muestra un ejemplo de cada una

Segundo experimento de H2: requiere que los ejemplos del primer experimento
estén en task_sets_v1/ (para excluirlos). Ver EXPERIMENTOS.md.

IMPORTANTE: revisá el ejemplo que imprime cada tarea. El prompt y la respuesta
tienen que tener sentido; la pérdida se calcula solo sobre la respuesta.
task_sets/ se commitea (son variables fijas del experimento).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tasks import (TASK_DIR, TASKS, V1_DIR, build_task, load_info,  # noqa: E402
                       load_task, save_task)


def show(name):
    ex, info = load_task(name), load_info().get(name, {})
    e = ex[0]
    n_a = sum(x["half"] == "A" for x in ex)
    print(f"\n{'=' * 70}\n{name}: {len(ex)} ejemplos (A={n_a}, B={len(ex) - n_a}) | "
          f"split={info.get('split')} | nuevos={info.get('ejemplos nuevos')} | "
          f"few-shot={info.get('few-shot')}\n{'-' * 70}")
    print(f"PROMPT (últimos 500 caracteres):\n{e['prompt'][-500:]}")
    print(f"{'-' * 70}\nRESPUESTA (primeros 300 caracteres):\n{e['answer'][:300]!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=TASKS, choices=TASKS)
    ap.add_argument("--n-max", type=int, default=500)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if not args.show and not V1_DIR.exists():
        print(f"AVISO: no existe {V1_DIR}/. No se van a excluir los ejemplos del primer "
              f"experimento. Si ya lo corriste, mové task_sets/ a {V1_DIR}/ antes de seguir.")
    for name in args.only:
        path = TASK_DIR / f"{name}.jsonl"
        if not args.show and not path.exists():
            print(f"{name}: descargando...")
            examples, info = build_task(name, n_max=args.n_max)
            save_task(name, examples, info)
        if path.exists():
            show(name)
        else:
            print(f"{name}: no existe todavía (correr sin --show)")
