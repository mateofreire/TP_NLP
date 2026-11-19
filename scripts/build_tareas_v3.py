"""Arma task_sets_v3/ desde task_sets/ (ver src/tareas_v3.py). Baja los datasets de HF.

Uso:
    python scripts/build_tareas_v3.py
Chequea que los ids sean los mismos y que, en las tareas cuyo formato no cambió, el prompt
sea idéntico al de la versión 2.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import tasks as T  # noqa: E402
from src.tareas_v3 import TASK_DIR_V3, build_v3  # noqa: E402

SAME_FORMAT = {"sciq", "arc_easy", "medmcqa", "gsm8k", "aqua_rat", "humaneval", "mbpp", "hellaswag", "lambada"}

if __name__ == "__main__":
    for name in T.TASKS:
        old = T.load_task(name)
        hf, config, _, _, _ = T.SOURCES[name]
        split = old[0]["id"].split("-")[-2]
        ds = T._load_hf(hf, config, split)
        new, n_shots = build_v3(name, ds, old)
        assert [e["id"] for e in new] == [e["id"] for e in old]
        assert all(a["answer"] == b["answer"] for a, b in zip(new, old))
        same = sum(a["prompt"] == b["prompt"] for a, b in zip(new, old))
        if name in SAME_FORMAT:
            assert same == len(old), f"{name}: {same} de {len(old)} prompts iguales a la v2"
        T.save_task(name, new, {"desde": "task_sets (v2)", "few-shot": n_shots, "n": len(new),
                                "prompts iguales a v2": same}, task_dir=TASK_DIR_V3)
        print(f"{name}: {len(new)} ejemplos | {n_shots} resueltos | prompts iguales a v2: {same}", flush=True)
