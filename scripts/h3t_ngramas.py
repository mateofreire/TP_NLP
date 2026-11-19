"""H3 de transferencia entre tareas: predicción barata por n-gramas, ANTES de entrenar.

Uso:
    python scripts/h3t_ngramas.py

P0[A, B] = proporción de las secuencias distintas de 4 tokens de la tarea B (mitad A de
task_sets_v3; solo la pregunta y la respuesta, sin los ejemplos resueltos del prompt)
que aparecen al menos una vez en los datos de entrenamiento de A (data/h3t/<A>_train.npy).
No usa el modelo ni gradientes: es contar coincidencias de texto.
Salida: results/h3t/prediccion_ngramas.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA, OUT = Path("data/h3t"), Path("results/h3t")
TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
N = 4


def hashes(ids):
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) < N:
        return np.array([], dtype=np.int64)
    h = np.zeros(len(ids) - N + 1, dtype=np.int64)
    for k in range(N):
        h = h * 1_000_003 + ids[k:len(ids) - N + 1 + k]
    return h


if __name__ == "__main__":
    from transformers import AutoTokenizer

    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import TASKS, load_task
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    ev = {}
    for b in TASKS:
        hs = [hashes(tok(e["prompt"].split("\n\n")[-1] + e["answer"])["input_ids"])
              for e in load_task(b, half="A", task_dir=TASK_DIR_V3)]
        ev[b] = np.unique(np.concatenate(hs))
    P0 = {}
    for a in TRAIN:
        tr = np.load(DATA / f"{a}_train.npy")
        pool = np.unique(np.concatenate([hashes(s) for s in tr]))
        P0[a] = {b: float(np.isin(ev[b], pool).mean()) for b in TASKS}
        print(a, {b: round(v, 3) for b, v in P0[a].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(P0).T.loc[TRAIN, TASKS].to_csv(OUT / "prediccion_ngramas.csv")
