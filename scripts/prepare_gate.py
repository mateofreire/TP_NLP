"""Datos para la condición del issue #4: entrenar con ejemplos de la tarea (split de
entrenamiento), en el mismo formato que la evaluación (tareas/v3/, sin ejemplos resueltos).

Uso:
    python scripts/prepare_gate.py
Cada ejemplo es prompt + respuesta; se concatenan separados por fin de texto y se
empaquetan en secuencias de 512 tokens, como el texto de los subdominios. Se descartan
los ejemplos que comparten un 13-grama con cualquier ejemplo de evaluación (todas las
tareas, ambas mitades). El 10% final (máximo 200 secuencias) queda reservado para la curva.
Salida: data/gate/<tarea>_train.npy, <tarea>_eval.npy, prep.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src import tasks as T  # noqa: E402
from src.h3_train import pack_domain, task_ngrams  # noqa: E402
from src.tareas_v3 import FMT, TASK_DIR_V3  # noqa: E402

OUT = Path("data/gate")
TRAIN_SPLIT = {"sciq": "train", "arc_easy": "train"}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    evals = [e for t in T.TASKS for e in T.load_task(t, task_dir=TASK_DIR_V3)]
    grams = task_ngrams(tok, evals)
    info = {}
    for name, split in TRAIN_SPLIT.items():
        hf, config, *_ = T.SOURCES[name]
        ds = T._load_hf(hf, config, split)
        docs = []
        for r in ds:
            try:
                p, a = FMT[name](r)
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            docs.append({"text": p + a})
        chunks, st = pack_domain(tok, docs, grams, name)
        n_eval = min(200, len(chunks) // 10)
        np.save(OUT / f"{name}_train.npy", chunks[:-n_eval])
        np.save(OUT / f"{name}_eval.npy", chunks[-n_eval:])
        info[name] = {**st, "split": split, "secuencias de entrenamiento": len(chunks) - n_eval,
                      "secuencias reservadas": n_eval}
        print(name, info[name], flush=True)
    (OUT / "prep.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
