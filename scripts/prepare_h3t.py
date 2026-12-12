"""Datos de la H3 de transferencia entre tareas (ver EXPERIMENTOS.md): ejemplos de práctica
de cada tarea de entrenamiento, en el formato de evaluación sin ejemplos resueltos.

Uso:
    python scripts/prepare_h3t.py                      # todas las tareas de entrenamiento
    python scripts/prepare_h3t.py --max-docs 300       # prueba chica

Por tarea: se baraja el split de práctica (semilla 0), se toman ejemplos hasta juntar
MAX_TOKENS, se descartan los que comparten un 13-grama con cualquier ejemplo de
evaluación (todas las tareas, ambas mitades) y se empaqueta en secuencias de 512.
Las secuencias se reparten así:
    últimas 200 -> <tarea>_eval.npy   (curva de entrenamiento)
    500 antes   -> <tarea>_grad.npy   (flecha de entrenamiento, para la predicción)
    el resto    -> <tarea>_train.npy  (entrenamiento; se recorre varias veces si no alcanza)
Salida en data/h3t/ y data/h3t/prep.json.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from src import tasks as T  # noqa: E402

OUT = Path("data/h3t")
# tarea -> (dataset, config, split de práctica)
TRAIN = {
    "sciq": ("allenai/sciq", None, "train"),
    "pubmedqa": ("qiaojin/PubMedQA", "pqa_artificial", "train"),
    "medmcqa": ("openlifescienceai/medmcqa", None, "train"),
    "gsm8k": ("openai/gsm8k", "main", "train"),
    "aqua_rat": ("deepmind/aqua_rat", "raw", "train"),
    "hellaswag": ("Rowan/hellaswag", None, "train"),
}
MAX_TOKENS = 4_200_000          # alcanza para 3,37M de entrenamiento + 700 secuencias reservadas
N_EVAL, N_GRAD = 200, 500


def main():
    from transformers import AutoTokenizer

    from src.h3_train import pack_domain, task_ngrams
    from src.tareas_v3 import FMT, TASK_DIR_V3
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(TRAIN))
    ap.add_argument("--max-docs", type=int, default=None, help="para pruebas")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    grams = task_ngrams(tok, [e for t in T.TASKS for e in T.load_task(t, task_dir=TASK_DIR_V3)])
    info_path = out / "prep.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    for name in a.only:
        hf, config, split = TRAIN[name]
        ds = T._load_hf(hf, config, split)
        order = list(range(len(ds)))
        random.Random(0).shuffle(order)
        docs, n_tok = [], 0
        for i in order:
            try:
                p, ans = FMT[name](ds[i])
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if not (p.strip() and ans.strip()):
                continue
            docs.append({"text": p + ans})
            n_tok += len(p + ans) // 4          # estimación barata; se corta por tokens reales abajo
            if n_tok >= MAX_TOKENS or (a.max_docs and len(docs) >= a.max_docs):
                break
        chunks, st = pack_domain(tok, docs, grams, name)
        n_ev, n_gr = (min(N_EVAL, len(chunks) // 10), min(N_GRAD, len(chunks) // 4))
        np.save(out / f"{name}_eval.npy", chunks[-n_ev:])
        np.save(out / f"{name}_grad.npy", chunks[-n_ev - n_gr:-n_ev])
        np.save(out / f"{name}_train.npy", chunks[:-n_ev - n_gr])
        info[name] = {**st, "dataset": f"{hf}/{config or ''}/{split}", "ejemplos tomados": len(docs),
                      "entrenamiento": len(chunks) - n_ev - n_gr, "flecha": n_gr, "curva": n_ev}
        print(name, info[name], flush=True)
        info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
