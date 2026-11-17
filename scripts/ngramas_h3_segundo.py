"""Comparación barata del segundo experimento de H3: solapamiento de 4 palabras.

Uso (después de prepare_h3_segundo.py):
    python scripts/ngramas_h3_segundo.py

P0[D, T] = proporción de las secuencias distintas de 4 palabras de la mitad A de T
(prompt y respuesta; minúsculas, espacios normalizados) que aparecen al menos una vez
en los documentos de entrenamiento de D (los mismos que usa prepare_h3_segundo.py:
sin los de gradiente y sin los contaminados), menos el promedio de esa proporción
sobre los 4 subdominios de la base. No usa el modelo.

Salida: results/h3_segundo/prediccion_ngramas.csv (relativa a la base) y
prediccion_ngramas_cruda.csv (sin restar el promedio).
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src.domains import DATA_DIR, load_domain  # noqa: E402
from src.h3_segundo import BASE, EXTRA  # noqa: E402
from src.h3_train import is_contaminated, task_ngrams  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

RAW, OUT = Path("data/h3_segundo/raw"), Path("results/h3_segundo")
N = 4


def words(text):
    return re.sub(r"\s+", " ", text.lower()).strip().split(" ")


def grams(text):
    w = words(text)
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


def norm_id(i):
    return re.sub(r"v\d+$", "", str(i).replace("http://arxiv.org/abs/", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--domains", nargs="+", default=BASE + EXTRA, choices=BASE + EXTRA)
    args = ap.parse_args()
    RAW, OUT = Path(args.raw_dir), Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    contam = task_ngrams(tok, [e for t in TASKS for e in load_task(t)])
    G = {t: set().union(*(grams(e["prompt"] + e["answer"]) for e in load_task(t, half="A")))
         for t in TASKS}
    allg = set().union(*G.values())
    print({t: len(g) for t, g in G.items()})

    raw = {}
    for d in args.domains:
        docs = load_domain(d, RAW)
        if (DATA_DIR / f"{d}.jsonl").exists():
            used = load_domain(d, DATA_DIR)
            ids, texts = {norm_id(x["id"]) for x in used}, {x["text"] for x in used}
            docs = [x for x in docs if norm_id(x["id"]) not in ids and x["text"] not in texts]
        found, kept = set(), 0
        for x in docs:
            if is_contaminated(tok(x["text"])["input_ids"], contam):
                continue
            kept += 1
            found |= grams(x["text"]) & allg
        raw[d] = {t: len(G[t] & found) / len(G[t]) for t in TASKS}
        print(f"{d}: {kept} documentos", {t: round(v, 4) for t, v in raw[d].items()}, flush=True)

    P0 = pd.DataFrame(raw).T.rename(columns=lambda t: f"task:{t}")
    P0.to_csv(OUT / "prediccion_ngramas_cruda.csv")
    (P0 - P0.loc[BASE].mean(axis=0)).to_csv(OUT / "prediccion_ngramas.csv")
