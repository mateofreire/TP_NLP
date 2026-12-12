"""Prepara los datos de entrenamiento del segundo experimento de H3.

Uso:
    python scripts/fetch_h3_segundo.py      # antes: descargar
    python scripts/prepare_h3_segundo.py

Para cada subdominio: excluye los documentos usados para estimar gradientes
(data/domains/), tokeniza, descontamina por 13-gramas contra las tareas y empaqueta en
secuencias de 512 tokens, con las mismas funciones que el primer experimento
(src/h3_train.py). Las últimas 200 secuencias se reservan para evaluar.

Salida: data/h3_segundo/<dominio>_train.npy, <dominio>_eval.npy (uint16) y prep.json.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src.domains import DATA_DIR, load_domain  # noqa: E402
from src.h3_segundo import BASE, EXTRA, needed  # noqa: E402
from src.h3_train import SEQ_LEN, pack_domain, split_pool, task_ngrams  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

RAW, OUT = Path("data/h3_segundo/raw"), Path("data/h3_segundo")


def norm_id(i):
    """arXiv: la API devuelve 'http://arxiv.org/abs/<id>v<versión>'; el snapshot, sin versión."""
    return re.sub(r"v\d+$", "", str(i).replace("http://arxiv.org/abs/", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--only", nargs="*", default=BASE + EXTRA)
    # Experimento de 50M (ver EXPERIMENTOS.md): otra carpeta
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    RAW, OUT = Path(args.raw_dir), Path(args.out_dir)

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    print("13-gramas de las tareas...")
    grams = task_ngrams(tok, [e for t in TASKS for e in load_task(t)])
    print(f"  {len(grams):,} 13-gramas distintos")

    n_seq = args.tokens // SEQ_LEN
    stats_path = OUT / "prep.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    for name in args.only:
        docs = load_domain(name, RAW)
        used_path = DATA_DIR / f"{name}.jsonl"
        if used_path.exists():
            used = load_domain(name, DATA_DIR)
            ids = {norm_id(d["id"]) for d in used}
            texts = {d["text"] for d in used}
            n0 = len(docs)
            docs = [d for d in docs if norm_id(d["id"]) not in ids and d["text"] not in texts]
            excl = n0 - len(docs)
        else:
            excl = None
            print(f"  AVISO {name}: no está {used_path}; no se excluyen los documentos de gradiente")
        chunks, st = pack_domain(tok, docs, grams, name)
        train, ev = split_pool(chunks)
        np.save(OUT / f"{name}_train.npy", train.astype(np.uint16))
        np.save(OUT / f"{name}_eval.npy", ev.astype(np.uint16))
        need = needed(n_seq, args.alpha, name)
        st.update({"excluidos por ser de gradiente": excl, "secuencias de entrenamiento": len(train),
                   "hacen falta": need, "alcanza": len(train) >= need})
        stats[name] = st
        print(f"{name}: {st['documentos']} docs, {excl} excluidos (gradiente), "
              f"{st['descartados por contaminación']} contaminados, {len(train)} secuencias "
              f"({len(train) * SEQ_LEN / 1e6:.1f}M tokens) "
              f"{'OK' if len(train) >= need else f'FALTAN {need - len(train)}'}", flush=True)
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
