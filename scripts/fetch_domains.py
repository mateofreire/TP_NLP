"""Descarga los subdominios.

Uso:
    python scripts/fetch_domains.py            # documentos para ESTIMAR gradientes (H1, H2)
    python scripts/fetch_domains.py --train    # documentos para ENTRENAR (H3)

Sin --train: 2400 documentos por dominio a data/domains/.
Con --train: documentos NUEVOS a data/domains_train/, excluyendo los que ya están
en data/domains/ (los gradientes se estiman con unos documentos y se entrena con
otros). Tiempo aproximado: arXiv ~8 min (1 consulta cada 3 s), el resto ~5 min.

Si un archivo ya existe se saltea (borralo para volver a bajarlo).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import domains as dm  # noqa: E402

# documentos por dominio para entrenar: los resúmenes son cortos (~250 tokens),
# así que hacen falta más para llegar al mismo número de tokens
N_TRAIN = {"arxiv": 9000, "pubmed": 6000, "math": 3000, "python": 3000}
HF_SKIP = 15000   # los documentos de estimación salieron de los primeros ~12.500

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="documentos por dominio")
    ap.add_argument("--only", nargs="*", default=dm.DOMAINS, choices=dm.DOMAINS)
    ap.add_argument("--pubmed-api-key", default=None)
    ap.add_argument("--python-dataset", default=dm.PYTHON_DATASET)
    ap.add_argument("--python-field", default=dm.PYTHON_FIELD)
    args = ap.parse_args()

    out_dir = dm.TRAIN_DIR if args.train else dm.DATA_DIR
    for name in args.only:
        out = out_dir / f"{name}.jsonl"
        if out.exists():
            print(f"{name}: ya existe ({out}), salteo")
            continue
        n = args.n or (N_TRAIN[name] if args.train else 2400)
        used = dm.load_domain(name) if args.train else []
        ids, texts = {d["id"] for d in used}, {d["text"] for d in used}
        skip, seed = (HF_SKIP, 1) if args.train else (0, 0)
        print(f"{name}: descargando {n} documentos"
              + (f" (excluyendo {len(used)} ya usados)..." if args.train else "..."))
        if name == "arxiv":
            docs = dm.fetch_arxiv(n, exclude=ids)
        elif name == "pubmed":
            docs = dm.fetch_pubmed(n, api_key=args.pubmed_api_key, exclude=ids)
        elif name == "math":
            docs = dm.fetch_math(n, seed=seed, skip=skip, exclude_texts=texts)
        else:
            docs = dm.fetch_python(n, args.python_dataset, args.python_field, seed=seed,
                                   skip=skip, exclude_texts=texts)
        docs = [d for d in docs if d["text"] not in texts]
        dm.save_jsonl(docs, out)
        print(f"{name}: {len(docs)} documentos -> {out}")
