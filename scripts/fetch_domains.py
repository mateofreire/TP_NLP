"""Descarga los subdominios a data/domains/<nombre>.jsonl.

Uso:
    python scripts/fetch_domains.py                       # los 4, 2400 docs cada uno
    python scripts/fetch_domains.py --only arxiv pubmed --n 2400
    python scripts/fetch_domains.py --python-dataset OTRO/DATASET --python-field content

Se bajan ~20% más documentos de los que se usan, porque compute_sketches.py
descarta los demasiado cortos. Tiempo aproximado: arXiv ~5 min (límite de 1
consulta cada 3 s), PubMed ~2 min, OpenWebMath y Python ~1-3 min.
Si un archivo ya existe se saltea (borralo para volver a bajarlo).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import domains as dm  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--only", nargs="*", default=dm.DOMAINS, choices=dm.DOMAINS)
    ap.add_argument("--pubmed-api-key", default=None)
    ap.add_argument("--python-dataset", default=dm.PYTHON_DATASET)
    ap.add_argument("--python-field", default=dm.PYTHON_FIELD)
    args = ap.parse_args()

    fetchers = {
        "arxiv": lambda: dm.fetch_arxiv(args.n),
        "pubmed": lambda: dm.fetch_pubmed(args.n, api_key=args.pubmed_api_key),
        "math": lambda: dm.fetch_math(args.n),
        "python": lambda: dm.fetch_python(args.n, args.python_dataset, args.python_field),
    }
    for name in args.only:
        out = dm.DATA_DIR / f"{name}.jsonl"
        if out.exists():
            print(f"{name}: ya existe ({out}), salteo")
            continue
        print(f"{name}: descargando {args.n} documentos...")
        docs = fetchers[name]()
        dm.save_jsonl(docs, out)
        print(f"{name}: {len(docs)} documentos -> {out}")
