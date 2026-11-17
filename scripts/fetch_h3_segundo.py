"""Descarga los documentos de entrenamiento del segundo experimento de H3.

Uso:
    python scripts/fetch_h3_segundo.py --only pubmed math python
    python scripts/fetch_h3_segundo.py --arxiv-snapshot <carpeta>   # arxiv y arxiv_visto

arXiv y arxiv_visto salen del snapshot de metadatos de arXiv en Kaggle
(Cornell-University/arxiv, versión del 2026-11-08), filtrado por el kernel
scripts/kaggle_h3_segundo/arxiv/arxiv_snapshot.py: muestreo al azar (semilla 0) de
9000 (arxiv) y 7300 (arxiv_visto) resúmenes por categoría, por fecha de la primera
versión. Se usa el snapshot y no la API porque la API limita a una consulta cada 3 s
y corta con error 429. Las funciones de la API quedan abajo como alternativa.

Salida:
    data/h3_segundo/raw/<dominio>.jsonl   documentos para entrenar (5 dominios)
    data/domains/arxiv_visto.jsonl        2400 resúmenes de arxiv_visto para estimar
                                          su gradiente (disjuntos de los de entrenar)

Diferencias con scripts/fetch_domains.py --train (primer experimento):
  * Más documentos: el presupuesto por corrida pasa de 2M a 20M tokens.
  * arXiv y PubMed se piden por trimestre o por mes, no "los más recientes", para que
    los documentos cubran todo el período y no solo las últimas semanas.
  * arXiv termina el 2026-09-30: los documentos para estimar gradientes (H1, H2) son
    los más recientes a principios de noviembre de 2026, así que no se superponen.
    Igual se excluyen por id contra data/domains/ en prepare_h3_segundo.py.
  * Nuevo dominio arxiv_visto: mismas 8 categorías, enviados entre 2015 y 2019
    (anteriores al corte de The Pile, el corpus con que se entrenó Pythia).
  * OpenWebMath y Python se leen hasta juntar un número de tokens, saltando los
    primeros 15.000 documentos del dataset igual que el primer experimento.

Si un archivo ya existe se saltea (borralo para volver a bajarlo).
"""
import argparse
import calendar
import json
import random
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import domains as dm  # noqa: E402

RAW = Path("data/h3_segundo/raw")
HF_SKIP, HF_SEED = 15000, 1
DOC_CAP = 2048                      # igual que src/h3_train.py
TOKENS = {"math": 17_000_000, "python": 17_000_000}

# (desde, hasta) por trimestre
def quarters(y0, y1, last=None):
    out = []
    for y in range(y0, y1 + 1):
        for q, (m0, m1, d1) in enumerate([(1, 3, 31), (4, 6, 30), (7, 9, 30), (10, 12, 31)]):
            if last and (y, q) > last:
                break
            out.append((f"{y}{m0:02d}010000", f"{y}{m1:02d}{d1}2359"))
    return out


ARXIV_NUEVO = quarters(2024, 2026, last=(2026, 2))    # 2024-01 .. 2026-09: 11 trimestres
ARXIV_VISTO = quarters(2015, 2019)                    # 20 trimestres
PER_CAT = {"arxiv": 9000, "arxiv_visto": 7300}        # arxiv_visto: 7000 entrenar + 300 gradiente


def fetch_arxiv_windows(per_cat, windows, page=1000, sleep=3.1):
    per_win = -(-per_cat // len(windows))
    docs, seen = [], set()
    for cat in dm.ARXIV_CATS:
        got = 0
        for since, until in windows:
            want, start, got_w = per_win, 0, 0
            while got_w < want and start < 2000:
                params = urllib.parse.urlencode({
                    "search_query": f"cat:{cat} AND submittedDate:[{since} TO {until}]",
                    "start": start, "max_results": min(page, want - got_w + 50),
                    "sortBy": "submittedDate", "sortOrder": "descending"})
                entries = dm.parse_arxiv(dm._get(f"{dm.ARXIV_API}?{params}"))
                time.sleep(sleep)
                if not entries:          # la API a veces devuelve vacío: un reintento
                    time.sleep(10)
                    entries = dm.parse_arxiv(dm._get(f"{dm.ARXIV_API}?{params}"))
                    time.sleep(sleep)
                if not entries:
                    break
                for d in entries:
                    if d["id"] in seen or got_w >= want:
                        continue
                    seen.add(d["id"])
                    docs.append({**d, "source": f"arxiv:{cat}"})
                    got_w += 1
                start += page
            got += got_w
        print(f"  {cat}: {got}", flush=True)
    return docs


def months(y0, m0, y1, m1):
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch_pubmed_monthly(per_month, batch=200, sleep=0.4):
    docs = []
    for y, m in months(2024, 1, 2026, 9):
        params = urllib.parse.urlencode({
            "db": "pubmed", "term": "hasabstract AND english[lang]", "datetype": "pdat",
            "mindate": f"{y}/{m:02d}/01", "maxdate": f"{y}/{m:02d}/{calendar.monthrange(y, m)[1]}",
            "retmax": int(per_month * 1.25), "retmode": "json"})
        ids = json.loads(dm._get(f"{dm.EUTILS}/esearch.fcgi?{params}"))["esearchresult"]["idlist"]
        got = []
        for i in range(0, len(ids), batch):
            params = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids[i:i + batch]),
                                             "rettype": "abstract", "retmode": "xml"})
            got += [{**d, "source": "pubmed"} for d in
                    dm.parse_pubmed(dm._get(f"{dm.EUTILS}/efetch.fcgi?{params}"))]
            time.sleep(sleep)
            if len(got) >= per_month:
                break
        docs += got[:per_month]
        print(f"  pubmed {y}-{m:02d}: {len(got[:per_month])}", flush=True)
    return docs


def fetch_hf_tokens(target, dataset, field, source):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    ds = load_dataset(dataset, split="train", streaming=True).skip(HF_SKIP)
    ds = ds.shuffle(seed=HF_SEED, buffer_size=10_000)
    docs, total = [], 0
    for i, row in enumerate(ds):
        text = row[field]
        if not text or len(text) < 200:
            continue
        docs.append({"id": f"{source}-s{HF_SKIP}-{i}", "text": text, "source": source, "date": ""})
        total += min(len(tok(text)["input_ids"]), DOC_CAP) + 1
        if len(docs) % 2000 == 0:
            print(f"  {source}: {len(docs)} docs, {total / 1e6:.1f}M tokens", flush=True)
        if total >= target:
            break
    print(f"  {source}: {len(docs)} docs, {total / 1e6:.1f}M tokens (antes de descontaminar)")
    return docs


if __name__ == "__main__":
    names = ["arxiv", "arxiv_visto", "pubmed", "math", "python"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[], choices=names)
    ap.add_argument("--arxiv-snapshot", default=None,
                    help="carpeta con arxiv.jsonl y arxiv_visto.jsonl del kernel de Kaggle")
    # Experimento de 50M (ver EXPERIMENTOS.md): otra carpeta y más documentos
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--pubmed-per-month", type=int, default=2000)
    ap.add_argument("--hf-tokens", type=int, default=17_000_000)
    args = ap.parse_args()
    RAW = Path(args.raw_dir)
    TOKENS = {"math": args.hf_tokens, "python": args.hf_tokens}
    RAW.mkdir(parents=True, exist_ok=True)

    if args.arxiv_snapshot:
        snap = Path(args.arxiv_snapshot)
        dm.save_jsonl(dm.load_domain("arxiv", snap), RAW / "arxiv.jsonl")
        if not (snap / "arxiv_visto.jsonl").exists():
            print("arxiv: listo; el snapshot no trae arxiv_visto")
            args.arxiv_snapshot = None
    if args.arxiv_snapshot:
        docs = dm.load_domain("arxiv_visto", snap)
        rng = random.Random(0)
        grad = []
        for cat in dm.ARXIV_CATS:
            grad += rng.sample([d for d in docs if d["source"] == f"arxiv:{cat}"], 300)
        gids = {d["id"] for d in grad}
        rng.shuffle(grad)
        dm.save_jsonl(grad, dm.DATA_DIR / "arxiv_visto.jsonl")
        dm.save_jsonl([d for d in docs if d["id"] not in gids], RAW / "arxiv_visto.jsonl")
        print(f"arxiv_visto: {len(grad)} para gradiente, {len(docs) - len(grad)} para entrenar")

    for name in args.only:
        out = RAW / f"{name}.jsonl"
        if out.exists():
            print(f"{name}: ya existe ({out}), salteo")
            continue
        print(f"{name}: descargando...", flush=True)
        t0 = time.time()
        if name == "arxiv":
            docs = fetch_arxiv_windows(PER_CAT["arxiv"], ARXIV_NUEVO)
        elif name == "arxiv_visto":
            docs = fetch_arxiv_windows(PER_CAT["arxiv_visto"], ARXIV_VISTO)
            # 300 por categoría, al azar con semilla 0, van a estimar el gradiente
            rng = random.Random(0)
            grad = []
            for cat in dm.ARXIV_CATS:
                pool = [d for d in docs if d["source"] == f"arxiv:{cat}"]
                grad += rng.sample(pool, 300)
            gids = {d["id"] for d in grad}
            rng.shuffle(grad)
            dm.save_jsonl(grad, dm.DATA_DIR / "arxiv_visto.jsonl")
            docs = [d for d in docs if d["id"] not in gids]
            print(f"  arxiv_visto: {len(grad)} para gradiente -> {dm.DATA_DIR / 'arxiv_visto.jsonl'}")
        elif name == "pubmed":
            docs = fetch_pubmed_monthly(args.pubmed_per_month)
        elif name == "math":
            docs = fetch_hf_tokens(TOKENS["math"], "open-web-math/open-web-math", "text", "openwebmath")
        else:
            docs = fetch_hf_tokens(TOKENS["python"], dm.PYTHON_DATASET, dm.PYTHON_FIELD, "python")
        dm.save_jsonl(docs, out)
        print(f"{name}: {len(docs)} documentos -> {out} [{(time.time() - t0) / 60:.1f} min]", flush=True)
