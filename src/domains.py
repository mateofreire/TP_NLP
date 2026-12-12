"""Descarga de los cuatro subdominios de entrenamiento.

Cada documento se guarda como una línea JSON en data/domains/<nombre>.jsonl:
    {"id": ..., "text": ..., "source": ..., "date": ...}

Subdominios (survey, Tabla 1):
    arxiv    -> resúmenes de arXiv desde 2024 (física y computación), API de arXiv
    pubmed   -> resúmenes de PubMed desde 2024, E-utilities de NCBI
    math     -> OpenWebMath (open-web-math/open-web-math), Hugging Face
    python   -> código Python de GitHub, Hugging Face (fuente PENDIENTE de confirmar)
"""
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

DOMAINS = ["arxiv", "pubmed", "math", "python"]
DATA_DIR = Path("data/domains")          # documentos para estimar gradientes (H1, H2)
TRAIN_DIR = Path("data/domains_train")   # documentos para entrenar (H3), disjuntos de los anteriores
USER_AGENT = "udesa-nlp-tp/0.1 (research project)"


def _get(url, retries=4, wait=5.0):
    """GET con reintentos (las APIs públicas a veces devuelven 429/503)."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            print(f"  reintento {attempt + 1} tras error: {e}")
            time.sleep(wait * (attempt + 1))


def _clean(text):
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom"}
# "Ciencia (física y CS)": mitad computación, mitad física
ARXIV_CATS = ["cs.LG", "cs.CL", "cs.CV", "cs.DS",
              "quant-ph", "cond-mat.mtrl-sci", "hep-th", "astro-ph.GA"]


def parse_arxiv(xml_text):
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall("a:entry", ARXIV_NS):
        summary = e.find("a:summary", ARXIV_NS)
        if summary is None or not summary.text:
            continue
        out.append({"id": e.find("a:id", ARXIV_NS).text.strip(),
                    "text": _clean(summary.text),
                    "date": e.find("a:published", ARXIV_NS).text[:10]})
    return out


def fetch_arxiv(n, since="202401010000", cats=ARXIV_CATS, page=100, sleep=3.1,
                exclude=(), max_start=6000):
    """n resúmenes repartidos en partes iguales entre las categorías.
    arXiv pide como máximo una consulta cada 3 segundos.
    exclude: ids que no se deben devolver (documentos ya usados)."""
    until = datetime.now().strftime("%Y%m%d%H%M")
    per_cat = -(-n // len(cats))
    docs, seen = [], set(exclude)
    for cat in cats:
        got, start = 0, 0
        while got < per_cat and start < max_start:
            q = f"cat:{cat} AND submittedDate:[{since} TO {until}]"
            params = urllib.parse.urlencode({
                "search_query": q, "start": start, "max_results": page,
                "sortBy": "submittedDate", "sortOrder": "descending"})
            entries = parse_arxiv(_get(f"{ARXIV_API}?{params}"))
            time.sleep(sleep)
            if not entries:
                break
            for d in entries:
                if d["id"] in seen or got >= per_cat:
                    continue  # repetidos (varias categorías) o ya usados
                seen.add(d["id"])
                docs.append({**d, "source": f"arxiv:{cat}"})
                got += 1
            start += page
        print(f"  arxiv {cat}: {got}")
    return docs[:n]


# ---------------------------------------------------------------------------
# PubMed
# ---------------------------------------------------------------------------
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def parse_pubmed(xml_text):
    root = ET.fromstring(xml_text)
    out = []
    for art in root.iter("PubmedArticle"):
        parts = []
        for t in art.findall(".//Abstract/AbstractText"):
            body = _clean("".join(t.itertext()))
            if body:
                label = t.get("Label")
                parts.append(f"{label}: {body}" if label else body)
        if not parts:
            continue
        year = art.find(".//PubDate/Year")
        out.append({"id": art.find(".//PMID").text,
                    "text": " ".join(parts),
                    "date": year.text if year is not None else ""})
    return out


def fetch_pubmed(n, mindate="2024/01/01", batch=200, sleep=0.4, api_key=None, exclude=()):
    """Sin api_key NCBI permite 3 consultas por segundo (con clave, 10).
    exclude: PMIDs que no se deben devolver (documentos ya usados)."""
    maxdate = datetime.now().strftime("%Y/%m/%d")
    key = {"api_key": api_key} if api_key else {}
    exclude = set(exclude)
    params = urllib.parse.urlencode({
        "db": "pubmed", "term": "hasabstract AND english[lang]",
        "datetype": "pdat", "mindate": mindate, "maxdate": maxdate,
        "retmax": min(int((n + len(exclude)) * 1.3), 9999), "retmode": "json", **key})
    ids = json.loads(_get(f"{EUTILS}/esearch.fcgi?{params}"))["esearchresult"]["idlist"]
    ids = [i for i in ids if i not in exclude]
    print(f"  pubmed: {len(ids)} ids nuevos")
    docs = []
    for i in range(0, len(ids), batch):
        params = urllib.parse.urlencode({
            "db": "pubmed", "id": ",".join(ids[i:i + batch]),
            "rettype": "abstract", "retmode": "xml", **key})
        docs += [{**d, "source": "pubmed"} for d in parse_pubmed(_get(f"{EUTILS}/efetch.fcgi?{params}"))]
        time.sleep(sleep)
        if len(docs) >= n:
            break
    return docs[:n]


# ---------------------------------------------------------------------------
# Hugging Face (OpenWebMath y Python)
# ---------------------------------------------------------------------------
def fetch_hf(n, dataset, text_field, source, split="train", min_chars=200,
             buffer=10_000, seed=0, skip=0, exclude_texts=(), **kwargs):
    """Lee en streaming (sin descargar todo) y toma n documentos de un buffer barajado.
    skip: saltea los primeros documentos del dataset (para no repetir los ya usados).
    exclude_texts: textos que no se deben devolver (segunda protección)."""
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split, streaming=True, **kwargs)
    if skip:
        ds = ds.skip(skip)
    ds = ds.shuffle(seed=seed, buffer_size=buffer)
    exclude_texts = set(exclude_texts)
    docs = []
    for i, row in enumerate(ds):
        text = row[text_field]
        if text and len(text) >= min_chars and text not in exclude_texts:
            docs.append({"id": f"{source}-s{skip}-{i}", "text": text, "source": source,
                         "date": str(row.get("date", ""))})
        if len(docs) >= n:
            break
    return docs


def fetch_math(n, seed=0, skip=0, exclude_texts=()):
    return fetch_hf(n, "open-web-math/open-web-math", "text", "openwebmath", seed=seed,
                    skip=skip, exclude_texts=exclude_texts)


# PENDIENTE: confirmar la fuente de Python con los docentes. Esta es una opción
# pública con solo archivos .py; se puede cambiar con --python-dataset/--python-field.
PYTHON_DATASET = "codeparrot/codeparrot-clean-valid"
PYTHON_FIELD = "content"


def fetch_python(n, dataset=PYTHON_DATASET, field=PYTHON_FIELD, seed=0, skip=0, exclude_texts=()):
    return fetch_hf(n, dataset, field, "python", seed=seed, skip=skip,
                    exclude_texts=exclude_texts)


# ---------------------------------------------------------------------------
def save_jsonl(docs, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_domain(name, data_dir=DATA_DIR):
    with open(Path(data_dir) / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
