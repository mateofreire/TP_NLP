# Selecciona los resúmenes de arXiv del segundo experimento de H3 desde el snapshot de
# metadatos de arXiv en Kaggle (Cornell-University/arxiv). Corre en CPU.
#   arxiv:       primera versión entre 2024-01-01 y 2026-09-30, 9000 por categoría
#   arxiv_visto: primera versión entre 2015-01-01 y 2019-12-31, 7300 por categoría
# Cada artículo se cuenta en una sola categoría (la primera de la lista en la que entra).
# Muestreo al azar con semilla 0 dentro de cada categoría.
import glob, json, random, re
from email.utils import parsedate_to_datetime

CATS = ["cs.LG", "cs.CL", "cs.CV", "cs.DS", "quant-ph", "cond-mat.mtrl-sci", "hep-th", "astro-ph.GA"]
SETS = {"arxiv": ("2024-01-01", "2026-09-30", 9000), "arxiv_visto": ("2015-01-01", "2019-12-31", 7300)}
path = glob.glob("/kaggle/input/**/arxiv-metadata-oai-snapshot.json", recursive=True)[0]
pools = {s: {c: [] for c in CATS} for s in SETS}
n = 0
with open(path) as f:
    for line in f:
        n += 1
        r = json.loads(line)
        cats = r["categories"].split()
        hit = [c for c in CATS if c in cats]
        if not hit:
            continue
        date = parsedate_to_datetime(r["versions"][0]["created"]).strftime("%Y-%m-%d")
        for s, (a, b, _) in SETS.items():
            if a <= date <= b:
                text = re.sub(r"\s+", " ", r["abstract"]).strip()
                pools[s][hit[0]].append({"id": f"http://arxiv.org/abs/{r['id']}", "text": text,
                                         "date": date, "cats": cats})
print("artículos leídos:", n)
for s, (a, b, k) in SETS.items():
    rng = random.Random(0)
    docs, seen = [], set()
    for c in CATS:
        # un artículo con varias de las 8 categorías puede caer en la de su primera aparición
        # en CATS (hit[0]); por eso cada uno está en un solo pool
        pool = sorted(pools[s][c], key=lambda d: d["id"])
        take = rng.sample(pool, min(k, len(pool)))
        print(s, c, "disponibles", len(pool), "tomados", len(take))
        docs += [{"id": d["id"], "text": d["text"], "source": f"arxiv:{c}", "date": d["date"]} for d in take]
    with open(f"/kaggle/working/{s}.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(s, "total", len(docs))
