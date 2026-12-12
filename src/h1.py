"""Análisis de la Hipótesis 1 (representatividad) a partir de los sketches.

Notación: cada documento x tiene un gradiente comprimido s(x) (vector de k números).
El gradiente de un conjunto de documentos es el promedio de sus s(x).

Tres mediciones:
  1. split_half: coseno entre los gradientes de dos mitades DISJUNTAS de un
     mismo dominio, cada una con n documentos, repetido R veces.
  2. cross: coseno entre n documentos de un dominio y n de otro.
  3. nearest: dada una mitad de un dominio, ¿su gradiente se parece más a la
     otra mitad de su propio dominio que a los demás dominios?
Más un modelo de ruido que explica cómo crece el coseno entre mitades con n.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SKETCH_DIR = Path("data/sketches")


def load_sketches(domains, group="body", center=False, sketch_dir=SKETCH_DIR):
    """group: "body" (sin embeddings), "embed" o "all" (suma de ambos)."""
    S = {}
    for d in domains:
        z = np.load(Path(sketch_dir) / f"{d}.npz")
        S[d] = (z["body"] + z["embed"]) if group == "all" else z[group]
        S[d] = S[d].astype(np.float64)
    if center:
        # restar la dirección común a todos los dominios (promedio de los promedios)
        common = np.mean([X.mean(0) for X in S.values()], axis=0)
        S = {d: X - common for d, X in S.items()}
    return S


def load_meta(sketch_dir=SKETCH_DIR):
    p = Path(sketch_dir) / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def split_half(S, ns, R=20, seed=0):
    """Coseno entre dos mitades disjuntas de cada dominio, para cada n."""
    rng = np.random.default_rng(seed)
    rows = []
    for d, X in S.items():
        for n in ns:
            if 2 * n > len(X):
                continue
            for r in range(R):
                perm = rng.permutation(len(X))
                rows.append({"domain": d, "n": n, "r": r,
                             "cos": cos(X[perm[:n]].mean(0), X[perm[n:2 * n]].mean(0))})
    return pd.DataFrame(rows)


def cross_domain(S, ns, R=20, seed=1):
    """Coseno entre n documentos de un dominio y n de otro (todos los pares)."""
    rng = np.random.default_rng(seed)
    names, rows = list(S), []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for n in ns:
                if n > min(len(S[a]), len(S[b])):
                    continue
                for r in range(R):
                    ia = rng.choice(len(S[a]), n, replace=False)
                    ib = rng.choice(len(S[b]), n, replace=False)
                    rows.append({"pair": f"{a}-{b}", "a": a, "b": b, "n": n, "r": r,
                                 "cos": cos(S[a][ia].mean(0), S[b][ib].mean(0))})
    return pd.DataFrame(rows)


def halves_matrix(S, n, R=20, seed=2):
    """Matriz 2D x 2D (mitad A y mitad B de cada dominio), promediada sobre R
    particiones. La diagonal es 1; el bloque A-B de un mismo dominio es su
    coseno entre mitades."""
    rng = np.random.default_rng(seed)
    labels = [f"{d}·{h}" for d in S for h in ("A", "B")]
    M = np.zeros((len(labels), len(labels)))
    for _ in range(R):
        vecs = []
        for X in S.values():
            perm = rng.permutation(len(X))
            vecs += [X[perm[:n]].mean(0), X[perm[n:2 * n]].mean(0)]
        V = np.stack(vecs)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        M += V @ V.T / R
    return pd.DataFrame(M, index=labels, columns=labels)


def nearest_domain(S, ns, R=20, seed=3):
    """Para cada dominio d y repetición: mitad A de d contra la mitad B de d y
    un conjunto de n docs de cada otro dominio. Acierta si el más parecido es d."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in ns:
        if any(2 * n > len(X) for X in S.values()):
            continue
        for r in range(R):
            refs, queries = {}, {}
            for d, X in S.items():
                perm = rng.permutation(len(X))
                queries[d] = X[perm[:n]].mean(0)
                refs[d] = X[perm[n:2 * n]].mean(0)
            for d, q in queries.items():
                sims = {e: cos(q, v) for e, v in refs.items()}
                best = max(sims, key=sims.get)
                rows.append({"n": n, "r": r, "domain": d, "pred": best,
                             "correct": best == d,
                             "margin": sims[d] - max(v for e, v in sims.items() if e != d)})
    return pd.DataFrame(rows)


def noise_model(X):
    """Descompone el gradiente de un documento en señal + ruido:
        s(x) = mu + e,   mu = dirección del dominio,  E||e||^2 = sigma2.
    El promedio de n documentos tiene ruido sigma2/n, y el coseno esperado entre
    dos mitades independientes es
        cos(n) ~ ||mu||^2 / (||mu||^2 + sigma2 / n).
    ||mu||^2 se estima sin sesgo con los productos internos entre documentos
    DISTINTOS. snr = ||mu||^2 / sigma2 es la relación señal/ruido de UN documento."""
    N = len(X)
    total = X.sum(0)
    sumsq = float((X ** 2).sum())
    mu2 = (float(total @ total) - sumsq) / (N * (N - 1))
    sigma2 = sumsq / N - mu2
    return {"mu2": mu2, "sigma2": sigma2, "snr": mu2 / sigma2,
            "n_for_0.9": 9 * sigma2 / mu2}


def predicted_cos(nm, n):
    return nm["mu2"] / (nm["mu2"] + nm["sigma2"] / np.asarray(n, dtype=float))


def verdict(sh, cx, nd, n):
    """Criterios de la Hipótesis 1 (survey, Sec. 4) evaluados en un n dado:
      (a) para cada dominio, el PEOR coseno entre mitades (sobre R particiones)
          supera al MEJOR coseno contra cualquier otro dominio;
      (b) el dominio más cercano a cada mitad es siempre el propio (100%)."""
    rows = []
    for d in sh["domain"].unique():
        within = sh[(sh.domain == d) & (sh.n == n)]["cos"]
        between = cx[((cx.a == d) | (cx.b == d)) & (cx.n == n)]["cos"]
        acc = nd[(nd.domain == d) & (nd.n == n)]["correct"].mean()
        rows.append({"domain": d, "n": n,
                     "within_mean": within.mean(), "within_min": within.min(),
                     "between_mean": between.mean(), "between_max": between.max(),
                     "nearest_acc": acc,
                     "separated": within.min() > between.max(),
                     "passes": bool(within.min() > between.max() and acc == 1.0)})
    return pd.DataFrame(rows)
