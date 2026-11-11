"""Análisis de la Hipótesis 3: ¿la geometría predice la transferencia medida?

Efecto medido (para cada subdominio D y tarea T):
    E[D, T] = pérdida de T en la condición base - pérdida de T en la condición D
promediado sobre semillas y ejemplos (mitad B de la tarea), comparando ejemplo a
ejemplo. E > 0: aumentar D mejoró T más que la mezcla base.

Predicción geométrica (survey, ec. 5): el efecto relativo a la base es proporcional a
    P[D, T] = <g_T, g_D - c>
con g_T el gradiente de la tarea (mitad A), g_D el del subdominio y c la dirección
común (= gradiente de la mezcla base, que son los 4 subdominios en partes iguales).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import h2

RUN_DIR = Path("results/h3/runs")


def load_runs(run_dir=RUN_DIR):
    """{(condición, semilla): {"task:x": pérdidas por ejemplo, "dom:x": ..., "train_loss": ...}}"""
    runs = {}
    for p in sorted(Path(run_dir).glob("*.npz")):
        cond, seed = p.stem.rsplit("_s", 1)
        runs[(cond, int(seed))] = dict(np.load(p))
    return runs


def complete_seeds(runs, conditions):
    seeds = sorted({s for _, s in runs})
    return [s for s in seeds if all((c, s) in runs for c in conditions)]


def improvements(runs, domains, targets, seeds, base="base"):
    """{target: array [n_dominios, n_ejemplos]} con la mejora por ejemplo
    (base - condición), promediada sobre las semillas."""
    return {t: np.stack([np.mean([runs[(base, s)][t] - runs[(d, s)][t] for s in seeds], axis=0)
                         for d in domains]) for t in targets}


def effect_tables(imp, domains):
    """E (media) y SE (error estándar sobre ejemplos), como tablas dominio x target."""
    E = pd.DataFrame({t: a.mean(axis=1) for t, a in imp.items()}, index=domains)
    SE = pd.DataFrame({t: a.std(axis=1, ddof=1) / np.sqrt(a.shape[1]) for t, a in imp.items()},
                      index=domains)
    return E, SE


def seed_table(runs, domains, targets, seeds, base="base"):
    """Efecto medio por semilla (para ver cuánto varía entre corridas)."""
    rows = []
    for s in seeds:
        for d in domains:
            for t in targets:
                rows.append({"semilla": s, "dominio": d, "target": t,
                             "efecto": float(np.mean(runs[(base, s)][t] - runs[(d, s)][t]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Predictores geométricos
# ---------------------------------------------------------------------------
def predictors(SD, ST):
    """Tablas dominio x tarea con cada predictor."""
    mD = {d: X.mean(0) for d, X in SD.items()}
    mT = {t: X.mean(0) for t, X in ST.items()}
    c = np.mean(list(mD.values()), axis=0)
    ip = pd.DataFrame({t: {d: float(gt @ (gd - c)) for d, gd in mD.items()}
                       for t, gt in mT.items()})
    return {"producto interno relativo <g_T, g_D - c>": ip,
            "coseno relativo corregido": h2.alignment(SD, ST, "relative", True),
            "coseno relativo": h2.alignment(SD, ST, "relative", False),
            "coseno crudo cos(g_T, g_D)": h2.alignment(SD, ST, "raw", False)}


def domain_predictor(SD, seed=0):
    """Lo mismo para los pares dominio -> dominio (control positivo). Para no
    usar los mismos documentos de los dos lados del producto interno, el vector
    "objetivo" sale de una mitad de los documentos y el "fuente" de la otra."""
    rng = np.random.default_rng(seed)
    tgt, src = {}, {}
    for d, X in SD.items():
        perm = rng.permutation(len(X))
        tgt[d], src[d] = X[perm[: len(X) // 2]].mean(0), X[perm[len(X) // 2:]].mean(0)
    c = np.mean(list(src.values()), axis=0)
    return pd.DataFrame({f"dom:{t}": {d: float(tgt[t] @ (src[d] - c)) for d in SD} for t in SD})


# ---------------------------------------------------------------------------
# Estadísticos
# ---------------------------------------------------------------------------
def spearman(x, y):
    x, y = pd.Series(np.ravel(x)).rank(), pd.Series(np.ravel(y)).rank()
    return float(np.corrcoef(x, y)[0, 1])


def pearson(x, y):
    return float(np.corrcoef(np.ravel(x), np.ravel(y))[0, 1])


def column_permutation_test(P, E, n_perm=20000, seed=0):
    """Hipótesis nula: el perfil de predicción de cada tarea no tiene relación con
    su perfil de efectos. Se permutan las columnas (tareas) de P y se recalcula
    la correlación de Spearman. p unilateral (rho >= observado)."""
    rng = np.random.default_rng(seed)
    Pv, Ev = P.values, E[P.columns].values
    obs = spearman(Pv, Ev)
    null = np.array([spearman(Pv[:, rng.permutation(Pv.shape[1])], Ev) for _ in range(n_perm)])
    return {"rho": obs, "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)), "null": null}


def bootstrap_rho(imp, P, B=1000, seed=0):
    """Incertidumbre de rho por el ruido de medición: se remuestrean los ejemplos
    de cada tarea (los mismos para todos los dominios) y se recalcula el efecto."""
    rng = np.random.default_rng(seed)
    cols = list(P.columns)
    out = []
    for _ in range(B):
        Eb = np.stack([imp[t][:, rng.integers(0, imp[t].shape[1], imp[t].shape[1])].mean(axis=1)
                       for t in cols], axis=1)
        out.append(spearman(P.values, Eb))
    return np.percentile(out, [2.5, 97.5])


def top_match(P, E):
    """Por tarea: ¿el dominio con mayor predicción es el de mayor efecto medido?"""
    rows = {t: {"predicho": P[t].idxmax(), "medido": E[t].idxmax(),
                "coincide": P[t].idxmax() == E[t].idxmax(),
                "rho dentro de la tarea": spearman(P[t], E[t])} for t in P.columns}
    return pd.DataFrame(rows).T


def sign_agreement(P, E, SE, z=2.0):
    """Entre los pares con efecto medido distinguible de cero (|E| > z·SE):
    fracción en que el signo de la predicción coincide con el del efecto."""
    Pv, Ev, Sv = P.values.ravel(), E[P.columns].values.ravel(), SE[P.columns].values.ravel()
    mask = np.abs(Ev) > z * Sv
    n = int(mask.sum())
    k = int(np.sum(np.sign(Pv[mask]) == np.sign(Ev[mask])))
    return {"pares con efecto claro": n, "signo coincide": k,
            "p (azar 50%)": h2.binom_p(k, n, 0.5) if n else np.nan}
