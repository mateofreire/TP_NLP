"""Análisis de la Hipótesis 2 (alineación dominio-tarea).

Notación (survey, Sec. 2 y 5):
    g_D = gradiente promedio del subdominio D (2000 documentos)
    g_T = gradiente promedio de la tarea T (mitad A; pérdida solo sobre la respuesta)
    c   = dirección común = promedio de los g_D de los 4 subdominios

Tres medidas de alineación entre D y T:
    "raw"       cos(g_T, g_D)
    "relative"  cos(g_T, g_D - c)      <- PRINCIPAL. Es el predictor de la ec. (5)
                                          del survey cuando la mezcla base de H3 son
                                          los 4 subdominios en partes iguales.
    corrected   cualquiera de las anteriores dividida por sqrt(f_D * f_T), donde f
                es la confiabilidad de cada dirección (coseno esperado entre dos
                muestras independientes del mismo tamaño, del modelo de ruido de H1).
                Es la "corrección por atenuación": compensa que las tareas, con
                pocos ejemplos, tienen direcciones más ruidosas.
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from src.h1 import cos, noise_model, predicted_cos
from src.tasks import PAIRED

TASK_SKETCH_DIR = Path("data/sketches/tasks")


def load_task_sketches(tasks, group="body", sketch_dir=TASK_SKETCH_DIR):
    S = {}
    for t in tasks:
        z = np.load(Path(sketch_dir) / f"{t}.npz")
        S[t] = ((z["body"] + z["embed"]) if group == "all" else z[group]).astype(np.float64)
    return S


def task_info(tasks, sketch_dir=TASK_SKETCH_DIR):
    rows = {}
    for t in tasks:
        z = np.load(Path(sketch_dir) / f"{t}.npz")
        rows[t] = {"ejemplos A": len(z["loss_A"]), "ejemplos B": len(z["loss_B"]),
                   "tokens de respuesta (media)": z["ans_tokens_A"].mean(),
                   "loss A": z["loss_A"].mean(), "loss B": z["loss_B"].mean()}
    return pd.DataFrame(rows).T


def common_direction(SD):
    return np.mean([X.mean(0) for X in SD.values()], axis=0)


def reliability(X, shift=None):
    """Confiabilidad del promedio de las filas de X (coseno esperado con otra
    muestra independiente del mismo tamaño). shift: vector a restar (centrado)."""
    nm = noise_model(X if shift is None else X - shift)
    if nm["mu2"] <= 0:          # la señal no se distingue del ruido
        return np.nan
    return float(predicted_cos(nm, len(X)))


def reliabilities(SD, ST):
    c = common_direction(SD)
    return {"task": {t: reliability(X) for t, X in ST.items()},
            "domain_raw": {d: reliability(X) for d, X in SD.items()},
            "domain_rel": {d: reliability(X, shift=c) for d, X in SD.items()}}


def alignment(SD, ST, mode="relative", corrected=True, rel=None, means=None):
    """Matriz dominios x tareas. `means` permite pasar promedios ya calculados
    (lo usa el bootstrap); `rel` las confiabilidades (si no, se calculan)."""
    if means is None:
        means = ({d: X.mean(0) for d, X in SD.items()}, {t: X.mean(0) for t, X in ST.items()})
    mD, mT = means
    c = np.mean(list(mD.values()), axis=0)
    if corrected and rel is None:
        rel = reliabilities(SD, ST)
    M = pd.DataFrame(index=list(mD), columns=list(mT), dtype=float)
    for d, gd in mD.items():
        vd = gd - c if mode == "relative" else gd
        for t, gt in mT.items():
            v = cos(gt, vd)
            if corrected:
                fd = rel["domain_rel" if mode == "relative" else "domain_raw"][d]
                v = v / np.sqrt(fd * rel["task"][t])
            M.loc[d, t] = v
    return M


def bootstrap(SD, ST, B=200, mode="relative", corrected=True, seed=0):
    """Remuestrea (con reposición) los documentos de cada dominio y los ejemplos
    de cada tarea. Devuelve un array (B, n_dominios, n_tareas). Las
    confiabilidades se mantienen fijas (las de la muestra completa)."""
    rng = np.random.default_rng(seed)
    rel = reliabilities(SD, ST) if corrected else None

    def resampled_mean(X):
        w = rng.multinomial(len(X), np.full(len(X), 1 / len(X))) / len(X)
        return w @ X

    out = []
    for _ in range(B):
        means = ({d: resampled_mean(X) for d, X in SD.items()},
                 {t: resampled_mean(X) for t, X in ST.items()})
        out.append(alignment(SD, ST, mode, corrected, rel=rel, means=means).values)
    return np.stack(out)


def column_test(M, boots):
    """Para cada tarea: ¿qué dominio está más alineado? y con qué estabilidad."""
    domains, rows = list(M.index), []
    for j, t in enumerate(M.columns):
        col = M[t]
        winner = col.idxmax()
        wins = np.argmax(boots[:, :, j], axis=1)
        p = PAIRED[t]
        rows.append({"tarea": t, "dominio emparejado": p or "(control)",
                     "dominio ganador": winner,
                     "P(ganador) bootstrap": np.mean(wins == domains.index(winner)),
                     "acierto": (winner == p) if p else np.nan,
                     "P(emparejado gana)": np.mean(wins == domains.index(p)) if p else np.nan,
                     "margen": col.max() - col.drop(winner).max()})
    return pd.DataFrame(rows).set_index("tarea")


def binom_p(k, n, p=0.25):
    """P(X >= k) con X ~ Binomial(n, p): probabilidad de acertar k o más por azar."""
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def verdict(ct, rel_task, threshold=5, min_rel=0.3):
    """Criterio de H2 (fijado antes de ver los datos): el dominio emparejado es
    el más alineado en al menos `threshold` de las 8 tareas emparejadas
    (azar: 2/8; P(>=5 | azar) = 0.027). Se reporta también excluyendo las
    tareas cuya dirección no es confiable (f_T < min_rel)."""
    paired = ct[ct["dominio emparejado"] != "(control)"]
    hits = int(paired["acierto"].sum())
    reliable = [t for t in paired.index if rel_task[t] >= min_rel]
    hits_rel = int(paired.loc[reliable, "acierto"].sum())
    return {"aciertos": hits, "de": len(paired), "p_azar": binom_p(hits, len(paired)),
            "aciertos (tareas confiables)": hits_rel, "tareas confiables": len(reliable),
            "p_azar (confiables)": binom_p(hits_rel, len(reliable)) if reliable else np.nan,
            "se cumple": hits >= threshold}


def row_view(M):
    """Para cada dominio: alineación media con sus tareas, con las de otros
    dominios y con los controles."""
    rows = {}
    for d in M.index:
        own = [t for t in M.columns if PAIRED[t] == d]
        other = [t for t in M.columns if PAIRED[t] not in (d, None)]
        ctrl = [t for t in M.columns if PAIRED[t] is None]
        rows[d] = {"propias": M.loc[d, own].mean(), "de otros dominios": M.loc[d, other].mean(),
                   "controles": M.loc[d, ctrl].mean()}
    return pd.DataFrame(rows).T
