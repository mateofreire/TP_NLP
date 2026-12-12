"""¿La geometría de gradientes predice la transferencia más allá de los n-gramas?
Declarado en EXPERIMENTOS.md ("Geometría contra n-gramas"). No entrena nada.

Uso:
    python scripts/geometria_vs_ngramas.py

Principal: por columna B, Spearman parcial de P[·, B] con E[·, B] descontando N[·, B]
(filas A ≠ B), promedio sobre columnas; nula = permutar P dentro de cada columna.
Secundario: ρ(P) − ρ(N) con IC 95% por bootstrap sobre los ejemplos de evaluación.
Salida: results/geometria_vs_ngramas.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analyze_h3t import SEEDS, TRAIN, rho  # noqa: E402
from src.tasks import TASKS  # noqa: E402

MODELS = {"160M": (Path("results/h3t_lr1e-07"), Path("results/h3t")),
          "410M": (Path("results/h3t_410m"), Path("results/h3t_410m"))}
NGRAMS = Path("results/h3t/prediccion_ngramas.csv")
N_PERM, N_BOOT = 20_000, 2000


def ranks(v):
    return pd.Series(v).rank().values


def partial(x, y, z):
    """Spearman parcial de x e y descontando z (correlación de residuos sobre rangos)."""
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    ex, ey = res(rx), res(ry)
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ex, ey)[0, 1])


def per_example(out):
    """d[b] = matriz (tareas de entrenamiento × ejemplos) de mejora por ejemplo."""
    R = out / "runs"
    orig = dict(np.load(R / "original.npz"))
    runs = {(a, s): dict(np.load(R / f"{a}_s{s}.npz")) for a in TRAIN for s in SEEDS}
    return {b: np.stack([np.mean([orig[f"task:{b}"] - runs[(a, s)][f"task:{b}"] for s in SEEDS], axis=0)
                         for a in TRAIN]) for b in TASKS}


def col_mean(f, P, N, E):
    vals = {}
    for b in TASKS:
        r = [i for i, a in enumerate(TRAIN) if a != b]
        vals[b] = f(P[r, TASKS.index(b)], E[r, TASKS.index(b)], N[r, TASKS.index(b)])
    return float(np.mean(list(vals.values()))), vals


def analyze(out, pred, seed=0):
    d = per_example(out)
    E = np.stack([d[b].mean(axis=1) for b in TASKS], axis=1)
    P = pd.read_csv(pred / "prediccion.csv", index_col=0).loc[TRAIN, TASKS].values
    N = pd.read_csv(NGRAMS, index_col=0).loc[TRAIN, TASKS].values
    obs, by = col_mean(partial, P, N, E)
    rng = np.random.default_rng(seed)
    cols = [(TASKS.index(b), np.array([i for i, a in enumerate(TRAIN) if a != b])) for b in TASKS]
    null = np.empty(N_PERM)
    for k in range(N_PERM):
        Pp = P.copy()
        for j, r in cols:
            Pp[r, j] = rng.permutation(P[r, j])
        null[k] = col_mean(partial, Pp, N, E)[0]
    p = float((1 + np.sum(null >= obs - 1e-12)) / (1 + N_PERM))

    simple = lambda x, y, z: rho(x, y)
    diff = col_mean(simple, P, N, E)[0] - col_mean(simple, N, N, E)[0]
    boots = []
    for _ in range(N_BOOT):
        Eb = np.stack([d[b][:, rng.integers(0, d[b].shape[1], d[b].shape[1])].mean(axis=1) for b in TASKS], axis=1)
        boots.append(col_mean(simple, P, N, Eb)[0] - col_mean(simple, N, N, Eb)[0])
    return {"parcial medio": obs, "p": p, "por tarea": by,
            "rho geometria": col_mean(simple, P, N, E)[0], "rho ngramas": col_mean(simple, N, N, E)[0],
            "diferencia": diff, "ic95 diferencia": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


if __name__ == "__main__":
    res = {m: analyze(o, p) for m, (o, p) in MODELS.items()}
    pos = [r["parcial medio"] > 0 and r["p"] < 0.05 for r in res.values()]
    neg = [r["parcial medio"] <= 0 for r in res.values()]
    res["veredicto"] = "aporta" if all(pos) else ("no aporta" if all(neg) else "no concluyente")
    for m in MODELS:
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[m].items() if k != "por tarea"})
        print("   por tarea:", {k: round(v, 2) for k, v in res[m]["por tarea"].items()})
    print("VEREDICTO:", res["veredicto"])
    Path("results/geometria_vs_ngramas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
