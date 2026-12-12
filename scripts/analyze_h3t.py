"""Análisis de la H3 de transferencia entre tareas, tal como está declarado en EXPERIMENTOS.md.

Uso:
    python scripts/analyze_h3t.py [--out results/h3t_lr1e-07] [--pred results/h3t]

E[A, B] = pérdida de B en el original − pérdida de B en el modelo entrenado con A
(mitad B de tareas/v3/, solo la respuesta; promedio sobre ejemplos y semillas).
Positivo = entrenar con A ayudó a B.

Criterio principal: para cada tarea evaluada B, Spearman entre P[·, B] y E[·, B] sobre las
tareas de entrenamiento A ≠ B; se promedia sobre las 10 tareas B. Nula: permutar la
predicción entre las tareas de entrenamiento, por separado en cada columna (20.000 veces).
Respaldada si el promedio es > 0 y p < 0,05, y si pasa el chequeo de la intervención
(entrenar con A mejora A, a más de 2 errores estándar, en las 6 tareas).
Salida: results/h3t/resumen.json, efecto.csv, efecto_error.csv, efecto_aciertos.csv.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("results/h3t")
PRED = Path(sys.argv[sys.argv.index("--pred") + 1]) if "--pred" in sys.argv else Path("results/h3t")  # la predicción no depende de la tasa
TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
SEEDS = [0, 1]
N_PERM = 20_000


def rho(x, y):
    r = spearmanr(x, y).statistic
    return 0.0 if np.isnan(r) else float(r)


def within_column_test(P, E, rows=None, n_perm=N_PERM, seed=0):
    """Promedio sobre columnas del Spearman entre P y E en las filas A ≠ B."""
    rows = rows or list(P.index)
    cols = []
    for b in E.columns:
        r = [a for a in rows if a != b and not np.isnan(E.loc[a, b])]
        if len(r) >= 3:
            cols.append((b, r))
    obs_by = {b: rho(P.loc[r, b].values, E.loc[r, b].values) for b, r in cols}
    obs = float(np.mean(list(obs_by.values())))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = np.mean([rho(rng.permutation(P.loc[r, b].values), E.loc[r, b].values) for b, r in cols])
    return {"rho medio": obs, "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm)),
            "por tarea": obs_by}


if __name__ == "__main__":
    from src.tasks import TASKS
    R = OUT / "runs"
    orig = dict(np.load(R / "original.npz"))
    runs = {(a, s): dict(np.load(R / f"{a}_s{s}.npz")) for a in TRAIN for s in SEEDS if (R / f"{a}_s{s}.npz").exists()}
    seeds = {a: [s for s in SEEDS if (a, s) in runs] for a in TRAIN}
    print("corridas:", seeds)
    E, SE, EA = (pd.DataFrame(index=TRAIN, columns=TASKS, dtype=float) for _ in range(3))
    for a in TRAIN:
        if not seeds[a]:
            continue
        for b in TASKS:
            d = np.mean([orig[f"task:{b}"] - runs[(a, s)][f"task:{b}"] for s in seeds[a]], axis=0)
            E.loc[a, b], SE.loc[a, b] = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            if f"acc:{b}" in orig:
                EA.loc[a, b] = np.mean([runs[(a, s)][f"acc:{b}"].mean() - orig[f"acc:{b}"].mean() for s in seeds[a]])
    E.to_csv(OUT / "efecto.csv"); SE.to_csv(OUT / "efecto_error.csv"); EA.to_csv(OUT / "efecto_aciertos.csv")
    res = {}

    chk = {a: {"mejora": float(E.loc[a, a]), "error": float(SE.loc[a, a])} for a in TRAIN if seeds[a]}
    res["intervencion"] = chk
    res["intervencion_ok"] = bool(len(chk) == len(TRAIN) and all(v["mejora"] > 2 * v["error"] for v in chk.values()))
    print("intervención (entrenar con A mejora A):", {a: round(v["mejora"] / v["error"], 1) for a, v in chk.items()},
          "->", res["intervencion_ok"])

    P = pd.read_csv(PRED / "prediccion.csv", index_col=0).loc[TRAIN, TASKS]
    t = within_column_test(P, E)
    res["principal"] = {**t, "respaldada": bool(t["rho medio"] > 0 and t["p"] < 0.05 and res["intervencion_ok"])}
    print("CRITERIO PRINCIPAL:", {k: v for k, v in res["principal"].items() if k != "por tarea"})

    sec = {}
    for name, f in (("coseno", "prediccion_coseno.csv"), ("n-gramas", "prediccion_ngramas.csv")):
        if (PRED / f).exists():
            sec[name] = within_column_test(pd.read_csv(PRED / f, index_col=0).loc[TRAIN, TASKS], E, n_perm=5000)
    sin_pqa = [a for a in TRAIN if a != "pubmedqa"]
    t5 = within_column_test(P, E, rows=sin_pqa, n_perm=5000)
    sec["sin PubMedQA"] = {**t5, "intervencion_ok": all(chk[a]["mejora"] > 2 * chk[a]["error"] for a in sin_pqa if a in chk)}
    sec["sin SciQ (fila ya vista)"] = within_column_test(P, E, rows=[a for a in TRAIN if a != "sciq"], n_perm=5000)
    acc_cols = [b for b in TASKS if EA[b].notna().any()]
    sec["aciertos"] = within_column_test(P[acc_cols], EA[acc_cols], n_perm=5000)
    off = [(a, b) for a in TRAIN for b in TASKS if a != b]
    sec["global (todos los pares A≠B)"] = rho([P.loc[a, b] for a, b in off], [E.loc[a, b] for a, b in off])
    res["secundarios"] = sec
    for k, v in sec.items():
        print(f"  {k}:", {kk: vv for kk, vv in v.items() if kk != "por tarea"} if isinstance(v, dict) else round(v, 3))
    print("\nEfecto (positivo = ayudó):\n" + E.round(3).to_string())
    print("\nPredicción:\n" + P.round(4).to_string())
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
