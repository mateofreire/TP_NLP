"""Análisis exploratorios del segundo experimento de H3 (decididos el 13/11, DESPUÉS de
ver los resultados; no deciden nada, ver EXPERIMENTOS.md).

Uso:
    python scripts/exploratorio_h3_segundo.py

1. Predictor de familia: G[D, T] = +1 si D y T son de la misma familia (prosa = arxiv,
   pubmed; formal = math, python), -1 si son de familias distintas, 0 en las tareas de
   control. ¿Cuánto del acierto de la geometría explica solo la familia?
   - Spearman de G con E (mismo test de permutación de columnas que el principal).
   - Spearman parcial de P con E descontando G.
   - Dentro de cada familia: para cada tarea, ¿P ordena igual que E a los dos
     subdominios de la misma familia? (10 tareas x 2 familias = 20 comparaciones).
2. Geometría contra n-gramas: diferencia de rho con intervalo por bootstrap sobre los
   ejemplos (los mismos remuestreos para los dos predictores).

Salida: results/h3_segundo/exploratorio.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import h2, h3  # noqa: E402
from src.h3_segundo import BASE, CONDITIONS  # noqa: E402
from src.tasks import PAIRED, TASKS  # noqa: E402

OUT = Path("results/h3_segundo")
TT = [f"task:{t}" for t in TASKS]
FAM = {"arxiv": "prosa", "pubmed": "prosa", "math": "formal", "python": "formal"}


def partial_spearman(x, y, z):
    """Spearman parcial de x e y descontando z (sobre rangos)."""
    r = lambda v: pd.Series(np.ravel(v)).rank().values
    rx, ry, rz = r(x), r(y), r(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


if __name__ == "__main__":
    runs = h3.load_runs(OUT / "runs")
    seeds = h3.complete_seeds(runs, CONDITIONS)
    imp = h3.improvements(runs, BASE, TT, seeds)
    E, _ = h3.effect_tables(imp, BASE)
    P = pd.read_csv(OUT / "prediccion.csv", index_col=0).loc[BASE, TT]
    P0 = pd.read_csv(OUT / "prediccion_ngramas.csv", index_col=0).loc[BASE, TT]
    G = pd.DataFrame({f"task:{t}": {d: (0 if PAIRED[t] is None else (1 if FAM[d] == FAM[PAIRED[t]] else -1))
                                    for d in BASE} for t in TASKS}).loc[BASE, TT]
    res = {"nota": "exploratorio, decidido después de ver los resultados"}

    tg = h3.column_permutation_test(G, E)
    res["familia"] = {"rho": tg["rho"], "p": tg["p"]}
    res["geometria"] = {"rho": h3.spearman(P.values, E.values)}
    res["parcial_geometria_descontando_familia"] = partial_spearman(P.values, E.values, G.values)
    res["parcial_familia_descontando_geometria"] = partial_spearman(G.values, E.values, P.values)

    rows = []
    for t in TT:
        for a, b in (("arxiv", "pubmed"), ("math", "python")):
            dp, de = P.loc[a, t] - P.loc[b, t], E.loc[a, t] - E.loc[b, t]
            rows.append({"tarea": t, "par": f"{a} vs {b}", "acierta": bool(np.sign(dp) == np.sign(de))})
    k, n = sum(r["acierta"] for r in rows), len(rows)
    res["dentro_de_familia"] = {"aciertos": k, "de": n, "p (azar 50%)": h2.binom_p(k, n, 0.5),
                                "detalle": rows}

    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        Eb = np.stack([imp[t][:, rng.integers(0, imp[t].shape[1], imp[t].shape[1])].mean(axis=1)
                       for t in TT], axis=1)
        diffs.append(h3.spearman(P.values, Eb) - h3.spearman(P0.values, Eb))
    obs = h3.spearman(P.values, E.values) - h3.spearman(P0.values, E.values)
    res["geometria_menos_ngramas"] = {"diferencia": obs, "ic95": [float(np.percentile(diffs, 2.5)),
                                                                   float(np.percentile(diffs, 97.5))],
                                      "nota": "bootstrap solo sobre el ruido de los ejemplos (P y P0 fijos)"}

    (OUT / "exploratorio.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "dentro_de_familia"}, indent=1, ensure_ascii=False))
    print("dentro de familia:", k, "de", n, "p =", round(res["dentro_de_familia"]["p (azar 50%)"], 3))
    for r in rows:
        print(" ", r["tarea"], r["par"], "OK" if r["acierta"] else "falla")
