"""Análisis de la predicción adaptada a Adam (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_adam.py

Para 160M (efectos de results/h3t_lr1e-07) y 410M (results/h3t_410m): Spearman medio
por columna de cada predicción con los efectos ya medidos, IC del 95% de
ρ(Adam) − ρ(original) por bootstrap de ejemplos, parcial descontando n-gramas y la
predicción de MedMCQA sobre sí misma. Salida: results/h3t_adam/resumen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analyze_h3t import TRAIN, rho, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS, N_BOOT, col_mean, partial, per_example  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3t_adam")
MODELS = {"160M": (Path("results/h3t_lr1e-07"), Path("results/h3t"), OUT / "160m"),
          "410M": (Path("results/h3t_410m"), Path("results/h3t_410m"), OUT / "410m")}


def load(path):
    return pd.read_csv(path, index_col=0).loc[TRAIN, TASKS]


if __name__ == "__main__":
    res = {}
    for m, (eff, pred, adam) in MODELS.items():
        E = load(eff / "efecto.csv")
        preds = {"original": load(pred / "prediccion.csv"), "coseno original": load(pred / "prediccion_coseno.csv"),
                 "adam": load(adam / "prediccion_adam.csv"), "adam coseno": load(adam / "prediccion_adam_coseno.csv"),
                 "m (mismos datos, sin Adam)": load(adam / "prediccion_m.csv")}
        r = {k: within_column_test(P, E, n_perm=20_000 if k == "adam" else 5000) for k, P in preds.items()}
        d = per_example(eff)
        Pa, Po, N = preds["adam"].values, preds["original"].values, load(NGRAMS).values
        simple = lambda x, y, z: rho(x, y)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(N_BOOT):
            Eb = np.stack([d[b][:, rng.integers(0, d[b].shape[1], d[b].shape[1])].mean(axis=1) for b in TASKS], axis=1)
            boots.append(col_mean(simple, Pa, N, Eb)[0] - col_mean(simple, Po, N, Eb)[0])
        res[m] = {k: {kk: vv for kk, vv in v.items()} for k, v in r.items()}
        res[m]["adam - original"] = {"diferencia": r["adam"]["rho medio"] - r["original"]["rho medio"],
                                     "ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        res[m]["adam parcial descontando n-gramas"] = col_mean(partial, Pa, N, E.values)[0]
        res[m]["medmcqa sobre si misma"] = {"original": float(preds["original"].loc["medmcqa", "medmcqa"]),
                                            "adam": float(preds["adam"].loc["medmcqa", "medmcqa"])}
    orig = {"160M": res["160M"]["original"]["rho medio"], "410M": res["410M"]["original"]["rho medio"]}
    better = [res[m]["adam"]["rho medio"] > orig[m] and res[m]["adam"]["p"] < 0.05 for m in MODELS]
    worse = [res[m]["adam"]["rho medio"] <= orig[m] for m in MODELS]
    res["veredicto"] = "mejora" if all(better) else ("no mejora" if all(worse) else "no concluyente")
    for m in MODELS:
        print(m)
        for k, v in res[m].items():
            print("  ", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "por tarea"}
                  if isinstance(v, dict) else round(v, 3))
    print("VEREDICTO:", res["veredicto"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
