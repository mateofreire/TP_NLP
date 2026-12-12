"""Réplica de la predicción de Adam con otros lotes (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_adam_s1.py

Compara la predicción con la dirección de Adam estimada con los lotes de semilla 1
(results/h3t_adam_s1) contra la de semilla 0 (results/h3t_adam), con los efectos de tasa
1e-7 de cada modelo. Salida: results/h3t_adam_s1/resumen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3t_adam_s1")
MODELS = {"160M": (Path("results/h3t_lr1e-07"), Path("results/h3t"), Path("results/h3t_adam/160m"), OUT / "160m"),
          "410M": (Path("results/h3t_410m"), Path("results/h3t_410m"), Path("results/h3t_adam/410m"), OUT / "410m")}
load = lambda p: pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]

if __name__ == "__main__":
    res = {}
    for m, (eff, pred, s0, s1) in MODELS.items():
        E = load(eff / "efecto.csv")
        P0, P1 = load(s0 / "prediccion_adam.csv"), load(s1 / "prediccion_adam.csv")
        # la suma de las dos semillas: cada una normalizada por su escala para pesar igual
        Ps = P0 / np.abs(P0.values).mean() + P1 / np.abs(P1.values).mean()
        r = {"semilla 0": within_column_test(P0, E, n_perm=20_000),
             "semilla 1": within_column_test(P1, E, n_perm=20_000),
             "suma": within_column_test(Ps, E, n_perm=20_000),
             "cruda": within_column_test(load(pred / "prediccion.csv"), E, n_perm=5000),
             "n-gramas": within_column_test(load(NGRAMS), E, n_perm=5000)}
        res[m] = {k: {"rho medio": v["rho medio"], "p": v["p"]} for k, v in r.items()}
        res[m]["diferencia s1 - s0"] = r["semilla 1"]["rho medio"] - r["semilla 0"]["rho medio"]
        res[m]["spearman entre predicciones (60 celdas)"] = float(spearmanr(P0.values.ravel(), P1.values.ravel()).statistic)
        f1 = np.load(s1 / "flechas_adam.npz")
        if (s0 / "flechas_adam.npz").exists():
            f0 = np.load(s0 / "flechas_adam.npz")
            res[m]["coseno entre direcciones"] = {t: float(f0[f"adam:{t}"] @ f1[f"adam:{t}"] / np.linalg.norm(f0[f"adam:{t}"]) / np.linalg.norm(f1[f"adam:{t}"])) for t in TRAIN}
        else:
            res[m]["coseno entre direcciones"] = "falta flechas_adam.npz de semilla 0"
        res[m]["por tarea semilla 1"] = r["semilla 1"]["por tarea"]
    ok = all(res[m]["semilla 1"]["rho medio"] > max(res[m]["cruda"]["rho medio"], res[m]["n-gramas"]["rho medio"])
             and res[m]["semilla 1"]["p"] < 0.05 for m in MODELS)
    bad = any(res[m]["semilla 1"]["rho medio"] <= res[m]["cruda"]["rho medio"] for m in MODELS)
    res["veredicto"] = "se replica" if ok else ("no se replica" if bad else "parcial")
    (OUT / "resumen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({m: {k: v for k, v in res[m].items() if k != "por tarea semilla 1"} for m in MODELS}, indent=1, ensure_ascii=False))
    print(res["veredicto"])
