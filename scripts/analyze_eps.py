"""Hiperparámetro ε de Adam (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_eps.py

Predicción P[A,B] = <m/(√v+ε) de A, gradiente de evaluación de B> para cada ε guardado en
results/h3t_eps/flechas, contra los efectos de entrenar con ε = 1e-3 (results/h3t_eps) y con
ε = 1e-8 (results/h3t_lr1e-07). Salida: results/h3t_eps/resumen_eps.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3t_eps")
EPS = ["1e-08", "1e-06", "1e-05", "0.0001", "0.001"]
load = lambda p: pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]

if __name__ == "__main__":
    F = np.load(OUT / "flechas/flechas_adam.npz")
    G = np.load("results/h3t/flechas.npz")
    preds = {f"eps {e}": pd.DataFrame([[float(F[f"adam_eps{e}:{a}"] @ G[f"evaluar:{b}"]) for b in TASKS] for a in TRAIN],
                                      index=TRAIN, columns=TASKS) for e in EPS}
    preds["cruda"] = load("results/h3t/prediccion.csv")
    preds["n-gramas"] = load(NGRAMS)
    res = {"cuantiles sqrt(v) (0,1 0,25 0,5 0,75 0,9 0,99)": {t: [float(x) for x in F[f"cuantiles_sqrtv:{t}"]] for t in TRAIN}}
    for name, eff in (("entrenado con eps 1e-3", OUT), ("entrenado con eps 1e-8", Path("results/h3t_lr1e-07"))):
        E = load(eff / "efecto.csv")
        res[name] = {k: within_column_test(P, E, n_perm=20_000) for k, P in preds.items()}
        res[name] = {k: {"rho medio": v["rho medio"], "p": v["p"]} for k, v in res[name].items()}
        res[name]["eps 1e-3 - eps 1e-8"] = res[name]["eps 0.001"]["rho medio"] - res[name]["eps 1e-08"]["rho medio"]
    d = res["entrenado con eps 1e-3"]["eps 1e-3 - eps 1e-8"]
    ok = json.load(open(OUT / "resumen.json", encoding="utf-8"))["intervencion_ok"]
    res["veredicto"] = ("no concluyente" if not ok else "el ajuste al optimizador importa" if d > 0.05
                        else "no importa" if d < -0.05 else "empate")
    (OUT / "resumen_eps.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k in ("entrenado con eps 1e-3", "entrenado con eps 1e-8"):
        print(k, {a: (round(b["rho medio"], 3), round(b["p"], 4)) if isinstance(b, dict) else round(b, 3) for a, b in res[k].items()})
    print("VEREDICTO:", res["veredicto"])
