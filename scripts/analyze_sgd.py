"""Entrenar con SGD (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_sgd.py

Con los efectos de results/h3t_sgd (SGD, tasa 1e-5): Spearman medio por columna de la
predicción cruda, la de Adam y n-gramas, con y sin la fila de PubMedQA, y el veredicto
declarado. Salida: results/h3t_sgd/resumen_sgd.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3t_sgd")
load = lambda p: pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]

if __name__ == "__main__":
    E = load(OUT / "efecto.csv")
    P = {"cruda": load("results/h3t/prediccion.csv"), "adam": load("results/h3t_adam/160m/prediccion_adam.csv"),
         "n-gramas": load(NGRAMS)}
    base = json.loads((OUT / "resumen.json").read_text())
    res = {"intervencion": base["intervencion"], "intervencion_ok": base["intervencion_ok"]}
    for name, rows in (("todas", None), ("sin PubMedQA", [t for t in TRAIN if t != "pubmedqa"])):
        res[name] = {k: {kk: v for kk, v in within_column_test(p, E, rows=rows, n_perm=20_000).items()}
                     for k, p in P.items()}
    c, a = res["todas"]["cruda"], res["todas"]["adam"]
    if not res["intervencion_ok"]:
        res["veredicto"] = "no concluyente (falla la intervención)"
    elif c["p"] < 0.05 and c["rho medio"] >= a["rho medio"] - 0.05:
        res["veredicto"] = "se sostiene"
    elif a["rho medio"] - c["rho medio"] > 0.10:
        res["veredicto"] = "no se sostiene"
    else:
        res["veredicto"] = "parcial"
    (OUT / "resumen_sgd.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(res["intervencion"], indent=0))
    for s in ("todas", "sin PubMedQA"):
        print(s, {k: (round(v["rho medio"], 3), round(v["p"], 4)) for k, v in res[s].items()})
    print({k: round(v, 2) for k, v in res["todas"]["cruda"]["por tarea"].items()})
    print({k: round(v, 2) for k, v in res["todas"]["adam"]["por tarea"].items()})
    print("VEREDICTO:", res["veredicto"])
