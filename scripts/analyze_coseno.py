"""Tasa que baja a cero (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_coseno.py

Con los efectos de results/h3t_coseno (tope 1e-6, coseno a cero): Spearman medio por columna
de Adam, cruda y n-gramas, con y sin PubMedQA, contra 0,34 (tasa 1e-6 constante), y aciertos
de SciQ. Salida: results/h3t_coseno/resumen_coseno.json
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

OUT = Path("results/h3t_coseno")
load = lambda p: pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]
CONSTANTE = 0.34

if __name__ == "__main__":
    E = load(OUT / "efecto.csv")
    P = {"adam": load("results/h3t_adam/160m/prediccion_adam.csv"), "cruda": load("results/h3t/prediccion.csv"),
         "n-gramas": load(NGRAMS)}
    base = json.loads((OUT / "resumen.json").read_text(encoding="utf-8"))
    res = {"intervencion": base["intervencion"], "intervencion_ok": base["intervencion_ok"]}
    for name, rows in (("todas", None), ("sin PubMedQA", [t for t in TRAIN if t != "pubmedqa"])):
        res[name] = {k: {kk: v for kk, v in within_column_test(p, E, rows=rows, n_perm=20_000).items()}
                     for k, p in P.items()}
    acc = {}
    for f, k in ((OUT / "runs/original.npz", "original"), (OUT / "runs/sciq_s0.npz", "sciq s0"), (OUT / "runs/sciq_s1.npz", "sciq s1")):
        z = np.load(f)
        acc[k] = float(z["acc:sciq"].mean())
    res["aciertos SciQ"] = acc
    a = res["todas"]["adam"]
    if not res["intervencion_ok"]:
        res["veredicto"] = "no concluyente (falla la intervención)"
    elif a["p"] < 0.05 and a["rho medio"] > CONSTANTE + 0.05:
        res["veredicto"] = "extiende el régimen"
    elif abs(a["rho medio"] - CONSTANTE) <= 0.05:
        res["veredicto"] = "igual"
    else:
        res["veredicto"] = "peor"
    (OUT / "resumen_coseno.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(res["intervencion"]), acc)
    for s in ("todas", "sin PubMedQA"):
        print(s, {k: (round(v["rho medio"], 3), round(v["p"], 4)) for k, v in res[s].items()})
    print("VEREDICTO:", res["veredicto"])
