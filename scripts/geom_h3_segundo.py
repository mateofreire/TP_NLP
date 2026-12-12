"""Predicción geométrica del segundo experimento de H3 (ver EXPERIMENTOS.md).

Uso (después de compute_sketches.py y compute_task_sketches.py):
    python scripts/geom_h3_segundo.py

c = dirección común de los 4 subdominios de la base. arxiv_visto NO entra en c.
Guarda en results/h3_segundo/:
    prediccion.csv                 P = <g_T, g_D - c>, 5 subdominios x 10 tareas (principal)
    prediccion_<nombre>.csv        predictores secundarios
    prediccion_dominios.csv        control positivo subdominio -> subdominio (4 x 4)
    reproduccion.json              P de los 40 pares contra results/h3/prediccion.csv
    arxiv_visto_check.json         pérdida del modelo sin entrenar: arxiv_visto vs arxiv
    geom_means.npz                 gradiente medio de cada subdominio y tarea (para rehacer)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import h1, h2, h3  # noqa: E402
from src.h3_segundo import BASE, EXTRA  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3_segundo")


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SD = h1.load_sketches(BASE + EXTRA, group="body")
    ST = h2.load_task_sketches(TASKS, group="body")
    SB = {d: SD[d] for d in BASE}
    tasks = [f"task:{t}" for t in TASKS]

    preds = {k: v.rename(columns=lambda t: f"task:{t}") for k, v in h3.predictors(SB, ST).items()}
    c = np.mean([SB[d].mean(0) for d in BASE], axis=0)
    mT = {t: X.mean(0) for t, X in ST.items()}
    for d in EXTRA:
        gd = SD[d].mean(0)
        extra = {"producto interno relativo <g_T, g_D - c>": {f"task:{t}": float(g @ (gd - c)) for t, g in mT.items()},
                 "coseno relativo": {f"task:{t}": cos(g, gd - c) for t, g in mT.items()},
                 "coseno crudo cos(g_T, g_D)": {f"task:{t}": cos(g, gd) for t, g in mT.items()},
                 "coseno relativo corregido": {f"task:{t}": np.nan for t in mT}}
        for k in preds:
            preds[k].loc[d] = pd.Series(extra[k])
    names = {"producto interno relativo <g_T, g_D - c>": "prediccion.csv",
             "coseno relativo corregido": "prediccion_coseno_relativo_corregido.csv",
             "coseno relativo": "prediccion_coseno_relativo.csv",
             "coseno crudo cos(g_T, g_D)": "prediccion_coseno_crudo.csv"}
    for k, v in preds.items():
        v[tasks].to_csv(OUT / names[k])
    h3.domain_predictor(SB).to_csv(OUT / "prediccion_dominios.csv")

    P = preds["producto interno relativo <g_T, g_D - c>"].loc[BASE, tasks]
    old = pd.read_csv("results/h3/prediccion.csv", index_col=0).loc[BASE, tasks]
    rep = {"pearson": float(np.corrcoef(P.values.ravel(), old.values.ravel())[0, 1]),
           "spearman": h3.spearman(P.values, old.values)}
    rep["reproduce"] = rep["pearson"] > 0.99
    (OUT / "reproduccion.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("reproducción de la predicción del primer experimento:", rep)

    loss = {d: np.load(Path("data/sketches") / f"{d}.npz")["loss"] for d in ["arxiv", "arxiv_visto"]}
    chk = {d: {"media": float(v.mean()), "error estandar": float(v.std(ddof=1) / np.sqrt(len(v))),
               "n": int(len(v))} for d, v in loss.items()}
    chk["valido"] = chk["arxiv_visto"]["media"] < chk["arxiv"]["media"]
    (OUT / "arxiv_visto_check.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print("chequeo de arxiv_visto:", chk)

    np.savez(OUT / "geom_means.npz", **{f"dom:{d}": X.mean(0) for d, X in SD.items()},
             **{f"task:{t}": g for t, g in mT.items()})
