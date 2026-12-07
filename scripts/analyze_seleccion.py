"""Elegir datos con la predicción (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_seleccion.py

Para cada régimen, tarea evaluada B y predictor, se elige la tarea de entrenamiento A ≠ B con
la predicción más alta. Ganancia normalizada por columna = (efecto de la elegida − media) /
(mejor − media): 1 = elige la mejor, 0 = lo esperado al azar. Nula: predicciones permutadas
dentro de cada columna. Salida: results/seleccion/resumen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analyze_h3t import TRAIN  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/seleccion")
R = Path("results")
NG = R / "h3t/prediccion_ngramas.csv"
REG = {  # régimen: (carpeta de efectos, cruda, adam)
    "160M 1e-7": ("h3t_lr1e-07", "h3t/prediccion.csv", "h3t_adam/160m/prediccion_adam.csv"),
    "160M 1e-6": ("h3t_lr1e-06", "h3t/prediccion.csv", "h3t_adam/160m/prediccion_adam.csv"),
    "160M 1e-5": ("h3t", "h3t/prediccion.csv", "h3t_adam/160m/prediccion_adam.csv"),
    "410M 1e-7": ("h3t_410m", "h3t_410m/prediccion.csv", "h3t_adam/410m/prediccion_adam.csv"),
    "160M SGD": ("h3t_sgd", "h3t/prediccion.csv", "h3t_adam/160m/prediccion_adam.csv"),
}
N_PERM = 20_000
load = lambda p: pd.read_csv(p, index_col=0).reindex(index=TRAIN, columns=TASKS)


def columns(E):
    out = []
    for b in TASKS:
        rows = [a for a in TRAIN if a != b and not np.isnan(E.loc[a, b])]
        e = E.loc[rows, b].values
        if len(rows) >= 3 and e.max() > e.mean():
            out.append((b, rows, e))
    return out


def gain(pred, e):
    return (e[int(np.argmax(pred))] - e.mean()) / (e.max() - e.mean())


def evaluate(P, E, EA):
    cols = columns(E)
    per, hits, acc = {}, 0, []
    for b, rows, e in cols:
        p = P.loc[rows, b].values
        per[b] = {"elegida": rows[int(np.argmax(p))], "mejor": rows[int(np.argmax(e))], "ganancia": float(gain(p, e))}
        hits += per[b]["elegida"] == per[b]["mejor"]
        if EA is not None and not np.isnan(EA.loc[per[b]["elegida"], b]):
            acc.append(float(EA.loc[per[b]["elegida"], b]))
            per[b]["aciertos de la elegida"] = acc[-1]
    obs = float(np.mean([v["ganancia"] for v in per.values()]))
    rng = np.random.default_rng(0)
    null = np.array([np.mean([gain(rng.permutation(P.loc[rows, b].values), e) for b, rows, e in cols])
                     for _ in range(N_PERM)])
    return {"ganancia media": obs, "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + N_PERM)),
            "elige la mejor": f"{hits}/{len(cols)}",
            "aciertos medios de la elegida": float(np.mean(acc)) if acc else None, "por tarea": per}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (eff, raw, adam) in REG.items():
        E = load(R / eff / "efecto.csv")
        EA = load(R / eff / "efecto_aciertos.csv") if (R / eff / "efecto_aciertos.csv").exists() else None
        res[name] = {k: evaluate(load(R / p) if k != "n-gramas" else load(NG), E, EA)
                     for k, p in (("adam", adam), ("cruda", raw), ("n-gramas", NG))}
        # referencia: aciertos medios si se eligiera la mejor por efecto en pérdida, y al azar
        if EA is not None:
            cols = columns(E)
            res[name]["referencia aciertos"] = {
                "mejor por pérdida": float(np.nanmean([EA.loc[rows[int(np.argmax(e))], b] for b, rows, e in cols])),
                "al azar": float(np.nanmean([np.nanmean(EA.loc[rows, b].values) for b, rows, e in cols]))}
        print(name, {k: (round(v["ganancia media"], 2), round(v["p"], 4), v["elige la mejor"],
                         None if v["aciertos medios de la elegida"] is None else round(v["aciertos medios de la elegida"], 4))
                     for k, v in res[name].items() if k != "referencia aciertos"}, res[name].get("referencia aciertos"))
    ok = all(res[r]["adam"]["p"] < 0.05 and res[r]["adam"]["ganancia media"] > res[r]["n-gramas"]["ganancia media"]
             for r in ("160M 1e-7", "160M 1e-6"))
    some = all(res[r]["adam"]["p"] < 0.05 for r in ("160M 1e-7", "160M 1e-6"))
    res["veredicto"] = "sirve para elegir" if ok else ("parcial" if some else "no sirve")
    (OUT / "resumen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("VEREDICTO:", res["veredicto"])
