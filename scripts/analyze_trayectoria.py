"""Análisis de las flechas sobre una trayectoria común (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_trayectoria.py [carpeta]   # por defecto results/h3t_trayectoria

P_tray[A, B] = suma sobre los puntos k de <dirección de Adam de A, flecha de evaluación de B>,
contra los efectos medidos con tasa 1e-5 (sin y con mezcla). Salida:
results/h3t_trayectoria/resumen.json y prediccion_*.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.analyze_adam import load  # noqa: E402
from scripts.analyze_h3t import TRAIN, rho, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS, N_BOOT, col_mean, partial, per_example  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/h3t_trayectoria")
PASOS = [0, 25, 50, 75, 102]
SETS = {"1e-5 sin mezcla": (Path("results/h3t"), 0.33), "1e-5 con mezcla": (Path("results/h3t_mezcla"), 0.30)}


def arrows(k):
    if k == 0 and not (OUT / "flechas_0.npz").exists():
        a, e = np.load("results/h3t_adam/160m/flechas_adam.npz"), np.load("results/h3t/flechas.npz")
        return {**{f"adam:{t}": a[f"adam:{t}"] for t in TRAIN}, **{f"evaluar:{b}": e[f"evaluar:{b}"] for b in TASKS}}
    return dict(np.load(OUT / f"flechas_{k}.npz"))


def table(f):
    return pd.DataFrame({b: {t: f(t, b) for t in TRAIN} for b in TASKS}).loc[TRAIN, TASKS]


if __name__ == "__main__":
    F = {k: arrows(k) for k in PASOS}
    dot = {k: table(lambda t, b, k=k: float(F[k][f"adam:{t}"] @ F[k][f"evaluar:{b}"])) for k in PASOS}
    cos = {k: table(lambda t, b, k=k: float(F[k][f"adam:{t}"] @ F[k][f"evaluar:{b}"] / np.linalg.norm(F[k][f"adam:{t}"])
                                            / np.linalg.norm(F[k][f"evaluar:{b}"]))) for k in PASOS}
    if not (OUT / "flechas_0.npz").exists():
        assert np.allclose(dot[0].values, load(Path("results/h3t_adam/160m/prediccion_adam.csv")).values, rtol=1e-4)
    preds = {"trayectoria": sum(dot.values()), "trayectoria coseno": sum(cos.values()),
             **{f"solo paso {k}": dot[k] for k in PASOS}, "n-gramas": load(NGRAMS)}
    preds["trayectoria"].to_csv(OUT / "prediccion_trayectoria.csv")
    preds["trayectoria coseno"].to_csv(OUT / "prediccion_trayectoria_coseno.csv")
    res = {}
    for name, (eff, ng) in SETS.items():
        E = load(eff / "efecto.csv")
        r = {k: within_column_test(P, E, n_perm=20_000 if k == "trayectoria" else 5000) for k, P in preds.items()}
        d = per_example(eff)
        Pt, P0, N = preds["trayectoria"].values, dot[0].values, preds["n-gramas"].values
        simple = lambda x, y, z: rho(x, y)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(N_BOOT):
            Eb = np.stack([d[b][:, rng.integers(0, d[b].shape[1], d[b].shape[1])].mean(axis=1) for b in TASKS], axis=1)
            boots.append(col_mean(simple, Pt, N, Eb)[0] - col_mean(simple, P0, N, Eb)[0])
        res[name] = r
        res[name]["trayectoria - adam en el original"] = {
            "diferencia": r["trayectoria"]["rho medio"] - r["solo paso 0"]["rho medio"],
            "ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        res[name]["trayectoria parcial descontando n-gramas"] = col_mean(partial, Pt, N, E.values)[0]
        if "mezcla" in name:
            rows = [a for a in TRAIN if a != "pubmedqa"]
            res[name]["trayectoria sin pubmedqa"] = within_column_test(
                preds["trayectoria"].drop(columns="pubmedqa"), E.drop(columns="pubmedqa"), rows=rows, n_perm=5000)
        res[name]["predice"] = bool(r["trayectoria"]["p"] < 0.05 and r["trayectoria"]["rho medio"] > ng)
    n = sum(res[k]["predice"] for k in SETS)
    res["veredicto"] = {2: "la trayectoria común predice con pasos grandes", 1: "parcial", 0: "no predice"}[n]
    for k in SETS:
        print(k)
        for kk, v in res[k].items():
            print("  ", kk, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "por tarea"}
                  if isinstance(v, dict) else (round(v, 3) if isinstance(v, float) else v))
    print("VEREDICTO:", res["veredicto"])
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
