"""Flechas de Adam (160M) contra los efectos medidos con tasa 1e-5, con y sin mezcla
(ver EXPERIMENTOS.md, "Flechas de Adam con pasos grandes"). Sin GPU.

Uso:
    python scripts/analyze_adam_1e5.py

Salida: results/h3t_adam/resumen_1e-5.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from scripts.analyze_adam import load  # noqa: E402
from scripts.analyze_h3t import TRAIN, rho, within_column_test  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS, N_BOOT, col_mean, partial, per_example  # noqa: E402
from src.tasks import TASKS  # noqa: E402

ADAM = Path("results/h3t_adam/160m")
SETS = {"1e-5 sin mezcla": (Path("results/h3t"), 0.33), "1e-5 con mezcla": (Path("results/h3t_mezcla"), 0.30)}

if __name__ == "__main__":
    preds = {"original": load(Path("results/h3t/prediccion.csv")), "adam": load(ADAM / "prediccion_adam.csv"),
             "adam coseno": load(ADAM / "prediccion_adam_coseno.csv"), "m (sin Adam)": load(ADAM / "prediccion_m.csv"),
             "n-gramas": load(NGRAMS)}
    res = {}
    for name, (eff, ng) in SETS.items():
        E = load(eff / "efecto.csv")
        r = {k: within_column_test(P, E, n_perm=20_000 if k == "adam" else 5000) for k, P in preds.items()}
        d = per_example(eff)
        Pa, Po, N = preds["adam"].values, preds["original"].values, preds["n-gramas"].values
        simple = lambda x, y, z: rho(x, y)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(N_BOOT):
            Eb = np.stack([d[b][:, rng.integers(0, d[b].shape[1], d[b].shape[1])].mean(axis=1) for b in TASKS], axis=1)
            boots.append(col_mean(simple, Pa, N, Eb)[0] - col_mean(simple, Po, N, Eb)[0])
        res[name] = r
        res[name]["adam - original"] = {"diferencia": r["adam"]["rho medio"] - r["original"]["rho medio"],
                                        "ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        res[name]["adam parcial descontando n-gramas"] = col_mean(partial, Pa, N, E.values)[0]
        if "mezcla" in name:
            rows = [a for a in TRAIN if a != "pubmedqa"]
            Ec = E.drop(columns="pubmedqa")
            res[name]["adam sin pubmedqa"] = within_column_test(preds["adam"].drop(columns="pubmedqa"), Ec, rows=rows, n_perm=5000)
        res[name]["predice"] = bool(r["adam"]["p"] < 0.05 and r["adam"]["rho medio"] > ng)
    n = sum(res[k]["predice"] for k in SETS)
    res["veredicto"] = {2: "Adam predice con pasos grandes", 1: "parcial", 0: "no predice"}[n]
    for k in SETS:
        print(k)
        for kk, v in res[k].items():
            print("  ", kk, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "por tarea"}
                  if isinstance(v, dict) else (round(v, 3) if isinstance(v, float) else v))
    print("VEREDICTO:", res["veredicto"])
    Path("results/h3t_adam/resumen_1e-5.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
