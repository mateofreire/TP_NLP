"""Elegir datos: prueba con ARC-Easy completo (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_arc_completo.py

Aciertos en ARC-Easy completo (2123 preguntas) del original y de las 6 tareas de
entrenamiento con 2 semillas; McNemar exacto de la elegida contra el original y contra la
peor según la predicción, por semilla. Salida: results/arc_completo/resumen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from scripts.analyze_h3t import TRAIN  # noqa: E402
from scripts.gate import mcnemar_p  # noqa: E402

OUT = Path("results/arc_completo")
ELEGIDA, PEOR = "sciq", "medmcqa"

if __name__ == "__main__":
    acc = lambda n: np.load(OUT / "runs" / f"{n}.npz")["acc:arc_easy"]
    orig = acc("original")
    A = {t: [acc(f"{t}_s{s}") for s in (0, 1)] for t in TRAIN}
    tabla = {t: {"aciertos s0": float(A[t][0].mean()), "aciertos s1": float(A[t][1].mean()),
                 "aciertos medios": float(np.mean([x.mean() for x in A[t]])),
                 "ganancia (puntos)": 100 * float(np.mean([x.mean() for x in A[t]]) - orig.mean())} for t in TRAIN}
    vs = lambda a, b: [dict(zip(("p", "gana en", "pierde en"), mcnemar_p(a[s], b[s] if isinstance(b, list) else b))) for s in (0, 1)]
    contra_original = vs(A[ELEGIDA], orig)
    contra_peor = vs(A[ELEGIDA], A[PEOR])
    otras = [t for t in TRAIN if t != ELEGIDA]
    azar = float(np.mean([tabla[t]["aciertos medios"] for t in otras]))
    c1 = all(r["p"] < 0.05 and r["gana en"] > r["pierde en"] for r in contra_original)
    c2 = all(r["p"] < 0.05 and r["gana en"] > r["pierde en"] for r in contra_peor) and tabla[ELEGIDA]["aciertos medios"] > azar
    P = pd.read_csv("results/h3t_adam/160m/prediccion_adam.csv", index_col=0).loc[TRAIN, "arc_easy"]
    res = {"n preguntas": int(len(orig)), "original": float(orig.mean()), "por tarea": tabla,
           "promedio de las no elegidas": azar,
           "elegida contra original": contra_original, "elegida contra peor": contra_peor,
           "spearman prediccion - ganancia": float(spearmanr(P.values, [tabla[t]["ganancia (puntos)"] for t in TRAIN]).statistic),
           "veredicto": "la demostración funciona" if c1 and c2 else "mejora pero la elección no se distingue" if c1 else "no alcanza"}
    (OUT / "resumen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(f"original {orig.mean():.3f} ({len(orig)} preguntas)")
    for t in sorted(TRAIN, key=lambda t: -P[t]):
        print(f"  {t:10s} pred {P[t]:9.0f}  {tabla[t]['aciertos s0']:.3f} {tabla[t]['aciertos s1']:.3f}  ganancia {tabla[t]['ganancia (puntos)']:+.1f}")
    print("no elegidas:", round(azar, 3), "| contra original:", contra_original, "| contra peor:", contra_peor)
    print("VEREDICTO:", res["veredicto"])
