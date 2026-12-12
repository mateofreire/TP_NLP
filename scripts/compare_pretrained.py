"""Compara cada modelo entrenado de H3 contra el modelo original (issue #4, punto 1).

Uso:
    python scripts/compare_pretrained.py

Lee los .npz de los tres experimentos (2M, 20M, 50M), que ya incluyen el modelo original
(pretrained_s0.npz). Para cada condición y tarea calcula:
    cambio = pérdida del entrenado − pérdida del original
promediando sobre semillas y ejemplos. Positivo = el entrenado está peor que el original.
El error estándar es sobre ejemplos (la comparación es ejemplo a ejemplo).

Salida en results/vs_original/:
    cambio_<exp>.csv, error_<exp>.csv, curva_entrenamiento_<exp>.csv, resumen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import h3  # noqa: E402
from src.tasks import TASKS  # noqa: E402

EXPS = {"2M": "results/h3/runs", "20M": "results/h3_segundo/runs", "50M": "results/h3_50m/runs"}
OUT = Path("results/vs_original")
STEP_TOKENS = 8 * 512
WINDOWS = [(0, 50), (50, 200), (200, 1000), (1000, 3000), (3000, 6000), (6000, None)]


def compare(runs):
    pre = runs[("pretrained", 0)]
    conds = sorted({c for c, _ in runs if c != "pretrained"}, key=lambda c: (c != "base", c))
    D, S = {}, {}
    for c in conds:
        seeds = sorted(s for cc, s in runs if cc == c)
        D[c], S[c] = {}, {}
        for t in TASKS:
            k = f"task:{t}"
            d = np.mean([runs[(c, s)][k] - pre[k] for s in seeds], axis=0)
            D[c][t], S[c][t] = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    return pd.DataFrame(D), pd.DataFrame(S)


def curve(runs):
    rows = {}
    for c in sorted({c for c, _ in runs if c != "pretrained"}):
        tl = [runs[(c, s)]["train_loss"] for cc, s in runs if cc == c and "train_loss" in runs[(c, s)]]
        if not tl:
            continue
        a = np.mean(tl, axis=0)
        rows[c] = {f"pasos {i}-{j if j else len(a)}": float(a[i:j].mean()) for i, j in WINDOWS if i < len(a)}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"nota": "positivo = el modelo entrenado está peor que el original; |cambio| > 2 errores = claro"}
    for name, d in EXPS.items():
        runs = h3.load_runs(d)
        if ("pretrained", 0) not in runs:
            print(f"{name}: falta pretrained_s0.npz, salteo")
            continue
        D, S = compare(runs)
        D.to_csv(OUT / f"cambio_{name}.csv")
        S.to_csv(OUT / f"error_{name}.csv")
        C = curve(runs)
        C.to_csv(OUT / f"curva_entrenamiento_{name}.csv")
        n_steps = len(next(v["train_loss"] for k, v in runs.items() if k[0] != "pretrained"))
        z = D / S
        mejora = [(c, t, round(D.loc[t, c], 3)) for c in D.columns for t in D.index if z.loc[t, c] < -2]
        empeora = int((z > 2).sum().sum())
        pre = runs[("pretrained", 0)]
        own = {c: float(np.mean([np.mean(runs[(c, s)][f"dom:{c}"] - pre[f"dom:{c}"])
                                 for cc, s in runs if cc == c]))
               for c in D.columns if f"dom:{c}" in pre}
        print(f"[{name}] texto reservado del propio dominio, cambio contra el original:", {k: round(v, 3) for k, v in own.items()})
        res[name] = {"pasos": n_steps, "tokens por paso": STEP_TOKENS, "propio dominio vs original": own,
                     "celdas": int(D.size), "empeora claro": empeora, "mejora claro": mejora,
                     "cambio medio por condición": D.mean().round(3).to_dict()}
        print(f"\n== {name} ({n_steps} pasos) — cambio contra el original (positivo = peor)")
        print(D.round(2).to_string())
        print(f"empeora claro: {empeora} de {D.size} | mejora claro: {mejora}")
        print("curva de entrenamiento:\n" + C.round(2).to_string())
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {OUT}")
