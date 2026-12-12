"""Réplica de la trayectoria común: compara las semillas 0 y 1 (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/compare_trayectoria_semillas.py

(2) Spearman entre las predicciones P_tray de las dos semillas (las 60 entradas 6 × 10).
(3) Suma de las dos (10 puntos) contra los efectos con tasa 1e-5, sin y con mezcla.
Salida: results/h3t_trayectoria_s1/comparacion.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.stats import spearmanr  # noqa: E402

from scripts.analyze_adam import load  # noqa: E402
from scripts.analyze_h3t import within_column_test  # noqa: E402
from scripts.analyze_trayectoria import SETS  # noqa: E402

S0, S1 = Path("results/h3t_trayectoria"), Path("results/h3t_trayectoria_s1")

if __name__ == "__main__":
    P0, P1 = load(S0 / "prediccion_trayectoria.csv"), load(S1 / "prediccion_trayectoria.csv")
    res = {"spearman entre semillas": float(spearmanr(P0.values.ravel(), P1.values.ravel())[0])}
    for name, (eff, _) in SETS.items():
        res[f"suma de las dos, {name}"] = within_column_test(P0 + P1, load(eff / "efecto.csv"), n_perm=20_000)
    for k, v in res.items():
        print(k, round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items() if a != "por tarea"})
    (S1 / "comparacion.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
