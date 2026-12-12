"""Verifica el selector de datos (V1 y V2 del notebook 9). Sin GPU, unos segundos.

Uso:
    python scripts/verificar_selector.py

V1: con ε = 1e-8 reproduce exactamente results/seleccion/resumen.json (160M, tres tasas).
V2: con ε = 1e-3 la ganancia con tasas 1e-7 y 1e-6 es mayor o igual (por eso es el ε por defecto).
Además: la predicción con ε = 1e-8 coincide con results/h3t_adam/160m/prediccion_adam.csv.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import selector as S  # noqa: E402

ref = json.loads((S.R / "seleccion/resumen.json").read_text(encoding="utf-8"))
v8, v3 = S.validar(1e-8, n_perm=200), S.validar(1e-3, n_perm=200)
for reg in S.REGIMENES:
    r = ref[f"160M {reg}"]["adam"]
    assert abs(v8[reg]["ganancia media"] - r["ganancia media"]) < 1e-9, reg
    assert v8[reg]["elige la mejor"] == r["elige la mejor"], reg
    print(f"V1 tasa {reg}: ganancia {v8[reg]['ganancia media']:.3f}, {v8[reg]['elige la mejor']} (igual a lo publicado)")
for reg in ("1e-7", "1e-6"):
    assert v3[reg]["ganancia media"] >= v8[reg]["ganancia media"], reg
    print(f"V2 tasa {reg}: ε = 1e-3 {v3[reg]['ganancia media']:.3f} >= ε = 1e-8 {v8[reg]['ganancia media']:.3f}")
P = S.prediccion(1e-8).loc[S.TRAIN, S.TASKS]
Q = pd.read_csv(S.R / "h3t_adam/160m/prediccion_adam.csv", index_col=0).loc[S.TRAIN, S.TASKS]
assert np.allclose(P.values, Q.values, rtol=1e-4), "la predicción no coincide con la publicada"  # float32
assert S.ranking("arc_easy", eps=1e-3).query("index in @S.TRAIN").index[0] == "sciq"
print("predicción y ranking: ok\nTODO OK")
