"""Guarda los cálculos que necesitan los gradientes de cada documento (data/sketches/, 1,3 GB, fuera
del repo), para que los notebooks 1, 2 y 3 corran sin ellos.

    calc = Calculado("results/h1/calculado.json", recalcular=False)
    sh = calc("entre mitades", lambda: h1.split_half(S, NS, R=R))

Con recalcular=True hace la cuenta y actualiza el archivo; si no, devuelve lo guardado. Acepta
DataFrames, arrays, diccionarios y números.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _a_json(x):
    if isinstance(x, pd.DataFrame):
        return {"__df__": {"columns": list(x.columns), "index": x.index.tolist()},
                "valores": [_a_json(x[c].to_numpy()) for c in x.columns]}
    if isinstance(x, np.ndarray):
        return {"__array__": x.tolist()}
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _a_json(v) for k, v in x.items()}
    return x


def _de_json(x):
    if isinstance(x, dict) and "__df__" in x:
        d = x["__df__"]
        return pd.DataFrame({c: _de_json(v) for c, v in zip(d["columns"], x["valores"])}, index=d["index"])
    if isinstance(x, dict) and "__array__" in x:
        return np.array(x["__array__"])
    if isinstance(x, dict):
        return {k: _de_json(v) for k, v in x.items()}
    return x


class Calculado:
    def __init__(self, path, recalcular):
        self.path, self.recalcular = Path(path), recalcular
        self.datos = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        print(f"se recalcula todo desde data/sketches/ y se guarda en {path}" if recalcular else
              f"cálculos con los gradientes: guardados en {path}")

    def __call__(self, nombre, cuenta):
        if self.recalcular:
            self.datos[nombre] = _a_json(cuenta())
            self.path.write_text(json.dumps(self.datos, ensure_ascii=False), encoding="utf-8")
        return _de_json(self.datos[nombre])
