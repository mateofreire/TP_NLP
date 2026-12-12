"""V3 del notebook 9: ¿las flechas que calcula el selector en la laptop coinciden con las de Kaggle?

    python scripts/validar_v3.py --calcular   # recalcula en la laptop (MPS/CPU, ~5 min) y guarda
                                              # results/selector/v3_laptop.npz
    python scripts/validar_v3.py              # compara contra las guardadas (sin GPU) y escribe
                                              # results/selector/v3.json

Flechas de evaluación (mitad de predicción) de ARC-Easy, SciQ y GSM8K, y dirección de Adam de SciQ con los
mismos 20 lotes de semilla 0 de data/h3t/sciq_train.npy (`scripts/prepare_h3t.py --only sciq`).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import selector as S  # noqa: E402

LAPTOP = S.R / "selector/v3_laptop.npz"
OUT = S.R / "selector/v3.json"
OBJETIVOS = ["arc_easy", "sciq", "gsm8k"]


def calcular():
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import load_task
    out = {}
    for t in OBJETIVOS:
        print(f"flecha de evaluación: {t}")
        out[f"evaluar:{t}"] = S.flecha_objetivo(load_task(t, half="A", task_dir=TASK_DIR_V3))
    print("dirección de Adam: sciq (20 lotes)")
    chunks = np.load(ROOT / "data/h3t/sciq_train.npy")
    for e, v in S.direccion_adam(chunks).items():
        out[f"adam_eps{S._clave_eps(e)}:sciq"] = v
    LAPTOP.parent.mkdir(parents=True, exist_ok=True)
    np.savez(LAPTOP, **out)


def cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def comparar():
    L = np.load(LAPTOP)
    res = {"flechas de evaluación": {}, "dirección de Adam de SciQ": {}}
    for eps in S.EPS_VALIDOS:
        cand, obj = S.flechas(eps)
        cand = {a: cand[a] for a in S.TRAIN}
        for t in OBJETIVOS:
            nueva = L[f"evaluar:{t}"]
            filas = [a for a in S.TRAIN if a != t]
            p_kaggle = [cand[a] @ obj[t] for a in filas]
            p_laptop = [cand[a] @ nueva for a in filas]
            d = res["flechas de evaluación"].setdefault(S.NOMBRES[t], {"coseno": cos(nueva, obj[t])})
            d[f"ε = {eps:g}"] = {
                "Spearman del ranking": float(spearmanr(p_kaggle, p_laptop)[0]),
                "misma recomendada": filas[int(np.argmax(p_kaggle))] == filas[int(np.argmax(p_laptop))],
                "ranking igual": list(np.argsort(p_kaggle)) == list(np.argsort(p_laptop))}
        nueva = L[f"adam_eps{S._clave_eps(eps)}:sciq"]
        objs = [obj[b] for b in S.TASKS]
        res["dirección de Adam de SciQ"][f"ε = {eps:g}"] = {
            "coseno": cos(nueva, cand["sciq"]),
            "Spearman de la fila de SciQ (10 objetivos)": float(spearmanr([cand["sciq"] @ o for o in objs],
                                                                          [nueva @ o for o in objs])[0])}
    ev = res["flechas de evaluación"]
    res["V3 flecha de evaluación (ARC-Easy, coseno ≥ 0,999 y ranking idéntico)"] = (
        ev["ARC-Easy"]["coseno"] >= 0.999 and ev["ARC-Easy"][f"ε = {S.EPS_DEFECTO:g}"]["ranking igual"])
    res["V3 dirección de Adam (coseno ≥ 0,99)"] = all(
        d["coseno"] >= 0.99 for d in res["dirección de Adam de SciQ"].values())
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=bool), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=bool))


if __name__ == "__main__":
    if "--calcular" in sys.argv or not LAPTOP.exists():
        calcular()
    comparar()
