"""Flechas crudas sobre la trayectoria común (ver EXPERIMENTOS.md). Sin GPU.

Uso:
    python scripts/analyze_trayectoria_crudas.py

Con las flechas de results/h3t_trayectoria_crudas (semilla 0, guardan adam:<A> y m:<A>):
P_adam = Σ_k <d_A^k, e_B^k> y P_cruda = Σ_k <m_A^k, e_B^k>, contra los efectos con tasa 1e-5
sin y con mezcla. Salida: results/h3t_trayectoria_crudas/resumen_crudas.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from scripts.analyze_adam import load  # noqa: E402
from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from scripts.analyze_trayectoria import PASOS, SETS, table  # noqa: E402
from scripts.geometria_vs_ngramas import NGRAMS  # noqa: E402

OUT = Path("results/h3t_trayectoria_crudas")

if __name__ == "__main__":
    F = {k: dict(np.load(OUT / f"flechas_{k}.npz")) for k in PASOS}
    dot = lambda kind, k: table(lambda t, b: float(F[k][f"{kind}:{t}"] @ F[k][f"evaluar:{b}"]))
    preds = {}
    for kind, name in (("adam", "adam"), ("m", "cruda")):
        per = {k: dot(kind, k) for k in PASOS}
        preds[f"{name} recalculada"] = sum(per.values())
        for k in PASOS:
            preds[f"{name} solo paso {k}"] = per[k]
    preds["n-gramas"] = load(NGRAMS)
    res = {}
    for set_name, (eff, _) in SETS.items():
        E = load(eff / "efecto.csv")
        r = {k: within_column_test(P, E, n_perm=20_000 if "recalculada" in k else 5000) for k, P in preds.items()}
        res[set_name] = {k: {"rho medio": v["rho medio"], "p": v["p"]} for k, v in r.items()}
        res[set_name]["adam - cruda (recalculadas)"] = r["adam recalculada"]["rho medio"] - r["cruda recalculada"]["rho medio"]
    d = [res[s]["adam - cruda (recalculadas)"] for s in SETS]
    res["veredicto"] = ("la mejora viene sobre todo de Adam" if all(x > 0.10 for x in d)
                        else "la mejora viene sobre todo de recalcular" if all(x < 0.10 for x in d) else "mixto")
    (OUT / "resumen_crudas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for s in SETS:
        print(s)
        for k, v in res[s].items():
            print("  ", k, {a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else round(v, 3))
    print("VEREDICTO:", res["veredicto"])
