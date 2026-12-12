"""Análisis del segundo experimento de H3, tal como está declarado en EXPERIMENTOS.md.

Uso (con results/h3_segundo/runs/ bajado de Kaggle):
    python scripts/analyze_h3_segundo.py

Necesita results/h3_segundo/prediccion*.csv (geom_h3_segundo.py) y
prediccion_ngramas.csv (ngramas_h3_segundo.py). Si faltan, hace lo que puede y avisa.
Salida: results/h3_segundo/resumen.json, verdict.csv y tablas de efectos.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import h3  # noqa: E402
from src.h3_segundo import BASE, CONDITIONS, EXTRA  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("results/h3_segundo")
ALL = BASE + EXTRA
TT = [f"task:{t}" for t in TASKS]
LONG = [f"task:{t}" for t in ("gsm8k", "aqua_rat", "humaneval", "mbpp")]


def within_task_test(P, E, cols, n_perm=20000, seed=0):
    """Promedio del Spearman dentro de cada tarea; nula: permutar subdominios dentro de cada tarea."""
    rng = np.random.default_rng(seed)
    stat = lambda Pm: float(np.mean([h3.spearman(Pm[:, j], E[c].values) for j, c in enumerate(cols)]))
    Pv = P[cols].values
    obs = stat(Pv)
    null = np.array([stat(np.stack([rng.permutation(Pv[:, j]) for j in range(len(cols))], axis=1))
                     for _ in range(n_perm)])
    return {"rho medio": obs, "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))}


def load_pred(name):
    p = OUT / name
    return pd.read_csv(p, index_col=0) if p.exists() else None


if __name__ == "__main__":
    runs = h3.load_runs(OUT / "runs")
    seeds = h3.complete_seeds(runs, CONDITIONS)
    print("semillas completas:", seeds)
    res = {"semillas": seeds}

    # Control de datos: el pool de pubmed no puede ser una copia del de math
    r0 = runs[("pretrained", 0)]
    res["pubmed_distinto_de_math"] = bool(not np.allclose(r0["dom:pubmed"], r0["dom:math"]))
    print("pubmed distinto de math:", res["pubmed_distinto_de_math"])

    # Chequeo de la intervención
    imp_d = h3.improvements(runs, ALL, [f"dom:{d}" for d in ALL], seeds)
    Ed, SEd = h3.effect_tables(imp_d, ALL)
    chk = {d: {"mejora": float(Ed.loc[d, f"dom:{d}"]), "error": float(SEd.loc[d, f"dom:{d}"])} for d in ALL}
    for d in chk:
        chk[d]["mejora/error"] = chk[d]["mejora"] / chk[d]["error"]
    res["intervencion"] = chk
    res["intervencion_ok"] = bool(all(chk[d]["mejora/error"] > 2 for d in BASE))
    print("intervención:", {d: round(v["mejora/error"], 1) for d, v in chk.items()}, "->", res["intervencion_ok"])

    imp = h3.improvements(runs, ALL, TT, seeds)
    E, SE = h3.effect_tables(imp, ALL)
    E.to_csv(OUT / "efecto_medido.csv"); SE.to_csv(OUT / "efecto_error_estandar.csv")
    Ed.to_csv(OUT / "efecto_dominios.csv")
    h3.seed_table(runs, ALL, TT, seeds).to_csv(OUT / "efecto_por_semilla.csv", index=False)
    Eb = E.loc[BASE]

    # 4. Comparación con el primer experimento
    E1 = pd.read_csv("results/h3/efecto_medido.csv", index_col=0).loc[BASE, TT]
    res["E_primero_vs_segundo"] = {"pearson": h3.pearson(E1.values, Eb[TT].values),
                                   "spearman": h3.spearman(E1.values, Eb[TT].values),
                                   "escala (mediana |E2|/|E1|)": float(np.median(np.abs(Eb[TT].values)) / np.median(np.abs(E1.values)))}
    print("E primer vs segundo experimento:", res["E_primero_vs_segundo"])

    # 3. Novedad
    ia, iv = ALL.index("arxiv"), ALL.index("arxiv_visto")
    res["novedad"] = {t: {"N": float((imp[t][ia] - imp[t][iv]).mean()),
                          "error": float((imp[t][ia] - imp[t][iv]).std(ddof=1) / np.sqrt(imp[t].shape[1]))}
                      for t in TT}
    print("novedad N = E[arxiv] - E[arxiv_visto]:", {t: round(v["N"], 4) for t, v in res["novedad"].items()})

    P = load_pred("prediccion.csv")
    if P is None:
        print("AVISO: falta prediccion.csv (geom_h3_segundo.py); no hay criterio principal")
    else:
        Pb = P.loc[BASE, TT]
        test = h3.column_permutation_test(Pb, Eb)
        ci = h3.bootstrap_rho({t: imp[t][:4] for t in TT}, Pb)
        tm = h3.top_match(Pb, Eb)
        ok = bool(test["rho"] > 0 and test["p"] < 0.05)
        res["principal"] = {"rho": test["rho"], "p": test["p"], "ic": [float(ci[0]), float(ci[1])],
                            "coincidencias": int(tm["coincide"].sum()), "respaldada": ok and res["intervencion_ok"]}
        print("CRITERIO PRINCIPAL:", res["principal"])
        res["respuesta_larga"] = within_task_test(Pb, Eb, LONG)
        print("respuesta larga:", res["respuesta_larga"])
        res["signo"] = h3.sign_agreement(Pb, Eb, SE.loc[BASE])
        # Predicción recalculada en Kaggle (geom_h3_segundo.py). Si no reproduce la del
        # primer experimento, el criterio principal sigue con prediccion.csv y esta se usa
        # solo para arxiv_visto y como robustez (ver EXPERIMENTOS.md).
        Pv = load_pred("prediccion_recalculada.csv")
        if Pv is None and "arxiv_visto" in P.index:
            Pv = P
        if Pv is not None and "arxiv_visto" in Pv.index:
            t50 = h3.column_permutation_test(Pv.loc[ALL, TT], E.loc[ALL, TT], n_perm=5000)
            res["50_pares"] = {"rho": t50["rho"], "p": t50["p"]}
            res["arxiv_visto_pred_vs_medido"] = h3.spearman(Pv.loc["arxiv_visto", TT].values, E.loc["arxiv_visto", TT].values)
            tr = h3.column_permutation_test(Pv.loc[BASE, TT], Eb, n_perm=20000)
            res["principal_con_prediccion_recalculada"] = {"rho": tr["rho"], "p": tr["p"]}
            print("50 pares:", res["50_pares"], "| arxiv_visto pred vs medido:", round(res["arxiv_visto_pred_vs_medido"], 3),
                  "| principal con predicción recalculada:", res["principal_con_prediccion_recalculada"])
        else:
            print("AVISO: no hay predicción de arxiv_visto (falta geom_h3_segundo.py)")
        for f in ["reproduccion.json", "arxiv_visto_check.json"]:
            if (OUT / f).exists():
                res[f.removesuffix(".json")] = json.loads((OUT / f).read_text(encoding="utf-8"))
        sec = {}
        for name in ["prediccion_coseno_relativo_corregido.csv", "prediccion_coseno_relativo.csv",
                     "prediccion_coseno_crudo.csv", "prediccion_ngramas.csv"]:
            Pk = load_pred(name)
            if Pk is None:
                print("AVISO: falta", name)
                continue
            tk = h3.column_permutation_test(Pk.loc[BASE, TT], Eb, n_perm=5000)
            sec[name] = {"rho": tk["rho"], "p": tk["p"]}
        res["secundarios"] = sec
        print("predictores secundarios:", sec)
        Pd = load_pred("prediccion_dominios.csv")
        if Pd is not None:
            Edb = Ed.loc[BASE, [f"dom:{d}" for d in BASE]]
            res["control_dominios_rho"] = h3.spearman(Pd[Edb.columns].values, Edb.values)
        pd.Series({"rho": test["rho"], "p": test["p"], "ic_inf": ci[0], "ic_sup": ci[1],
                   "coincidencias": res["principal"]["coincidencias"],
                   "intervencion_ok": res["intervencion_ok"],
                   "respaldada": res["principal"]["respaldada"]}).to_csv(OUT / "verdict.csv")

    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"-> {OUT / 'resumen.json'}")
