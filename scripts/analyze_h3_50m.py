"""Análisis del tercer experimento de H3 (50M tokens), tal como está declarado en EXPERIMENTOS.md.

Uso (con results/h3_50m/runs/ bajado de Kaggle):
    python scripts/analyze_h3_50m.py

Mismo criterio principal que el segundo experimento, con la predicción de
results/h3/prediccion.csv. Los predictores secundarios se toman de results/h3_segundo/
(mismos documentos de gradiente). n-gramas: si existe results/h3_50m/prediccion_ngramas.csv.
Salida: results/h3_50m/resumen.json, verdict.csv y tablas de efectos.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import h2, h3  # noqa: E402
from src.h3_segundo import BASE  # noqa: E402
from src.tasks import PAIRED, TASKS  # noqa: E402

OUT = Path("results/h3_50m")
SEG = Path("results/h3_segundo")
CONDITIONS = ["base"] + BASE
TT = [f"task:{t}" for t in TASKS]
LONG = [f"task:{t}" for t in ("gsm8k", "aqua_rat", "humaneval", "mbpp")]
FAM = {"arxiv": "prosa", "pubmed": "prosa", "math": "formal", "python": "formal"}


def within_task_test(P, E, cols, n_perm=20000, seed=0):
    """Promedio del Spearman dentro de cada tarea; nula: permutar subdominios dentro de cada tarea."""
    rng = np.random.default_rng(seed)
    stat = lambda Pm: float(np.mean([h3.spearman(Pm[:, j], E[c].values) for j, c in enumerate(cols)]))
    Pv = P[cols].values
    obs = stat(Pv)
    null = np.array([stat(np.stack([rng.permutation(Pv[:, j]) for j in range(len(cols))], axis=1))
                     for _ in range(n_perm)])
    return {"rho medio": obs, "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))}


def partial_spearman(x, y, z):
    r = lambda v: pd.Series(np.ravel(v)).rank().values
    rx, ry, rz = r(x), r(y), r(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


if __name__ == "__main__":
    runs = h3.load_runs(OUT / "runs")
    seeds = h3.complete_seeds(runs, CONDITIONS)
    print("semillas completas:", seeds)
    res = {"semillas": seeds}

    # Chequeo de la intervención
    imp_d = h3.improvements(runs, BASE, [f"dom:{d}" for d in BASE], seeds)
    Ed, SEd = h3.effect_tables(imp_d, BASE)
    chk = {d: {"mejora": float(Ed.loc[d, f"dom:{d}"]), "error": float(SEd.loc[d, f"dom:{d}"])} for d in BASE}
    for d in chk:
        chk[d]["mejora/error"] = chk[d]["mejora"] / chk[d]["error"]
    res["intervencion"] = chk
    res["intervencion_ok"] = bool(all(chk[d]["mejora/error"] > 2 for d in BASE))
    print("intervención:", {d: round(v["mejora/error"], 1) for d, v in chk.items()}, "->", res["intervencion_ok"])

    imp = h3.improvements(runs, BASE, TT, seeds)
    E, SE = h3.effect_tables(imp, BASE)
    E.to_csv(OUT / "efecto_medido.csv"); SE.to_csv(OUT / "efecto_error_estandar.csv")
    Ed.to_csv(OUT / "efecto_dominios.csv")
    h3.seed_table(runs, BASE, TT, seeds).to_csv(OUT / "efecto_por_semilla.csv", index=False)

    # Criterio principal
    P = pd.read_csv("results/h3/prediccion.csv", index_col=0).loc[BASE, TT]
    test = h3.column_permutation_test(P, E[TT])
    ci = h3.bootstrap_rho({t: imp[t] for t in TT}, P)
    tm = h3.top_match(P, E[TT])
    ok = bool(test["rho"] > 0 and test["p"] < 0.05)
    res["principal"] = {"rho": test["rho"], "p": test["p"], "ic": [float(ci[0]), float(ci[1])],
                        "coincidencias": int(tm["coincide"].sum()), "respaldada": ok and res["intervencion_ok"]}
    print("CRITERIO PRINCIPAL:", res["principal"])

    # Secundarios
    res["respuesta_larga"] = within_task_test(P, E, LONG)
    print("respuesta larga:", res["respuesta_larga"])
    res["signo"] = h3.sign_agreement(P, E[TT], SE[TT])
    sec = {}
    for name in ["prediccion_recalculada.csv", "prediccion_coseno_relativo_corregido.csv",
                 "prediccion_coseno_relativo.csv", "prediccion_coseno_crudo.csv"]:
        p = SEG / name
        if p.exists():
            tk = h3.column_permutation_test(pd.read_csv(p, index_col=0).loc[BASE, TT], E[TT], n_perm=5000)
            sec[name] = {"rho": tk["rho"], "p": tk["p"]}
    ng = OUT / "prediccion_ngramas.csv"
    if ng.exists():
        P0 = pd.read_csv(ng, index_col=0).loc[BASE, TT]
        tk = h3.column_permutation_test(P0, E[TT], n_perm=5000)
        sec["prediccion_ngramas.csv (50M)"] = {"rho": tk["rho"], "p": tk["p"]}
    else:
        P0 = None
        print("AVISO: faltan los n-gramas de 50M")
    res["secundarios"] = sec
    print("secundarios:", sec)
    Pd = pd.read_csv(SEG / "prediccion_dominios.csv", index_col=0)
    Edb = Ed.loc[BASE, [f"dom:{d}" for d in BASE]]
    res["control_dominios_rho"] = h3.spearman(Pd.loc[BASE, Edb.columns].values, Edb.values)

    # Curva y comparación de E con los experimentos anteriores
    res["curva_rho"] = {"2M": 0.123, "20M": json.loads((SEG / "resumen.json").read_text(encoding="utf-8"))["principal"]["rho"],
                        "50M": test["rho"]}
    for nm, path in (("2M", "results/h3/efecto_medido.csv"), ("20M", SEG / "efecto_medido.csv")):
        Eo = pd.read_csv(path, index_col=0).loc[BASE, TT]
        res[f"E_{nm}_vs_50M"] = {"spearman": h3.spearman(Eo.values, E[TT].values),
                                 "escala (mediana |E50|/|Eo|)": float(np.median(np.abs(E[TT].values)) / np.median(np.abs(Eo.values)))}
    print("curva:", res["curva_rho"], "| E vs anteriores:", res["E_2M_vs_50M"], res["E_20M_vs_50M"])

    # Familia y dentro de familia (declarados de antemano para 50M)
    G = pd.DataFrame({f"task:{t}": {d: (0 if PAIRED[t] is None else (1 if FAM[d] == FAM[PAIRED[t]] else -1))
                                    for d in BASE} for t in TASKS}).loc[BASE, TT]
    tg = h3.column_permutation_test(G, E[TT])
    res["familia"] = {"rho": tg["rho"], "p": tg["p"],
                      "parcial_geometria_descontando_familia": partial_spearman(P.values, E[TT].values, G.values),
                      "parcial_familia_descontando_geometria": partial_spearman(G.values, E[TT].values, P.values)}
    rows = []
    for t in TT:
        for a, b in (("arxiv", "pubmed"), ("math", "python")):
            rows.append({"tarea": t, "par": f"{a} vs {b}",
                         "acierta": bool(np.sign(P.loc[a, t] - P.loc[b, t]) == np.sign(E.loc[a, t] - E.loc[b, t]))})
    k = sum(r["acierta"] for r in rows)
    res["dentro_de_familia"] = {"aciertos": k, "de": len(rows), "p (azar 50%)": h2.binom_p(k, len(rows), 0.5), "detalle": rows}
    print("familia:", res["familia"], "| dentro de familia:", k, "de", len(rows))
    if P0 is not None:
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            Eb = np.stack([imp[t][:, rng.integers(0, imp[t].shape[1], imp[t].shape[1])].mean(axis=1) for t in TT], axis=1)
            diffs.append(h3.spearman(P.values, Eb) - h3.spearman(P0.values, Eb))
        res["geometria_menos_ngramas"] = {"diferencia": h3.spearman(P.values, E[TT].values) - h3.spearman(P0.values, E[TT].values),
                                          "ic95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
        print("geometría - n-gramas:", res["geometria_menos_ngramas"])

    pd.Series({"rho": test["rho"], "p": test["p"], "ic_inf": ci[0], "ic_sup": ci[1],
               "coincidencias": res["principal"]["coincidencias"], "intervencion_ok": res["intervencion_ok"],
               "respaldada": res["principal"]["respaldada"]}).to_csv(OUT / "verdict.csv")
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"-> {OUT / 'resumen.json'}")
