"""Chequeos de cordura del entrenamiento y escalera de tasas (ver EXPERIMENTOS.md, 2026-11-20).

Uso:
    python scripts/analyze_cordura.py [--out results/cordura_respuesta]

Para cada corrida, contra el original (mitad B de tareas/v3/ y texto reservado de los 4
subdominios):
  * propia: cuánto bajó la pérdida de la tarea con la que se entrenó (positivo = mejoró);
  * texto: cuánto subió la pérdida en texto general (positivo = empeoró);
  * otras: cuánto bajó, en promedio, la pérdida de las otras 9 tareas (negativo = empeoraron).
Criterios declarados:
  1. tasa 0: ninguna pérdida cambia más de 1e-4 nats por ejemplo;
  2. texto con tasa 1e-5: la pérdida en texto general no sube más de 0,01 nats;
  3. tasa elegida: la más alta en la que, para SciQ y GSM8K, la tarea propia mejora a más
     de 2 errores estándar y el texto general empeora menos de 0,05 nats.
Salida: results/cordura/tabla.csv y resumen.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("results/cordura")
LRS = [1e-7, 1e-6, 3e-6, 1e-5]


def row(name, orig, r, own):
    dom = [k for k in orig if k.startswith("dom:")]
    tasks = [k for k in orig if k.startswith("task:")]
    out = {"corrida": name,
           "texto": float(np.mean([r[k].mean() - orig[k].mean() for k in dom])),
           "otras": float(np.mean([orig[k].mean() - r[k].mean() for k in tasks if k != f"task:{own}"]))}
    if f"task:{own}" in orig:
        d = orig[f"task:{own}"] - r[f"task:{own}"]
        out.update({"propia": float(d.mean()), "propia_error": float(d.std(ddof=1) / np.sqrt(len(d)))})
        if f"acc:{own}" in orig:
            from scipy.stats import binomtest
            a, b = r[f"acc:{own}"], orig[f"acc:{own}"]
            n01, n10 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            out.update({"aciertos original": float(b.mean()), "aciertos entrenado": float(a.mean()),
                        "p aciertos": float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0})
    else:      # texto: la propia es el texto general
        out.update({"propia": -out["texto"], "propia_error": float("nan")})
    info = OUT / "runs" / f"{name}.json"
    if info.exists():
        c = json.loads(info.read_text(encoding="utf-8"))["curva"]
        out["curva mezcla (antes -> después)"] = f"{c[0]['mezcla']:.3f} -> {c[-1]['mezcla']:.3f}"
    return out


if __name__ == "__main__":
    R = OUT / "runs"
    orig = dict(np.load(R / "original.npz"))
    res, rows = {}, []
    if (R / "cero.npz").exists():
        z = dict(np.load(R / "cero.npz"))
        dmax = max(float(np.abs(orig[k] - z[k]).max()) for k in orig if k.startswith(("task:", "dom:")))
        res["1 tasa cero"] = {"diferencia máxima": dmax, "ok": dmax <= 1e-4}
        rows.append(row("cero", orig, z, "sciq"))
    for lr in [1e-6, 1e-5]:
        p = R / f"texto_lr{lr:.0e}.npz"
        if p.exists():
            rows.append(row(p.stem, orig, dict(np.load(p)), "texto"))
    t = [r for r in rows if r["corrida"] == "texto_lr1e-05"]
    if t:
        res["2 texto con 1e-5"] = {"texto": t[0]["texto"], "ok": t[0]["texto"] <= 0.01}
    ok = {}
    for task in ["sciq", "gsm8k"]:
        for lr in LRS:
            p = R / f"{task}_lr{lr:.0e}.npz"
            if p.exists():
                r = row(p.stem, orig, dict(np.load(p)), task)
                rows.append(r)
                ok[(task, lr)] = r["propia"] > 2 * r["propia_error"] and r["texto"] < 0.05
    good = [lr for lr in LRS if ok.get(("sciq", lr)) and ok.get(("gsm8k", lr))]
    res["3 tasa elegida"] = max(good) if good else None
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabla.csv", index=False)
    print(df.round(4).to_string(index=False))
    for k, v in res.items():
        print(k, v)
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
