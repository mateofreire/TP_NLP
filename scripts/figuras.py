"""Figuras para el informe, a partir de los resultados del repo. Sin GPU.

Uso:
    python scripts/figuras.py

Salida en figuras/:
    1_curvas.png          pérdida en SciQ y en texto general durante el entrenamiento, por tasa
    2_aprender_olvidar.png  cuánto mejora la tarea propia, cuánto empeora el texto general y aciertos
    3_matriz_efectos.png  efecto de entrenar con cada tarea sobre cada tarea (160M, tasa 1e-7)
    4_por_tarea.png       Spearman por tarea evaluada: predicción cruda contra Adam
    5_resumen.png         Spearman medio de cada predicción en cada régimen (tasas 1e-7, 1e-6 y 1e-5)
    6_trayectoria.png     tasa 1e-5: flechas recalculadas en cada punto de una corrida de referencia y su suma (2 semillas)
    7_conclusion.png      resultado principal: cada predicción en cada régimen (1e-7, 1e-6 y 1e-5), con IC 95%
                          (bootstrap de preguntas evaluadas) y la banda del azar (misma figura que el notebook 8)
    8_epsilon.png         Spearman medio según el ε de la flecha de Adam, y ε = 1e-3 contra 1e-8 en otros regímenes
Cada figura también sale en PDF y SVG vectoriales en figuras/vector/ (para el póster).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from src.tasks import TASKS  # noqa: E402

OUT = Path("figuras")
R = Path("results")
# paleta de referencia (skill dataviz): categóricos en orden fijo, neutros y divergente azul-gris-rojo
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID, SURF, MID, RED = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff", "#f0efec", "#e34948"
BLUES = ["#a9c8f0", "#6fa3e6", "#2a78d6", "#174a8c"]          # secuencial: tasa chica -> grande
NAMES = {"sciq": "SciQ", "arc_easy": "ARC-Easy", "pubmedqa": "PubMedQA", "medmcqa": "MedMCQA", "gsm8k": "GSM8K",
         "aqua_rat": "AQuA-RAT", "humaneval": "HumanEval", "mbpp": "MBPP", "hellaswag": "HellaSwag", "lambada": "LAMBADA"}
LRS = ["1e-07", "1e-06", "3e-06", "1e-05"]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})

plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})   # texto editable en los vectoriales


def save(fig, name):
    """PNG para el informe y la bitácora; PDF y SVG vectoriales (figuras/vector/) para imprimir el póster."""
    fig.savefig(OUT / f"{name}.png")
    (OUT / "vector").mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / "vector" / f"{name}.{ext}")


def lr_label(lr):
    return {"1e-07": "1e-7", "1e-06": "1e-6", "3e-06": "3e-6", "1e-05": "1e-5"}[lr]


def curvas():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for lr, c in zip(LRS, BLUES):
        cur = json.loads((R / "cordura/runs" / f"sciq_lr{lr}.json").read_text())["curva"]
        tok = [r["tokens"] / 1e6 for r in cur]
        axes[0].plot(tok, [r["sciq"] for r in cur], color=c, label=f"tasa {lr_label(lr)}")
        axes[1].plot(tok, [r["mezcla"] for r in cur], color=c, label=f"tasa {lr_label(lr)}")
    axes[0].set_title("Pérdida en SciQ reservado (lo que se aprende)", loc="left", color=INK)
    axes[1].set_title("Pérdida en texto general (lo que se olvida)", loc="left", color=INK)
    for ax in axes:
        ax.set_xlabel("millones de tokens entrenados")
        ax.set_ylabel("pérdida (nats por token)")
    axes[0].legend(title="entrenando con SciQ")
    fig.suptitle("Subir la tasa aprende más la tarea y olvida más el resto", x=0.01, y=1.04, ha="left", fontweight="bold")
    save(fig, "1_curvas")
    plt.close(fig)


def aprender_olvidar():
    tab = pd.read_csv(R / "cordura/tabla.csv").set_index("corrida")
    x = [float(lr) for lr in LRS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for task, c in (("sciq", BLUE), ("gsm8k", ORANGE)):
        rows = tab.loc[[f"{task}_lr{lr}" for lr in LRS]]
        axes[0].plot(x, rows["propia"], color=c, marker="o", markersize=6, label=NAMES[task])
        axes[1].plot(x, rows["texto"], color=c, marker="o", markersize=6, label=NAMES[task])
    rows = tab.loc[[f"sciq_lr{lr}" for lr in LRS]]
    acc = 100 * rows["aciertos entrenado"].values
    axes[2].plot(x, acc, color=BLUE, marker="o", markersize=6)
    for xi, a in zip(x, acc):
        axes[2].annotate(f"{a:.1f}%", (xi, a), textcoords="offset points", xytext=(0, 8), ha="center", color=INK)
    base = 100 * rows["aciertos original"].iloc[0]
    axes[2].axhline(base, color=GRAY, linestyle="--", linewidth=1.5)
    axes[2].annotate(f"modelo original {base:.1f}%", (x[-1], base), textcoords="offset points", xytext=(0, -14),
                     ha="right", color=INK2)
    axes[0].set_title("Mejora en la tarea entrenada", loc="left", color=INK)
    axes[1].set_title("Daño en texto general", loc="left", color=INK)
    axes[2].set_title("Aciertos en SciQ", loc="left", color=INK)
    axes[0].set_ylabel("baja de pérdida (nats)")
    axes[1].set_ylabel("suba de pérdida (nats)")
    axes[2].set_ylabel("% de aciertos")
    axes[2].set_ylim(77, 94)
    axes[0].legend(title="entrenada con")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(x, [lr_label(lr) for lr in LRS])
        ax.minorticks_off()
        ax.set_xlabel("tasa de aprendizaje")
    axes[1].axhline(0, color=INK2, linewidth=0.8)
    fig.suptitle("Con 1e-7 no hay olvido pero tampoco mejoran los aciertos; desde 1e-6 hay las dos cosas",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    save(fig, "2_aprender_olvidar")
    plt.close(fig)


def matriz():
    E = pd.read_csv(R / "h3t_lr1e-07/efecto.csv", index_col=0).loc[TRAIN, TASKS]
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    lim = 0.15
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.grid(False)
    im = ax.imshow(E.values.clip(-lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            v = E.values[i, j]
            ax.text(j, i, f"{v:+.2f}" if abs(v) >= 0.005 else "0", ha="center", va="center", fontsize=8.5,
                    color=SURF if abs(v) > 0.11 else INK)
            if TRAIN[i] == TASKS[j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.5))
    ax.set_xticks(range(len(TASKS)), [NAMES[t] for t in TASKS], rotation=30, ha="right")
    ax.set_yticks(range(len(TRAIN)), [NAMES[t] for t in TRAIN])
    ax.set_xlabel("tarea evaluada (mitad de medición)")
    ax.set_ylabel("entrenado con")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f"efecto (nats; azul = ayuda; recortado a ±{lim})")
    ax.set_title("Efecto de entrenar con cada tarea (Pythia-160M, tasa 1e-7). Recuadro: la propia tarea",
                 loc="left", fontweight="bold", color=INK)
    save(fig, "3_matriz_efectos")
    plt.close(fig)


def por_tarea():
    res = json.loads((R / "h3t_adam/resumen.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    y = np.arange(len(TASKS))[::-1]
    for ax, m in zip(axes, ["160M", "410M"]):
        o, a = res[m]["original"]["por tarea"], res[m]["adam"]["por tarea"]
        for yi, t in zip(y, TASKS):
            ax.plot([o[t], a[t]], [yi, yi], color=GRID, linewidth=2, zorder=1)
        ax.scatter([o[t] for t in TASKS], y, color=GRAY, s=45, zorder=2, label="flechas crudas")
        ax.scatter([a[t] for t in TASKS], y, color=BLUE, s=45, zorder=3, label="flechas de Adam")
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlim(-0.5, 1.05)
        ax.set_title(f"Pythia-{m}: media {res[m]['original']['rho medio']:.2f} → {res[m]['adam']['rho medio']:.2f}",
                     loc="left", color=INK)
    axes[0].set_yticks(y, [NAMES[t] for t in TASKS])
    fig.supxlabel("Spearman entre predicción y efecto real, por tarea evaluada (6 tareas de entrenamiento)", fontsize=10)
    axes[0].legend(loc="lower left")
    fig.suptitle("Con la dirección de Adam mejoran sobre todo las tareas que antes salían negativas",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    save(fig, "4_por_tarea")
    plt.close(fig)


def resumen():
    def load(p):
        return pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]
    ng = load(R / "h3t/prediccion_ngramas.csv")
    regimes = {  # nombre: (efectos, cruda, coseno, adam)
        "160M, tasa 1e-7": ("h3t_lr1e-07", "h3t", "h3t", "h3t_adam/160m"),
        "410M, tasa 1e-7": ("h3t_410m", "h3t_410m", "h3t_410m", "h3t_adam/410m"),
        "160M, tasa 1e-6": ("h3t_lr1e-06", "h3t", "h3t", "h3t_adam/160m"),
        "160M, tasa 1e-5": ("h3t", "h3t", "h3t", "h3t_adam/160m"),
        "160M, tasa 1e-5 + texto general": ("h3t_mezcla", "h3t", "h3t", "h3t_adam/160m"),
    }
    series = [("flechas crudas", GRAY), ("coseno (crudo)", AQUA), ("flechas de Adam", BLUE), ("palabras compartidas (n-gramas)", ORANGE)]
    vals = {}
    for name, (e, c, co, ad) in regimes.items():
        E = load(R / e / "efecto.csv")
        preds = [load(R / c / "prediccion.csv"), load(R / co / "prediccion_coseno.csv"),
                 load(R / ad / "prediccion_adam.csv"), ng]
        vals[name] = [within_column_test(P, E, n_perm=2000) for P in preds]
    fig, ax = plt.subplots(figsize=(10, 6))
    h = 0.19
    y0 = np.arange(len(regimes))[::-1]
    for k, (lab, col) in enumerate(series):
        ys = y0 + (1.5 - k) * h
        rs = [vals[n][k]["rho medio"] for n in regimes]
        ps = [vals[n][k]["p"] for n in regimes]
        ax.barh(ys, rs, height=h * 0.86, color=col, label=lab)
        for yi, r, p in zip(ys, rs, ps):
            ax.text(r + (0.01 if r >= 0 else -0.01), yi, f"{r:.2f}" + ("" if p < 0.05 else " (n.s.)"),
                    va="center", ha="left" if r >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y0, list(regimes))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.15, 0.8)
    ax.set_xlabel("Spearman medio por tarea evaluada entre predicción y efecto (0 = azar, 1 = orden perfecto)")
    ax.legend(loc="lower right")
    fig.suptitle("Las flechas de Adam predicen bien con pasos chicos y pierden ventaja a medida que sube la tasa",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    ax.set_title("n.s. = no significativo (p ≥ 0.05, test de permutaciones)", loc="left", color=INK2, fontsize=9)
    save(fig, "5_resumen")
    plt.close(fig)


def trayectoria():
    runs = [("semilla 0", json.loads((R / "h3t_trayectoria/resumen.json").read_text()), GRAY, BLUE),
            ("semilla 1", json.loads((R / "h3t_trayectoria_s1/resumen.json").read_text()), AQUA, "#174a8c")]
    pasos = [0, 25, 50, 75, 102]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, [("1e-5 sin mezcla", "tasa 1e-5"), ("1e-5 con mezcla", "tasa 1e-5 + texto general")]):
        for lab, d, col, colsum in runs:
            r = d[key]
            ys = [r[f"solo paso {k}"]["rho medio"] for k in pasos]
            ax.plot(pasos, ys, color=col, marker="o", markersize=8, label=f"un solo punto, {lab}")
            t = r["trayectoria"]["rho medio"]
            ax.axhline(t, color=colsum, linewidth=2, label=f"suma de los 5 puntos, {lab}")
        ng = runs[0][1][key]["n-gramas"]["rho medio"]
        ax.axhline(ng, color=ORANGE, linewidth=2, linestyle="--", label="n-gramas")
        ax.set_title(title, loc="left", color=INK2, fontsize=10)
        ax.set_xticks(pasos)
        ax.set_ylim(-0.05, 0.6)
    axes[0].set_ylabel("Spearman medio por tarea evaluada")
    fig.supxlabel("paso de la corrida de referencia donde se calculan las flechas (0 = modelo original)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.suptitle("Recalcular las flechas durante el entrenamiento ayuda con pasos grandes, pero cada punto es ruidoso",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    save(fig, "6_trayectoria")
    plt.close(fig)


def conclusion(n_boot=1000, seed=0):
    """Resultado principal: cada predicción en cada régimen (160M y 410M con 1e-7, 160M con 1e-6 y 1e-5),
    con IC 95% por bootstrap de las preguntas evaluadas y la banda del azar. La trayectoria (solo 1e-5)
    se muestra como sus tres corridas (semilla 0, semilla 1 y semilla 0 repetida), sin intervalo."""
    from scipy.stats import rankdata, spearmanr
    from scripts.geometria_vs_ngramas import per_example

    def load(p):
        return pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]

    def filas(b):
        return [i for i, a in enumerate(TRAIN) if a != b]

    def rho_medio(P, E):
        return float(np.mean([spearmanr(P.values[filas(b), j], E.values[filas(b), j]).statistic
                              for j, b in enumerate(TASKS)]))

    def rho_boot(P, d, idx):
        out = []
        for j, b in enumerate(TASKS):
            r = filas(b)
            Eb = d[b][r][:, idx[b]].mean(axis=2).T
            rp = rankdata(P.values[r, j]); rp = (rp - rp.mean()) / rp.std()
            re = rankdata(Eb, axis=1); re = (re - re.mean(1, keepdims=True)) / re.std(1, keepdims=True)
            out.append((re * rp).mean(axis=1))
        return np.mean(out, axis=0)

    ng = load(R / "h3t/prediccion_ngramas.csv")
    cruda, adam = load(R / "h3t/prediccion.csv"), load(R / "h3t_adam/160m/prediccion_adam.csv")
    tray = [load(R / f"{c}/prediccion_trayectoria.csv")
            for c in ("h3t_trayectoria", "h3t_trayectoria_s1", "h3t_trayectoria_crudas")]
    base = [("n-gramas", ng), ("gradiente crudo", cruda), ("dirección de Adam", adam)]
    regimenes = [
        ("Pythia-160M · tasa 1e-7", "h3t_lr1e-07", base),
        ("Pythia-410M · tasa 1e-7", "h3t_410m", [("n-gramas", ng), ("gradiente crudo", load(R / "h3t_410m/prediccion.csv")),
                                                 ("dirección de Adam", load(R / "h3t_adam/410m/prediccion_adam.csv"))]),
        ("Pythia-160M · tasa 1e-6 (falla la intervención en PubMedQA)", "h3t_lr1e-06", base),
        ("Pythia-160M · tasa 1e-5", "h3t", base + [("Adam en la trayectoria", tray)]),
        ("Pythia-160M · tasa 1e-5 + texto general", "h3t_mezcla", base + [("Adam en la trayectoria", tray)]),
    ]
    color = {"n-gramas": ORANGE, "gradiente crudo": GRAY, "dirección de Adam": BLUE, "Adam en la trayectoria": AQUA}
    rng = np.random.default_rng(seed)
    res = {}
    for nombre, carpeta, preds in regimenes:
        d, E = per_example(R / carpeta), load(R / carpeta / "efecto.csv")
        idx = {b: rng.integers(0, d[b].shape[1], (n_boot, d[b].shape[1])) for b in TASKS}
        for pn, P in preds:
            if isinstance(P, list):
                res[(nombre, pn)] = [rho_medio(Pi, E) for Pi in P]
            else:
                res[(nombre, pn)] = (rho_medio(P, E), *np.percentile(rho_boot(P, d, idx), [2.5, 97.5]))
    E0 = load(R / "h3t_lr1e-07/efecto.csv")
    nula = [rho_medio(pd.DataFrame(np.column_stack([rng.permutation(E0.values[:, j]) for j in range(len(TASKS))]),
                                   index=TRAIN, columns=TASKS), E0) for _ in range(2000)]
    azar = np.percentile(nula, [2.5, 97.5])

    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    y, ticks, labels, grupos = 0, [], [], []
    for nombre, _, preds in regimenes:
        y0 = y
        for pn, P in preds:
            if isinstance(P, list):
                vals = res[(nombre, pn)]
                ax.plot([min(vals), max(vals)], [y, y], color=color[pn], lw=6, alpha=0.25, solid_capstyle="round", zorder=1)
                ax.scatter(vals, [y] * len(vals), s=45, color=color[pn], zorder=3, edgecolor="white", linewidth=1)
                ax.text(max(vals) + 0.015, y, f"{min(vals):.2f} a {max(vals):.2f}".replace(".", ","), va="center",
                        fontsize=9, color=INK)
                labels.append(pn + " (3 corridas)")
            else:
                r, lo, hi = res[(nombre, pn)]
                main = pn == "dirección de Adam" and "1e-7" in nombre
                ax.plot([lo, hi], [y, y], color=color[pn], lw=2.5, solid_capstyle="round", zorder=2)
                ax.scatter(r, y, s=110 if main else 60, color=color[pn], zorder=3, edgecolor="white", linewidth=1)
                ax.text(hi + 0.015, y, f"{r:.2f}".replace(".", ",").replace("-", "−"), va="center", fontsize=9,
                        fontweight="bold" if main else "normal", color=INK)
                labels.append(pn)
            ticks.append(y); y -= 1
        grupos.append((nombre, y0, y + 1)); y -= 0.9
    ax.axvspan(*azar, color=GRID, alpha=0.9, zorder=0)
    ax.text(np.mean(azar), y + 0.75, "lo que da el azar (95%)", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(ticks, labels); ax.grid(axis="y", visible=False)
    for nombre, ya, _ in grupos:
        ax.text(-0.43, ya + 0.55, nombre, fontsize=10, fontweight="bold", color=INK, va="bottom")
    ax.axhline(grupos[1][2] - 0.6, color=INK2, lw=0.8, ls=":")
    ax.text(0.99, grupos[0][1] + 0.55, "pasos chicos: la cuenta de primer orden vale", ha="right", va="bottom",
            fontsize=9, color=BLUE, transform=ax.get_yaxis_transform())
    ax.text(0.99, grupos[3][1] + 0.55, "pasos grandes: el modelo se aleja del punto de partida", ha="right",
            va="bottom", fontsize=9, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.45, 0.95); ax.set_ylim(y + 0.5, 1.9)
    ax.set_xlabel("ρ medio por tarea evaluada entre predicción y efecto real   (0 = azar, 1 = orden perfecto)")
    fig.suptitle("Con pasos chicos, la dirección de Adam predice qué tarea ayuda a cuál (ρ ≈ 0,64)\n"
                 "y le gana con margen a contar palabras compartidas; al subir la tasa se degrada de a poco",
                 x=0.01, y=1.01, ha="left", fontweight="bold", fontsize=12)
    ax.set_title("Barras: intervalo del 95% por bootstrap de las preguntas evaluadas. Trayectoria: semilla 0, "
                 "semilla 1 y semilla 0 repetida.", loc="left", fontsize=8.5, color=INK2)
    save(fig, "7_conclusion")
    plt.close(fig)


def epsilon():
    def load(p):
        return pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]
    res = json.loads((R / "h3t_eps/resumen_eps.json").read_text())
    eps = ["1e-08", "1e-06", "1e-05", "0.0001", "0.001"]
    xl = ["1e-8", "1e-6", "1e-5", "1e-4", "1e-3", "cruda\n(ε → ∞)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(eps))
    for key, lab, col in (("entrenado con eps 1e-8", "entrenando con ε = 1e-8 (el de siempre)", BLUE),
                          ("entrenado con eps 1e-3", "entrenando con ε = 1e-3", AQUA)):
        r = res[key]
        ys = [r[f"eps {e}"]["rho medio"] for e in eps]
        ax.plot(x, ys, color=col, marker="o", markersize=7, label=lab)
        ax.plot([x[-1], len(eps)], [ys[-1], r["cruda"]["rho medio"]], color=col, linestyle=":", linewidth=1.5)
        ax.scatter([len(eps)], [r["cruda"]["rho medio"]], color=col, s=45, zorder=3)
        ax.axhline(r["n-gramas"]["rho medio"], color=col, linestyle="--", linewidth=1, alpha=0.7)
    ax.annotate("n-gramas (líneas cortadas)", (0, 0.27), color=INK2, fontsize=8.5)
    ax.set_xticks(range(len(xl)), xl)
    ax.set_ylim(0.15, 0.9)
    ax.set_xlabel("ε con que se calcula la flecha m/(√v + ε)")
    ax.set_ylabel("Spearman medio por tarea evaluada")
    ax.set_title("160M, tasa 1e-7", loc="left", color=INK2, fontsize=10)
    ax.legend(loc="upper left", fontsize=8.5)
    # otros regímenes (mirado después de ver el resultado): flecha de siempre contra la de ε = 1e-3
    F = np.load(R / "h3t_eps/flechas/flechas_adam.npz")
    G = np.load(R / "h3t/flechas.npz")
    preds = {e: pd.DataFrame([[float(F[f"adam_eps{e}:{a}"] @ G[f"evaluar:{b}"]) for b in TASKS] for a in TRAIN],
                             index=TRAIN, columns=TASKS) for e in ("1e-08", "0.001")}
    regimes = {"tasa 1e-7": "h3t_lr1e-07", "tasa 1e-6": "h3t_lr1e-06", "tasa 1e-6 con coseno a cero": "h3t_coseno",
               "tasa 1e-5": "h3t"}
    ax = axes[1]
    y = np.arange(len(regimes))[::-1]
    for yi, (name, d) in zip(y, regimes.items()):
        E = load(R / d / "efecto.csv")
        a, b = (within_column_test(preds[e], E, n_perm=2000)["rho medio"] for e in ("1e-08", "0.001"))
        ax.plot([a, b], [yi, yi], color=GRID, linewidth=2, zorder=1)
        ax.scatter([a], [yi], color=BLUE, s=45, zorder=2, label="ε = 1e-8" if yi == y[0] else None)
        ax.scatter([b], [yi], color=ORANGE, s=45, zorder=3, label="ε = 1e-3" if yi == y[0] else None)
        ax.annotate(f"{a:.2f} → {b:.2f}", (max(a, b), yi), textcoords="offset points", xytext=(8, -3), color=INK,
                    fontsize=8.5)
    ax.set_yticks(y, list(regimes))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Spearman medio por tarea evaluada")
    ax.set_title("160M, otros regímenes (mirado después)", loc="left", color=INK2, fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Sumar ε = 1e-3 a la división de Adam mejora la predicción, con cualquier ε de entrenamiento",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "8_epsilon")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (curvas, aprender_olvidar, matriz, por_tarea, resumen, trayectoria, conclusion, epsilon):
        f()
        print("listo:", f.__name__, flush=True)
