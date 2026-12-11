"""Arma el póster A0 del TP: figuras en SVG desde results/, HTML y PDF vectorial con Chrome.

Uso (desde la raíz del repo):
    .venv/bin/python docs/poster/construir.py

Lee solo de results/ (los datos son los mismos que usa scripts/figuras.py) y escribe todo en
docs/poster/: poster.html, poster.pdf y las capturas. Cada número que aparece en el póster se
compara contra el valor publicado en EXPERIMENTOS.md (DOC); si alguno no coincide, se corta.
"""
import json
import re
import subprocess
import sys
from math import sqrt
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

import pandas as pd  # noqa: E402

from scripts.analyze_h3t import TRAIN, within_column_test  # noqa: E402
from src.tasks import TASKS  # noqa: E402

R = RAIZ / "results"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Paleta (validada con el script de la skill dataviz, todos los pares): Adam es el único acento.
ADAM, CRUDA, NGR = "#00684F", "#91918C", "#C25A00"
INK, INK2, RULE, TINT = "#000000", "#4D4D49", "#D3D3CE", "#D4EAE1"
PT = 0.3528  # mm por punto tipográfico
F_LAB, F_SMALL, F_HEAD = 25 * PT, 23 * PT, 28 * PT
MINUS = "−"
NOMBRES = {"sciq": "SciQ", "arc_easy": "ARC-Easy", "pubmedqa": "PubMedQA", "medmcqa": "MedMCQA",
           "gsm8k": "GSM8K", "aqua_rat": "AQuA-RAT", "humaneval": "HumanEval", "mbpp": "MBPP",
           "hellaswag": "HellaSwag", "lambada": "LAMBADA"}

# Valores publicados en EXPERIMENTOS.md, redondeados a dos decimales como aparecen ahí.
DOC = {
    "cruda_160": 0.39, "cruda_410": 0.43, "adam_160": 0.63, "adam_410": 0.65,
    "adam_s1_160": 0.65, "adam_s1_410": 0.69, "ngr_160": 0.31, "ngr_410": 0.39,
    "m_160": 0.39, "m_410": 0.49, "parcial_160": 0.72, "parcial_410": 0.69,
    "pred_semillas_160": 0.98, "pred_semillas_410": 0.98,
    "adam_1e6": 0.34, "cruda_1e6": 0.07, "ngr_1e6": 0.28,
    "adam_1e5": 0.13, "cruda_1e5": -0.05, "ngr_1e5": 0.33,
    "olvido_1e7": 0.002, "olvido_1e6": 0.063, "olvido_1e5": 0.432,
    "aciertos_1e7": 80.4, "aciertos_1e6": 86.8, "aciertos_1e5": 90.0, "aciertos_orig": 80.8,
    "sel_160": 0.87, "sel_410": 0.85, "eps_160": 0.79,
}


def coma(x, nd=2):
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    return (MINUS if x < 0 else "") + s


def chequear(nombre, valor, nd=2):
    if round(valor, nd) != round(DOC[nombre], nd):
        raise SystemExit(f"{nombre}: calculado {valor:.4f}, publicado {DOC[nombre]}")
    return valor


def cargar():
    def tabla(p):
        return pd.read_csv(p, index_col=0).loc[TRAIN, TASKS]

    adam = json.loads((R / "h3t_adam/resumen.json").read_text())
    s1 = json.loads((R / "h3t_adam_s1/resumen.json").read_text())
    a5 = json.loads((R / "h3t_adam/resumen_1e-5.json").read_text())["1e-5 sin mezcla"]
    l6 = json.loads((R / "h3t_lr1e-06/resumen.json").read_text())
    cord = pd.read_csv(R / "cordura/tabla.csv").set_index("corrida")
    d = {}
    for m, k in (("160M", "160"), ("410M", "410")):
        d[f"cruda_{k}"] = chequear(f"cruda_{k}", adam[m]["original"]["rho medio"])
        d[f"adam_{k}"] = chequear(f"adam_{k}", adam[m]["adam"]["rho medio"])
        d[f"m_{k}"] = chequear(f"m_{k}", adam[m]["m (mismos datos, sin Adam)"]["rho medio"])
        d[f"parcial_{k}"] = chequear(f"parcial_{k}", adam[m]["adam parcial descontando n-gramas"])
        d[f"adam_s1_{k}"] = chequear(f"adam_s1_{k}", s1[m]["semilla 1"]["rho medio"])
        d[f"ngr_{k}"] = chequear(f"ngr_{k}", s1[m]["n-gramas"]["rho medio"])
        d[f"pred_semillas_{k}"] = chequear(f"pred_semillas_{k}", s1[m]["spearman entre predicciones (60 celdas)"])
    # tasa 1e-6: la cruda y los n-gramas están en el resumen; Adam se recalcula con las mismas tablas
    d["cruda_1e6"] = chequear("cruda_1e6", l6["principal"]["rho medio"])
    d["ngr_1e6"] = chequear("ngr_1e6", l6["secundarios"]["n-gramas"]["rho medio"])
    e6 = tabla(R / "h3t_lr1e-06/efecto.csv")
    p_adam = tabla(R / "h3t_adam/160m/prediccion_adam.csv")
    d["adam_1e6"] = chequear("adam_1e6", within_column_test(p_adam, e6, n_perm=50)["rho medio"])
    d["adam_1e5"] = chequear("adam_1e5", a5["adam"]["rho medio"])
    d["cruda_1e5"] = chequear("cruda_1e5", a5["original"]["rho medio"])
    d["ngr_1e5"] = chequear("ngr_1e5", a5["n-gramas"]["rho medio"])
    for lr, k in (("1e-07", "1e7"), ("1e-06", "1e6"), ("1e-05", "1e5")):
        d[f"olvido_{k}"] = chequear(f"olvido_{k}", cord.loc[f"sciq_lr{lr}", "texto"], 3)
    d["aciertos_1e7"] = chequear("aciertos_1e7", 100 * cord.loc["sciq_lr1e-07", "aciertos entrenado"], 1)
    # aciertos y olvido de las tres filas salen de la misma escalera de tasas (SciQ, semilla 0)
    d["aciertos_1e6"] = chequear("aciertos_1e6", 100 * cord.loc["sciq_lr1e-06", "aciertos entrenado"], 1)
    d["aciertos_1e5"] = chequear("aciertos_1e5", 100 * cord.loc["sciq_lr1e-05", "aciertos entrenado"], 1)
    d["aciertos_orig"] = chequear("aciertos_orig", 100 * cord.loc["sciq_lr1e-05", "aciertos original"], 1)
    # elegir datos: el texto dice "elige la mejor en 7 de 10" y "siempre arriba de los ngramas"
    sel = json.loads((R / "seleccion/resumen.json").read_text())
    assert sel["160M 1e-7"]["adam"]["elige la mejor"] == "7/10"
    assert all(v["adam"]["ganancia media"] > v["n-gramas"]["ganancia media"] for k, v in sel.items() if k != "veredicto")
    d["sel_160"] = chequear("sel_160", sel["160M 1e-7"]["adam"]["ganancia media"])
    d["sel_410"] = chequear("sel_410", sel["410M 1e-7"]["adam"]["ganancia media"])
    # TP de ingeniería (antes y después): el texto dice "gana 16 y pierde 6 o 7, 15 de las 16 iguales"
    ad = json.loads((R / "antes_despues/resumen.json").read_text())
    arc = ad["arc_easy"]
    assert [arc[f"semilla {s}"]["ganadas"] for s in (0, 1)] == [16, 16]
    assert sorted(arc[f"semilla {s}"]["perdidas"] for s in (0, 1)) == [6, 7]
    assert arc["ganadas en ambas semillas"] == 15
    # flecha m/(sqrt(v) + 1e-3) contra los efectos de siempre (AdamW con eps 1e-8, tasa 1e-7)
    eps = json.loads((R / "h3t_eps/resumen_eps.json").read_text())
    d["eps_160"] = chequear("eps_160", eps["entrenado con eps 1e-8"]["eps 0.001"]["rho medio"])
    d["efecto"] = tabla(R / "h3t_lr1e-07/efecto.csv")
    d["efecto_1e5"] = tabla(R / "h3t/efecto.csv")
    return d


# ------------------------------------------------------------------ primitivas SVG
def svg(w, h, cuerpo, clase=""):
    return (f'<svg class="{clase}" xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" '
            f'viewBox="0 0 {w} {h}">{cuerpo}</svg>')


def txt(x, y, s, size=F_LAB, fill=INK, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size:.2f}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{s}</text>')


def linea(x1, y1, x2, y2, color=RULE, w=0.4, extra=""):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{w}" {extra}/>'


def flecha(x0, y, largo, color, grosor=3.2, punta=7.0):
    """Flecha horizontal desde x0 con el largo dado (incluida la punta)."""
    if largo <= 0:
        return f'<circle cx="{x0:.2f}" cy="{y:.2f}" r="1.6" fill="none" stroke="{INK2}" stroke-width="0.5"/>'
    punta = min(punta, largo * 0.6)
    xs = x0 + largo - punta
    return (f'<rect x="{x0:.2f}" y="{y - grosor / 2:.2f}" width="{max(xs - x0, 0):.2f}" height="{grosor}" fill="{color}"/>'
            f'<path d="M{xs:.2f},{y - grosor * 1.35:.2f} L{x0 + largo:.2f},{y:.2f} L{xs:.2f},{y + grosor * 1.35:.2f} Z" '
            f'fill="{color}"/>')


def ngr_txt():
    return '<tspan font-style="italic">n</tspan>gramas'


def tasa(exp):
    """10 elevado a un exponente negativo, con el signo menos tipográfico."""
    return f'10<tspan dy="-3.2" font-size="{F_SMALL * 0.8:.2f}">{MINUS}{exp}</tspan>'


# ------------------------------------------------------------------ figura: las 3 perillas
def perillas():
    W, u = 515, 16.0
    B = [1, 3, 3]
    crudo = {"A1": [10, 0, 0], "A2": [0, 1, 1]}
    adam = {"A1": [1, 0, 0], "A2": [0, 1, 1]}
    xB, xC, xA = 78, 196, 420            # orígenes de cada panel
    y0, alto = 54, 31                    # primera fila y alto de cada fila
    o = []
    titulos = [(xB - 6, ["Lo que le sirve", "a la tarea B"], INK),
               (xC - 30, ["A según el", "gradiente crudo"], INK),
               (xA - 30, ["A según cómo", "la mueve Adam"], INK)]
    for x, lineas, c in titulos:
        for i, s in enumerate(lineas):
            o.append(txt(x, 11 + i * 11, s, F_HEAD, c, weight=700))
    o.append(txt(xA - 30, 43, "cada perilla ÷ su tamaño típico", F_SMALL, INK2))
    o.append(txt(xC - 30, 43, "el empuje tal cual", F_SMALL, INK2))
    for x in (xB, xC, xA):
        o.append(linea(x, y0 - 9, x, y0 + 3 * alto - 13, INK2, 0.5))
    for i in range(3):
        yr = y0 + i * alto
        if i:
            o.append(linea(0, yr - 11.2, W, yr - 11.2))
        o.append(txt(0, yr + 8.6, f"perilla {i + 1}", F_LAB, INK, weight=500))
        o.append(flecha(xB, yr + 5.75, B[i] * u, INK))
        o.append(txt(xB + B[i] * u + 3, yr + 8.75, coma(B[i], 0), F_LAB, INK))
        for x0, vec, col in ((xC, crudo, CRUDA), (xA, adam, ADAM)):
            for j, a in enumerate(("A1", "A2")):
                yl = yr + j * 11.5
                v = vec[a][i]
                o.append(txt(x0 - 6, yl + 3, a, F_SMALL, INK2, anchor="end"))
                o.append(flecha(x0, yl, v * u, col))
                if v:
                    o.append(txt(x0 + v * u + 3, yl + 3, coma(v, 0), F_LAB, INK))
    ys = y0 + 3 * alto - 2
    o.append(linea(0, ys - 10, W, ys - 10, INK, 0.6))

    def cuentas(x, vec):
        r = {a: sum(p * b for p, b in zip(vec[a], B)) for a in vec}
        ganador = max(r, key=r.get)
        for j, a in enumerate(("A1", "A2")):
            terminos = [f"{p} × {b}" for p, b in zip(vec[a], B) if p]
            peso = 700 if a == ganador else 400
            o.append(txt(x, ys + 6 + j * 11, f"{a} · B = {' + '.join(terminos)} = {r[a]}", F_LAB, INK, weight=peso))
        o.append(txt(x, ys + 35, f"gana {ganador}", 36 * PT, INK, weight=700))
        return r

    rc = cuentas(xC - 30, crudo)
    ra = cuentas(xA - 30, adam)
    assert (rc["A1"], rc["A2"], ra["A1"], ra["A2"]) == (10, 6, 1, 6)   # el ejemplo del brief
    o.append(txt(0, ys + 6, "Producto", F_LAB, INK2))
    o.append(txt(0, ys + 17, "interno", F_LAB, INK2))
    return svg(W, ys + 40, "".join(o), "fig")


# ------------------------------------------------------------------ figura central: cada predicción en cada régimen
def regimenes(d):
    W = 515
    x0, x1, v0, v1 = 118, 392, -0.1, 0.8
    X = lambda v: x0 + (x1 - x0) * (v - v0) / (v1 - v0)  # noqa: E731
    ca, co = 432, 488                      # columnas de aciertos y olvido
    o = []
    # leyenda
    items = [("ngr", "control de " + ngr_txt()), ("cruda", "gradiente crudo"), ("adam", "dirección de Adam"),
             ("s1", "Adam con otros 20 lotes")]
    for (k, s), x in zip(items, [0, 128, 255, 383]):
        o.append(marca(k, x + 5, 6.2))
        o.append(txt(x + 13, 9, s, F_SMALL, INK))
    DY = 43                                # separación entre filas (llena el alto de la sección 5)
    filas = [  # nombre, exponente, clave, y
        ("tasa", 7, "160", 48), ("tasa", 6, "1e6", 48 + DY), ("tasa", 5, "1e5", 48 + 2 * DY)]
    top, bot = 30, 48 + 2 * DY + 19
    # encabezados de grupo y de columnas
    o.append(txt(ca, 22, "aciertos", F_SMALL, INK2, anchor="middle"))
    o.append(txt(ca, 30, "en SciQ", F_SMALL, INK2, anchor="middle"))
    o.append(txt(co, 22, "olvido", F_SMALL, INK2, anchor="middle"))
    o.append(txt(co, 30, "(nats)", F_SMALL, INK2, anchor="middle"))
    for v in (0, 0.2, 0.4, 0.6, 0.8):
        o.append(linea(X(v), top + 4, X(v), bot, INK if v == 0 else RULE, 0.5 if v == 0 else 0.4))
        o.append(txt(X(v), bot + 9, coma(v, 1) if v else "0", F_SMALL, INK2, anchor="middle"))
    o.append(txt(x1, bot + 18.5, "Spearman medio entre predicción y efecto real (1 es acertar el orden entero)",
                 F_SMALL, INK2, anchor="end"))
    for nombre, e, k, y in filas:
        o.append(txt(0, y + 3.5, "tasa " + tasa(e), F_HEAD, INK, weight=700))
        o.append(txt(0, y + 13.5, {7: "pasos chicos", 6: "intermedios", 5: "pasos grandes"}[e], F_SMALL, INK2))
        if k in ("160", "410"):
            c, a, n, s1 = d[f"cruda_{k}"], d[f"adam_{k}"], d[f"ngr_{k}"], d[f"adam_s1_{k}"]
        else:
            c, a, n, s1 = d[f"cruda_{k}"], d[f"adam_{k}"], d[f"ngr_{k}"], None
        o.append(linea(X(c), y, X(a), y, INK2, 0.7))
        if k == "1e5":   # recalcular las flechas sobre una trayectoria: rango entre corridas
            ya = y + 11
            o.append(f'<rect x="{X(0.28):.2f}" y="{ya - 1.6:.2f}" width="{X(0.43) - X(0.28):.2f}" height="3.2" '
                     f'fill="{TINT}" stroke="{ADAM}" stroke-width="0.5"/>')
            o.append(txt(X(0.43) + 3, ya + 2.6, "recalculando: 0,28 a 0,43", F_SMALL, INK))
        o.append(marca("ngr", X(n), y))
        o.append(marca("cruda", X(c), y))
        if s1 is not None:
            o.append(marca("s1", X(s1), y))
        o.append(marca("adam", X(a), y))
        arriba, abajo = y - 8.5, y + 14
        o.append(txt(X(n), abajo if k in ("410", "1e6") else arriba, coma(n), F_LAB, INK2, anchor="middle"))
        o.append(txt(X(c), arriba, coma(c), F_LAB, INK2, anchor="middle"))
        o.append(txt(X(a), arriba, coma(a), F_HEAD, INK, anchor="middle", weight=700))
        if s1 is not None:
            o.append(txt(X(s1) + 1.5, abajo, coma(s1), F_LAB, INK2, anchor="middle"))
        if k not in ("410",):
            kk = {"160": "1e7"}.get(k, k)
            o.append(txt(ca, y + 3, f"{coma(d['aciertos_' + kk], 1)}%", F_LAB, INK, anchor="middle"))
            o.append(txt(co, y + 3, coma(d["olvido_" + kk], 3), F_LAB, INK, anchor="middle"))
    o.append(linea(ca - 22, top + 4, ca - 22, bot, RULE, 0.4))
    return svg(W, bot + 21, "".join(o), "fig")


def marca(k, x, y):
    if k == "ngr":
        r = 5.6
        return (f'<path d="M{x:.2f},{y - r:.2f} L{x + r:.2f},{y:.2f} L{x:.2f},{y + r:.2f} L{x - r:.2f},{y:.2f} Z" '
                f'fill="{NGR}" stroke="#fff" stroke-width="0.6"/>')
    if k == "cruda":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.8" fill="{CRUDA}" stroke="#fff" stroke-width="0.6"/>'
    if k == "adam":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.2" fill="{ADAM}" stroke="#fff" stroke-width="0.6"/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.6" fill="#fff" stroke="{ADAM}" stroke-width="1.5"/>'


# ------------------------------------------------------------------ figura: matriz de efectos
def matriz(E, tope):
    W = 253
    lab = 50
    c = (W - lab) / 10
    top = 45
    o = []
    for j, t in enumerate(TASKS):
        x = lab + c * (j + 0.5) + 2.4
        o.append(f'<text transform="translate({x:.2f},{top - 3}) rotate(-90)" font-size="{F_SMALL:.2f}" '
                 f'fill="{INK}">{NOMBRES[t]}</text>')
    for i, a in enumerate(TRAIN):
        y = top + c * i
        o.append(txt(lab - 3, y + c / 2 + 2.6, NOMBRES[a], F_SMALL, INK, anchor="end"))
        for j, b in enumerate(TASKS):
            v = float(E.loc[a, b])
            lado = 0.9 * c * sqrt(min(abs(v), tope) / tope)
            cx, cy = lab + c * (j + 0.5), y + c / 2
            if a == b:
                o.append(f'<rect x="{lab + c * j + 0.4:.2f}" y="{y + 0.4:.2f}" width="{c - 0.8:.2f}" '
                         f'height="{c - 0.8:.2f}" fill="none" stroke="{INK}" stroke-width="0.5" stroke-dasharray="1.2 1"/>')
            if lado < 0.8:
                o.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="0.5" fill="{INK2}"/>')
            elif v > 0:
                o.append(f'<rect x="{cx - lado / 2:.2f}" y="{cy - lado / 2:.2f}" width="{lado:.2f}" '
                         f'height="{lado:.2f}" fill="{INK}"/>')
            else:
                o.append(f'<rect x="{cx - lado / 2 + 0.3:.2f}" y="{cy - lado / 2 + 0.3:.2f}" width="{lado - 0.6:.2f}" '
                         f'height="{lado - 0.6:.2f}" fill="none" stroke="{INK}" stroke-width="0.6"/>')
    yb = top + c * 6
    o.append(txt(lab - 3, yb + 4, "", F_SMALL))
    # leyenda
    ly = yb + 11
    o.append(f'<rect x="{lab}" y="{ly - 5.5}" width="6" height="6" fill="{INK}"/>')
    o.append(txt(lab + 9, ly, "ayudó", F_SMALL, INK))
    o.append(f'<rect x="{lab + 40}" y="{ly - 5.5}" width="6" height="6" fill="none" stroke="{INK}" stroke-width="0.6"/>')
    o.append(txt(lab + 49, ly, "empeoró", F_SMALL, INK))
    o.append(f'<rect x="{lab + 90}" y="{ly - 5.5}" width="6" height="6" fill="none" stroke="{INK}" '
             f'stroke-width="0.5" stroke-dasharray="1.2 1"/>')
    o.append(txt(lab + 99, ly, "la propia tarea", F_SMALL, INK))
    o.append(txt(W, ly, f"tope {coma(tope, 1)} nats", F_SMALL, INK2, anchor="end"))
    o.append(txt(0, 8, "entrenado con", F_SMALL, INK2))
    return svg(W, ly + 3, "".join(o), "fig")


# ------------------------------------------------------------------ armado
def main():
    d = cargar()
    d["ngr_1e7"] = d["ngr_160"]
    figs = {"perillas": perillas(), "regimenes": regimenes(d), "matriz_1e7": matriz(d["efecto"], 0.3),
            "matriz_1e5": matriz(d["efecto_1e5"], 1.0)}
    html = (AQUI / "poster_base.html").read_text()
    for k, v in figs.items():
        html = html.replace(f"<!--FIG:{k}-->", v)
    for k in re.findall(r"\{\{(\w+)\}\}", html):
        html = html.replace("{{" + k + "}}", coma(d[k]))
    (AQUI / "poster.html").write_text(html)
    pdf = AQUI / "poster.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", (AQUI / "poster.html").as_uri()],
                   check=True, capture_output=True)
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    paginas = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    if paginas != 1:
        sys.exit(f"el póster ocupa {paginas} páginas: algo se desbordó, achicar antes de seguir")
    subprocess.run(["pdftoppm", "-png", "-r", "40", "-singlefile", str(pdf), str(AQUI / "poster_completo")],
                   check=True)
    # recorte a 72 ppp (lo que muestra un visor de PDF al 100%): diagrama central y gráfico de regímenes
    subprocess.run(["pdftoppm", "-png", "-r", "72", "-x", "0", "-y", "1700", "-W", "1900", "-H", "1250", "-singlefile",
                    str(pdf), str(AQUI / "poster_recorte_100")], check=True)
    print("listo:", pdf)


if __name__ == "__main__":
    main()
