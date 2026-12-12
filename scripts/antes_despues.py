"""TP de ingeniería: antes y después de seguir la recomendación del selector.

Objetivo ARC-Easy → el selector recomienda entrenar con SciQ. Con las corridas de tasa 1e-6 del TP
científico (sin GPU), compara pregunta por pregunta el modelo original y el entrenado con SciQ
(semillas 0 y 1) en la mitad de medición de ARC-Easy, y muestra PubMedQA como costo. Criterios en el notebook 10.

Uso:
    python scripts/antes_despues.py     # escribe results/antes_despues/resumen.json
                                        # y results/antes_despues/index.html
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, hypergeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tareas_v3 import TASK_DIR_V3  # noqa: E402
from src.tasks import load_task  # noqa: E402

RUNS = ROOT / "results/h3t_lr1e-06/runs"
OUT = ROOT / "results/antes_despues/resumen.json"
PAGINA = ROOT / "results/antes_despues/index.html"
OBJETIVO, CANDIDATA, COSTO, SEMILLAS = "arc_easy", "sciq", "pubmedqa", (0, 1)
NOMBRE = {"arc_easy": "ARC-Easy", "pubmedqa": "PubMedQA", "sciq": "SciQ"}


def pregunta(prompt):
    """La última pregunta del prompt, sin los ejemplos few-shot ni el contexto."""
    q = prompt.rsplit("Question:", 1)[-1]
    return q.rsplit("\nAnswer:", 1)[0].strip()


def mcnemar(gan, per):
    n = gan + per
    return 1.0 if n == 0 else binomtest(gan, n, 0.5).pvalue


def analizar(tarea, orig, runs):
    a0, p0 = orig[f"acc:{tarea}"], orig[f"pc:{tarea}"]
    res, ganadas = {"n": int(len(a0)), "aciertos original": float(a0.mean())}, {}
    for s, r in runs.items():
        a1, p1 = r[f"acc:{tarea}"], r[f"pc:{tarea}"]
        gan, per = int(((a0 == 0) & (a1 == 1)).sum()), int(((a0 == 1) & (a1 == 0)).sum())
        sube, baja = int((p1 > p0).sum()), int((p1 < p0).sum())
        ganadas[s] = set(np.flatnonzero((a0 == 0) & (a1 == 1)))
        res[f"semilla {s}"] = {
            "aciertos entrenado": float(a1.mean()), "ganadas": gan, "perdidas": per,
            "McNemar p": mcnemar(gan, per),
            "p(correcta) sube": sube, "p(correcta) baja": baja,
            "signos p": binomtest(sube, sube + baja, 0.5).pvalue,
            "cambio medio de p(correcta)": float((p1 - p0).mean()),
        }
    # criterio 2: solapamiento de las ganadas entre semillas contra el azar (hipergeométrica)
    errores = int((a0 == 0).sum())
    g0, g1 = ganadas[SEMILLAS[0]], ganadas[SEMILLAS[1]]
    k = len(g0 & g1)
    res["ganadas en ambas semillas"] = k
    res["esperado por azar"] = len(g0) * len(g1) / errores if errores else 0.0
    res["solapamiento p"] = float(hypergeom.sf(k - 1, errores, len(g0), len(g1)))
    return res


def criterios(r):
    out = {}
    for s in SEMILLAS:
        d = r[f"semilla {s}"]
        out[f"criterio 1 semilla {s}"] = d["ganadas"] > d["perdidas"]
        out[f"criterio 1 se distingue del azar, semilla {s}"] = d["McNemar p"] < 0.05
        out[f"criterio 3 semilla {s}"] = d["p(correcta) sube"] > d["p(correcta) baja"] and d["signos p"] < 0.05
    out["criterio 2"] = r["solapamiento p"] < 0.05
    return out


def puntos(tarea, orig, runs, ejemplos):
    a0, p0 = orig[f"acc:{tarea}"], orig[f"pc:{tarea}"]
    filas = []
    for i, e in enumerate(ejemplos):
        f = {"q": pregunta(e["prompt"]), "ops": [o.strip() for o in e["options"]], "c": int(e["correct"]),
             "a0": int(a0[i]), "p0": round(float(p0[i]), 4)}
        for s, r in runs.items():
            f[f"a{s + 1}"], f[f"p{s + 1}"] = int(r[f"acc:{tarea}"][i]), round(float(r[f"pc:{tarea}"][i]), 4)
        filas.append(f)
    return filas


def main():
    orig = np.load(RUNS / "original.npz")
    runs = {s: np.load(RUNS / f"{CANDIDATA}_s{s}.npz") for s in SEMILLAS}
    resumen, datos = {}, {}
    for t in (OBJETIVO, COSTO):
        ej = load_task(t, half="B", task_dir=TASK_DIR_V3)
        assert len(ej) == len(orig[f"acc:{t}"]), t
        r = analizar(t, orig, runs)
        if t == OBJETIVO:
            r["criterios"] = criterios(r)
        else:  # exploratorio, fuera de los criterios: aciertos según cuál es la respuesta correcta
            c = np.array([e["correct"] for e in ej])
            assert all(e["options"] == ej[0]["options"] for e in ej), "opciones en distinto orden"
            r["aciertos por respuesta correcta (exploratorio)"] = {
                lab: {
                    "n": int((c == j).sum()), "original": float(orig[f"acc:{t}"][c == j].mean()),
                    **{f"semilla {s}": float(runs[s][f"acc:{t}"][c == j].mean()) for s in SEMILLAS}}
                for j, lab in enumerate(o.strip() for o in ej[0]["options"])}
        resumen[t] = r
        datos[t] = {"nombre": NOMBRE[t], "resumen": r, "filas": puntos(t, orig, runs, ej)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(resumen, indent=1, ensure_ascii=False, default=bool), encoding="utf-8")
    PAGINA.parent.mkdir(parents=True, exist_ok=True)
    PAGINA.write_text(TEMPLATE.replace("__DATOS__", json.dumps(datos, ensure_ascii=False, default=bool)
                                       .replace("</", "<\\/")), encoding="utf-8")
    print(json.dumps(resumen, indent=1, ensure_ascii=False, default=bool))
    print(f"listo: {PAGINA.relative_to(ROOT)}")


TEMPLATE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Antes y después: entrenar con SciQ para ARC-Easy</title>
<style>
:root{--bg:#fbfbfa;--panel:#fff;--ink:#1c1c1a;--ink2:#5b5a56;--grid:#e6e5e1;--axis:#bdbcb7;
 --gan:#257de0;--per:#f47230;--igual:#a9a8a3}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe8;--ink2:#a5a49f;
 --grid:#2f2f2c;--axis:#4a4945;--gan:#338ced;--per:#e76624;--igual:#6b6a66}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
 font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 6px}
.sub{color:var(--ink2);margin:0 0 18px}
.ctl{display:flex;gap:16px;flex-wrap:wrap;margin:10px 0 14px}
label{color:var(--ink2);font-size:14px}select{font:inherit;padding:3px 6px;margin-left:6px}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin:8px 0 6px}
.tile{flex:1;background:var(--panel);border:1px solid var(--grid);border-radius:8px;padding:10px 14px;min-width:150px}
.tile b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.tile span{color:var(--ink2);font-size:13px}
.graf{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media (max-width:760px){.graf{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--grid);border-radius:8px;padding:12px}
.card h3{font-size:15px;margin:0 0 2px}.card p{margin:0 0 6px;color:var(--ink2);font-size:13px}
svg text{fill:var(--ink2);font-size:11px}
.leg{display:flex;gap:14px;font-size:13px;color:var(--ink2);margin:6px 0 0;flex-wrap:wrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
#tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--axis);border-radius:6px;
 padding:8px 10px;font-size:13px;max-width:360px;display:none;box-shadow:0 2px 8px rgba(0,0,0,.15)}
.lista{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media (max-width:760px){.lista{grid-template-columns:1fr}}
.q{background:var(--panel);border:1px solid var(--grid);border-radius:8px;padding:10px 12px;margin:0 0 10px;font-size:14px}
.q ol{margin:6px 0 4px;padding-left:20px}.q li.ok{font-weight:600}
.q .pp{color:var(--ink2);font-size:13px;font-variant-numeric:tabular-nums}
.mark{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid var(--grid);padding:4px 6px;text-align:left}
td.n{text-align:right;font-variant-numeric:tabular-nums}details{margin-top:14px}summary{cursor:pointer;color:var(--ink2)}
.nota{color:var(--ink2);font-size:13px}
</style></head><body><main>
<h1>Antes y después: entrenar Pythia-160M con SciQ, mirando ARC-Easy</h1>
<p class="sub">El selector recomienda SciQ para mejorar ARC-Easy. Acá se compara, pregunta por pregunta, el modelo
original con el entrenado con SciQ (tasa 1e-6, corridas del TP científico) en las mismas preguntas, que no se usaron
para entrenar ni para calcular la predicción.</p>
<div class="ctl"><label>Semilla del entrenamiento<select id="sem"><option value="1">0</option><option value="2">1</option></select></label></div>
<div class="tiles" id="tiles"></div>
<p class="nota" id="veredicto"></p>
<h2>Probabilidad de la respuesta correcta, antes y después</h2>
<p class="nota">Un punto por pregunta. Arriba de la diagonal, el modelo entrenado le da más probabilidad a la
respuesta correcta. El color marca si la pregunta cambió de error a acierto o al revés.</p>
<div class="graf" id="graf"></div>
<div class="leg"><span><i class="sw" style="background:var(--gan)"></i>pasa de error a acierto</span>
<span><i class="sw" style="background:var(--per)"></i>pasa de acierto a error</span>
<span><i class="sw" style="border:1.5px solid var(--igual)"></i>no cambia</span></div>
<h2>Preguntas de ARC-Easy que cambian</h2>
<p class="nota">En negrita la opción correcta. Probabilidad de la correcta: original → entrenado.</p>
<div class="lista"><div><h3 style="font-size:15px"><i class="mark" style="background:var(--gan)"></i><span id="tg"></span></h3><div id="lg"></div></div>
<div><h3 style="font-size:15px"><i class="mark" style="background:var(--per)"></i><span id="tp"></span></h3><div id="lp"></div></div></div>
<details><summary>Ver todos los números como tabla</summary><div id="tabla"></div></details>
<p class="nota" style="margin-top:24px">Generado por <code>scripts/antes_despues.py</code>. Criterios y análisis en el
notebook 10.</p>
</main><div id="tip"></div>
<script>
const D = __DATOS__;
const $ = id => document.getElementById(id), tip = $("tip");
const pct = x => (100 * x).toFixed(1).replace(".", ",") + "%";
const num = (x, d = 2) => x.toFixed(d).replace(".", ",");
const pv = p => p < 0.001 ? "p < 0,001" : "p = " + num(p, 3);
const esc = s => s.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function cat(f, k) { return f.a0 === 0 && f["a" + k] === 1 ? "gan" : f.a0 === 1 && f["a" + k] === 0 ? "per" : "igual"; }

function scatter(t, k) {
  const W = 420, H = 380, m = {l: 44, r: 12, t: 10, b: 40}, w = W - m.l - m.r, h = H - m.t - m.b;
  const X = v => m.l + v * w, Y = v => m.t + (1 - v) * h;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Probabilidad de la correcta antes y después en ${D[t].nombre}">`;
  for (const v of [0, .25, .5, .75, 1]) {
    s += `<line x1="${X(0)}" x2="${X(1)}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--grid)"/>`;
    s += `<line y1="${Y(0)}" y2="${Y(1)}" x1="${X(v)}" x2="${X(v)}" stroke="var(--grid)"/>`;
    s += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${num(v)}</text><text x="${X(v)}" y="${H - m.b + 16}" text-anchor="middle">${num(v)}</text>`;
  }
  s += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--axis)" stroke-dasharray="4 4"/>`;
  s += `<text x="${m.l + w / 2}" y="${H - 4}" text-anchor="middle">original</text>`;
  s += `<text transform="translate(12 ${m.t + h / 2}) rotate(-90)" text-anchor="middle">entrenado con SciQ</text>`;
  const orden = {igual: 0, per: 1, gan: 2};
  D[t].filas.map((f, i) => [f, i]).sort((a, b) => orden[cat(a[0], k)] - orden[cat(b[0], k)]).forEach(([f, i]) => {
    const c = cat(f, k), x = X(f.p0), y = Y(f["p" + k]);
    s += c === "igual" ? `<circle cx="${x}" cy="${y}" r="3.5" fill="none" stroke="var(--igual)" stroke-width="1.2"/>`
      : `<circle cx="${x}" cy="${y}" r="4.5" fill="var(--${c})" stroke="var(--panel)" stroke-width="2"/>`;
    s += `<circle cx="${x}" cy="${y}" r="8" fill="transparent" data-t="${t}" data-i="${i}"/>`;
  });
  return s + "</svg>";
}

function tarjeta(f, k) {
  const ops = f.ops.map((o, j) => `<li class="${j === f.c ? "ok" : ""}">${esc(o)}</li>`).join("");
  return `<div class="q">${esc(f.q)}<ol type="A">${ops}</ol><div class="pp">${num(f.p0)} → ${num(f["p" + k])}</div></div>`;
}

function pubmed(s) {
  const r = D.pubmedqa.resumen["aciertos por respuesta correcta (exploratorio)"];
  return `Opciones yes / no / maybe. Cambia la respuesta por defecto: acierta ${pct(r.yes.original)} → ${pct(r.yes["semilla " + s])} ` +
    `cuando la correcta es yes, y ${pct(r.no.original)} → ${pct(r.no["semilla " + s])} cuando es no.`;
}

function render() {
  const k = +$("sem").value, s = k - 1, A = D.arc_easy, P = D.pubmedqa;
  const ra = A.resumen["semilla " + s], rp = P.resumen["semilla " + s];
  $("tiles").innerHTML =
    `<div class="tile"><span>ARC-Easy, aciertos</span><b>${pct(A.resumen["aciertos original"])} → ${pct(ra["aciertos entrenado"])}</b><span>${A.resumen.n} preguntas</span></div>` +
    `<div class="tile"><span>ARC-Easy, preguntas</span><b>+${ra.ganadas} / −${ra.perdidas}</b><span>ganadas / perdidas (McNemar ${pv(ra["McNemar p"])})</span></div>` +
    `<div class="tile"><span>ARC-Easy, p(correcta) sube</span><b>${ra["p(correcta) sube"]} de ${A.resumen.n}</b><span>prueba de signos ${pv(ra["signos p"])}</span></div>` +
    `<div class="tile"><span>Costo: PubMedQA, aciertos</span><b>${pct(P.resumen["aciertos original"])} → ${pct(rp["aciertos entrenado"])}</b><span>+${rp.ganadas} / −${rp.perdidas} preguntas</span></div>`;
  $("veredicto").textContent = `Entre semillas, ${A.resumen["ganadas en ambas semillas"]} preguntas de ARC-Easy se ganan con las dos ` +
    `(por azar se esperarían ${num(A.resumen["esperado por azar"], 1)}; ${pv(A.resumen["solapamiento p"])}).`;
  $("graf").innerHTML = ["arc_easy", "pubmedqa"].map(t =>
    `<div class="card"><h3>${D[t].nombre}${t === "pubmedqa" ? " (costo)" : " (objetivo)"}</h3>` +
    `<p>${t === "pubmedqa" ? pubmed(s) : "Opción múltiple, 3 a 5 opciones."}</p>${scatter(t, k)}</div>`).join("");
  const gan = A.filas.filter(f => cat(f, k) === "gan"), per = A.filas.filter(f => cat(f, k) === "per");
  const dif = f => f["p" + k] - f.p0;
  $("tg").textContent = `Pasan de error a acierto (${gan.length})`;
  $("tp").textContent = `Pasan de acierto a error (${per.length})`;
  $("lg").innerHTML = gan.sort((a, b) => dif(b) - dif(a)).map(f => tarjeta(f, k)).join("");
  $("lp").innerHTML = per.sort((a, b) => dif(a) - dif(b)).map(f => tarjeta(f, k)).join("");
  $("tabla").innerHTML = "<table><tr><th>Tarea</th><th>Pregunta</th><th>Acierta antes</th><th>Acierta después</th><th>p antes</th><th>p después</th></tr>" +
    ["arc_easy", "pubmedqa"].flatMap(t => D[t].filas.map(f => `<tr><td>${D[t].nombre}</td><td>${esc(f.q.slice(0, 90))}</td>` +
      `<td>${f.a0 ? "sí" : "no"}</td><td>${f["a" + k] ? "sí" : "no"}</td><td class="n">${num(f.p0)}</td><td class="n">${num(f["p" + k])}</td></tr>`)).join("") + "</table>";
}

document.addEventListener("mousemove", ev => {
  const el = ev.target.closest("[data-i]");
  if (!el) { tip.style.display = "none"; return; }
  const k = +$("sem").value, f = D[el.dataset.t].filas[+el.dataset.i];
  tip.innerHTML = `${esc(f.q.slice(0, 220))}${f.q.length > 220 ? "…" : ""}<br><b>Correcta:</b> ${esc(f.ops[f.c])}<br>` +
    `p(correcta): ${num(f.p0)} → ${num(f["p" + k])}; ${f.a0 ? "acertaba" : "fallaba"} → ${f["a" + k] ? "acierta" : "falla"}`;
  tip.style.display = "block";
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - 380) + "px"; tip.style.top = ev.clientY + 14 + "px";
});
$("sem").onchange = render; render();
</script></body></html>
"""

if __name__ == "__main__":
    main()
