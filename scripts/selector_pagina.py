"""Página del selector de datos (TP de ingeniería, ver el notebook 9). Sin GPU.

Uso:
    python scripts/selector_pagina.py

Arma results/selector/index.html: un único archivo HTML, sin servidor ni dependencias, con los
datos incrustados. Para cada tarea objetivo muestra las candidatas ordenadas por la predicción
(dirección de Adam con ε = 1e-3 o 1e-8) y, al lado, el efecto medido al entrenar con cada una
(tasas 1e-7, 1e-6 y 1e-5, Pythia-160M). Incluye las candidatas y objetivos agregados con
`python -m comandos agregar`.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from src import selector as S  # noqa: E402

OUT = S.ROOT / "results" / "selector" / "index.html"


def datos():
    pred = {}
    for eps, clave in ((1e-3, "1e-3"), (1e-8, "1e-8")):
        P = S.prediccion(eps)
        pred[clave] = {b: {a: float(P.loc[a, b]) for a in P.index} for b in P.columns}
    efe = {}
    for reg in S.REGIMENES:
        E = S.efectos(reg)
        efe[reg] = {b: {a: (None if np.isnan(E.loc[a, b]) else float(E.loc[a, b])) for a in E.index}
                    for b in E.columns}
    val = {}
    for eps, clave in ((1e-3, "1e-3"), (1e-8, "1e-8")):
        v = S.validar(eps, n_perm=2000)
        val[clave] = {r: {"ganancia": x["ganancia media"], "mejor": x["elige la mejor"]} for r, x in v.items()}
    nombres = dict(S.NOMBRES)
    return {"pred": pred, "efecto": efe, "validacion": val, "nombres": nombres,
            "objetivos": list(pred["1e-3"]), "medidas": S.TRAIN}


HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Selector de datos de entrenamiento</title>
<style>
  :root { --surface:#ffffff; --ink:#191919; --ink2:#666666; --rule:#e3e3e0; --grid:#efefec;
          --pred:#257de0; --efecto:#f47230; --hl:#f4f7fd; }
  @media (prefers-color-scheme: dark) {
    :root { --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --rule:#333331; --grid:#262624;
            --pred:#338ced; --efecto:#e76624; --hl:#1f2530; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--surface); color:var(--ink);
         font: 15px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
  main { max-width: 920px; margin: 0 auto; padding: 28px 20px 40px; }
  h1 { font-size: 24px; margin: 0 0 6px; }
  .sub { color: var(--ink2); margin: 0 0 20px; max-width: 760px; }
  .controles { display:flex; flex-wrap:wrap; gap:16px; align-items:flex-end; margin-bottom: 18px; }
  label { display:flex; flex-direction:column; font-size:12px; color:var(--ink2); gap:4px; }
  select { font: inherit; color: var(--ink); background: var(--surface); border:1px solid var(--rule);
           border-radius: 6px; padding: 6px 8px; min-width: 150px; }
  .reco { font-size: 17px; margin: 4px 0 16px; }
  .reco b { color: var(--ink); }
  .ok { color: var(--ink2); }
  .leyenda { display:flex; gap:18px; font-size:13px; color:var(--ink2); margin-bottom:6px; }
  .leyenda span::before { content:""; display:inline-block; width:10px; height:10px; border-radius:2px;
                          margin-right:6px; vertical-align:-1px; background:var(--c); }
  svg { display:block; width:100%; height:auto; overflow:visible; }
  svg text { fill: var(--ink); font-size: 13px; }
  svg .t2 { fill: var(--ink2); font-size: 12px; }
  .fila:hover .fondo { fill: var(--hl); }
  #tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink);
         border:1px solid var(--rule); border-radius:6px; padding:8px 10px; font-size:13px;
         box-shadow:0 2px 8px rgba(0,0,0,.12); display:none; max-width:280px; }
  .nota { color: var(--ink2); font-size: 13px; margin-top: 14px; max-width: 800px; }
  details { margin-top: 14px; font-size: 14px; }
  table { border-collapse: collapse; margin-top: 8px; }
  th, td { padding: 4px 12px 4px 0; text-align: right; border-bottom: 1px solid var(--rule); }
  th:first-child, td:first-child { text-align: left; }
  .val { margin-top: 22px; border-top: 1px solid var(--rule); padding-top: 14px; }
  .val h2 { font-size: 15px; margin: 0 0 6px; }
</style>
</head>
<body>
<main>
  <h1>Selector de datos de entrenamiento</h1>
  <p class="sub">Para mejorar una tarea objetivo, ¿con qué tarea conviene entrenar? Cada candidata se ordena
  por el producto interno entre la dirección en que Adam movería a Pythia-160M al entrenar con ella y el
  gradiente de las respuestas del objetivo, calculado antes de entrenar. Al lado está lo que pasó al entrenar
  de verdad con cada una.</p>
  <div class="controles">
    <label>Tarea objetivo <select id="obj"></select></label>
    <label>Dirección de Adam <select id="eps">
      <option value="1e-3">ε = 1e-3 (por defecto)</option><option value="1e-8">ε = 1e-8</option></select></label>
    <label>Efecto medido con tasa <select id="reg">
      <option value="1e-7">1e-7 (pasos chicos)</option><option value="1e-6">1e-6</option>
      <option value="1e-5">1e-5 (pasos grandes)</option></select></label>
  </div>
  <p class="reco" id="reco"></p>
  <div class="leyenda"><span style="--c:var(--pred)">predicción (relativa a la más alta)</span>
    <span style="--c:var(--efecto)">efecto medido (nats; positivo = ayudó)</span>
    <em style="font-style:normal">★ la que más ayudó</em></div>
  <svg id="graf" role="img" aria-label="Candidatas ordenadas por predicción, con el efecto medido"></svg>
  <p class="nota">La predicción no tiene unidades útiles: importa el orden. El efecto es la pérdida de las
  respuestas del objetivo con el modelo original menos la del modelo entrenado, promediada sobre dos semillas.
  Con tasa 1e-7 el modelo casi no cambia de aciertos: lo que se predice es cuánto sube la probabilidad de las
  respuestas correctas. Con pasos grandes la predicción hecha en el modelo original deja de funcionar.</p>
  <details><summary>Ver como tabla</summary><table id="tabla"></table></details>
  <div class="val"><h2>¿Cuánto acierta?</h2><p id="val" class="nota" style="margin-top:0"></p></div>
</main>
<div id="tip"></div>
<script>
const D = __DATOS__;
const nom = t => D.nombres[t] || t;
const etiqueta = t => D.nombres[t] ? D.nombres[t] : `${t} (agregada)`;
const fmt = (x, d=3) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d).replace(".", ",");
const $ = id => document.getElementById(id);
for (const b of D.objetivos) $("obj").add(new Option(nom(b), b));
$("obj").value = "arc_easy";

function dibujar() {
  const b = $("obj").value, eps = $("eps").value, reg = $("reg").value;
  const P = D.pred[eps][b], E = (D.efecto[reg][b] || {});
  const cands = Object.keys(P).filter(a => a !== b).sort((x, y) => P[y] - P[x]);
  const pmax = Math.max(...cands.map(a => Math.abs(P[a])));
  const medidos = cands.filter(a => E[a] !== undefined && E[a] !== null);
  const emax = Math.max(1e-9, ...medidos.map(a => Math.abs(E[a])));
  const mejor = medidos.length ? medidos.reduce((x, y) => E[y] > E[x] ? y : x) : null;
  const puesto = a => 1 + medidos.filter(c => E[c] > E[a]).length;

  // recomendación
  const top = cands[0];
  let txt = `Recomendación: entrenar con <b>${nom(top)}</b>.`;
  if (E[top] !== undefined && E[top] !== null)
    txt += top === mejor ? ` <span class="ok">Medido con tasa ${reg}, fue la que más ayudó.</span>`
                         : ` <span class="ok">Medido con tasa ${reg}, fue la ${puesto(top)}.ª de ${medidos.length}; la que más ayudó fue ${nom(mejor)}.</span>`;
  else {
    txt += ` <span class="ok">No hay efecto medido para comparar.</span>`;
    const topm = cands.find(a => E[a] !== undefined && E[a] !== null);
    if (topm) txt += ` <span class="ok">Entre las candidatas medidas elegiría ${nom(topm)}, ` +
      (topm === mejor ? "que fue la que más ayudó." : `que fue la ${puesto(topm)}.ª de ${medidos.length}.`) + `</span>`;
  }
  $("reco").innerHTML = txt;

  // gráfico: dos paneles alineados por fila
  const W = 880, filaH = 34, top0 = 28, L = 200, gap = 40, panel = (W - L - gap) / 2;
  const H = top0 + filaH * cands.length + 8;
  const x1 = v => L + panel / 2 + (v / pmax) * (panel / 2 - 34);
  const x2 = v => L + panel + gap + panel / 2 + (v / emax) * (panel / 2 - 44);
  let s = `<text class="t2" x="${L + panel / 2}" y="14" text-anchor="middle">Predicción</text>`;
  s += `<text class="t2" x="${L + panel + gap + panel / 2}" y="14" text-anchor="middle">Efecto medido, tasa ${reg}</text>`;
  s += `<line x1="${x1(0)}" x2="${x1(0)}" y1="${top0 - 6}" y2="${H - 4}" stroke="var(--ink2)" stroke-width="1"/>`;
  s += `<line x1="${x2(0)}" x2="${x2(0)}" y1="${top0 - 6}" y2="${H - 4}" stroke="var(--ink2)" stroke-width="1"/>`;
  cands.forEach((a, i) => {
    const y = top0 + i * filaH, cy = y + filaH / 2, bh = 14;
    const p = P[a] / pmax, e = E[a];
    s += `<g class="fila" data-a="${a}"><rect class="fondo" x="0" y="${y}" width="${W}" height="${filaH}" fill="transparent"/>`;
    s += `<text class="t2" x="0" y="${cy + 4}">${i + 1}</text><text x="20" y="${cy + 4}">${etiqueta(a)}</text>`;
    const a1 = Math.min(x1(0), x1(P[a])), w1 = Math.max(1.5, Math.abs(x1(P[a]) - x1(0)));
    s += `<rect x="${a1}" y="${cy - bh / 2}" width="${w1}" height="${bh}" rx="3" fill="var(--pred)"/>`;
    s += `<text class="t2" x="${P[a] >= 0 ? a1 + w1 + 5 : a1 - 5}" y="${cy + 4}" text-anchor="${P[a] >= 0 ? "start" : "end"}">${fmt(p, 2)}</text>`;
    if (e === undefined || e === null) {
      s += `<text class="t2" x="${x2(0) + 8}" y="${cy + 4}">sin medir</text>`;
    } else {
      const a2 = Math.min(x2(0), x2(e)), w2 = Math.max(1.5, Math.abs(x2(e) - x2(0)));
      s += `<rect x="${a2}" y="${cy - bh / 2}" width="${w2}" height="${bh}" rx="3" fill="var(--efecto)"/>`;
      s += `<text class="t2" x="${e >= 0 ? a2 + w2 + 5 : a2 - 5}" y="${cy + 4}" text-anchor="${e >= 0 ? "start" : "end"}">${fmt(e)}${a === mejor ? " ★" : ""}</text>`;
    }
    s += `</g>`;
  });
  const g = $("graf");
  g.setAttribute("viewBox", `0 0 ${W} ${H}`);
  g.innerHTML = s;
  g.querySelectorAll(".fila").forEach(el => {
    const a = el.dataset.a, e = E[a];
    el.onmousemove = ev => {
      const t = $("tip");
      t.innerHTML = `<b>${etiqueta(a)}</b> para ${nom(b)}<br>puesto predicho: ${cands.indexOf(a) + 1} de ${cands.length}<br>` +
        (e === undefined || e === null ? "sin efecto medido" :
         `efecto medido: ${fmt(e)} nats (puesto ${puesto(a)} de ${medidos.length})`);
      t.style.display = "block"; t.style.left = (ev.clientX + 14) + "px"; t.style.top = (ev.clientY + 14) + "px";
    };
    el.onmouseleave = () => $("tip").style.display = "none";
  });

  // tabla
  let tb = `<tr><th>Candidata</th><th>Puesto predicho</th><th>Predicción relativa</th><th>Efecto medido (nats)</th><th>Puesto medido</th></tr>`;
  cands.forEach((a, i) => {
    const e = E[a], m = e === undefined || e === null;
    tb += `<tr><td>${etiqueta(a)}</td><td>${i + 1}</td><td>${fmt(P[a] / pmax, 2)}</td><td>${m ? "" : fmt(e)}</td><td>${m ? "" : puesto(a)}</td></tr>`;
  });
  $("tabla").innerHTML = tb;

  // validación
  const V = D.validacion[eps];
  $("val").innerHTML = `Con ε = ${eps}, eligiendo para cada una de las 10 tareas evaluadas la candidata con la predicción más alta: ` +
    ["1e-7", "1e-6", "1e-5"].map(r => `con tasa ${r} elige la mejor en ${V[r].mejor} y logra ${V[r].ganancia.toFixed(2).replace(".", ",")} de la ganancia posible`).join("; ") +
    ` (1 = siempre la mejor, 0 = al azar). Detalle en el notebook 9.`;
}
["obj", "eps", "reg"].forEach(id => $(id).onchange = dibujar);
dibujar();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(HTML.replace("__DATOS__", json.dumps(datos(), ensure_ascii=False)), encoding="utf-8")
    print("listo:", OUT.relative_to(S.ROOT))
