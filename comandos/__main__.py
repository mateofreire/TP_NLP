"""Un comando por experimento (issue #4, reproducibilidad).

Uso:
    python -m comandos lista
    python -m comandos run configs/gate.yaml               # usa lo ya calculado
    python -m comandos run configs/gate.yaml --no-cache    # recalcula todo
    python -m comandos run configs/gate.yaml --etapas original sciq

Selector de datos (TP de ingeniería, ver el notebook 9):
    python -m comandos elegir --objetivo arc_easy [--eps 1e-3] [--regimen 1e-7]
    python -m comandos validar [--eps 1e-3]
    python -m comandos agregar objetivo <nombre> <archivo.jsonl>     # "prompt" y "answer"
    python -m comandos agregar candidata <nombre> <archivo.jsonl>    # "texto" (o "prompt" + "answer")

Cada experimento es un archivo en configs/ con sus etapas, en orden. Cada etapa es un
comando del repo y la lista de archivos que produce:
  * Sin --no-cache, una etapa cuyas salidas ya existen no se corre ("cache"). Las salidas
    que están en el repo (results/, tareas/) sirven de cache: con ellas el comando
    reproduce las tablas en segundos.
  * Con --no-cache, las salidas existentes se apartan (sufijo .cache), la etapa se corre
    de cero y, si la etapa declara `comparar`, se compara lo nuevo con lo apartado con la
    tolerancia del config. Al final se informa qué coincide y qué no.
  * Una etapa con `gpu: true` no se corre sin GPU (salvo --forzar): el README dice cómo
    correrla en Kaggle.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def compare(new, old, tol, prefixes=None):
    """Diferencia máxima entre dos archivos .npz o .csv (solo números; en .npz, solo las
    claves que empiezan con alguno de `prefixes`, si se dan). Otros archivos: exacta."""
    if new.suffix == ".npz":
        a, b = np.load(new), np.load(old)
        keys = sorted(k for k in set(a.files) & set(b.files) if not prefixes or k.startswith(tuple(prefixes)))
        diffs = {k: float(np.max(np.abs(a[k].astype(float) - b[k].astype(float))))
                 for k in keys if a[k].shape == b[k].shape}
        missing = sorted(k for k in set(a.files) ^ set(b.files) if not prefixes or k.startswith(tuple(prefixes)))
    elif new.suffix == ".csv":
        import pandas as pd
        a, b = pd.read_csv(new), pd.read_csv(old)
        num = [c for c in a.columns if c in b.columns and pd.api.types.is_numeric_dtype(a[c])]
        diffs = {c: float((a[c] - b[c]).abs().max()) for c in num}
        missing = sorted(set(a.columns) ^ set(b.columns))
    else:
        return {"ok": new.read_bytes() == old.read_bytes(), "detalle": "comparación exacta"}
    worst = max(diffs.values(), default=0.0)
    return {"ok": worst <= tol and not missing, "diferencia máxima": worst, "tolerancia": tol,
            "faltan": missing, "peor": max(diffs, key=diffs.get) if diffs else None}


def run(cfg_path, no_cache, only, force):
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    print(f"== {cfg['nombre']}: {cfg.get('descripcion', '').strip()}")
    gpu = has_gpu()
    report = []
    for st in cfg["etapas"]:
        name, outs = st["nombre"], [ROOT / o for o in st.get("salidas", [])]
        if only and name not in only:
            continue
        cached = outs and all(o.exists() for o in outs)
        if cached and not no_cache:
            print(f"-- {name}: cache ({len(outs)} archivos)")
            report.append((name, "cache"))
            continue
        if st.get("gpu") and not gpu and not force:
            msg = f"necesita GPU (~{st.get('minutos', '?')} min en una T4); ver README"
            print(f"-- {name}: NO CORRIDA, {msg}")
            report.append((name, "falta GPU"))
            if not cached:
                break           # las etapas siguientes dependen de esta
            continue
        backups = []
        if no_cache:
            for o in outs:
                if o.exists():
                    b = o.with_name(o.name + ".cache")
                    if b.exists():
                        shutil.rmtree(b) if b.is_dir() else b.unlink()
                    o.rename(b)
                    backups.append((o, b))
        print(f"-- {name}: corriendo `{st['comando']}`", flush=True)
        t0 = time.time()
        cmd = st["comando"]
        if cmd.startswith("python "):     # el mismo intérprete que corre esto
            cmd = f'"{sys.executable}" ' + cmd[len("python "):]
        r = subprocess.run(cmd, shell=True, cwd=ROOT)
        took = (time.time() - t0) / 60
        if r.returncode != 0:
            for o, b in backups:        # si falló, se deja todo como estaba
                if not o.exists():
                    b.rename(o)
            sys.exit(f"-- {name}: falló (código {r.returncode})")
        absent = [str(o.relative_to(ROOT)) for o in outs if not o.exists()]
        if absent:
            sys.exit(f"-- {name}: terminó pero no produjo {absent}")
        state = f"corrida en {took:.1f} min"
        for c in st.get("comparar", []):
            o = ROOT / c
            b = o.with_name(o.name + ".cache")
            if b.exists():
                res = compare(o, b, float(st.get("tolerancia", cfg.get("tolerancia", 0.0))), st.get("claves"))
                print(f"   comparación con lo cacheado, {c}: {res}")
                state += " | coincide" if res["ok"] else " | NO COINCIDE"
        report.append((name, state))
    print("\n== resumen")
    for n, s in report:
        print(f"   {n}: {s}")


def lista():
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        c = yaml.safe_load(p.read_text(encoding="utf-8"))
        gpu = sum(st.get("minutos", 0) for st in c["etapas"] if st.get("gpu"))
        print(f"{p.relative_to(ROOT)}: {c['nombre']} — {len(c['etapas'])} etapas, ~{gpu} min de GPU")


def _nombre(t):
    from src.selector import NOMBRES
    return NOMBRES.get(t, t)


def elegir(objetivo, eps, regimen):
    from src import selector as S
    t = S.ranking(objetivo, eps=eps, regimen=regimen)
    print(f"Objetivo: {_nombre(objetivo)}. Predicción con la dirección de Adam (ε = {eps:g}), Pythia-160M.")
    print(f"Efecto medido: entrenando con tasa {regimen} (pérdida del original − del entrenado, en nats).\n")
    print(f"{'':3}{'candidata':18}{'predicción':>12}{'efecto medido':>16}{'puesto medido':>15}")
    for i, (a, r) in enumerate(t.iterrows(), 1):
        ef = r.get("efecto medido (nats)")
        pm = r.get("puesto medido")
        ef_s = "" if ef is None or ef != ef else f"{ef:+.3f}"
        pm_s = "" if pm is None or pm != pm else f"{int(pm)}"
        print(f"{i:<3}{_nombre(a):18}{r['predicción']:>12.4g}{ef_s:>16}{pm_s:>15}")
    top = t.index[0]
    print(f"\nRecomendación: entrenar con {_nombre(top)}.", end=" ")
    if "puesto medido" in t and t.loc[top, "puesto medido"] == t.loc[top, "puesto medido"]:
        pm = int(t.loc[top, "puesto medido"])
        print("Fue la que más ayudó." if pm == 1 else f"Medida, fue la {pm}.ª que más ayudó.")
    else:
        print("(sin efecto medido para comparar)")


def validar(eps):
    from src import selector as S
    print(f"Validación del selector (ε = {eps:g}): para cada tarea evaluada se elige la candidata con la")
    print("predicción más alta. Ganancia 1 = siempre la mejor, 0 = lo esperado al azar.\n")
    for reg, r in S.validar(eps).items():
        print(f"  tasa {reg}: ganancia {r['ganancia media']:.2f}, elige la mejor en {r['elige la mejor']}, "
              f"p = {r['p']:.4f}")


def agregar(tipo, nombre, archivo, lotes):
    from src import selector as S
    if tipo == "objetivo":
        n = S.agregar_objetivo(nombre, archivo)
        print(f"Objetivo {nombre!r} agregado ({n} ejemplos) en {S.USUARIO.relative_to(ROOT)}.")
    else:
        info = S.agregar_candidata(nombre, archivo, n_lotes=lotes)
        print(f"Candidata {nombre!r} agregada en {S.USUARIO.relative_to(ROOT)}: {info}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m comandos")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--etapas", nargs="*", default=None)
    r.add_argument("--forzar", action="store_true", help="correr etapas de GPU sin GPU")
    sub.add_parser("lista")
    e = sub.add_parser("elegir", help="ordenar candidatas para una tarea objetivo")
    e.add_argument("--objetivo", required=True)
    e.add_argument("--eps", type=float, default=1e-3, choices=[1e-8, 1e-3])
    e.add_argument("--regimen", default="1e-7", choices=["1e-7", "1e-6", "1e-5"])
    v = sub.add_parser("validar", help="cuánto acierta el selector contra lo medido")
    v.add_argument("--eps", type=float, default=1e-3, choices=[1e-8, 1e-3])
    g = sub.add_parser("agregar", help="agregar una tarea candidata u objetivo desde un .jsonl")
    g.add_argument("tipo", choices=["candidata", "objetivo"])
    g.add_argument("nombre")
    g.add_argument("archivo")
    g.add_argument("--lotes", type=int, default=20, help="lotes de 64 secuencias para estimar Adam")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    if a.cmd == "run":
        run(a.config, a.no_cache, a.etapas, a.forzar)
    elif a.cmd == "lista":
        lista()
    elif a.cmd == "elegir":
        elegir(a.objetivo, a.eps, a.regimen)
    elif a.cmd == "validar":
        validar(a.eps)
    else:
        agregar(a.tipo, a.nombre, a.archivo, a.lotes)
