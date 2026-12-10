"""Selector de datos de entrenamiento (TP de ingeniería, ver INGENIERIA.md).

Dada una tarea objetivo B, ordena las tareas candidatas A según la predicción del TP científico:
P[A, B] = <dirección de Adam de A, gradiente de la respuesta de B>, calculadas en Pythia-160M
(step143000) y comprimidas con el CountSketch de siempre (k = 16384, semilla 0, grupo "body").
Con pasos chicos, cuanto más alta la predicción, más baja la pérdida de B al entrenar con A.

Flechas guardadas (sin GPU):
    candidatas  dirección de Adam de las 6 tareas de entrenamiento, ε = 1e-8 y ε = 1e-3
    objetivos   gradiente de la respuesta de las 10 tareas evaluadas
    usuario     las que se agregan con `agregar_candidata` / `agregar_objetivo`
                (results/selector/usuario.npz)

Uso desde Python:
    from src import selector
    selector.ranking("arc_easy")              # tabla ordenada, con los efectos medidos
    selector.validar(eps=1e-8)                # ganancia al elegir, contra lo medido
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
USUARIO = R / "selector" / "usuario.npz"
TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
TASKS = ["sciq", "arc_easy", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "humaneval", "mbpp", "hellaswag", "lambada"]
NOMBRES = {"sciq": "SciQ", "arc_easy": "ARC-Easy", "pubmedqa": "PubMedQA", "medmcqa": "MedMCQA", "gsm8k": "GSM8K",
           "aqua_rat": "AQuA-RAT", "humaneval": "HumanEval", "mbpp": "MBPP", "hellaswag": "HellaSwag",
           "lambada": "LAMBADA"}
# régimen de entrenamiento -> carpeta con los efectos medidos (160M, dos semillas)
REGIMENES = {"1e-7": "h3t_lr1e-07", "1e-6": "h3t_lr1e-06", "1e-5": "h3t"}
EPS_VALIDOS = (1e-8, 1e-3)
EPS_DEFECTO = 1e-3          # decidido por la regla V2 de INGENIERIA.md (ver "Parte B — resultado")
MODELO, REVISION, K, SEMILLA_SKETCH = "EleutherAI/pythia-160m", "step143000", 16384, 0
N_LOTES, LOTE = 20, 64


# ------------------------------------------------------------------ flechas
def _clave_eps(eps):
    if eps not in EPS_VALIDOS:
        raise ValueError(f"ε tiene que ser uno de {EPS_VALIDOS}")
    return "1e-08" if eps == 1e-8 else "0.001"


def flechas(eps=EPS_DEFECTO):
    """Devuelve (candidatas, objetivos): dos dicts nombre -> vector de dimensión K."""
    if eps == 1e-8:
        A = np.load(R / "h3t_adam/160m/flechas_adam.npz")
        cand = {t: A[f"adam:{t}"] for t in TRAIN}
    else:
        A = np.load(R / "h3t_eps/flechas/flechas_adam.npz")
        cand = {t: A[f"adam_eps0.001:{t}"] for t in TRAIN}
    G = np.load(R / "h3t/flechas.npz")
    obj = {b: G[f"evaluar:{b}"] for b in TASKS}
    if USUARIO.exists():
        U = np.load(USUARIO)
        ce = _clave_eps(eps)
        cand |= {k.split(":", 1)[1]: U[k] for k in U.files if k.startswith(f"candidata_eps{ce}:")}
        obj |= {k.split(":", 1)[1]: U[k] for k in U.files if k.startswith("objetivo:")}
    return cand, obj


def prediccion(eps=EPS_DEFECTO):
    """Matriz candidatas × objetivos de productos internos."""
    cand, obj = flechas(eps)
    return pd.DataFrame({b: {a: float(va @ vb) for a, va in cand.items()} for b, vb in obj.items()})


def efectos(regimen):
    """Efecto medido (pérdida del original − del entrenado, en nats; positivo = ayudó)."""
    return pd.read_csv(R / REGIMENES[regimen] / "efecto.csv", index_col=0)


def ranking(objetivo, eps=EPS_DEFECTO, regimen="1e-7"):
    """Candidatas (sin el propio objetivo) ordenadas por predicción, con el efecto medido si existe."""
    P = prediccion(eps)
    if objetivo not in P.columns:
        raise KeyError(f"no hay flecha para el objetivo {objetivo!r}; opciones: {list(P.columns)}")
    filas = [a for a in P.index if a != objetivo]
    t = pd.DataFrame({"predicción": P.loc[filas, objetivo]}).sort_values("predicción", ascending=False)
    t["puesto predicho"] = range(1, len(t) + 1)
    E = efectos(regimen)
    if objetivo in E.columns:
        medidas = [a for a in t.index if a in E.index]
        t["efecto medido (nats)"] = E.reindex(t.index)[objetivo]
        orden = E.loc[medidas, objetivo].rank(ascending=False, method="min")
        t["puesto medido"] = orden.reindex(t.index)
    return t


# ------------------------------------------------------------------ validación
def validar(eps=EPS_DEFECTO, n_perm=20_000):
    """Para cada régimen de 160M: ganancia normalizada media al elegir la candidata con la
    predicción más alta, en cuántas columnas elige la mejor, y p por permutación. Usa la misma
    cuenta que scripts/analyze_seleccion.py (V1 de INGENIERIA.md)."""
    import scripts.analyze_seleccion as S
    S.N_PERM = n_perm
    P = prediccion(eps).reindex(index=TRAIN, columns=TASKS)
    out = {}
    for reg, carpeta in REGIMENES.items():
        E = S.load(R / carpeta / "efecto.csv")
        r = S.evaluate(P, E, None)
        out[reg] = {"ganancia media": r["ganancia media"], "p": r["p"], "elige la mejor": r["elige la mejor"],
                    "por tarea": r["por tarea"]}
    return out


# ------------------------------------------------------------------ flechas nuevas
def _dispositivo():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _modelo(device):
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.sketch import CountSketch
    model = GPTNeoXForCausalLM.from_pretrained(MODELO, revision=REVISION, dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
    return model, tok, CountSketch(model, k=K, seed=SEMILLA_SKETCH, device=device)


def flecha_objetivo(ejemplos, device=None, avisar=print):
    """Gradiente promedio de la pérdida de la respuesta (como scripts/h3t_flechas.py), comprimido.
    `ejemplos`: lista de dicts con "prompt" y "answer". Por defecto corre en CPU salvo que haya CUDA:
    en MPS la memoria crece con cada largo de prompt distinto (guarda un grafo por forma) y 250
    preguntas largas llegan a ~28 GiB; CPU y MPS dan la misma flecha hasta 1e-5."""
    import torch

    from src.sketch import answer_loss
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, sketch = _modelo(device)
    model.zero_grad(set_to_none=True)
    for i, e in enumerate(ejemplos):
        loss, _ = answer_loss(model, tok, e["prompt"], e["answer"], device)
        (loss / len(ejemplos)).backward()          # el sketch es lineal: sketch(promedio) = promedio(sketch)
        if (i + 1) % 50 == 0:
            avisar(f"   {i + 1}/{len(ejemplos)} ejemplos")
    v = sketch()["body"].numpy()
    del model, tok, sketch, loss
    _vaciar()
    return v


def secuencias(textos, nombre="candidata"):
    """Tokeniza y empaqueta textos de práctica en secuencias de 512 tokens, descartando los que
    comparten un 13-grama con alguna pregunta evaluada (igual que scripts/prepare_h3t.py)."""
    from transformers import AutoTokenizer

    from src import tasks as T
    from src.h3_train import pack_domain, task_ngrams
    from src.tareas_v3 import TASK_DIR_V3
    tok = AutoTokenizer.from_pretrained(MODELO, revision=REVISION)
    grams = task_ngrams(tok, [e for t in T.TASKS for e in T.load_task(t, task_dir=TASK_DIR_V3)])
    chunks, info = pack_domain(tok, [{"text": t} for t in textos], grams, nombre)
    return chunks, info


def direccion_adam(chunks, n_lotes=N_LOTES, lote=LOTE, micro=8, semilla=0, eps=EPS_VALIDOS, device=None,
                   avisar=print):
    """Dirección del primer paso de Adam, m / (√v + ε), con m y v estimados sobre `n_lotes` lotes de
    `lote` secuencias (como scripts/h3t_flechas_adam.py). Devuelve {ε: vector comprimido}."""
    import torch
    device = device or _dispositivo()
    model, _, sketch = _modelo(device)
    params = list(model.parameters())
    rng = np.random.default_rng(semilla)
    orden = np.concatenate([rng.permutation(len(chunks)) for _ in range(-(-n_lotes * lote // len(chunks)))])
    orden = orden[:n_lotes * lote]
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    for b in range(n_lotes):
        model.zero_grad(set_to_none=True)
        idx = orden[b * lote:(b + 1) * lote]
        for lo in range(0, lote, micro):
            ids = torch.tensor(chunks[idx[lo:lo + micro]].astype(np.int64), device=device)
            (model(input_ids=ids, labels=ids).loss * len(ids) / lote).backward()
        with torch.no_grad():
            for p, mm, vv in zip(params, m, v):
                mm.add_(p.grad / n_lotes)
                vv.add_(p.grad.square() / n_lotes)
        avisar(f"   lote {b + 1}/{n_lotes}")
    out = {}
    with torch.no_grad():
        for e in eps:
            for p, mm, vv in zip(params, m, v):
                p.grad = mm / (vv.sqrt() + e)
            out[e] = sketch()["body"].numpy()
    model.zero_grad(set_to_none=True)
    del m, v, model, sketch, params, mm, vv, p, ids
    _vaciar()
    return out


def _vaciar():
    """Libera la memoria de la GPU (en MPS la caché no se libera sola). Llamarla después de
    borrar con `del` las referencias al modelo y al sketch: si no, no hay nada que soltar."""
    import gc

    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def _guardar(nuevas):
    USUARIO.parent.mkdir(parents=True, exist_ok=True)
    viejas = dict(np.load(USUARIO)) if USUARIO.exists() else {}
    np.savez(USUARIO, **(viejas | nuevas))


def leer_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def agregar_objetivo(nombre, path, **kw):
    """Agrega una tarea objetivo desde un .jsonl con "prompt" y "answer" en cada línea."""
    ej = leer_jsonl(path)
    if not ej or not all("prompt" in e and "answer" in e for e in ej):
        raise ValueError("cada línea del .jsonl tiene que tener \"prompt\" y \"answer\"")
    _guardar({f"objetivo:{nombre}": flecha_objetivo(ej, **kw)})
    return len(ej)


def agregar_candidata(nombre, path, n_lotes=N_LOTES, **kw):
    """Agrega una tarea candidata desde un .jsonl con "texto" (o "prompt" + "answer") en cada línea."""
    ej = leer_jsonl(path)
    textos = [e["texto"] if "texto" in e else e["prompt"] + e["answer"] for e in ej]
    chunks, info = secuencias(textos, nombre)
    if len(chunks) == 0:
        raise ValueError("los textos no alcanzan para una secuencia de 512 tokens")
    d = direccion_adam(chunks, n_lotes=n_lotes, **kw)
    _guardar({f"candidata_eps{_clave_eps(e)}:{nombre}": vec for e, vec in d.items()})
    return info
