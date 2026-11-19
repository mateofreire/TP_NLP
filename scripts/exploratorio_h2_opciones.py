"""H2 sin ejemplos few-shot, con la pérdida restringida a las opciones. EXPLORATORIO:
decidido el 2026-11-18, después de ver los resultados de H2; no declarado de antemano.

Uso (en Kaggle, después de compute_sketches.py y compute_task_sketches.py):
    python scripts/exploratorio_h2_opciones.py

Pregunta: ¿la falta de alineación en las tareas de prosa es real, o el formato de la
respuesta sigue tapando el contenido? En vez de agregar ejemplos al prompt, se cambia qué
sorpresa se mide.

Para las 6 tareas que llevan few-shot en el segundo intento (SciQ, ARC, PubMedQA,
MedMCQA, AQuA, GSM8K), mismos ejemplos de la mitad A, prompt SIN ejemplos:
  * "sin ejemplos": pérdida por token de la respuesta sobre todo el vocabulario
    (como el primer experimento de H2).
  * "opciones" (solo las 5 de opción múltiple): -log softmax sobre las opciones del
    dataset del log-prob total de cada opción. Lo que comparten las opciones (el formato)
    se cancela. GSM8K no tiene opciones y queda "sin ejemplos".
Las otras 4 tareas no cambian (nunca tuvieron ejemplos).

Mismo análisis que H2: alineación relativa corregida, test de permutación de la
diagonal, criterio de aciertos y test por grupo, para tres variantes:
few-shot (segundo intento, referencia) / sin ejemplos / sin ejemplos + opciones.
Salida: results/h2_opciones/
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src import h1, h2  # noqa: E402
from src.sketch import CountSketch, answer_loss  # noqa: E402
from src.tasks import PAIRED, SOURCES, TASKS, _load_hf, load_task  # noqa: E402

BASE = ["arxiv", "pubmed", "math", "python"]
MC = ["sciq", "arc_easy", "pubmedqa", "medmcqa", "aqua_rat"]
ZS = MC + ["gsm8k"]
SK = Path("data/sketches")
OUT = Path("results/h2_opciones")
MAX_LEN = 2048


def options(name, r):
    if name == "sciq":
        opts, c = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0
    elif name == "arc_easy":
        opts, c = list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"])
    elif name == "pubmedqa":
        opts = ["yes", "no", "maybe"]
        c = opts.index(r["final_decision"])
    elif name == "medmcqa":
        opts, c = [r["opa"], r["opb"], r["opc"], r["opd"]], int(r["cop"])
    else:  # aqua_rat
        opts, c = list(r["options"]), "ABCDE".index(r["correct"])
    return [" " + str(o).strip() for o in opts], c


def option_loss(model, tok, prompt, opts, c, device):
    p_all = tok(prompt)["input_ids"]
    scores = []
    for o in opts:
        a = tok(o)["input_ids"][:MAX_LEN - 1]
        p = p_all[-(MAX_LEN - len(a)):] if len(p_all) + len(a) > MAX_LEN else p_all
        logits = model(input_ids=torch.tensor([p + a], device=device)).logits[0, len(p) - 1:-1]
        lp = torch.log_softmax(logits.float(), -1).gather(1, torch.tensor(a, device=device)[:, None]).sum()
        scores.append(lp)
    s = torch.stack(scores)
    return -torch.log_softmax(s, 0)[c], float(torch.softmax(s, 0)[c]), int(s.argmax().item() == c)


def grad_sketch(sketch, model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()
    s = sketch()
    return s["body"].numpy(), s["embed"].numpy()


def compute(model, tok, sketch, device):
    cache = {}
    for name in ZS:
        t0 = time.time()
        hf_name, config, _, fmt, _ = SOURCES[name]
        zs = {"body": [], "embed": [], "loss": []}
        op = {"body": [], "embed": [], "loss": [], "p_correcta": [], "acierta": []}
        mismatch = 0
        for e in load_task(name, half="A"):
            _, split, i = e["id"].rsplit("-", 2)
            if (name, split) not in cache:
                cache[(name, split)] = _load_hf(hf_name, config, split)
            r = cache[(name, split)][int(i)]
            prompt0, ans0 = fmt(r)
            mismatch += int(ans0 != e["answer"] or not e["prompt"].endswith(prompt0))
            loss, _ = answer_loss(model, tok, prompt0, ans0, device, MAX_LEN)
            b, em = grad_sketch(sketch, model, loss)
            zs["body"].append(b); zs["embed"].append(em); zs["loss"].append(loss.item())
            if name in MC:
                opts, c = options(name, r)
                loss, pc, ok = option_loss(model, tok, prompt0, opts, c, device)
                b, em = grad_sketch(sketch, model, loss)
                op["body"].append(b); op["embed"].append(em); op["loss"].append(loss.item())
                op["p_correcta"].append(pc); op["acierta"].append(ok)
        for var, rows in (("tasks_sin_ejemplos", zs), ("tasks_opciones", op)):
            if rows["body"]:
                (SK / var).mkdir(parents=True, exist_ok=True)
                np.savez(SK / var / f"{name}.npz", **{k: np.array(v) for k, v in rows.items()})
        msg = f"{name}: {len(zs['loss'])} ejemplos | no coinciden con task_sets: {mismatch} | " \
              f"pérdida sin ejemplos {np.mean(zs['loss']):.3f}"
        if op["loss"]:
            msg += f" | opciones: pérdida {np.mean(op['loss']):.3f}, acierto {np.mean(op['acierta']):.3f}"
        print(msg + f" [{time.time() - t0:.0f}s]", flush=True)
        model.zero_grad(set_to_none=True)


GRANDE_SPLIT = {"sciq": "train", "arc_easy": "train", "pubmedqa": "train", "medmcqa": "train", "aqua_rat": "train"}


def compute_grande(model, tok, sketch, device, n_max, seed=0):
    """Variante 'opciones' con muchos más ejemplos, tomados del split de entrenamiento
    de cada dataset (PubMedQA solo tiene uno: se excluyen los de la mitad B de H3)."""
    import random
    for name in MC:
        t0 = time.time()
        hf_name, config, _, fmt, _ = SOURCES[name]
        ds = _load_hf(hf_name, config, GRANDE_SPLIT[name])
        skip = {e["id"] for e in load_task(name, half="B")}
        order = list(range(len(ds)))
        random.Random(seed).shuffle(order)
        rows = {"body": [], "embed": [], "loss": [], "p_correcta": [], "acierta": []}
        for i in order:
            if len(rows["loss"]) >= n_max:
                break
            if f"{name}-{GRANDE_SPLIT[name]}-{i}" in skip:
                continue
            try:
                r = ds[i]
                prompt0, _ = fmt(r)
                opts, c = options(name, r)
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if len(set(opts)) < len(opts) or not all(o.strip() for o in opts):
                continue
            loss, pc, ok = option_loss(model, tok, prompt0, opts, c, device)
            b, em = grad_sketch(sketch, model, loss)
            rows["body"].append(b); rows["embed"].append(em); rows["loss"].append(loss.item())
            rows["p_correcta"].append(pc); rows["acierta"].append(ok)
        (SK / "tasks_opciones_grande").mkdir(parents=True, exist_ok=True)
        np.savez(SK / "tasks_opciones_grande" / f"{name}.npz", **{k: np.array(v) for k, v in rows.items()})
        print(f"{name}: {len(rows['loss'])} ejemplos | acierto {np.mean(rows['acierta']):.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        model.zero_grad(set_to_none=True)


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    SD = h1.load_sketches(BASE, group="body")
    fs = h2.load_task_sketches(TASKS, group="body")
    zs = h2.load_task_sketches(ZS, group="body", sketch_dir=SK / "tasks_sin_ejemplos")
    op = h2.load_task_sketches(MC, group="body", sketch_dir=SK / "tasks_opciones")
    variants = {"few_shot": fs,
                "sin_ejemplos": {t: zs.get(t, fs[t]) for t in TASKS},
                "opciones": {t: op.get(t, zs.get(t, fs[t])) for t in TASKS}}
    if (SK / "tasks_opciones_grande").exists():
        og = h2.load_task_sketches(MC, group="body", sketch_dir=SK / "tasks_opciones_grande")
        variants["opciones_grande"] = {t: og.get(t, zs.get(t, fs[t])) for t in TASKS}
    res = {"nota": "exploratorio, decidido el 2026-11-18 después de ver H2; no declarado"}
    for name, ST in variants.items():
        rel = h2.reliabilities(SD, ST)
        M = h2.alignment(SD, ST, mode="relative", corrected=True, rel=rel)
        Mu = h2.alignment(SD, ST, mode="relative", corrected=False)
        M.to_csv(OUT / f"alineacion_{name}.csv"); Mu.to_csv(OUT / f"alineacion_sin_corregir_{name}.csv")
        r = {"confiabilidad_tareas": rel["task"]}
        for lab, X in (("corregida", M), ("sin_corregir", Mu)):
            if X.isna().any().any():
                r[lab] = {"aviso": "hay confiabilidades no estimables (NaN)"}
                continue
            perm = h2.permutation_test(X)
            paired = [t for t in X.columns if PAIRED[t]]
            hits = int(sum(X[t].idxmax() == PAIRED[t] for t in paired))
            prosa = [t for t in paired if h2.GROUPS[PAIRED[t]] == "prosa"]
            r[lab] = {"S": perm["S"], "p permutación": perm["p"], "aciertos": hits,
                      "p grupo": h2.group_test(X)["p"],
                      "prosa: propia - otra familia": float(np.mean(
                          [X.loc[["arxiv", "pubmed"], t].mean() - X.loc[["math", "python"], t].mean() for t in prosa]))}
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "confiabilidad_tareas"}, ensure_ascii=False), flush=True)
        print(M.round(3).to_string(), flush=True)
    info = {}
    for t in MC:
        z = np.load(SK / "tasks_opciones" / f"{t}.npz")
        info[t] = {"acierto entre opciones": float(z["acierta"].mean()), "p(correcta)": float(z["p_correcta"].mean())}
        g = SK / "tasks_opciones_grande" / f"{t}.npz"
        if g.exists():
            z = np.load(g)
            info[t].update({"n grande": int(len(z["loss"])), "acierto grande": float(z["acierta"].mean())})
    for t in ZS:
        info.setdefault(t, {})["pérdida sin ejemplos"] = float(np.load(SK / "tasks_sin_ejemplos" / f"{t}.npz")["loss"].mean())
        info[t]["pérdida few-shot"] = float(np.load(SK / "tasks" / f"{t}.npz")["loss_A"].mean())
    res["tareas"] = info
    np.savez(OUT / "medias.npz", **{f"{v}:{t}": X.mean(0) for v, ST in variants.items() for t, X in ST.items()},
             **{f"dom:{d}": X.mean(0) for d, X in SD.items()})
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if "--solo-analisis" not in sys.argv:
        meta = json.loads((SK / "meta.json").read_text())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
        model = GPTNeoXForCausalLM.from_pretrained(meta["model"], revision=meta["revision"],
                                                   dtype=torch.float32).to(device).eval()
        sk = CountSketch(model, k=meta["k"], seed=meta["seed"], device=device)
        compute(model, tok, sk, device)
        if "--grande" in sys.argv:
            compute_grande(model, tok, sk, device, int(sys.argv[sys.argv.index("--grande") + 1]))
    analyze()
