"""Tareas, versión 3 (issue #4): mismos ejemplos que task_sets/, con opciones y aciertos.

Cambios respecto de task_sets/ (versión 2):
  * ARC-Easy y MedMCQA: se probó mostrar las opciones en el prompt (fmt_arc_v3,
    fmt_medmcqa_v3) y se descartó: en ARC baja los aciertos de 44,8% a 28,4% sobre las
    mismas preguntas (ver EXPERIMENTOS.md). Quedan con el prompt de la versión 2.
  * PubMedQA: los 3 ejemplos resueltos del prompt son uno "yes", uno "no" y uno "maybe"
    (antes los tres eran "yes").
  * Cada ejemplo de opción múltiple guarda "options" (con espacio inicial, como la
    respuesta) y "correct" (índice de la correcta). GSM8K guarda "final" (el número
    después de ####). LAMBADA no necesita nada: el acierto es acertar la última palabra.

Los ejemplos (ids y mitades A/B) son exactamente los de task_sets/: solo cambia el
formato. Los ejemplos resueltos del prompt se toman en el mismo orden que antes,
salteando los ejemplos del conjunto; fuera de PubMedQA son los mismos que en la versión 2.
Se guardan en task_sets_v3/.
"""
import random
import re
from pathlib import Path

from src import tasks as T

TASK_DIR_V3 = Path("task_sets_v3")
MC = ["sciq", "arc_easy", "pubmedqa", "medmcqa", "aqua_rat", "hellaswag"]


def _letters(opts):
    return " ".join(f"{'ABCDE'[i]}) {str(o).strip()}" for i, o in enumerate(opts))


def fmt_arc_v3(r):
    texts, labels = list(r["choices"]["text"]), list(r["choices"]["label"])
    c = labels.index(r["answerKey"])
    return (f"Question: {r['question']}\nOptions: {_letters(texts)}\nAnswer:", f" {texts[c]}")


def fmt_medmcqa_v3(r):
    opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
    return (f"Question: {r['question']}\nOptions: {_letters(opts)}\nAnswer:", f" {opts[int(r['cop'])]}")


# Formato usado: el de la versión 2 para todas las tareas (las *_v3 quedan como registro de lo probado).
FMT = {k: v[3] for k, v in T.SOURCES.items()}


def options(name, r):
    """(opciones con espacio inicial, índice de la correcta) para opción múltiple."""
    if name == "sciq":
        opts, c = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]], 0
    elif name == "arc_easy":
        opts, c = list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"])
    elif name == "pubmedqa":
        opts = ["yes", "no", "maybe"]
        c = opts.index(r["final_decision"])
    elif name == "medmcqa":
        opts, c = [r["opa"], r["opb"], r["opc"], r["opd"]], int(r["cop"])
    elif name == "aqua_rat":
        opts, c = list(r["options"]), "ABCDE".index(r["correct"])
    elif name == "hellaswag":
        opts, c = [T._hellaswag_clean(e) for e in r["endings"]], int(r["label"])
    else:
        raise ValueError(name)
    return [" " + str(o).strip() for o in opts], c


def gsm8k_final(text):
    m = re.search(r"####\s*([-\d,\.]+)", text)
    return m.group(1).replace(",", "").rstrip(".") if m else None


def build_v3(name, ds, old):
    """ds: el split de HF de la versión 2. old: ejemplos de task_sets/<name>.jsonl."""
    fmt = FMT[name]
    used = {int(e["id"].rsplit("-", 1)[1]) for e in old}
    split = old[0]["id"].split("-")[-2]
    v1 = T._used_in_v1(name) if split == T.SOURCES[name][2] else set()   # v1 solo excluye en el split viejo
    if name == "pubmedqa":
        # Fuera de los ejemplos y de v1 no quedan "no" ni "maybe" suficientes. Los de v1
        # solo se usaron en el primer experimento de H2 (no en la mitad B), así que pueden
        # ser ejemplos resueltos del prompt.
        v1 = set()
    order = list(range(len(ds)))
    random.Random(1).shuffle(order)          # mismo orden que tasks.build_task
    shots, need = [], (["yes", "no", "maybe"] if name == "pubmedqa" else None)
    if name in T.FEWSHOT:
        for i in order:
            if i in used or i in v1:
                continue
            try:
                p, a = fmt(ds[i])
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if not (p.strip() and a.strip()):
                continue
            if need is not None:
                lab = ds[i]["final_decision"]
                if lab not in need:
                    continue
                need.remove(lab)
            shots.append(f"{p}{a}\n\n")
            if len(shots) == T.N_SHOTS:
                break
        if name == "pubmedqa":   # el orden queda yes, no, maybe sin importar cuál apareció antes
            shots.sort(key=lambda s: ["yes", "no", "maybe"].index(s.rsplit("Answer: ", 1)[1].strip()))
    out = []
    for e in old:
        r = ds[int(e["id"].rsplit("-", 1)[1])]
        p, a = fmt(r)
        new = {"id": e["id"], "half": e["half"], "prompt": "".join(shots) + p, "answer": a}
        if name in MC:
            new["options"], new["correct"] = options(name, r)
            assert new["options"][new["correct"]].strip() == a.strip() or name in ("aqua_rat", "hellaswag"), (name, e["id"])
        if name == "gsm8k":
            new["final"] = gsm8k_final(r["answer"])
        out.append(new)
    return out, len(shots)
