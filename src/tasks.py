"""Las 10 tareas de evaluación (survey, Tabla 2).

Cada ejemplo se guarda como {"id", "prompt", "answer", "half"}:
  - prompt: lo que ve el modelo (incluye los ejemplos few-shot si corresponde)
  - answer: la respuesta correcta; la pérdida se calcula SOLO sobre sus tokens
  - half:   "A" (se usa para calcular el gradiente de la tarea, H2)
            "B" (se reserva para medir el efecto del entrenamiento, H3)

Segundo experimento de H2 (ver EXPERIMENTOS.md):
  * Few-shot: en las tareas con formato pregunta-respuesta se anteponen N_SHOTS
    ejemplos resueltos, FIJOS para toda la tarea. Así el formato de la respuesta
    queda resuelto por el contexto y el gradiente refleja el contenido.
  * Ejemplos nuevos: se excluyen los ejemplos usados en el primer experimento
    (tareas/v1/), o se toma otro split del dataset, siempre que haya
    suficientes. Si no los hay (HumanEval), se reutilizan y queda registrado.

Los conjuntos se guardan en tareas/v2/<tarea>.jsonl y SE COMMITEAN.
"""
import json
import random
import re
from pathlib import Path

TASK_DIR = Path("tareas/v2")
V1_DIR = Path("tareas/v1")   # ejemplos del primer experimento (para excluirlos)
N_SHOTS = 3
MIN_FRESH = 100                 # mínimo de ejemplos nuevos para no reutilizar

# tarea -> subdominio emparejado (None = control)
PAIRED = {
    "sciq": "arxiv", "arc_easy": "arxiv",
    "pubmedqa": "pubmed", "medmcqa": "pubmed",
    "gsm8k": "math", "aqua_rat": "math",
    "humaneval": "python", "mbpp": "python",
    "hellaswag": None, "lambada": None,
}
TASKS = list(PAIRED)

# Tareas con formato pregunta-respuesta (el prompt termina en "Answer:").
# Las demás son continuación natural de texto o de código y no llevan few-shot.
FEWSHOT = {"sciq", "arc_easy", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat"}


# ---------------------------------------------------------------------------
# Formateadores: fila del dataset -> (prompt, answer)
# ---------------------------------------------------------------------------
def fmt_sciq(r):
    support = (r.get("support") or "").strip()
    prompt = f"{support}\nQuestion: {r['question']}\nAnswer:" if support else \
        f"Question: {r['question']}\nAnswer:"
    return prompt, f" {r['correct_answer']}"


def fmt_arc(r):
    labels = list(r["choices"]["label"])
    return (f"Question: {r['question']}\nAnswer:",
            f" {r['choices']['text'][labels.index(r['answerKey'])]}")


def fmt_pubmedqa(r):
    ctx = " ".join(r["context"]["contexts"])
    return (f"Abstract: {ctx}\nQuestion: {r['question']}\nAnswer:",
            f" {r['final_decision']}")


def fmt_medmcqa(r):
    opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
    return f"Question: {r['question']}\nAnswer:", f" {opts[int(r['cop'])]}"


def fmt_gsm8k(r):
    sol = re.sub(r"<<.*?>>", "", r["answer"]).strip()  # quita anotaciones de calculadora
    return f"Question: {r['question']}\nAnswer:", f" {sol}"


def fmt_aqua(r):
    opts = " ".join(r["options"])
    return (f"Question: {r['question']}\nOptions: {opts}\nAnswer:",
            f" {r['rationale'].strip()}")


def fmt_humaneval(r):
    return r["prompt"], r["canonical_solution"]


def fmt_mbpp(r):
    code = r["code"].replace("\r\n", "\n").strip() + "\n"  # MBPP mezcla finales de línea
    return f'"""\n{r["text"]}\n{r["test_list"][0]}\n"""\n', code


def _hellaswag_clean(text):  # mismo preprocesamiento que lm-evaluation-harness
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def fmt_hellaswag(r):
    ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
    return (_hellaswag_clean(f"{r['activity_label']}: {ctx}"),
            " " + _hellaswag_clean(r["endings"][int(r["label"])]))


def fmt_lambada(r):
    context, last = r["text"].rsplit(" ", 1)
    return context, f" {last}"


# nombre -> (dataset, config, split del primer experimento, formateador, split nuevo)
# "split nuevo": otro split del mismo dataset, nunca usado en el primer
# experimento. Si es None, se usa el mismo split excluyendo los ejemplos ya usados.
SOURCES = {
    "sciq": ("allenai/sciq", None, "test", fmt_sciq, "validation"),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", fmt_arc, None),
    "pubmedqa": ("qiaojin/PubMedQA", "pqa_labeled", "train", fmt_pubmedqa, None),
    "medmcqa": ("openlifescienceai/medmcqa", None, "validation", fmt_medmcqa, None),
    "gsm8k": ("openai/gsm8k", "main", "test", fmt_gsm8k, None),
    "aqua_rat": ("deepmind/aqua_rat", "raw", "test", fmt_aqua, "validation"),
    "humaneval": ("openai/openai_humaneval", None, "test", fmt_humaneval, None),
    "mbpp": ("google-research-datasets/mbpp", "full", "test", fmt_mbpp, "train"),
    "hellaswag": ("Rowan/hellaswag", None, "validation", fmt_hellaswag, None),
    "lambada": ("EleutherAI/lambada_openai", None, "test", fmt_lambada, None),
}


def _load_hf(name, config, split):
    """Carga un split. Si el dataset usa un script de carga (no soportado en
    versiones nuevas de `datasets`), usa la conversión a parquet de Hugging Face."""
    from datasets import load_dataset
    try:
        return load_dataset(name, config, split=split)
    except Exception as e:  # noqa: BLE001
        print(f"  {name}: carga directa falló ({type(e).__name__}); pruebo la versión parquet")
        return load_dataset(name, config or "default", split=split,
                            revision="refs/convert/parquet")


def _used_in_v1(name):
    """Índices (dentro del split original) usados en el primer experimento."""
    path = V1_DIR / f"{name}.jsonl"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {int(json.loads(line)["id"].rsplit("-", 1)[1]) for line in f}


def build_task(name, n_max=500, seed=1):
    """Devuelve (ejemplos, info). info registra de dónde salieron los ejemplos."""
    hf_name, config, split, fmt, fresh_split = SOURCES[name]
    exclude, fresh, ds = _used_in_v1(name), True, None
    if fresh_split:
        try:
            ds, split, exclude = _load_hf(hf_name, config, fresh_split), fresh_split, set()
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: no pude cargar el split '{fresh_split}' ({type(e).__name__})")
    if ds is None:
        ds = _load_hf(hf_name, config, split)
    order = list(range(len(ds)))
    random.Random(seed).shuffle(order)
    idx = [i for i in order if i not in exclude]
    if len(idx) < MIN_FRESH:        # no alcanzan los ejemplos nuevos: se reutilizan
        idx, fresh = order, False

    n_shots = N_SHOTS if name in FEWSHOT else 0
    shots, out = [], []
    for i in idx:
        try:
            prompt, answer = fmt(ds[i])
        except (KeyError, ValueError, IndexError, TypeError):
            continue  # fila mal formada (p. ej. sin etiqueta)
        if not (prompt.strip() and answer.strip()):
            continue
        if len(shots) < n_shots:    # los primeros válidos son los ejemplos few-shot
            shots.append(f"{prompt}{answer}\n\n")
            continue
        out.append({"id": f"{name}-{split}-{i}", "prompt": "".join(shots) + prompt,
                    "answer": answer})
        if len(out) >= n_max:
            break
    half = len(out) // 2
    for j, e in enumerate(out):
        e["half"] = "A" if j < half else "B"
    info = {"split": split, "ejemplos nuevos": fresh, "few-shot": n_shots, "n": len(out)}
    return out, info


def save_task(name, examples, info=None, task_dir=TASK_DIR):
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    with open(task_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    if info is not None:
        path = task_dir / "_info.json"
        all_info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        all_info[name] = info
        path.write_text(json.dumps(all_info, indent=2, ensure_ascii=False), encoding="utf-8")


def load_task(name, half=None, task_dir=TASK_DIR):
    with open(Path(task_dir) / f"{name}.jsonl", encoding="utf-8") as f:
        ex = [json.loads(line) for line in f]
    return [e for e in ex if half is None or e["half"] == half]


def load_info(task_dir=TASK_DIR):
    path = Path(task_dir) / "_info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
