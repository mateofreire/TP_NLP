"""Las 10 tareas de evaluación (survey, Tabla 2).

Cada ejemplo se guarda como {"id", "prompt", "answer", "half"}:
  - prompt: lo que ve el modelo
  - answer: la respuesta correcta; la pérdida se calcula SOLO sobre sus tokens
  - half:   "A" (se usa para calcular el gradiente de la tarea, H2)
            "B" (se reserva para medir el efecto del entrenamiento, H3)

Los conjuntos ya formateados se guardan en task_sets/<tarea>.jsonl y SE COMMITEAN:
son una variable fija del experimento (mismos ejemplos, mismo formato, misma
partición para todos).
"""
import json
import random
import re
from pathlib import Path

TASK_DIR = Path("task_sets")

# tarea -> subdominio emparejado (None = control)
PAIRED = {
    "sciq": "arxiv", "arc_easy": "arxiv",
    "pubmedqa": "pubmed", "medmcqa": "pubmed",
    "gsm8k": "math", "aqua_rat": "math",
    "humaneval": "python", "mbpp": "python",
    "hellaswag": None, "lambada": None,
}
TASKS = list(PAIRED)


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
    # PENDIENTE (survey): respuesta = justificación completa (rationale), que
    # termina con la opción correcta. Alternativa: solo la letra.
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


# nombre -> (dataset, config, split, formateador)
SOURCES = {
    "sciq": ("allenai/sciq", None, "test", fmt_sciq),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", fmt_arc),
    "pubmedqa": ("qiaojin/PubMedQA", "pqa_labeled", "train", fmt_pubmedqa),
    "medmcqa": ("openlifescienceai/medmcqa", None, "validation", fmt_medmcqa),
    "gsm8k": ("openai/gsm8k", "main", "test", fmt_gsm8k),
    "aqua_rat": ("deepmind/aqua_rat", "raw", "test", fmt_aqua),
    "humaneval": ("openai/openai_humaneval", None, "test", fmt_humaneval),
    "mbpp": ("google-research-datasets/mbpp", "full", "test", fmt_mbpp),
    "hellaswag": ("Rowan/hellaswag", None, "validation", fmt_hellaswag),
    "lambada": ("EleutherAI/lambada_openai", None, "test", fmt_lambada),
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


def build_task(name, n_max=500, seed=0):
    """Toma hasta n_max ejemplos al azar (semilla fija) y los parte en dos mitades."""
    hf_name, config, split, fmt = SOURCES[name]
    ds = _load_hf(hf_name, config, split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        try:
            prompt, answer = fmt(ds[i])
        except (KeyError, ValueError, IndexError, TypeError):
            continue  # fila mal formada (p. ej. sin etiqueta)
        if prompt.strip() and answer.strip():
            out.append({"id": f"{name}-{i}", "prompt": prompt, "answer": answer})
        if len(out) >= n_max:
            break
    half = len(out) // 2
    for j, e in enumerate(out):
        e["half"] = "A" if j < half else "B"
    return out


def save_task(name, examples, task_dir=TASK_DIR):
    Path(task_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(task_dir) / f"{name}.jsonl", "w") as f:
        for e in examples:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def load_task(name, half=None, task_dir=TASK_DIR):
    with open(Path(task_dir) / f"{name}.jsonl") as f:
        ex = [json.loads(line) for line in f]
    return [e for e in ex if half is None or e["half"] == half]
