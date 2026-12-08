"""Condición del issue #4: un modelo entrenado que le gane al original en aciertos.

Uso:
    python scripts/gate.py --original                     # aciertos y pérdidas del original
    python scripts/gate.py --task sciq --lr 1e-5 --accum 8 --warmup-tokens 200000 --epochs 1
    python scripts/gate.py --analizar

Entrena con el split de entrenamiento de la tarea (data/gate/, ver prepare_gate.py) y
evalúa todas las tareas en la mitad B de task_sets_v3: pérdida (como H3) y aciertos.
Guarda los pesos. Salida en results/gate/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

DATA, OUT = Path("data/gate"), Path("results/gate")
MODEL, REVISION, MAX_LEN = "EleutherAI/pythia-160m", "step143000", 2048
MICRO = 8


def mcnemar_p(a, b):
    """p exacto de dos colas para aciertos pareados (a = entrenado, b = original)."""
    from scipy.stats import binomtest
    n01, n10 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def evaluate_all(model, tok, device, gsm8k, eval_dir=""):
    from src.aciertos import evaluate_hits
    from src.h3_train import evaluate
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import TASKS, load_task
    if eval_dir:     # otro conjunto de evaluación: todas las preguntas de cada .jsonl, sin texto de dominios
        sets = {p.stem: load_task(p.stem, task_dir=eval_dir) for p in sorted(Path(eval_dir).glob("*.jsonl"))}
        return {**evaluate(model, tok, device, sets, {}, MAX_LEN), **evaluate_hits(model, tok, device, sets)}
    sets = {t: load_task(t, half="B", task_dir=TASK_DIR_V3) for t in TASKS}
    dom = {d: np.load(f"data/h3_50m/{d}_eval.npy").astype(np.int64) for d in ["arxiv", "pubmed", "math", "python"]}
    return {**evaluate(model, tok, device, sets, dom, MAX_LEN), **evaluate_hits(model, tok, device, sets, gsm8k=gsm8k)}


def run(a):
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.entrenamiento import SEQ_LEN, train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda: GPTNeoXForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    if a.original:
        t0 = time.time()
        np.savez(OUT / "runs" / "original.npz", **evaluate_all(load(), tok, device, a.gsm8k, a.eval_dir))
        print(f"original listo en {(time.time() - t0) / 60:.1f} min", flush=True)
        return
    pool = np.load(DATA / f"{a.task}_train.npy")
    held = {a.task: np.load(DATA / f"{a.task}_eval.npy"),
            "mezcla": np.concatenate([np.load(f"data/h3_50m/{d}_eval.npy")[:25] for d in ["arxiv", "pubmed", "math", "python"]])}
    rng = np.random.default_rng(a.seed)
    seqs = [(a.task, int(j)) for _ in range(a.epochs) for j in rng.permutation(len(pool))]
    if a.n_seqs:     # presupuesto fijo de secuencias: se recorre el pool las veces que haga falta
        seqs = []
        while len(seqs) < a.n_seqs:
            seqs += [(a.task, int(j)) for j in rng.permutation(len(pool))]
        seqs = seqs[:a.n_seqs]
    pools = {a.task: pool}
    if a.mix_text:   # se agregan secuencias de texto general (no reemplazan a las de la tarea)
        text = np.load(a.text_file or DATA / "texto_train.npy")
        k = round(len(seqs) * a.mix_text / (1 - a.mix_text))
        extra = []
        while len(extra) < k:
            extra += [("texto", int(j)) for j in rng.permutation(len(text))]
        seqs = seqs + extra[:k]
        seqs = [seqs[i] for i in rng.permutation(len(seqs))]
        pools["texto"] = text
    tps = MICRO * a.accum * SEQ_LEN
    name = a.name or (f"{a.task}_s{a.seed}" if a.n_seqs else f"{a.task}_lr{a.lr:.0e}_b{MICRO * a.accum}_e{a.epochs}_s{a.seed}")
    if (OUT / "runs" / f"{name}.npz").exists():
        print(f"{name}: ya hecha", flush=True)
        return
    torch.manual_seed(a.seed)
    model = load()
    if a.lora:       # LoRA en todas las capas lineales; se fusiona antes de evaluar
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0,
                                                 target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]))
    t0 = time.time()
    losses, curve, speed = train(model, seqs, pools, device, a.lr,
                                 warmup_steps=max(1, round(a.warmup_tokens / tps)), micro_batch=MICRO,
                                 accum=a.accum, heldout=held, eval_every=max(1, round(131_072 / tps)),
                                 answer_only=a.answer_only, sgd=a.sgd,
                                 adam_eps=a.adam_eps, coseno=a.coseno)
    if a.lora:
        model = model.merge_and_unload().eval()
    res = evaluate_all(model, tok, device, a.gsm8k, a.eval_dir)
    np.savez(OUT / "runs" / f"{name}.npz", **res, train_loss=losses)
    (OUT / "runs" / f"{name}.json").write_text(json.dumps({**vars(a), "curva": curve, "tokens/s": speed}, indent=1))
    if a.save_weights:
        model.save_pretrained(Path(a.save_weights) / name, safe_serialization=True)
    print(f"{name} listo en {(time.time() - t0) / 60:.1f} min", flush=True)


def analyze():
    import pandas as pd
    orig = dict(np.load(OUT / "runs" / "original.npz"))
    rows = []
    for p in sorted((OUT / "runs").glob("*.json")):
        info = json.loads(p.read_text())
        r = dict(np.load(p.with_suffix(".npz")))
        for k in sorted(k for k in r if k.startswith("acc:")):
            t = k[4:]
            pv, n01, n10 = mcnemar_p(r[k], orig[k])
            rows.append({"corrida": p.stem, "tarea": t, "entrenada en": info["task"],
                         "aciertos original": orig[k].mean(), "aciertos entrenado": r[k].mean(),
                         "diferencia": r[k].mean() - orig[k].mean(), "gana en": n01, "pierde en": n10,
                         "p": pv, "pérdida original": float(orig[f"task:{t}"].mean()),
                         "pérdida entrenado": float(r[f"task:{t}"].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabla.csv", index=False)
    print(df.round(3).to_string(index=False))
    own = df[df["tarea"] == df["entrenada en"]]
    res = {"criterio": "en la tarea con la que se entrenó, más aciertos que el original con p < 0,05 (McNemar exacto)",
           "resultado": own.to_dict("records"),
           "cumple": bool(((own["diferencia"] > 0) & (own["p"] < 0.05)).any())}
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print("CONDICIÓN:", res["cumple"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="sciq")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--warmup-tokens", type=int, default=200_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gsm8k", action="store_true", help="también aciertos de GSM8K (lento)")
    ap.add_argument("--save-weights", default="")
    ap.add_argument("--n-seqs", type=int, default=0, help="presupuesto fijo de secuencias (en vez de pasadas)")
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--name", default="", help="nombre de la corrida (por defecto, se arma con los parámetros)")
    ap.add_argument("--mix-text", type=float, default=0.0,
                    help="fracción final de texto general (texto_train.npy de --data-dir) que se agrega a la tarea")
    ap.add_argument("--text-file", default="", help="texto general para --mix-text (por defecto, texto_train.npy de --data-dir)")
    ap.add_argument("--answer-only", action="store_true", help="pérdida solo en los tokens de la respuesta")
    ap.add_argument("--model", default=MODEL, help="p. ej. EleutherAI/pythia-410m (misma revisión step143000)")
    ap.add_argument("--micro", type=int, default=MICRO, help="micro-lote; lote efectivo = micro × accum")
    ap.add_argument("--lora", type=int, default=0, help="rango de LoRA (0 = ajustar todos los parámetros)")
    ap.add_argument("--sgd", action="store_true", help="SGD sin momento ni recorte en vez de AdamW")
    ap.add_argument("--adam-eps", type=float, default=1e-8, help="ε de AdamW")
    ap.add_argument("--coseno", action="store_true", help="tasa que baja a cero con coseno tras el calentamiento")
    ap.add_argument("--eval-dir", default="", help="evaluar con todas las preguntas de los .jsonl de esta carpeta")
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args()
    DATA, OUT, MODEL, MICRO = Path(a.data_dir), Path(a.out), a.model, a.micro
    analyze() if a.analizar else run(a)
