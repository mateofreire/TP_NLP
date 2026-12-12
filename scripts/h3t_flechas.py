"""H3 de transferencia entre tareas: flechas y predicción, ANTES de entrenar (ver EXPERIMENTOS.md).

Uso (GPU):
    python scripts/h3t_flechas.py [--model EleutherAI/pythia-410m --out results/h3t_410m]

Con el modelo original (Pythia-160M step143000) y el mismo CountSketch de H1/H2
(k = 16384, semilla 0, parámetros "body"):
  * flecha de entrenamiento de cada tarea A: gradiente de la pérdida de lenguaje (todos
    los tokens, como al entrenar) en las 500 secuencias de data/h3t/<A>_grad.npy;
  * flecha de evaluación de cada tarea B: gradiente de la pérdida solo sobre la respuesta,
    en la mitad A de tareas/v3/ (la mitad B es la que se evalúa).
Predicción: P[A, B] = <flecha de entrenamiento de A, flecha de evaluación de B>. Por la
expansión de primer orden, dar un paso en la dirección que baja la pérdida de A cambia
la pérdida de B en proporción a ese producto (positivo = ayuda).
Salida en results/h3t/: prediccion.csv, prediccion_coseno.csv, confiabilidad.json,
flechas.npz (promedios).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.h1 import noise_model, predicted_cos  # noqa: E402

DATA, OUT = Path("data/h3t"), Path("results/h3t")
TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
K, SEED = 16384, 0


def reliability(X):
    nm = noise_model(X)
    return float(predicted_cos(nm, len(X))) if nm["mu2"] > 0 else float("nan")


if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.sketch import CountSketch, answer_loss
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import TASKS, load_task
    device = "cuda" if torch.cuda.is_available() else "cpu"
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    model = GPTNeoXForCausalLM.from_pretrained(args.model, revision="step143000",
                                               dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.model, revision="step143000")
    sketch = CountSketch(model, k=K, seed=SEED, device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    def grad_of(loss):
        model.zero_grad(set_to_none=True)
        loss.backward()
        return sketch()["body"].numpy()

    rows = {}
    for a in TRAIN:
        t0 = time.time()
        seqs = np.load(DATA / f"{a}_grad.npy").astype(np.int64)
        X = []
        for s in seqs:
            ids = torch.tensor(s[None], device=device)
            X.append(grad_of(model(input_ids=ids, labels=ids).loss))
        rows[f"entrenar:{a}"] = np.stack(X)
        print(f"entrenar {a}: {len(X)} secuencias [{time.time() - t0:.0f}s]", flush=True)
    for b in TASKS:
        t0 = time.time()
        ex = load_task(b, half="A", task_dir=TASK_DIR_V3)
        X = [grad_of(answer_loss(model, tok, e["prompt"], e["answer"], device)[0]) for e in ex]
        rows[f"evaluar:{b}"] = np.stack(X)
        print(f"evaluar {b}: {len(X)} ejemplos [{time.time() - t0:.0f}s]", flush=True)

    means = {k: v.mean(0) for k, v in rows.items()}
    rel = {k: reliability(v) for k, v in rows.items()}
    P = pd.DataFrame({b: {a: float(means[f"entrenar:{a}"] @ means[f"evaluar:{b}"]) for a in TRAIN} for b in TASKS})
    C = pd.DataFrame({b: {a: float(means[f"entrenar:{a}"] @ means[f"evaluar:{b}"] /
                                   np.linalg.norm(means[f"entrenar:{a}"]) / np.linalg.norm(means[f"evaluar:{b}"]))
                          for a in TRAIN} for b in TASKS})
    P.to_csv(OUT / "prediccion.csv")
    C.to_csv(OUT / "prediccion_coseno.csv")
    np.savez(OUT / "flechas.npz", **means)
    (OUT / "confiabilidad.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(P.round(4).to_string())
    print("confiabilidad:", {k: round(v, 2) for k, v in rel.items()})
