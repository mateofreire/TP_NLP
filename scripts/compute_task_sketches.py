"""Gradiente comprimido de cada ejemplo de cada tarea (pérdida solo sobre la respuesta).

Uso:
    python scripts/compute_task_sketches.py
    python scripts/compute_task_sketches.py --only gsm8k humaneval

Requisitos: haber corrido scripts/fetch_tasks.py y scripts/compute_sketches.py.
Usa EXACTAMENTE el mismo modelo, checkpoint, k y semilla que los subdominios
(los lee de data/sketches/meta.json): si no, los vectores no serían comparables.

Por cada tarea:
  * mitad A: sketch del gradiente de cada ejemplo + su pérdida  (para H2)
  * mitad B: solo la pérdida del modelo base                      (línea de base para H3)

Salida: data/sketches/tasks/<tarea>.npz con
    body, embed (N_A, k)   sketches de la mitad A
    loss_A (N_A,), loss_B (N_B,)   pérdida por token de la respuesta
    ans_tokens_A, ids_A, ids_B

Tiempo estimado en Mac con MPS: ~20-40 min para las 10 tareas (los prompts
few-shot son más largos que los del primer experimento).
Para recalcular una tarea, borrar su .npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src.sketch import CountSketch, answer_loss  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

META = Path("data/sketches/meta.json")
OUT = Path("data/sketches/tasks")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sketch_task(model, tok, sketch, examples, device, max_len):
    rows = {"body": [], "embed": [], "loss": [], "ans_tokens": [], "ids": []}
    for e in examples:
        model.zero_grad(set_to_none=True)
        loss, n_ans = answer_loss(model, tok, e["prompt"], e["answer"], device, max_len)
        loss.backward()
        s = sketch()
        rows["body"].append(s["body"].numpy())
        rows["embed"].append(s["embed"].numpy())
        rows["loss"].append(loss.item())
        rows["ans_tokens"].append(n_ans)
        rows["ids"].append(e["id"])
    model.zero_grad(set_to_none=True)
    return rows


@torch.no_grad()
def losses_only(model, tok, examples, device, max_len):
    return [answer_loss(model, tok, e["prompt"], e["answer"], device, max_len)[0].item()
            for e in examples]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=TASKS, choices=TASKS)
    # 2048 = contexto máximo de Pythia. Hace falta para que entren los ejemplos
    # few-shot (PubMedQA: 4 resúmenes). Si falta memoria: --max-len 1536
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    meta = json.loads(META.read_text(encoding="utf-8"))
    device = pick_device()
    print(f"device: {device} | modelo {meta['model']}@{meta['revision']} | k={meta['k']} seed={meta['seed']}")
    tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
    model = GPTNeoXForCausalLM.from_pretrained(meta["model"], revision=meta["revision"],
                                               dtype=torch.float32).to(device)
    model.eval()
    sketch = CountSketch(model, k=meta["k"], seed=meta["seed"], device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.only:
        path = OUT / f"{name}.npz"
        if path.exists():
            print(f"{name}: ya calculado, salteo")
            continue
        t0 = time.time()
        A, B = load_task(name, half="A"), load_task(name, half="B")
        rows = sketch_task(model, tok, sketch, A, device, args.max_len)
        loss_B = losses_only(model, tok, B, device, args.max_len)
        np.savez(path, body=np.stack(rows["body"]), embed=np.stack(rows["embed"]),
                 loss_A=np.array(rows["loss"]), loss_B=np.array(loss_B),
                 ans_tokens_A=np.array(rows["ans_tokens"]),
                 ids_A=np.array(rows["ids"]), ids_B=np.array([e["id"] for e in B]))
        print(f"{name}: A={len(A)} B={len(B)} | loss A={np.mean(rows['loss']):.3f} "
              f"B={np.mean(loss_B):.3f} | tokens de respuesta (media) "
              f"{np.mean(rows['ans_tokens']):.0f} [{time.time() - t0:.0f}s]")

    meta["tasks"] = {"max_len": args.max_len}
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
