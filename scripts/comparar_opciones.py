"""¿Mostrar las opciones en el prompt empeora al modelo? (exploratorio, 2026-11-19)

Mismas preguntas (mitad B de ARC-Easy y MedMCQA), mismas opciones y misma forma de
puntuar (suma de log-probs del texto de cada opción). Lo único que cambia es el prompt:
  * sin_opciones: prompt de tareas/v2/ (versión 2), que no muestra las opciones;
  * con_opciones: prompt de tareas/v3/, con "Options: A) … B) …".

Uso:
    python scripts/comparar_opciones.py [--pesos carpeta_de_un_modelo_entrenado ...]
Salida: results/comparar_opciones/resumen.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

OUT = Path("results/comparar_opciones")
TASKS = ["arc_easy", "medmcqa"]


def mcnemar(a, b):
    from scipy.stats import binomtest
    n01, n10 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    return {"solo con opciones acierta": n01, "solo sin opciones acierta": n10,
            "p": 1.0 if n01 + n10 == 0 else float(binomtest(n01, n01 + n10, 0.5).pvalue)}


def sets():
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import load_task
    out = {}
    for t in TASKS:
        v2, v3 = load_task(t, half="B"), load_task(t, half="B", task_dir=TASK_DIR_V3)
        assert [e["id"] for e in v2] == [e["id"] for e in v3]
        out[t] = {"sin_opciones": [{**b, "prompt": a["prompt"]} for a, b in zip(v2, v3)],
                  "con_opciones": v3}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", nargs="*", default=[])
    args = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.aciertos import evaluate_hits
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
    models = {"original": ("EleutherAI/pythia-160m", {"revision": "step143000"})}
    models.update({Path(p).name: (p, {}) for p in args.pesos})
    S = sets()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"nota": "exploratorio, decidido el 2026-11-19 después de ver la condición del issue #4"}
    for mname, (path, kw) in models.items():
        model = GPTNeoXForCausalLM.from_pretrained(path, dtype=torch.float32, **kw).to(device).eval()
        res[mname] = {}
        for t in TASKS:
            h = {f: evaluate_hits(model, tok, device, {t: S[t][f]})[f"acc:{t}"] for f in S[t]}
            res[mname][t] = {"aciertos sin opciones": float(h["sin_opciones"].mean()),
                             "aciertos con opciones": float(h["con_opciones"].mean()),
                             "n": int(len(h["sin_opciones"])), **mcnemar(h["con_opciones"], h["sin_opciones"])}
            print(mname, t, res[mname][t], flush=True)
        del model
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
