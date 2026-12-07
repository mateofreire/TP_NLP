"""Predicción de la H3 entre tareas con la dirección de Adam (ver EXPERIMENTOS.md,
"Predicción adaptada a Adam"). Corre en GPU, antes de mirar resultados.

Uso:
    python scripts/h3t_flechas_adam.py --model EleutherAI/pythia-160m --eval results/h3t --out results/h3t_adam/160m
    python scripts/h3t_flechas_adam.py --model EleutherAI/pythia-410m --eval results/h3t_410m --out results/h3t_adam/410m

Para cada tarea de entrenamiento A: 20 lotes de 64 secuencias de data/h3t/<A>_train.npy,
gradiente promedio de cada lote en todos los parámetros (fp32). m = promedio de los
gradientes de lote, v = promedio de sus cuadrados. Dirección de Adam d = m / (sqrt(v) + eps).
Se comprimen d y m con el CountSketch de siempre y se multiplican por las flechas de
evaluación ya guardadas en <eval>/flechas.npz.
Salida: prediccion_adam.csv, prediccion_adam_coseno.csv, prediccion_m.csv, flechas_adam.npz.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
K, SEED, N_BATCH, BATCH, EPS = 16384, 0, 20, 64, 1e-8

if __name__ == "__main__":
    import torch
    from transformers import GPTNeoXForCausalLM

    from src.sketch import CountSketch
    from src.tasks import TASKS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--eval", default="results/h3t")
    ap.add_argument("--out", default="results/h3t_adam/160m")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--data-dir", default="data/h3t")
    ap.add_argument("--n-batch", type=int, default=N_BATCH, help="solo para pruebas")
    ap.add_argument("--eps-extra", default="", help="ε adicionales separados por coma: guarda adam_eps<ε>:<A>")
    ap.add_argument("--semilla", type=int, default=0, help="elige los 20 lotes (el CountSketch sigue con SEED = 0)")
    a = ap.parse_args()
    N_BATCH = a.n_batch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPTNeoXForCausalLM.from_pretrained(a.model, revision="step143000", dtype=torch.float32).to(device).eval()
    params = [p for p in model.parameters()]
    sketch = CountSketch(model, k=K, seed=SEED, device=device)
    ev = np.load(Path(a.eval) / "flechas.npz")
    E = {b: ev[f"evaluar:{b}"] for b in TASKS}

    def sk(vecs):
        for p, v in zip(params, vecs):
            p.grad = v
        return sketch()["body"].numpy()

    arrows = {}
    for t in TRAIN:
        t0 = time.time()
        data = np.load(Path(a.data_dir) / f"{t}_train.npy")
        rng = np.random.default_rng(a.semilla)   # si no alcanza (GSM8K: 1254), se vuelve a recorrer, como al entrenar
        order = np.concatenate([rng.permutation(len(data)) for _ in range(-(-N_BATCH * BATCH // len(data)))])[:N_BATCH * BATCH]
        m = [torch.zeros_like(p) for p in params]
        v = [torch.zeros_like(p) for p in params]
        for b in range(N_BATCH):
            model.zero_grad(set_to_none=True)
            idx = order[b * BATCH:(b + 1) * BATCH]
            for lo in range(0, BATCH, a.micro):
                ids = torch.tensor(data[idx[lo:lo + a.micro]].astype(np.int64), device=device)
                (model(input_ids=ids, labels=ids).loss * len(ids) / BATCH).backward()
            with torch.no_grad():
                for p, mm, vv in zip(params, m, v):
                    mm.add_(p.grad / N_BATCH)
                    vv.add_(p.grad.square() / N_BATCH)
        with torch.no_grad():
            d = [mm / (vv.sqrt() + EPS) for mm, vv in zip(m, v)]
            arrows[f"adam:{t}"] = sk(d)
            arrows[f"m:{t}"] = sk(m)
            for e in [float(x) for x in a.eps_extra.split(",") if x]:
                arrows[f"adam_eps{e:g}:{t}"] = sk([mm / (vv.sqrt() + e) for mm, vv in zip(m, v)])
            if a.eps_extra:   # escala de sqrt(v) para interpretar ε (sobre una muestra de coordenadas)
                sv = torch.cat([vv.sqrt().flatten()[::97] for vv in v]).float().cpu().numpy()
                arrows[f"cuantiles_sqrtv:{t}"] = np.quantile(sv, [0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        del m, v, d
        model.zero_grad(set_to_none=True)
        print(f"{t}: {N_BATCH} lotes [{time.time() - t0:.0f}s]", flush=True)

    P = pd.DataFrame({b: {t: float(arrows[f"adam:{t}"] @ E[b]) for t in TRAIN} for b in TASKS})
    C = pd.DataFrame({b: {t: float(arrows[f"adam:{t}"] @ E[b] / np.linalg.norm(arrows[f"adam:{t}"]) / np.linalg.norm(E[b]))
                          for t in TRAIN} for b in TASKS})
    M = pd.DataFrame({b: {t: float(arrows[f"m:{t}"] @ E[b]) for t in TRAIN} for b in TASKS})
    P.to_csv(out / "prediccion_adam.csv")
    C.to_csv(out / "prediccion_adam_coseno.csv")
    M.to_csv(out / "prediccion_m.csv")
    np.savez(out / "flechas_adam.npz", **arrows)
    print(P.round(4).to_string())
