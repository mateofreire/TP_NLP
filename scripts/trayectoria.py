"""Flechas sobre una trayectoria común (ver EXPERIMENTOS.md). Corre en GPU.

Uso:
    python scripts/trayectoria.py --entrenar                 # corrida de referencia, guarda pesos
    python scripts/trayectoria.py --flechas 25 [--esperar]   # flechas en el paso 25

--entrenar: las 6 tareas de entrenamiento mezcladas en partes iguales (6582 secuencias,
semilla 0), tasa 1e-5, lote 64, calentamiento 200k tokens. Guarda los pesos en
data/trayectoria/paso_<k>/ para k en PASOS.
--flechas k: con los pesos del paso k, dirección de Adam de cada tarea de entrenamiento
(como scripts/h3t_flechas_adam.py), su flecha cruda m (mismos lotes, sin dividir) y flecha de evaluación de cada tarea (como
scripts/h3t_flechas.py). Salida: results/h3t_trayectoria/flechas_<k>.npz.
--esperar: espera a que existan los pesos (para correr en la otra GPU mientras entrena).
--flechas 0: lo mismo con el modelo original.
--semilla s: orden de datos, torch y lotes de Adam (el CountSketch queda con semilla 0).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

TRAIN = ["sciq", "pubmedqa", "medmcqa", "gsm8k", "aqua_rat", "hellaswag"]
MODEL, REVISION = "EleutherAI/pythia-160m", "step143000"
PASOS = [25, 50, 75, 102]
N_SEQS, LR, ACCUM, MICRO, WARMUP = 6582, 1e-5, 8, 8, 200_000
K, SEED, N_BATCH, BATCH, EPS = 16384, 0, 20, 64, 1e-8   # SEED: solo el CountSketch
SEMILLA = 0   # datos, torch y lotes de Adam (--semilla; la réplica usa 1)
MAX_EX = None
DATA, CKPT, OUT = Path("data/h3t"), Path("data/trayectoria"), Path("results/h3t_trayectoria")


def mixed_seqs(sizes, n, seed):
    """n secuencias en partes iguales de cada tarea (recorriendo el pool si no alcanza), barajadas."""
    rng = np.random.default_rng(seed)
    per = [n // len(TRAIN) + (i < n % len(TRAIN)) for i in range(len(TRAIN))]
    seqs = []
    for t, k in zip(TRAIN, per):
        idx = np.concatenate([rng.permutation(sizes[t]) for _ in range(-(-k // sizes[t]))])[:k]
        seqs += [(t, int(j)) for j in idx]
    return [seqs[i] for i in rng.permutation(len(seqs))]


def entrenar(device):
    import torch
    from transformers import GPTNeoXForCausalLM

    from src.entrenamiento import SEQ_LEN, train
    pools = {t: np.load(DATA / f"{t}_train.npy") for t in TRAIN}
    seqs = mixed_seqs({t: len(p) for t, p in pools.items()}, N_SEQS, SEMILLA)
    torch.manual_seed(SEMILLA)
    model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device)

    def save(step):
        if step in PASOS:
            model.save_pretrained(CKPT / f"paso_{step}", safe_serialization=True)
            (CKPT / f"paso_{step}" / "listo").touch()
            print(f"  pesos del paso {step} guardados", flush=True)
            model.train()

    tps = MICRO * ACCUM * SEQ_LEN
    losses, _, _ = train(model, seqs, pools, device, LR, warmup_steps=max(1, round(WARMUP / tps)),
                         micro_batch=MICRO, accum=ACCUM, on_step=save)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "perdida_entrenamiento.npy", losses)


def flechas(step, device, wait):
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.sketch import CountSketch, answer_loss
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import TASKS, load_task
    path = CKPT / f"paso_{step}"
    while step and wait and not (path / "listo").exists():
        time.sleep(30)
    src = dict(pretrained_model_name_or_path=MODEL, revision=REVISION) if step == 0 else dict(pretrained_model_name_or_path=path)
    model = GPTNeoXForCausalLM.from_pretrained(**src, dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    params = list(model.parameters())
    sketch = CountSketch(model, k=K, seed=SEED, device=device)

    def sk(vecs):
        for p, v in zip(params, vecs):
            p.grad = v
        return sketch()["body"].numpy()

    arrows = {}
    for t in TRAIN:      # dirección de Adam, igual que h3t_flechas_adam.py
        t0 = time.time()
        data = np.load(DATA / f"{t}_train.npy")
        rng = np.random.default_rng(SEMILLA)
        order = np.concatenate([rng.permutation(len(data)) for _ in range(-(-N_BATCH * BATCH // len(data)))])[:N_BATCH * BATCH]
        m = [torch.zeros_like(p) for p in params]
        v = [torch.zeros_like(p) for p in params]
        for b in range(N_BATCH):
            model.zero_grad(set_to_none=True)
            idx = order[b * BATCH:(b + 1) * BATCH]
            for lo in range(0, BATCH, MICRO):
                ids = torch.tensor(data[idx[lo:lo + MICRO]].astype(np.int64), device=device)
                (model(input_ids=ids, labels=ids).loss * len(ids) / BATCH).backward()
            with torch.no_grad():
                for p, mm, vv in zip(params, m, v):
                    mm.add_(p.grad / N_BATCH)
                    vv.add_(p.grad.square() / N_BATCH)
        with torch.no_grad():
            arrows[f"adam:{t}"] = sk([mm / (vv.sqrt() + EPS) for mm, vv in zip(m, v)])
            arrows[f"m:{t}"] = sk(m)   # flecha cruda: mismos lotes, sin dividir por sqrt(v)
        del m, v
        print(f"paso {step} adam {t} [{time.time() - t0:.0f}s]", flush=True)
    for b in TASKS:      # flecha de evaluación, igual que h3t_flechas.py
        t0 = time.time()
        acc = np.zeros(K, dtype=np.float64)
        ex = load_task(b, half="A", task_dir=TASK_DIR_V3)[:MAX_EX]
        for e in ex:
            model.zero_grad(set_to_none=True)
            answer_loss(model, tok, e["prompt"], e["answer"], device)[0].backward()
            acc += sketch()["body"].numpy()
        arrows[f"evaluar:{b}"] = (acc / len(ex)).astype(np.float32)
        print(f"paso {step} evaluar {b}: {len(ex)} ejemplos [{time.time() - t0:.0f}s]", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"flechas_{step}.npz", **arrows)


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrenar", action="store_true")
    ap.add_argument("--flechas", type=int, nargs="*", default=[])
    ap.add_argument("--esperar", action="store_true")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--n-seqs", type=int, default=N_SEQS, help="solo para pruebas")
    ap.add_argument("--n-batch", type=int, default=N_BATCH, help="solo para pruebas")
    ap.add_argument("--model", default=MODEL, help="solo para pruebas")
    ap.add_argument("--pasos", type=int, nargs="*", default=PASOS, help="solo para pruebas")
    ap.add_argument("--max-ex", type=int, default=None, help="solo para pruebas")
    ap.add_argument("--out", default=str(OUT), help="solo para pruebas")
    ap.add_argument("--ckpt", default=str(CKPT), help="solo para pruebas")
    a = ap.parse_args()
    N_SEQS, N_BATCH, MODEL, PASOS, MAX_EX, SEMILLA = a.n_seqs, a.n_batch, a.model, a.pasos, a.max_ex, a.semilla
    OUT, CKPT = Path(a.out), Path(a.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.entrenar:
        entrenar(device)
    for k in a.flechas:
        flechas(k, device, a.esperar)
