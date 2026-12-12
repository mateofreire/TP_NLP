"""Hipótesis 3: entrena y evalúa cada condición.

Uso:
    python scripts/train_h3.py --pilot          # 30 pasos: mide la velocidad y estima el tiempo
    python scripts/train_h3.py --seeds 0        # etapa 1: una semilla, las 5 condiciones
    python scripts/train_h3.py                  # etapa 2: todas las semillas (saltea lo ya hecho)

Condiciones: "base" (los 4 subdominios en partes iguales) y una por subdominio
(la base con una fracción alpha reemplazada por ese subdominio). Además evalúa una
vez el modelo sin entrenar ("pretrained").

Cada corrida parte del mismo checkpoint, entrena, evalúa y guarda las pérdidas por
ejemplo en results/h3/runs/<condición>_s<semilla>.npz. No guarda los pesos.
Si una corrida ya existe se saltea: se puede cortar y retomar.

Al terminar cada semilla imprime SOLO el chequeo de la intervención (pérdida de cada
dominio en su propio texto reservado). Los efectos sobre las tareas se miran recién
en el notebook, con todas las semillas.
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

from src.domains import DOMAINS  # noqa: E402
from src.h3_train import SEQ_LEN, build_sequences, chunks_needed, evaluate, train  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

DATA, OUT = Path("data/h3"), Path("results/h3")
FIXED = ("model", "revision", "tokens", "alpha", "lr", "warmup", "batch_size",
         "weight_decay", "clip", "seq_len", "max_len")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(meta, device):
    model = GPTNeoXForCausalLM.from_pretrained(meta["model"], revision=meta["revision"],
                                               dtype=torch.float32).to(device)
    return model.eval()


def free(model, device):
    del model
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def intervention_check(seed):
    """Pérdida en el texto reservado de cada dominio: base contra su propia condición."""
    runs = {c: np.load(OUT / "runs" / f"{c}_s{seed}.npz") for c in ["base"] + DOMAINS
            if (OUT / "runs" / f"{c}_s{seed}.npz").exists()}
    if len(runs) < 1 + len(DOMAINS):
        return
    print(f"\n  Chequeo de la intervención (semilla {seed}): pérdida en texto reservado del dominio")
    print(f"  {'dominio':<10}{'base':>9}{'con más D':>12}{'mejora':>10}{'error est.':>12}")
    for d in DOMAINS:
        diff = runs["base"][f"dom:{d}"] - runs[d][f"dom:{d}"]
        print(f"  {d:<10}{runs['base'][f'dom:{d}'].mean():>9.4f}{runs[d][f'dom:{d}'].mean():>12.4f}"
              f"{diff.mean():>10.4f}{diff.std(ddof=1) / np.sqrt(len(diff)):>12.4f}")
    print("  (la mejora tiene que ser positiva y varias veces mayor que su error estándar)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=["base"] + DOMAINS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--pilot", action="store_true", help="30 pasos para medir la velocidad")
    args = ap.parse_args()

    meta = json.loads(Path("data/sketches/meta.json").read_text(encoding="utf-8"))
    device = pick_device()
    max_len = meta.get("tasks", {}).get("max_len", 2048)
    config = {"model": meta["model"], "revision": meta["revision"], "tokens": args.tokens,
              "alpha": args.alpha, "lr": args.lr, "warmup": args.warmup,
              "batch_size": args.batch_size, "weight_decay": args.weight_decay,
              "clip": args.clip, "seq_len": SEQ_LEN, "max_len": max_len}

    tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
    pools = {d: np.load(DATA / f"{d}_train.npy") for d in DOMAINS}
    dom_eval = {d: np.load(DATA / f"{d}_eval.npy") for d in DOMAINS}
    task_sets = {t: load_task(t, half="B") for t in TASKS}
    sizes = {d: len(p) for d, p in pools.items()}
    n_seq = args.tokens // SEQ_LEN
    need = chunks_needed(n_seq, args.alpha)
    short = [d for d in DOMAINS if sizes[d] < need]
    if short:
        sys.exit(f"Faltan secuencias de entrenamiento en {short} (hacen falta {need}). "
                 f"Correr prepare_h3_data.py con el mismo --tokens y --alpha.")
    print(f"device: {device} | {n_seq} secuencias de {SEQ_LEN} tokens por corrida | "
          f"alpha = {args.alpha} | lr = {args.lr}")

    if args.pilot:
        model = load_model(meta, device)
        seqs = build_sequences(sizes, "base", args.alpha, n_seq, 0, DOMAINS)
        _, speed = train(model, seqs, pools, device, args.lr, args.warmup, args.batch_size,
                         args.weight_decay, args.clip, max_steps=30, log_every=10)
        t0 = time.time()
        evaluate(model, tok, device, {t: ex[:10] for t, ex in task_sets.items()},
                 {d: c[:10] for d, c in dom_eval.items()}, max_len)
        n_eval = sum(len(e) for e in task_sets.values()) + sum(len(c) for c in dom_eval.values())
        t_eval = (time.time() - t0) / 140 * n_eval
        t_train = args.tokens / speed
        n_runs = len(args.conditions) * len(args.seeds)
        print(f"\nPILOTO: {speed:,.0f} tokens/s")
        print(f"  por corrida: ~{t_train / 60:.0f} min de entrenamiento + ~{t_eval / 60:.0f} min de evaluación")
        print(f"  plan completo ({n_runs} corridas): ~{n_runs * (t_train + t_eval) / 3600:.1f} horas")
        sys.exit(0)

    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    cfg_path = OUT / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), config[k]) for k in FIXED if old.get(k) != config[k]}
        if diff:
            sys.exit(f"La configuración no coincide con la de las corridas ya hechas: {diff}\n"
                     f"Las variables fijas no pueden cambiar entre corridas. Para empezar de "
                     f"nuevo con otra configuración, mover results/h3/ a otra carpeta.")
    cfg_path.write_text(json.dumps({**config, "device": device}, indent=2), encoding="utf-8")

    path = OUT / "runs" / "pretrained_s0.npz"
    if not path.exists():
        print("pretrained (sin entrenar): evaluando...")
        model = load_model(meta, device)
        np.savez(path, **evaluate(model, tok, device, task_sets, dom_eval, max_len))
        free(model, device)

    for seed in args.seeds:                      # por semilla: primero se completa la semilla 0
        for cond in args.conditions:
            path = OUT / "runs" / f"{cond}_s{seed}.npz"
            if path.exists():
                print(f"{cond} semilla {seed}: ya hecha, salteo")
                continue
            print(f"{cond} semilla {seed}: entrenando...")
            t0 = time.time()
            torch.manual_seed(seed)
            model = load_model(meta, device)
            seqs = build_sequences(sizes, cond, args.alpha, n_seq, seed, DOMAINS)
            curve, speed = train(model, seqs, pools, device, args.lr, args.warmup,
                                 args.batch_size, args.weight_decay, args.clip)
            res = evaluate(model, tok, device, task_sets, dom_eval, max_len)
            np.savez(path, **res, train_loss=curve,
                     share=np.array([np.mean([d == x for d, _ in seqs]) for x in DOMAINS]))
            free(model, device)
            print(f"  listo en {(time.time() - t0) / 60:.1f} min -> {path}")
        intervention_check(seed)
