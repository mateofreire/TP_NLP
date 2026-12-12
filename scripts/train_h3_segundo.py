"""Hipótesis 3, segundo experimento: entrena y evalúa cada condición (ver EXPERIMENTOS.md).

Uso:
    python scripts/train_h3_segundo.py --pilot                      # 30 pasos: velocidad
    python scripts/train_h3_segundo.py --pretrained                 # evalúa el modelo sin entrenar
    python scripts/train_h3_segundo.py --conditions base arxiv      # algunas condiciones, 3 semillas

Igual que scripts/train_h3.py salvo: 20M tokens por corrida, condición extra
arxiv_visto, cálculo en float16 en CUDA (train_amp) y carpetas propias
(data/h3_segundo/, results/h3_segundo/). La evaluación es la misma (float32).
Para usar las dos GPUs de Kaggle se corren dos procesos con distintas condiciones y
CUDA_VISIBLE_DEVICES distinto.

Cada corrida guarda las pérdidas por ejemplo en results/h3_segundo/runs/<cond>_s<semilla>.npz.
Si una corrida ya existe se saltea.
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

from src.h3_segundo import BASE, CONDITIONS, EXTRA, build_sequences_v2, needed, train_amp  # noqa: E402
from src.h3_train import SEQ_LEN, evaluate  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

DATA, OUT = Path("data/h3_segundo"), Path("results/h3_segundo")
MODEL, REVISION, MAX_LEN = "EleutherAI/pythia-160m", "step143000", 2048
FIXED = ("model", "revision", "tokens", "alpha", "lr", "warmup", "batch_size",
         "weight_decay", "clip", "seq_len", "max_len", "precision")


def load_model(device):
    model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device)
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pretrained", action="store_true")
    # Experimento de 50M (ver EXPERIMENTOS.md): otras carpetas y sin arxiv_visto
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--domains", nargs="*", default=BASE + EXTRA, choices=BASE + EXTRA)
    args = ap.parse_args()
    DATA, OUT = Path(args.data_dir), Path(args.out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    domains = args.domains
    config = {"model": MODEL, "revision": REVISION, "tokens": args.tokens, "alpha": args.alpha,
              "lr": args.lr, "warmup": args.warmup, "batch_size": args.batch_size,
              "weight_decay": args.weight_decay, "clip": args.clip, "seq_len": SEQ_LEN,
              "max_len": MAX_LEN, "precision": "fp32 weights, fp16 autocast (cuda)"}

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    pools = {d: np.load(DATA / f"{d}_train.npy") for d in domains}
    dom_eval = {d: np.load(DATA / f"{d}_eval.npy").astype(np.int64) for d in domains}
    task_sets = {t: load_task(t, half="B") for t in TASKS}
    sizes = {d: len(p) for d, p in pools.items()}
    n_seq = args.tokens // SEQ_LEN
    short = {d: needed(n_seq, args.alpha, d) for d in domains if sizes[d] < needed(n_seq, args.alpha, d)}
    if short:
        sys.exit(f"Faltan secuencias de entrenamiento: {short} (hay {sizes})")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else ''}) | "
          f"{n_seq} secuencias de {SEQ_LEN} tokens | alpha = {args.alpha} | lr = {args.lr}", flush=True)

    if args.pilot:
        model = load_model(device)
        seqs = build_sequences_v2(sizes, "base", args.alpha, n_seq, 0)
        _, speed = train_amp(model, seqs, pools, device, args.lr, args.warmup, args.batch_size,
                             args.weight_decay, args.clip, max_steps=60, log_every=20)
        t0 = time.time()
        evaluate(model, tok, device, {t: ex[:10] for t, ex in task_sets.items()},
                 {d: c[:10] for d, c in dom_eval.items()}, MAX_LEN)
        n_eval = sum(len(e) for e in task_sets.values()) + sum(len(c) for c in dom_eval.values())
        t_eval = (time.time() - t0) / 150 * n_eval
        print(f"PILOTO: {speed:,.0f} tokens/s | por corrida ~{args.tokens / speed / 60:.0f} min "
              f"de entrenamiento + ~{t_eval / 60:.0f} min de evaluación", flush=True)
        sys.exit(0)

    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    cfg_path = OUT / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), config[k]) for k in FIXED if old.get(k) != config[k]}
        if diff:
            sys.exit(f"La configuración no coincide con la de las corridas ya hechas: {diff}")
    else:
        cfg_path.write_text(json.dumps({**config, "device": device}, indent=2), encoding="utf-8")

    if args.pretrained:
        path = OUT / "runs" / "pretrained_s0.npz"
        if not path.exists():
            print("pretrained (sin entrenar): evaluando...", flush=True)
            model = load_model(device)
            np.savez(path, **evaluate(model, tok, device, task_sets, dom_eval, MAX_LEN))
            del model
            torch.cuda.empty_cache()

    for seed in args.seeds:
        for cond in args.conditions:
            path = OUT / "runs" / f"{cond}_s{seed}.npz"
            if path.exists():
                print(f"{cond} semilla {seed}: ya hecha, salteo", flush=True)
                continue
            print(f"{cond} semilla {seed}: entrenando...", flush=True)
            t0 = time.time()
            torch.manual_seed(seed)
            model = load_model(device)
            seqs = build_sequences_v2(sizes, cond, args.alpha, n_seq, seed)
            curve, speed = train_amp(model, seqs, pools, device, args.lr, args.warmup,
                                     args.batch_size, args.weight_decay, args.clip)
            res = evaluate(model, tok, device, task_sets, dom_eval, MAX_LEN)
            np.savez(path, **res, train_loss=curve,
                     share=np.array([np.mean([d == x for d, _ in seqs]) for x in domains]))
            del model
            torch.cuda.empty_cache()
            print(f"  listo en {(time.time() - t0) / 60:.1f} min -> {path}", flush=True)
