"""Barrido corto de la configuración de entrenamiento (issue #4, punto 3). Ver EXPERIMENTOS.md.

Uso:
    python scripts/barrido_entrenamiento.py --pilot                 # 20 pasos, prueba el código
    python scripts/barrido_entrenamiento.py --part 0 --parts 2      # la mitad de las configuraciones
    python scripts/barrido_entrenamiento.py --analizar              # tabla y elección

Entrena sobre la mezcla (los 4 subdominios en partes iguales, datos de data/h3_50m) con
cada combinación de tasa × batch efectivo × calentamiento, y mide la pérdida en texto
reservado cada ~131k tokens. Al final evalúa las tareas (mitad B) y el texto reservado
completo, igual que H3. Salida en results/barrido/.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

DATA, OUT = Path("data/h3_50m"), Path("results/barrido")
MODEL, REVISION, MAX_LEN = "EleutherAI/pythia-160m", "step143000", 2048
DOMAINS = ["arxiv", "pubmed", "math", "python"]
LRS = [1e-6, 3e-6, 1e-5, 2e-5]
ACCUMS = [1, 8]                       # batch efectivo 8 o 64 secuencias de 512
WARMUP_TOKENS = [200_000, 1_000_000]
MICRO = 8
EVAL_EVERY_TOKENS = 131_072
CURVE_SEQS = 50                        # por dominio, para la curva
TOL = 0.002                            # tolerancia para "no sube" (declarada)


def configs():
    return [{"lr": lr, "accum": a, "warmup_tokens": w} for lr, a, w in itertools.product(LRS, ACCUMS, WARMUP_TOKENS)]


def cid(c):
    return f"lr{c['lr']:.0e}_b{MICRO * c['accum']}_w{c['warmup_tokens'] // 1000}k"


def run(args):
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from src.entrenamiento import SEQ_LEN, train
    from src.h3_segundo import build_sequences_v2
    from src.h3_train import evaluate
    from src.tasks import TASKS, load_task

    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda: GPTNeoXForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device).eval()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    pools = {d: np.load(DATA / f"{d}_train.npy", mmap_mode="r") for d in DOMAINS}
    dom_eval = {d: np.load(DATA / f"{d}_eval.npy").astype(np.int64) for d in DOMAINS}
    curve_sets = {d: c[:CURVE_SEQS] for d, c in dom_eval.items()}
    task_sets = {t: load_task(t, half="B") for t in TASKS}
    sizes = {d: len(p) for d, p in pools.items()}
    n_seq = args.tokens // SEQ_LEN
    seqs = build_sequences_v2(sizes, "base", 0.5, n_seq, args.seed, DOMAINS)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    print(f"device {device} | {n_seq} secuencias | {len(configs())} configuraciones", flush=True)

    if args.pilot:
        model = load()
        c = {"lr": 2e-5, "accum": 8, "warmup_tokens": 200_000}
        _, curve, speed = train(model, seqs[:20 * MICRO * 8], pools, device, c["lr"], 5, MICRO, 8,
                                heldout=curve_sets, eval_every=5, log_every=5)
        t0 = time.time()
        evaluate(model, tok, device, {t: e[:10] for t, e in task_sets.items()}, {d: x[:10] for d, x in dom_eval.items()}, MAX_LEN)
        n_eval = sum(len(e) for e in task_sets.values()) + sum(len(x) for x in dom_eval.values())
        t_eval = (time.time() - t0) / 140 * n_eval
        print(f"PILOTO: {speed:,.0f} tokens/s (con curva) | por corrida ~{args.tokens / speed / 60:.0f} min "
              f"+ ~{t_eval / 60:.0f} min de evaluación final | curva: {curve}", flush=True)
        return

    if args.part == 0 and not (OUT / "runs" / "original.npz").exists():
        print("modelo original: evaluando...", flush=True)
        model = load()
        np.savez(OUT / "runs" / "original.npz", **evaluate(model, tok, device, task_sets, dom_eval, MAX_LEN))
        del model

    for c in configs()[args.part::args.parts]:
        name = cid(c)
        if (OUT / "runs" / f"{name}.npz").exists():
            print(f"{name}: ya hecha", flush=True)
            continue
        print(f"{name}: entrenando...", flush=True)
        t0 = time.time()
        torch.manual_seed(args.seed)
        model = load()
        tps = MICRO * c["accum"] * SEQ_LEN
        losses, curve, speed = train(model, seqs, pools, device, c["lr"],
                                     warmup_steps=max(1, round(c["warmup_tokens"] / tps)),
                                     micro_batch=MICRO, accum=c["accum"], heldout=curve_sets,
                                     eval_every=max(1, round(EVAL_EVERY_TOKENS / tps)))
        res = evaluate(model, tok, device, task_sets, dom_eval, MAX_LEN)
        np.savez(OUT / "runs" / f"{name}.npz", **res, train_loss=losses)
        (OUT / "runs" / f"{name}.json").write_text(json.dumps(
            {**c, "micro_batch": MICRO, "tokens": args.tokens, "seed": args.seed, "tokens/s": speed,
             "curva": curve}, indent=1), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
        print(f"  listo en {(time.time() - t0) / 60:.1f} min", flush=True)


def analyze():
    import pandas as pd

    from src.tasks import TASKS

    orig = dict(np.load(OUT / "runs" / "original.npz"))
    rows = []
    for c in configs():
        p = OUT / "runs" / f"{cid(c)}.json"
        if not p.exists():
            continue
        info = json.loads(p.read_text(encoding="utf-8"))
        r = dict(np.load(OUT / "runs" / f"{cid(c)}.npz"))
        mix = [np.mean([pt[d] for d in DOMAINS]) for pt in info["curva"]]
        dom = {d: float(np.mean(r[f"dom:{d}"] - orig[f"dom:{d}"])) for d in DOMAINS}
        task = {t: float(np.mean(r[f"task:{t}"] - orig[f"task:{t}"])) for t in TASKS}
        rows.append({"config": cid(c), "lr": c["lr"], "batch": MICRO * c["accum"],
                     "warmup (k tokens)": c["warmup_tokens"] // 1000,
                     "inicial": mix[0], "máximo": max(mix), "suba máxima": max(mix) - mix[0],
                     "final": mix[-1], "no sube": bool(max(mix) - mix[0] <= TOL),
                     "texto reservado vs original": float(np.mean(list(dom.values()))),
                     "tareas que mejoran": int(sum(v < 0 for v in task.values())),
                     "tareas vs original (media)": float(np.mean(list(task.values()))),
                     **{f"tarea {t}": v for t, v in task.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabla.csv", index=False)
    ok = df[df["no sube"]]
    elegida = (ok if len(ok) else df).sort_values("final").iloc[0]
    res = {"criterio": f"la pérdida en texto reservado (mezcla) no supera la inicial en más de {TOL} "
                       "en ningún punto; entre las que cumplen, la de menor pérdida final",
           "cumplen": ok["config"].tolist(), "elegida": elegida["config"],
           "elegida cumple": bool(elegida["no sube"]), "fila elegida": elegida.to_dict()}
    (OUT / "resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    cols = ["config", "suba máxima", "final", "no sube", "texto reservado vs original",
            "tareas que mejoran", "tareas vs original (media)"]
    print(df[cols].round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in res.items() if k != "fila elegida"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=5_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--analizar", action="store_true")
    a = ap.parse_args()
    analyze() if a.analizar else run(a)
