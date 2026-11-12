"""Hipótesis 3, segundo experimento (ver EXPERIMENTOS.md).

Reutiliza src/h3_train.py sin modificarlo. Agrega:
  * build_sequences_v2: igual que build_sequences para la base y los 4 subdominios;
    para un subdominio extra (arxiv_visto), que no forma parte de la base, reemplaza las
    MISMAS posiciones con secuencias de ese subdominio sorteadas por separado.
  * train_amp: igual que h3_train.train, con cálculo en float16 (torch.autocast y
    GradScaler) en CUDA. Los pesos y el optimizador siguen en float32.
"""
import time

import numpy as np
import torch

from src.h3_train import SEQ_LEN, build_sequences

BASE = ["arxiv", "pubmed", "math", "python"]
EXTRA = ["arxiv_visto"]
CONDITIONS = ["base"] + BASE + EXTRA


def build_sequences_v2(pool_sizes, cond, alpha, n_seq, seed, domains=BASE):
    if cond == "base" or cond in domains:
        return build_sequences(pool_sizes, cond, alpha, n_seq, seed, domains)
    # Mismo sorteo que build_sequences (mismas llamadas al generador, en el mismo orden)
    rng = np.random.default_rng(seed)
    per = n_seq // len(domains)
    perm = {d: rng.permutation(pool_sizes[d]) for d in domains}
    seqs = [(d, int(perm[d][i])) for d in domains for i in range(per)]
    order = rng.permutation(len(seqs))
    seqs = [seqs[i] for i in order]
    n_rep = int(round(alpha * len(seqs)))
    positions = rng.permutation(len(seqs))[:n_rep]
    fresh = np.random.default_rng([seed, 1]).permutation(pool_sizes[cond])[:n_rep]
    if len(fresh) < n_rep:
        raise ValueError(f"{cond}: hacen falta {n_rep} secuencias y hay {pool_sizes[cond]}")
    for p, j in zip(positions, fresh):
        seqs[int(p)] = (cond, int(j))
    return seqs


def needed(n_seq, alpha, cond, n_domains=4):
    """Secuencias de entrenamiento que hacen falta para un subdominio."""
    n_rep = int(round(alpha * (n_seq // n_domains) * n_domains))
    return n_rep if cond in EXTRA else n_seq // n_domains + n_rep


def train_amp(model, seqs, pools, device, lr=2e-5, warmup=50, batch_size=8,
              weight_decay=0.01, clip=1.0, max_steps=None, log_every=250):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n_steps = len(seqs) // batch_size
    if max_steps:
        n_steps = min(n_steps, max_steps)
    curve, t0 = [], time.time()
    for step in range(n_steps):
        batch = seqs[step * batch_size:(step + 1) * batch_size]
        ids = torch.tensor(np.stack([pools[d][j] for d, j in batch]).astype(np.int64),
                           device=device)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        curve.append(loss.item())
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            speed = (step + 1) * batch_size * SEQ_LEN / (time.time() - t0)
            print(f"    paso {step + 1}/{n_steps} | loss {np.mean(curve[-log_every:]):.3f} "
                  f"| {speed:,.0f} tokens/s", flush=True)
    model.eval()
    speed = n_steps * batch_size * SEQ_LEN / max(time.time() - t0, 1e-9)
    return np.array(curve), speed
