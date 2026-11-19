"""Entrenamiento con acumulación de gradiente y curva de pérdida en texto reservado.

Reemplaza a train_amp (src/h3_segundo.py) para lo que viene después del issue #4.
Diferencias con train_amp:
  * batch efectivo = micro_batch × accum (acumulación de gradiente);
  * el calentamiento se cuenta en pasos del optimizador;
  * cada `eval_every` pasos del optimizador mide la pérdida en texto reservado
    (y una vez antes de entrenar, que es el modelo original).
Todo lo demás igual: AdamW (betas 0,9/0,95), recorte de gradiente 1,0, fp16 en CUDA.
"""
import time

import numpy as np
import torch

SEQ_LEN = 512


@torch.no_grad()
def heldout_loss(model, chunks, device, batch_size=16):
    """Pérdida media por token sobre secuencias reservadas (array [n, SEQ_LEN])."""
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    use_amp = device.startswith("cuda")
    for i in range(0, len(chunks), batch_size):
        ids = torch.tensor(np.asarray(chunks[i:i + batch_size]).astype(np.int64), device=device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                 ids[:, 1:].reshape(-1), reduction="sum")
        tot += loss.item()
        n += ids[:, 1:].numel()
    if was_training:
        model.train()
    return tot / n


def train(model, seqs, pools, device, lr, warmup_steps, micro_batch=8, accum=1,
          weight_decay=0.01, clip=1.0, heldout=None, eval_every=25, log_every=50):
    """Entrena sobre `seqs` (lista de (dominio, índice) en `pools`).

    heldout: {nombre: array de secuencias} para la curva. Devuelve
    (pérdida de entrenamiento por paso del optimizador, curva, tokens/s), donde curva es
    una lista de {"paso", "tokens", nombre: pérdida}.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    per_step = micro_batch * accum
    n_steps = len(seqs) // per_step
    tokens_per_step = per_step * SEQ_LEN

    def measure(step):
        row = {"paso": step, "tokens": step * tokens_per_step}
        for k, c in (heldout or {}).items():
            row[k] = heldout_loss(model, c, device)
        return row

    curve = [measure(0)] if heldout else []
    model.train()
    losses, t0 = [], time.time()
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup_steps))
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for a in range(accum):
            lo = (step * accum + a) * micro_batch
            batch = seqs[lo:lo + micro_batch]
            ids = torch.tensor(np.stack([pools[d][j] for d, j in batch]).astype(np.int64), device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids, labels=ids).loss / accum
            scaler.scale(loss).backward()
            acc += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        losses.append(acc)
        if heldout and ((step + 1) % eval_every == 0 or step + 1 == n_steps):
            curve.append(measure(step + 1))
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            speed = (step + 1) * tokens_per_step / (time.time() - t0)
            last = {k: round(v, 3) for k, v in curve[-1].items() if k not in ("paso", "tokens")} if curve else ""
            print(f"    paso {step + 1}/{n_steps} | loss {np.mean(losses[-log_every:]):.3f} "
                  f"| reservado {last} | {speed:,.0f} tokens/s", flush=True)
    model.eval()
    speed = n_steps * tokens_per_step / max(time.time() - t0, 1e-9)
    return np.array(losses), curve, speed
