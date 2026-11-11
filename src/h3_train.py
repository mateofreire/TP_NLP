"""Hipótesis 3: datos de entrenamiento, entrenamiento y evaluación.

Diseño (ver EXPERIMENTOS.md):
  * Mezcla base: los 4 subdominios en partes iguales.
  * Condición D: la MISMA secuencia de entrenamiento que la base, con una fracción
    alpha de las posiciones reemplazada por texto de D. Mismo presupuesto de tokens,
    mismo orden y mismas posiciones reemplazadas en todas las condiciones de una
    semilla: lo único que cambia entre condiciones son los textos reemplazados.
    Proporción de D en su condición: alpha + (1 - alpha) / 4.
  * Los textos de entrenamiento son distintos de los usados para estimar los
    gradientes, y se filtran contra las tareas por solapamiento de 13-gramas.
"""
import random
import time

import numpy as np
import torch

from src.sketch import answer_loss, lm_loss

SEQ_LEN = 512       # largo de cada secuencia de entrenamiento (igual que en H1/H2)
DOC_CAP = 2048      # máximo de tokens que aporta un documento (ventana al azar)
EVAL_CHUNKS = 200   # secuencias de cada dominio reservadas para evaluar
NGRAM = 13          # descontaminación: solapamiento de n-gramas con las tareas


# ---------------------------------------------------------------------------
# Preparación de los datos
# ---------------------------------------------------------------------------
def task_ngrams(tok, examples):
    """Conjunto de 13-gramas (como hashes) de todos los ejemplos de las tareas."""
    grams = set()
    for e in examples:
        ids = tok(e["prompt"] + e["answer"])["input_ids"]
        grams.update(hash(tuple(ids[i:i + NGRAM])) for i in range(len(ids) - NGRAM + 1))
    return grams


def is_contaminated(ids, grams):
    return any(hash(tuple(ids[i:i + NGRAM])) in grams for i in range(len(ids) - NGRAM + 1))


def pack_domain(tok, docs, grams, name, seed=0):
    """Tokeniza, descarta documentos contaminados, y empaqueta todo en secuencias
    de SEQ_LEN tokens (documentos concatenados y separados por el token de fin de
    texto, como en el preentrenamiento de Pythia).
    Devuelve (array [n_secuencias, SEQ_LEN], estadísticas)."""
    rng = random.Random(f"{seed}-{name}-pack")
    docs = list(docs)
    rng.shuffle(docs)
    stream, dropped = [], 0
    for d in docs:
        ids = tok(d["text"])["input_ids"]
        if len(ids) > DOC_CAP:
            start = rng.randrange(len(ids) - DOC_CAP + 1)
            ids = ids[start:start + DOC_CAP]
        if is_contaminated(ids, grams):
            dropped += 1
            continue
        stream.extend(ids)
        stream.append(tok.eos_token_id)
    n = len(stream) // SEQ_LEN
    chunks = np.array(stream[: n * SEQ_LEN], dtype=np.int32).reshape(n, SEQ_LEN)
    return chunks, {"documentos": len(docs), "descartados por contaminación": dropped,
                    "secuencias": n, "tokens": n * SEQ_LEN}


def split_pool(chunks):
    """Las últimas EVAL_CHUNKS secuencias se reservan para evaluar."""
    return chunks[:-EVAL_CHUNKS], chunks[-EVAL_CHUNKS:]


def chunks_needed(n_seq, alpha, n_domains=4):
    """Secuencias de entrenamiento que hacen falta por dominio."""
    return n_seq // n_domains + int(round(alpha * n_seq))


def build_sequences(pool_sizes, cond, alpha, n_seq, seed, domains):
    """Lista ordenada de (dominio, índice de secuencia) para una corrida.

    Todo el azar se sortea ANTES de mirar la condición, así que para una misma
    semilla todas las condiciones comparten el orden, las secuencias de la base
    y las posiciones reemplazadas."""
    rng = np.random.default_rng(seed)
    per = n_seq // len(domains)
    perm = {d: rng.permutation(pool_sizes[d]) for d in domains}
    seqs = [(d, int(perm[d][i])) for d in domains for i in range(per)]
    order = rng.permutation(len(seqs))
    seqs = [seqs[i] for i in order]
    n_rep = int(round(alpha * len(seqs)))
    positions = rng.permutation(len(seqs))[:n_rep]
    if cond != "base":
        fresh = perm[cond][per:per + n_rep]      # secuencias de D que la base no usa
        if len(fresh) < n_rep:
            raise ValueError(f"{cond}: hacen falta {per + n_rep} secuencias y hay {pool_sizes[cond]}")
        for p, j in zip(positions, fresh):
            seqs[int(p)] = (cond, int(j))
    return seqs


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def train(model, seqs, pools, device, lr=2e-5, warmup=50, batch_size=8,
          weight_decay=0.01, clip=1.0, max_steps=None, log_every=50):
    """Continuación del preentrenamiento. AdamW con calentamiento lineal y luego
    tasa constante. Devuelve la curva de pérdida y la velocidad (tokens/s)."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay)
    n_steps = len(seqs) // batch_size
    if max_steps:
        n_steps = min(n_steps, max_steps)
    curve, t0 = [], time.time()
    for step in range(n_steps):
        batch = seqs[step * batch_size:(step + 1) * batch_size]
        ids = torch.tensor(np.stack([pools[d][j] for d, j in batch]), dtype=torch.long,
                           device=device)
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / max(1, warmup))
        loss = model(input_ids=ids, labels=ids).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        curve.append(loss.item())
        if (step + 1) % log_every == 0 or step + 1 == n_steps:
            speed = (step + 1) * batch_size * ids.shape[1] / (time.time() - t0)
            print(f"    paso {step + 1}/{n_steps} | loss {np.mean(curve[-log_every:]):.3f} "
                  f"| {speed:,.0f} tokens/s", flush=True)
    model.eval()
    speed = n_steps * batch_size * SEQ_LEN / max(time.time() - t0, 1e-9)
    return np.array(curve), speed


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, tok, device, task_sets, dom_eval, max_len):
    """Pérdida por ejemplo en la mitad B de cada tarea (solo sobre la respuesta) y
    en las secuencias reservadas de cada dominio. Devuelve {"task:x": array, "dom:x": array}."""
    model.eval()
    out = {}
    for name, examples in task_sets.items():
        out[f"task:{name}"] = np.array([
            answer_loss(model, tok, e["prompt"], e["answer"], device, max_len)[0].item()
            for e in examples])
    for name, chunks in dom_eval.items():
        out[f"dom:{name}"] = np.array([lm_loss(model, c.tolist(), device).item() for c in chunks])
    return out
