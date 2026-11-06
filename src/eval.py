"""Evaluación por log-probabilidad (sin generar texto).

Para cada ejemplo calculamos log P(candidato | prompt) para la respuesta
correcta y los 3 distractores, y de ahí sacamos tres métricas:
  - logp_correct: log-prob de la respuesta correcta (continua, sin techo)
  - p_correct:    probabilidad de la correcta normalizada entre las 4 opciones
                  (continua, 0-1, azar = 1/n_opciones)  <- métrica principal
  - acc:          1 si la correcta tiene la mayor log-prob (azar = 1/n_opciones)
"""
import math

import torch


@torch.no_grad()
def candidate_logprobs(model, tok, prompt, candidates, device):
    """Suma de log-probs de los tokens de cada candidato, dado el prompt."""
    prompt_ids = tok(prompt)["input_ids"]
    start = len(prompt_ids)
    scores = []
    for cand in candidates:
        cand_ids = tok(cand)["input_ids"]
        ids = torch.tensor([prompt_ids + cand_ids], device=device)
        logp = torch.log_softmax(model(ids).logits[0].float(), dim=-1)
        # el token en la posición t lo predice la salida de la posición t-1
        scores.append(sum(logp[start + i - 1, t].item() for i, t in enumerate(cand_ids)))
    return scores


def evaluate_task(model, tok, examples, device):
    model.eval()
    lp, pc, acc, chance = [], [], [], []
    for e in examples:
        s = candidate_logprobs(model, tok, e["prompt"], [e["answer"]] + e["distractors"], device)
        m = max(s)
        z = sum(math.exp(x - m) for x in s)          # softmax entre candidatos
        lp.append(s[0])
        pc.append(math.exp(s[0] - m) / z)
        acc.append(float(s[0] == m))
        chance.append(1 / len(s))
    n = len(examples)
    return {"n": n, "chance": sum(chance) / n, "logp_correct": sum(lp) / n,
            "p_correct": sum(pc) / n, "acc": sum(acc) / n}