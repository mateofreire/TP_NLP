"""Aciertos por ejemplo (issue #4, punto de evaluación). Usa los conjuntos de task_sets_v3/.

  * Opción múltiple (SciQ, ARC-Easy, PubMedQA, MedMCQA, AQuA, HellaSwag): se puntúa cada
    opción por la suma del log-prob de sus tokens después del prompt; acierta si la
    correcta tiene el mayor puntaje. También la versión normalizada por largo en
    caracteres (como acc_norm de lm-evaluation-harness).
  * LAMBADA: acierta si el modelo, con decodificación greedy, predice exactamente todos
    los tokens de la última palabra (como lm-evaluation-harness).
  * GSM8K (opcional, es lento): genera hasta 256 tokens greedy y compara el número final.
  * HumanEval y MBPP: sin aciertos todavía (habría que ejecutar código); queda la pérdida.
"""
import re

import numpy as np
import torch

MAX_LEN = 2048
MC = ["sciq", "arc_easy", "pubmedqa", "medmcqa", "aqua_rat", "hellaswag"]


@torch.no_grad()
def option_scores(model, tok, prompt, opts, device):
    """Suma de log-probs de cada opción dado el prompt (una sola pasada, opciones en lote)."""
    p_all = tok(prompt)["input_ids"]
    o_ids = [tok(o)["input_ids"][:MAX_LEN - 1] for o in opts]
    keep = MAX_LEN - max(len(a) for a in o_ids)
    p = p_all[-keep:] if len(p_all) > keep else p_all
    seqs = [p + a for a in o_ids]
    L = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), L), dtype=torch.long, device=device)
    mask = torch.zeros((len(seqs), L), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
    logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), -1)
    out = []
    for i, a in enumerate(o_ids):
        pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=device)
        out.append(logp[i, pos, torch.tensor(a, device=device)].sum().item())
    return np.array(out)


@torch.no_grad()
def lambada_hit(model, tok, prompt, answer, device):
    p, a = tok(prompt)["input_ids"], tok(answer)["input_ids"]
    ids = torch.tensor([(p + a)[-MAX_LEN:]], device=device)
    pred = model(input_ids=ids).logits[0, -len(a) - 1:-1].argmax(-1).tolist()
    return int(pred == a)


def _last_number(text):
    m = re.search(r"####\s*([-\d,\.]+)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


@torch.no_grad()
def gsm8k_hit(model, tok, prompt, final, device, max_new=256):
    ids = torch.tensor([tok(prompt)["input_ids"][-(MAX_LEN - max_new):]], device=device)
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                         pad_token_id=tok.eos_token_id or 0)
    gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    gen = re.split(r"\n\n|\nQuestion:", gen)[0]
    pred = _last_number(gen)
    try:
        return int(pred is not None and final is not None and abs(float(pred) - float(final)) < 1e-6)
    except ValueError:
        return 0


def evaluate_hits(model, tok, device, task_sets, gsm8k=False):
    """{"acc:tarea": aciertos 0/1 por ejemplo, "accn:tarea": normalizado, "pc:tarea": p(correcta)}."""
    model.eval()
    out = {}
    for name, examples in task_sets.items():
        if name in MC:
            acc, accn, pc = [], [], []
            for e in examples:
                s = option_scores(model, tok, e["prompt"], e["options"], device)
                n = s / np.array([max(1, len(o)) for o in e["options"]])
                acc.append(int(s.argmax() == e["correct"]))
                accn.append(int(n.argmax() == e["correct"]))
                pc.append(float(np.exp(s[e["correct"]] - np.logaddexp.reduce(s))))
            out[f"acc:{name}"], out[f"accn:{name}"], out[f"pc:{name}"] = np.array(acc), np.array(accn), np.array(pc)
        elif name == "lambada":
            out["acc:lambada"] = np.array([lambada_hit(model, tok, e["prompt"], e["answer"], device) for e in examples])
        elif name == "gsm8k" and gsm8k:
            out["acc:gsm8k"] = np.array([gsm8k_hit(model, tok, e["prompt"], e["final"], device) for e in examples])
    return out
