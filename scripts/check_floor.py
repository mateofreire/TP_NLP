"""Chequeo de efecto piso/techo: ¿las tareas son medibles en Pythia?

Uso:  python scripts/check_floor.py                      (solo 160M)
      python scripts/check_floor.py 70m 160m 410m        (varios tamaños)
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src.eval import evaluate_task  # noqa: E402
from src.tasks import load_task  # noqa: E402

TASKS = ["t1_code", "t3_brackets", "t4_arith", "t5_factual", "t6_kv", "t6_code",
         "t7_agreement", "t2_tracking", "t2_fewshot"]
# desglose por subgrupo: tarea -> campo del ejemplo
BREAKDOWN = {"t2_tracking": "n_transfers", "t2_fewshot": "n_transfers",
             "t3_brackets": "depth", "t6_kv": "query_pos", "t6_code": "query_pos",
             "t7_agreement": "kind"}


def row(label, r, dt=None):
    t = f"   ({dt:.0f}s)" if dt is not None else ""
    print(f"{label:<28}{r['n']:>5}{r['chance']:>7.2f}{r['logp_correct']:>11.2f}"
          f"{r['p_correct']:>9.3f}{r['acc']:>7.3f}{t}")


if __name__ == "__main__":
    sizes = sys.argv[1:] or ["160m"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n")
    for size in sizes:
        name = f"EleutherAI/pythia-{size}"
        tok = AutoTokenizer.from_pretrained(name)
        model = GPTNeoXForCausalLM.from_pretrained(name).to(device)
        print(f"== pythia-{size} ==")
        print(f"{'tarea':<28}{'n':>5}{'azar':>7}{'logp_corr':>11}{'p_corr':>9}{'acc':>7}")
        for task in TASKS:
            ex = load_task(task)
            t0 = time.time()
            row(task, evaluate_task(model, tok, ex, device), time.time() - t0)
            if task in BREAKDOWN:
                field = BREAKDOWN[task]
                groups = defaultdict(list)
                for e in ex:
                    groups[e[field]].append(e)
                for k in sorted(groups):
                    row(f"   {field}={k}", evaluate_task(model, tok, groups[k], device))
        print()
        del model