"""Chequeo de efecto piso: ¿Pythia-70M / 160M hacen las tareas mejor que el azar?"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src.eval import evaluate_task  # noqa: E402
from src.tasks import load_task  # noqa: E402

MODELS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m",
          "EleutherAI/pythia-410m"]
TASKS = ["t1_code", "t2_tracking", "t5_factual"]

if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}   (azar: p_correct = 0.25, acc = 0.25)\n")
    print(f"{'modelo':<24}{'tarea':<14}{'n':>5}{'logp_corr':>11}{'p_corr':>9}{'acc':>7}")
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(name)
        model = GPTNeoXForCausalLM.from_pretrained(name).to(device)
        for task in TASKS:
            t0 = time.time()
            r = evaluate_task(model, tok, load_task(task), device)
            print(f"{name.split('/')[-1]:<24}{task:<14}{r['n']:>5}"
                  f"{r['logp_correct']:>11.2f}{r['p_correct']:>9.3f}{r['acc']:>7.3f}"
                  f"   ({time.time() - t0:.0f}s)")
        del model