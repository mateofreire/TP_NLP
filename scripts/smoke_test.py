import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

device = "mps" if torch.backends.mps.is_available() else "cpu"
name = "EleutherAI/pythia-70m"

tok = AutoTokenizer.from_pretrained(name)
model = GPTNeoXForCausalLM.from_pretrained(name).to(device)

x = tok("def add(a, b):\n    return a + b", return_tensors="pt").to(device)
out = model(**x, labels=x["input_ids"])
out.loss.backward()

n_params = sum(p.numel() for p in model.parameters())
n_grads = sum(p.grad.numel() for p in model.parameters() if p.grad is not None)
print(f"device: {device} | loss: {out.loss.item():.3f}")
print(f"params: {n_params:,} | params con gradiente: {n_grads:,}")