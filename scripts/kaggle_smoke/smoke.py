# Prueba de humo: velocidad y memoria de continued pretraining de Pythia-160M en la GPU de Kaggle.
import json, time, torch, gc
from transformers import AutoTokenizer, GPTNeoXForCausalLM
from datasets import load_dataset

out = {"gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count()}
print(out, flush=True)
M, REV, SEQ, EFF_BATCH = "EleutherAI/pythia-160m", "step143000", 2048, 32
tok = AutoTokenizer.from_pretrained(M, revision=REV)

ds = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
ids = []
for d in ds:
    ids += tok(d["content"])["input_ids"] + [tok.eos_token_id]
    if len(ids) > SEQ * 200: break
blocks = torch.tensor(ids[: (len(ids) // SEQ) * SEQ]).view(-1, SEQ)
print("bloques", blocks.shape, flush=True)

def run(micro, steps=20, warm=4):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = GPTNeoXForCausalLM.from_pretrained(M, revision=REV, attn_implementation="sdpa", torch_dtype=torch.float32).cuda()
    out["param_dtype"] = str(next(model.parameters()).dtype)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    accum = EFF_BATCH // micro
    losses, t0 = [], None
    for s in range(steps):
        if s == warm: torch.cuda.synchronize(); t0 = time.time()
        for a in range(accum):
            i = (s * EFF_BATCH + a * micro) % (len(blocks) - micro)
            x = blocks[i:i + micro].cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(x, labels=x).loss / accum
            scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item() * accum)
    torch.cuda.synchronize()
    dt = time.time() - t0
    tps = (steps - warm) * EFF_BATCH * SEQ / dt
    model.eval(); torch.cuda.synchronize(); te = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, 64, 16): model(blocks[i:i + 16, :512].cuda())
    torch.cuda.synchronize()
    eval_s_per_ex = (time.time() - te) / 64
    return {"micro_batch": micro, "tokens_per_s": round(tps), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "min_por_20M_tokens": round(20e6 / tps / 60, 1), "eval_s_por_ejemplo_512": round(eval_s_per_ex, 4),
            "loss_primeros_pasos": [round(l, 3) for l in losses[:3]], "loss_ultimos_pasos": [round(l, 3) for l in losses[-3:]]}

out["runs"] = []
for micro in [16, 8, 4, 2]:
    try:
        r = run(micro); out["runs"].append(r); print(r, flush=True); break
    except torch.cuda.OutOfMemoryError:
        gc.collect(); torch.cuda.empty_cache()
        print("OOM con micro_batch", micro, flush=True); out["runs"].append({"micro_batch": micro, "oom": True})
json.dump(out, open("/kaggle/working/smoke.json", "w"), indent=1)
print(json.dumps(out, indent=1))
