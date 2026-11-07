"""Calcula el gradiente comprimido (CountSketch) de cada documento de cada subdominio.

Uso:
    python scripts/compute_sketches.py                    # Pythia-160M, 2000 docs por dominio
    python scripts/compute_sketches.py --n-docs 300       # prueba rápida
    python scripts/compute_sketches.py --verify           # además verifica el sketch contra el gradiente exacto

Salida: data/sketches/<dominio>.npz con
    body   (N, k)  float32   sketch de los bloques transformer
    embed  (N, k)  float32   sketch de embedding + unembedding
    loss   (N,)              pérdida por token de cada documento
    n_tokens (N,)            tokens usados (truncado a --max-tokens)
    ids    (N,)              id de cada documento
y data/sketches/meta.json con la configuración (variables fijas del experimento).

Tiempo estimado en una Mac con MPS: ~0.1-0.2 s por documento -> ~15-25 min en total.
Si un dominio ya está calculado se saltea; se puede cortar y retomar.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src.domains import DOMAINS, load_domain  # noqa: E402
from src.sketch import CountSketch, doc_loss, exact_mean_gradient  # noqa: E402

OUT = Path("data/sketches")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def verify(model, tok, sketch, docs, device, max_tokens, n=50):
    """Compara el coseno entre dos mitades calculado (a) con gradientes exactos y
    (b) con sketches. Si difieren en más de ~0.03, subir k."""
    texts = [d["text"] for d in docs[: 2 * n]]
    ga = exact_mean_gradient(model, tok, texts[:n], device, max_tokens)
    gb = exact_mean_gradient(model, tok, texts[n:], device, max_tokens)
    exact = torch.nn.functional.cosine_similarity(ga, gb, dim=0).item()
    sk = []
    for t in texts:
        model.zero_grad(set_to_none=True)
        doc_loss(model, tok, t, device, max_tokens)[0].backward()
        sk.append(sketch()["body"])
    sa, sb = torch.stack(sk[:n]).mean(0), torch.stack(sk[n:]).mean(0)
    approx = torch.nn.functional.cosine_similarity(sa, sb, dim=0).item()
    model.zero_grad(set_to_none=True)
    return exact, approx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--revision", default="step143000")  # checkpoint final
    ap.add_argument("--domains", nargs="*", default=DOMAINS)
    ap.add_argument("--n-docs", type=int, default=2000)
    ap.add_argument("--min-tokens", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--k", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    print(f"device: {device}")
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # dtype=float32 explícito: las versiones nuevas de transformers cargan el modelo
    # en la precisión en que está guardado (float16 en Pythia), y en float16 los
    # gradientes pierden precisión.
    model = GPTNeoXForCausalLM.from_pretrained(args.model, revision=args.revision,
                                               dtype=torch.float32).to(device)
    model.eval()  # sin dropout; los gradientes se calculan igual
    sketch = CountSketch(model, k=args.k, seed=args.seed, device=device)

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {**vars(args), "device": device,
            "n_params": sum(p.numel() for p in model.parameters())}

    if args.verify:
        exact, approx = verify(model, tok, sketch, load_domain(args.domains[0]),
                               device, args.max_tokens)
        print(f"verificación ({args.domains[0]}, 50 vs 50 docs): "
              f"coseno exacto = {exact:.4f} | con sketch = {approx:.4f}")
        meta["verify"] = {"domain": args.domains[0], "exact": exact, "sketch": approx}

    for name in args.domains:
        path = OUT / f"{name}.npz"
        if path.exists():
            print(f"{name}: ya calculado, salteo")
            continue
        docs = load_domain(name)
        rows = {"body": [], "embed": [], "loss": [], "n_tokens": [], "ids": []}
        t0, skipped = time.time(), 0
        for d in docs:
            if len(rows["ids"]) >= args.n_docs:
                break
            n_tok = len(tok(d["text"], truncation=True, max_length=args.max_tokens)["input_ids"])
            if n_tok < args.min_tokens:
                skipped += 1
                continue
            model.zero_grad(set_to_none=True)
            loss, n_tok = doc_loss(model, tok, d["text"], device, args.max_tokens)
            loss.backward()
            s = sketch()
            rows["body"].append(s["body"].numpy())
            rows["embed"].append(s["embed"].numpy())
            rows["loss"].append(loss.item())
            rows["n_tokens"].append(n_tok)
            rows["ids"].append(d["id"])
            if len(rows["ids"]) % 200 == 0:
                print(f"  {name}: {len(rows['ids'])}/{args.n_docs} ({time.time() - t0:.0f}s)")
        n = len(rows["ids"])
        if n < args.n_docs:
            print(f"  AVISO {name}: solo {n} documentos válidos (pedidos {args.n_docs})")
        np.savez(path, body=np.stack(rows["body"]), embed=np.stack(rows["embed"]),
                 loss=np.array(rows["loss"]), n_tokens=np.array(rows["n_tokens"]),
                 ids=np.array(rows["ids"]))
        print(f"{name}: {n} docs (descartados por cortos: {skipped}) -> {path} "
              f"[{time.time() - t0:.0f}s]")
        meta[f"n_{name}"] = n

    meta_path = OUT / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta_path.write_text(json.dumps({**old, **meta}, indent=2))
