"""Calcula el gradiente comprimido (CountSketch) de cada documento de cada subdominio.

Uso:
    python scripts/compute_sketches.py --verify      # Pythia-160M, 2000 docs por dominio
    python scripts/compute_sketches.py --n-docs 300  # prueba rápida
    python scripts/compute_sketches.py --window start  # comportamiento del primer experimento

Documentos más largos que --max-tokens: se toma una ventana AL AZAR (semilla
fija), no el comienzo. Ver EXPERIMENTOS.md.

Salida: data/sketches/<dominio>.npz con
    body   (N, k)  float32   sketch de los bloques transformer
    embed  (N, k)  float32   sketch de embedding + unembedding
    loss   (N,)              pérdida por token de cada documento
    n_tokens (N,)            tokens usados
    ids    (N,)              id de cada documento
y data/sketches/meta.json con la configuración (variables fijas del experimento).

Tiempo estimado en una Mac con MPS: ~15-25 min en total.
Si un dominio ya está calculado se saltea. Para recalcular, borrar su .npz.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoTokenizer, GPTNeoXForCausalLM  # noqa: E402

from src.domains import DOMAINS, load_domain  # noqa: E402
from src.sketch import CountSketch, doc_ids, exact_mean_gradient, lm_loss  # noqa: E402

OUT = Path("data/sketches")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_domain(tok, docs, name, args):
    """Tokeniza y recorta. Devuelve [(id, tokens)] de los primeros n_docs documentos
    con al menos min_tokens. La ventana de cada documento depende solo de la
    semilla, el dominio y su posición: es reproducible."""
    out, skipped = [], 0
    for j, d in enumerate(docs):
        if len(out) >= args.n_docs:
            break
        rng = random.Random(f"{args.seed}-{name}-{j}") if args.window == "random" else None
        ids = doc_ids(tok, d["text"], args.max_tokens, rng)
        if len(ids) < args.min_tokens:
            skipped += 1
            continue
        out.append((d["id"], ids))
    return out, skipped


def verify(model, sketch, id_lists, device, n=50):
    """Compara el coseno entre dos mitades calculado (a) con gradientes exactos y
    (b) con sketches. Si difieren en más de ~0.03, subir k."""
    id_lists = id_lists[: 2 * n]
    ga = exact_mean_gradient(model, id_lists[:n], device)
    gb = exact_mean_gradient(model, id_lists[n:], device)
    exact = torch.nn.functional.cosine_similarity(ga, gb, dim=0).item()
    sk = []
    for ids in id_lists:
        model.zero_grad(set_to_none=True)
        lm_loss(model, ids, device).backward()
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
    ap.add_argument("--window", choices=["random", "start"], default="random")
    ap.add_argument("--k", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    print(f"device: {device} | ventana: {args.window}")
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
        name = args.domains[0]
        enc, _ = encode_domain(tok, load_domain(name), name, args)
        exact, approx = verify(model, sketch, [ids for _, ids in enc], device)
        print(f"verificación ({name}, 50 vs 50 docs): "
              f"coseno exacto = {exact:.4f} | con sketch = {approx:.4f}")
        meta["verify"] = {"domain": name, "exact": exact, "sketch": approx}

    for name in args.domains:
        path = OUT / f"{name}.npz"
        if path.exists():
            print(f"{name}: ya calculado, salteo (borrar {path} para recalcular)")
            continue
        enc, skipped = encode_domain(tok, load_domain(name), name, args)
        rows = {"body": [], "embed": [], "loss": [], "n_tokens": [], "ids": []}
        t0 = time.time()
        for doc_id, ids in enc:
            model.zero_grad(set_to_none=True)
            loss = lm_loss(model, ids, device)
            loss.backward()
            s = sketch()
            rows["body"].append(s["body"].numpy())
            rows["embed"].append(s["embed"].numpy())
            rows["loss"].append(loss.item())
            rows["n_tokens"].append(len(ids))
            rows["ids"].append(doc_id)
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
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta_path.write_text(json.dumps({**old, **meta}, indent=2), encoding="utf-8")
