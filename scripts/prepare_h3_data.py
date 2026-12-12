"""Prepara los datos de entrenamiento de H3.

Uso:
    python scripts/fetch_domains.py --train     # antes: bajar los documentos nuevos
    python scripts/prepare_h3_data.py

Para cada subdominio: tokeniza los documentos de data/domains_train/, descarta los
que comparten algún 13-grama con un ejemplo de las tareas (descontaminación), y los
empaqueta en secuencias de 512 tokens. Las últimas 200 secuencias de cada dominio
se reservan para evaluar.

Salida: data/h3/<dominio>_train.npy, data/h3/<dominio>_eval.npy y data/h3/prep.json.
Al final informa cuántos tokens de entrenamiento soporta cada dominio.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src.domains import DOMAINS, TRAIN_DIR, load_domain  # noqa: E402
from src.h3_train import SEQ_LEN, chunks_needed, pack_domain, split_pool, task_ngrams  # noqa: E402
from src.tasks import TASKS, load_task  # noqa: E402

OUT = Path("data/h3")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2_000_000, help="presupuesto por corrida")
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    meta = json.loads(Path("data/sketches/meta.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(meta["model"], revision=meta["revision"])
    OUT.mkdir(parents=True, exist_ok=True)

    print("13-gramas de las tareas...")
    grams = task_ngrams(tok, [e for t in TASKS for e in load_task(t)])
    print(f"  {len(grams):,} 13-gramas distintos")

    n_seq = args.tokens // SEQ_LEN
    need = chunks_needed(n_seq, args.alpha)
    stats, ok = {}, True
    for name in DOMAINS:
        chunks, st = pack_domain(tok, load_domain(name, TRAIN_DIR), grams, name)
        train, ev = split_pool(chunks)
        np.save(OUT / f"{name}_train.npy", train)
        np.save(OUT / f"{name}_eval.npy", ev)
        st["secuencias de entrenamiento"] = len(train)
        stats[name] = st
        enough = len(train) >= need
        ok &= enough
        print(f"{name}: {st['documentos']} docs, {st['descartados por contaminación']} descartados, "
              f"{len(train)} secuencias de entrenamiento ({len(train) * SEQ_LEN / 1e6:.2f}M tokens) "
              f"{'OK' if enough else f'FALTAN {need - len(train)}'}")
    (OUT / "prep.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nCon {args.tokens / 1e6:.1f}M tokens por corrida y alpha = {args.alpha}, "
          f"cada dominio necesita {need} secuencias ({need * SEQ_LEN / 1e6:.2f}M tokens).")
    if not ok:
        m = min(s["secuencias de entrenamiento"] for s in stats.values())
        max_tokens = int(m / (0.25 + args.alpha)) * SEQ_LEN
        print(f"NO ALCANZA. Opciones: bajar más documentos del dominio que falta "
              f"(fetch_domains.py --train --n ...) o usar --tokens {max_tokens // 100_000 * 100_000}.")
        sys.exit(1)
    print("Datos listos.")
