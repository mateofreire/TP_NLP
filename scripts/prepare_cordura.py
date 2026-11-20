"""Datos de los chequeos de cordura del entrenamiento (ver EXPERIMENTOS.md, 2026-11-20).

Uso:
    python scripts/prepare_cordura.py

  * sciq, gsm8k: copia de data/h3t (mismo entrenamiento que la H3 entre tareas).
  * texto: texto general de los 4 subdominios (data/h3_50m), parecido al de preentrenamiento
    de Pythia (el Pile incluye arXiv, PubMed, matemática y código). 6582 secuencias de
    entrenamiento sorteadas con semilla 0 (1646 por subdominio, salvo la última), y 200 de
    evaluación tomadas de las secuencias reservadas 25-74 de cada subdominio (las 0-24 son
    la curva "mezcla" y no se repiten).
Salida: data/cordura/.
"""
import shutil
from pathlib import Path

import numpy as np

SRC, H3T, OUT = Path("data/h3_50m"), Path("data/h3t"), Path("data/cordura")
DOMS = ["arxiv", "pubmed", "math", "python"]
N = 6582

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for t in ["sciq", "gsm8k"]:
        for s in ["train", "eval"]:
            shutil.copy(H3T / f"{t}_{s}.npy", OUT / f"{t}_{s}.npy")
    rng = np.random.default_rng(0)
    per = -(-N // len(DOMS))
    tr = []
    for d in DOMS:
        a = np.load(SRC / f"{d}_train.npy", mmap_mode="r")
        tr.append(np.asarray(a[np.sort(rng.choice(len(a), per, replace=False))]))
    tr = np.concatenate(tr)[rng.permutation(per * len(DOMS))][:N]
    ev = np.concatenate([np.load(SRC / f"{d}_eval.npy")[25:75] for d in DOMS])
    np.save(OUT / "texto_train.npy", tr)
    np.save(OUT / "texto_eval.npy", ev)
    print("texto:", tr.shape, ev.shape)
