"""ARC-Easy completo para el modelo de muestra (ver EXPERIMENTOS.md, "Elegir datos: prueba con
ARC-Easy completo"). Sin GPU.

Uso:
    python scripts/prepare_arc_completo.py

Todas las preguntas del split test de ARC-Easy, con el mismo prompt de task_sets_v3 (los
mismos 3 ejemplos resueltos), menos la mitad A (se usó para calcular la predicción que elige)
y menos las preguntas que aparecen como ejemplo resuelto. Salida:
task_sets_arc_completo/arc_easy.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import load_dataset  # noqa: E402

from src import tasks as T  # noqa: E402
from src.tareas_v3 import FMT, TASK_DIR_V3, options  # noqa: E402

OUT = Path("task_sets_arc_completo")

if __name__ == "__main__":
    old = [json.loads(l) for l in open(TASK_DIR_V3 / "arc_easy.jsonl")]
    shots = old[0]["prompt"].rsplit("Question: ", 1)[0]
    assert all(e["prompt"].startswith(shots) for e in old)
    half_a = {int(e["id"].rsplit("-", 1)[1]) for e in old if e["half"] == "A"}
    src = T.SOURCES["arc_easy"]
    ds = load_dataset(src[0], src[1], split=src[2])
    out, skipped = [], {"mitad A": 0, "ejemplo del prompt": 0}
    for i, r in enumerate(ds):
        if i in half_a:
            skipped["mitad A"] += 1
            continue
        p, a = FMT["arc_easy"](r)
        if p.split("\nAnswer:")[0] in shots:
            skipped["ejemplo del prompt"] += 1
            continue
        opts, c = options("arc_easy", r)
        assert opts[c].strip() == a.strip()
        out.append({"id": f"arc_easy-test-{i}", "half": "completo", "prompt": shots + p, "answer": a,
                    "options": opts, "correct": c})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "arc_easy.jsonl", "w") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    # chequeo: las preguntas de la mitad B quedan con el mismo prompt que en task_sets_v3
    b = {e["id"]: e["prompt"] for e in old if e["half"] == "B"}
    same = sum(e["prompt"] == b[e["id"]] for e in out if e["id"] in b)
    print(len(ds), "preguntas;", len(out), "quedan;", skipped, "; mitad B con prompt idéntico:", same, "/", len(b))
