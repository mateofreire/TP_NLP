"""Demo del selector de datos (TP de ingeniería) para mostrar en vivo.

Levanta una página local con tres pestañas:
  1. Probalo: el visitante elige un tema o escribe sus preguntas (pregunta | respuesta, en
     inglés); Pythia-160M calcula en la laptop el gradiente de esas respuestas y el selector
     ordena las 6 bases de entrenamiento. Con "Entrenar y comparar" entrena unos segundos con la
     recomendada y con la última (10 pasos de AdamW, tasa 3e-6, 4 secuencias de 512 tokens de
     data/h3t/) y mide cuántas veces más probables quedan las respuestas del visitante.
  2. ¿Acierta? Lo comprobamos: para las 10 tareas del TP, el orden predicho al lado de lo que se
     midió al entrenar (resultados guardados, sin GPU).
  3. Antes y después de entrenar: preguntas de ARC-Easy que el modelo aprende a contestar
     después de entrenar con la tarea que recomendó el selector (SciQ).

Uso (desde la raíz del repo):
    uv run python demo/servidor.py            # abre http://localhost:8000
    uv run python demo/servidor.py --puerto 8080 --sin-navegador

Solo usa la biblioteca estándar y lo que el repo ya instala. El modelo se carga una vez al
arrancar (unos segundos) y la recomendación corre en CPU (2 o 3 segundos); "Entrenar y comparar"
usa la GPU de la Mac si hay (unos 25 segundos). Cómo funciona por dentro: demo/README.md.
"""
import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import selector as S  # noqa: E402

AQUI = Path(__file__).resolve().parent
MAX_EJEMPLOS, MAX_LARGO = 40, 600
DATOS_ENTRENO = ROOT / "data" / "h3t"          # secuencias de práctica (scripts/prepare_h3t.py)
PASOS, LOTE, TASA = 10, 4, 3e-6                # elegido en un barrido a mano (7 temas, 2 tandas): ~10 s por entrenamiento en una Mac M4


def _limpio(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def datos_objetivos():
    """Para cada tarea evaluada: ranking predicho y efectos medidos con tasa 1e-7 y 1e-6."""
    out = {}
    for b in S.TASKS:
        filas = {}
        for reg in ("1e-7", "1e-6"):
            t = S.ranking(b, regimen=reg)
            for a, r in t.iterrows():
                if a not in S.TRAIN:      # candidatas agregadas a mano: sin efectos medidos
                    continue
                f = filas.setdefault(a, {"tarea": a, "nombre": S.NOMBRES.get(a, a),
                                         "prediccion": float(r["predicción"]),
                                         "puesto": int(r["puesto predicho"])})
                f[f"efecto {reg}"] = _limpio(float(r.get("efecto medido (nats)", np.nan)))
                f[f"puesto {reg}"] = _limpio(float(r.get("puesto medido", np.nan)))
        orden = sorted(filas.values(), key=lambda f: -f["prediccion"])
        for i, f in enumerate(orden, 1):
            f["puesto"] = i
        out[b] = {"nombre": S.NOMBRES[b], "es candidata": b in S.TRAIN, "filas": orden}
    return out


def datos_validacion():
    v = S.validar(n_perm=200)
    return {reg: {"ganancia": r["ganancia media"], "elige la mejor": r["elige la mejor"]} for reg, r in v.items()}


def datos_antes_despues():
    """Preguntas de ARC-Easy (mitad B) con aciertos del original y del entrenado con SciQ, tasa 1e-6."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import antes_despues as AD
    from src.tareas_v3 import TASK_DIR_V3
    from src.tasks import load_task
    orig = np.load(AD.RUNS / "original.npz")
    runs = {s: np.load(AD.RUNS / f"{AD.CANDIDATA}_s{s}.npz") for s in AD.SEMILLAS}
    filas = AD.puntos(AD.OBJETIVO, orig, runs, load_task(AD.OBJETIVO, half="B", task_dir=TASK_DIR_V3))
    res = json.loads((ROOT / "results/antes_despues/resumen.json").read_text())["arc_easy"]
    return {"filas": filas, "resumen": res}


class Modelo:
    """Pythia-160M cargado una sola vez; calcula la flecha de una tarea objetivo nueva."""

    def __init__(self):
        self.lock = threading.Lock()
        self.model, self.tok, self.sketch = S._modelo("cpu")
        self.cand, self.obj = S.flechas()          # ε = 1e-3, el del selector
        self.cand = {a: v for a, v in self.cand.items() if a in S.TRAIN}

    def prompts(self, pares):
        """Mismo formato que las tareas del TP: hasta 3 ejemplos resueltos y la pregunta."""
        out = []
        for i, (q, a) in enumerate(pares):
            shots = [p for j, p in enumerate(pares) if j != i][:3]
            pre = "".join(f"Question: {sq}\nAnswer: {sa}\n\n" for sq, sa in shots)
            out.append({"prompt": f"{pre}Question: {q}\nAnswer:", "answer": f" {a}"})
        return out

    def recomendar(self, pares):
        import torch

        from src.sketch import answer_loss
        ej = self.prompts(pares)
        t0 = time.time()
        with self.lock:
            self.model.zero_grad(set_to_none=True)
            for e in ej:
                loss, _ = answer_loss(self.model, self.tok, e["prompt"], e["answer"], "cpu")
                (loss / len(ej)).backward()
            v = self.sketch()["body"].numpy().copy()
            self.model.zero_grad(set_to_none=True)
            with torch.no_grad():
                perdida = float(np.mean([answer_loss(self.model, self.tok, e["prompt"], e["answer"], "cpu")[0].item()
                                         for e in ej]))
        pred = sorted(({"tarea": a, "nombre": S.NOMBRES[a], "prediccion": float(va @ v)} for a, va in self.cand.items()),
                      key=lambda f: -f["prediccion"])
        nv = np.linalg.norm(v)
        parecido = sorted(({"tarea": b, "nombre": S.NOMBRES[b],
                            "coseno": float(vb @ v / (np.linalg.norm(vb) * nv))} for b, vb in self.obj.items()
                           if b in S.TASKS), key=lambda f: -f["coseno"])
        return {"ranking": pred, "parecido": parecido[:3], "n": len(ej), "segundos": round(time.time() - t0, 1),
                "perdida": perdida}

    def _entrenador(self):
        """Segunda copia del modelo para entrenar, en la GPU de la Mac si hay (se crea la primera vez)."""
        if getattr(self, "tr", None) is None:
            import copy

            import torch
            dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            m = copy.deepcopy(self.model).to(dev)
            self.tr = (m, dev, {k: v.detach().clone() for k, v in m.state_dict().items()})
        return self.tr

    def entrenar(self, pares, tareas):
        """Entrena desde el original con cada tarea y devuelve la pérdida de las respuestas antes y después."""
        import torch

        from src.sketch import answer_loss
        faltan = [a for a in tareas if not (DATOS_ENTRENO / f"{a}_train.npy").exists()]
        if faltan:
            raise FileNotFoundError(f"faltan los datos de entrenamiento en {DATOS_ENTRENO} "
                                    "(se crean con scripts/prepare_h3t.py)")
        ej = self.prompts(pares)
        t0 = time.time()
        with self.lock:
            model, dev, base = self._entrenador()

            def perdidas():
                model.eval()
                with torch.no_grad():
                    return [float(answer_loss(model, self.tok, e["prompt"], e["answer"], dev)[0]) for e in ej]
            model.load_state_dict(base)
            antes = perdidas()
            out = {}
            for a in tareas:
                model.load_state_dict(base)
                model.train()
                opt = torch.optim.AdamW(model.parameters(), lr=TASA, betas=(0.9, 0.95), eps=1e-8, weight_decay=0)
                X = np.load(DATOS_ENTRENO / f"{a}_train.npy", mmap_mode="r")
                rng = np.random.default_rng(0)
                for _ in range(PASOS):
                    idx = np.sort(rng.choice(len(X), LOTE, replace=False))
                    ids = torch.tensor(np.asarray(X[idx]).astype(np.int64), device=dev)
                    opt.zero_grad(set_to_none=True)
                    model(input_ids=ids, labels=ids).loss.backward()
                    opt.step()
                del opt
                d = np.array(antes) - np.array(perdidas())
                out[a] = {"nombre": S.NOMBRES[a], "veces": float(np.exp(d.mean())),
                          "por pregunta": [float(x) for x in np.exp(d)]}
            model.load_state_dict(base)
        return {"tareas": out, "segundos": round(time.time() - t0, 1), "pasos": PASOS, "lote": LOTE, "tasa": TASA}


def parsear(texto):
    pares = []
    for linea in texto.splitlines():
        if "|" not in linea:
            continue
        q, a = (x.strip() for x in linea.split("|", 1))
        if q and a:
            pares.append((q[:MAX_LARGO], a[:MAX_LARGO]))
    return pares[:MAX_EJEMPLOS]


def handler(estado):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _enviar(self, cuerpo, tipo="application/json", codigo=200):
            b = cuerpo if isinstance(cuerpo, bytes) else json.dumps(cuerpo, ensure_ascii=False).encode()
            self.send_response(codigo)
            self.send_header("Content-Type", f"{tipo}; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._enviar((AQUI / "index.html").read_bytes(), "text/html")
            if self.path == "/api/datos":
                return self._enviar(estado["datos"])
            if self.path == "/api/estado":
                return self._enviar({"modelo listo": estado["modelo"] is not None, "error": estado["error"]})
            self._enviar({"error": "no existe"}, codigo=404)

        def do_POST(self):
            if self.path not in ("/api/probar", "/api/entrenar"):
                return self._enviar({"error": "no existe"}, codigo=404)
            try:
                n = int(self.headers.get("Content-Length", 0))
                pedido = json.loads(self.rfile.read(min(n, 200_000)) or b"{}")
                pares = parsear(pedido.get("texto", ""))
            except (ValueError, json.JSONDecodeError):
                return self._enviar({"error": "no pude leer el pedido"}, codigo=400)
            if len(pares) < 2:
                return self._enviar({"error": "escribí al menos 2 líneas con la forma pregunta | respuesta"}, codigo=400)
            if estado["modelo"] is None:
                return self._enviar({"error": "el modelo todavía se está cargando, probá en unos segundos"}, codigo=503)
            if self.path == "/api/probar":
                return self._enviar(estado["modelo"].recomendar(pares))
            tareas = [a for a in pedido.get("tareas", []) if a in S.TRAIN][:2]
            if not tareas:
                return self._enviar({"error": "no sé con qué entrenar"}, codigo=400)
            try:
                self._enviar(estado["modelo"].entrenar(pares, tareas))
            except Exception as e:  # noqa: BLE001 — se muestra en la página
                self._enviar({"error": str(e)}, codigo=500)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--sin-navegador", action="store_true")
    a = ap.parse_args()
    print("Preparando datos del selector...", flush=True)
    estado = {"datos": {"objetivos": datos_objetivos(), "validacion": datos_validacion(),
                        "antes_despues": datos_antes_despues()}, "modelo": None, "error": None}

    def cargar():
        try:
            estado["modelo"] = Modelo()
            print("Modelo listo (Pythia-160M en CPU).", flush=True)
        except Exception as e:  # noqa: BLE001 — se muestra en la página
            estado["error"] = f"no se pudo cargar el modelo: {e}"
            print(estado["error"], flush=True)
    threading.Thread(target=cargar, daemon=True).start()
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), handler(estado))
    except OSError:
        sys.exit(f"El puerto {a.puerto} está ocupado: ¿ya hay una demo corriendo? Cortala con Ctrl+C "
                 f"o usá otro puerto, por ejemplo --puerto {a.puerto + 1}.")
    url = f"http://localhost:{a.puerto}"
    print(f"Demo en {url}  (Ctrl+C para cortar)", flush=True)
    if not a.sin_navegador:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nchau")


if __name__ == "__main__":
    main()
