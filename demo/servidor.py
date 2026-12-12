"""Demo del selector de datos (TP de ingeniería) para mostrar en vivo en el AI Fest.

Una sola pantalla, con Pythia-160M:
  0. "Desplegar modelo": carga el modelo y avisa cada fase real (leer los pesos, armar la compresión
     de gradientes, cargar las flechas de las bases, copiarlo a la GPU para entrenar).
  1. El visitante elige un tema (o escribe sus preguntas con respuesta, en inglés).
  2. "¿Con qué entreno?": el modelo calcula en CPU el gradiente de la pérdida de esas respuestas
     (CountSketch k = 16384, semilla 0, grupo body) y lo multiplica por la flecha de Adam
     precalculada de cada una de las 6 bases (ε = 1e-3, la del selector). La que da más alto es la
     recomendada.
  3. "Entrenar y comparar": entrena desde el original con la recomendada y con la última
     (10 pasos de AdamW, tasa 3e-6, lote 4 de data/h3t/<base>_train.npy, en la GPU de la Mac si
     hay). Manda lo que hace en cada momento (una línea JSON por evento: los 4 ejemplos que lee
     en cada paso, cuándo ajusta, cuánto mejora cada pregunta) y al final, para cada pregunta, la
     probabilidad de la respuesta correcta y las 5 palabras más probables antes y después.

Uso (desde la raíz del repo):
    uv run python demo/servidor.py            # abre http://localhost:8000
    uv run python demo/servidor.py --puerto 8080 --sin-navegador

Solo usa la biblioteca estándar y lo que el repo ya instala. Cómo funciona por dentro:
demo/README.md.
"""
import argparse
import gc
import json
import re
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
PASOS, LOTE, TASA = 10, 4, 3e-6                # barrido a mano: la recomendada mejora 13 de 14 temas

MODELO = "EleutherAI/pythia-160m"
NOMBRE = "Pythia-160M"
FLECHAS = ROOT / "results/h3t_eps/flechas/flechas_adam.npz"      # flechas de Adam con ε = 1e-3
FASES = ["pesos", "brujula", "flechas", "gpu"]                     # fases del despliegue, en orden


def _vaciar():
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def prompts(pares):
    """Mismo formato que las tareas del TP: hasta 3 ejemplos resueltos y la pregunta."""
    out = []
    for i, (q, a) in enumerate(pares):
        shots = [p for j, p in enumerate(pares) if j != i][:3]
        pre = "".join(f"Question: {sq}\nAnswer: {sa}\n\n" for sq, sa in shots)
        out.append({"prompt": f"{pre}Question: {q}\nAnswer:", "answer": f" {a}"})
    return out


def _sincronizar(dev):
    """En la GPU de la Mac las cuentas son asíncronas: esperar a que terminen para avisar a tiempo."""
    import torch
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


class Modelo:
    """Pythia-160M cargado una vez: calcula la flecha del visitante (CPU) y entrena (MPS si hay)."""

    def __init__(self, fase=lambda f: None):
        import torch
        from transformers import AutoTokenizer, GPTNeoXForCausalLM

        from src.sketch import CountSketch
        self.nombre = NOMBRE
        self.lock = threading.Lock()
        fase("pesos")

        def cargar(**kw):
            return (GPTNeoXForCausalLM.from_pretrained(MODELO, revision=S.REVISION, dtype=torch.float32, **kw).eval(),
                    AutoTokenizer.from_pretrained(MODELO, revision=S.REVISION, **kw))
        try:        # primero lo ya bajado: sin internet, consultar a Hugging Face demora casi un minuto
            self.model, self.tok = cargar(local_files_only=True)
        except OSError:
            self.model, self.tok = cargar()
        self.parametros = sum(p.numel() for p in self.model.parameters())
        self.capas = self.model.config.num_hidden_layers
        fase("brujula")
        self.sketch = CountSketch(self.model, k=S.K, seed=S.SEMILLA_SKETCH)
        fase("flechas")
        A = np.load(FLECHAS)
        self.cand = {t: A[f"adam_eps0.001:{t}"] for t in S.TRAIN}
        self.tr = None
        fase("gpu")
        self._entrenador()          # la copia para entrenar, ya lista para el primer visitante

    def recomendar(self, pares):
        from src.sketch import answer_loss
        ej = prompts(pares)
        t0 = time.time()
        with self.lock:
            self.model.zero_grad(set_to_none=True)
            for e in ej:
                loss, _ = answer_loss(self.model, self.tok, e["prompt"], e["answer"], "cpu")
                (loss / len(ej)).backward()
            v = self.sketch()["body"].numpy().copy()
            self.model.zero_grad(set_to_none=True)
        nv = np.linalg.norm(v)
        ranking = sorted(({"tarea": a, "nombre": S.NOMBRES[a], "prediccion": float(va @ v),
                           "coseno": float(va @ v / (np.linalg.norm(va) * nv))} for a, va in self.cand.items()),
                         key=lambda f: -f["prediccion"])
        return {"ranking": ranking, "n": len(ej), "segundos": round(time.time() - t0, 1), "modelo": self.nombre}

    def _entrenador(self):
        """Segunda copia del modelo para entrenar, en la GPU de la Mac si hay (se crea la primera vez)."""
        if self.tr is None:
            import copy

            import torch
            dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            m = copy.deepcopy(self.model).to(dev)
            self.tr = (m, dev, {k: v.detach().clone() for k, v in m.state_dict().items()})
            # un paso de prueba con la forma real (sin actualizar nada): la GPU de la Mac prepara sus
            # cuentas la primera vez, y si no el primer paso del primer visitante tarda ~25 s
            ids = torch.zeros((LOTE, 512), dtype=torch.long, device=dev)
            m.train()
            m(input_ids=ids, labels=ids).loss.backward()
            m.zero_grad(set_to_none=True)
            _sincronizar(dev)
        return self.tr

    def _medir(self, model, ej, dev, detalle=True):
        """Por pregunta: pérdida media por token de la respuesta y, si `detalle`, la probabilidad de la
        primera palabra de la respuesta correcta y las 5 palabras más probables en ese lugar."""
        import torch
        model.eval()
        out = []
        with torch.no_grad():
            for e in ej:
                pi, ai = self.tok(e["prompt"])["input_ids"], self.tok(e["answer"])["input_ids"]
                pi = pi[-(2048 - len(ai)):]
                lp = torch.log_softmax(model(torch.tensor([pi + ai], device=dev)).logits[0, len(pi) - 1:].float(), -1)
                tl = lp[torch.arange(len(ai)), torch.tensor(ai, device=dev)]
                f = {"perdida": float(-tl.mean())}
                if detalle:
                    top = torch.topk(lp[0].exp(), 5)
                    f |= {"p": float(tl[0].exp()), "correcta": self.tok.decode(ai[:1]).strip(),
                          "top": [[self.tok.decode([i]).strip(), round(float(p), 4)]
                                  for i, p in zip(top.indices.tolist(), top.values.tolist())]}
                out.append(f)
        return out

    def _ejemplo(self, ids):
        """Un ejemplo legible de una secuencia de práctica (512 tokens con varios ejemplos pegados,
        separados por <|endoftext|>): el primero completo, separado en texto, pregunta y respuesta."""
        partes = self.tok.decode(ids).split("<|endoftext|>")
        completos = [p for p in partes[1:-1] if p.strip()]
        seg = (completos or sorted(partes, key=len, reverse=True))[0].strip()
        corto = lambda t, n: " ".join(t.split()) if len(" ".join(t.split())) <= n else " ".join(t.split())[:n].rsplit(" ", 1)[0] + "…"
        m = re.search(r"(?:^|\n)Question:\s*(.*?)\nAnswer:\s*(.*)$", seg, re.S)
        if not m:
            return {"texto": corto(seg, 260), "pregunta": "", "respuesta": "", "entero": bool(completos)}
        return {"texto": corto(seg[:m.start()], 200), "pregunta": corto(m.group(1), 170),
                "respuesta": corto(m.group(2), 130), "entero": bool(completos)}

    def entrenar(self, pares, tareas, avisar):
        """Entrena desde el original con cada tarea; llama a `avisar(evento)` en cada paso."""
        import torch
        faltan = [a for a in tareas if not (DATOS_ENTRENO / f"{a}_train.npy").exists()]
        if faltan:
            raise FileNotFoundError(f"faltan los datos de entrenamiento en {DATOS_ENTRENO} "
                                    "(se crean con scripts/prepare_h3t.py)")
        ej = prompts(pares)
        t0 = time.time()
        with self.lock:
            model, dev, base = self._entrenador()
            model.load_state_dict(base)
            antes = self._medir(model, ej, dev)
            p0 = float(np.mean([f["perdida"] for f in antes]))
            avisar({"tipo": "antes", "perdida": p0, "preguntas": antes, "pasos": PASOS, "tareas": tareas,
                    "lote": LOTE, "parametros": self.parametros})
            for a in tareas:
                model.load_state_dict(base)          # cada base arranca del modelo original
                opt = torch.optim.AdamW(model.parameters(), lr=TASA, betas=(0.9, 0.95), eps=1e-8, weight_decay=0)
                X = np.load(DATOS_ENTRENO / f"{a}_train.npy", mmap_mode="r")
                rng = np.random.default_rng(0)
                lotes = [np.asarray(X[np.sort(rng.choice(len(X), LOTE, replace=False))]).astype(np.int64)
                         for _ in range(PASOS)]          # los mismos que antes: semilla 0, de a LOTE
                eot = self.tok.eos_token_id
                avisar({"tipo": "inicio tarea", "tarea": a, "nombre": S.NOMBRES[a], "textos": PASOS * LOTE,
                        "tokens": int(sum(x.size for x in lotes)),
                        "ejemplos": int(sum(int((x == eot).sum()) for x in lotes))})
                for k, lote in enumerate(lotes, 1):
                    model.train()
                    avisar({"tipo": "leyendo", "tarea": a, "paso": k,
                            "ejemplos": [self._ejemplo(x.tolist()) for x in lote]})
                    ids = torch.tensor(lote, device=dev)
                    opt.zero_grad(set_to_none=True)
                    perdida_lote = model(input_ids=ids, labels=ids).loss
                    perdida_lote.backward()
                    _sincronizar(dev)
                    avisar({"tipo": "ajustando", "tarea": a, "paso": k, "perdida lote": perdida_lote.item()})
                    opt.step()
                    _sincronizar(dev)
                    avisar({"tipo": "probando", "tarea": a, "paso": k})
                    ult = k == PASOS
                    m = self._medir(model, ej, dev, detalle=ult)
                    pm = float(np.mean([f["perdida"] for f in m]))
                    avisar({"tipo": "paso", "tarea": a, "paso": k, "perdida": pm,
                            "por pregunta": [f["perdida"] for f in m], "segundos": round(time.time() - t0, 1)})
                del opt
                d = np.array([f["perdida"] for f in antes]) - np.array([f["perdida"] for f in m])
                avisar({"tipo": "fin tarea", "tarea": a, "nombre": S.NOMBRES[a], "veces": float(np.exp(d.mean())),
                        "por pregunta": [float(x) for x in np.exp(d)], "preguntas": m})
            model.load_state_dict(base)
        avisar({"tipo": "fin", "segundos": round(time.time() - t0, 1), "pasos": PASOS, "lote": LOTE,
                "tasa": TASA, "modelo": self.nombre})


def parsear(texto):
    pares = []
    for linea in texto.splitlines():
        if "|" not in linea:
            continue
        q, a = (x.strip() for x in linea.split("|", 1))
        if q and a:
            pares.append((q[:MAX_LARGO], a[:MAX_LARGO]))
    return pares[:MAX_EJEMPLOS]


class Estado:
    """El modelo desplegado y, mientras se despliega, en qué fase está."""

    def __init__(self):
        self.modelo, self.cargando, self.fase, self.error = None, False, None, None
        self.lock = threading.Lock()

    def desplegar(self):
        with self.lock:
            if self.cargando:
                return
            self.cargando, self.fase, self.error = True, None, None
        threading.Thread(target=self._cargar, daemon=True).start()

    def _cargar(self):
        """Suelta el modelo que estaba (si había) y carga uno nuevo: nunca dos copias a la vez en memoria."""
        t0 = time.time()

        def fase(f):
            self.fase = f
            print(f"  desplegando: {f}", flush=True)
        viejo, self.modelo = self.modelo, None
        if viejo is not None:
            with viejo.lock:            # espera a que termine lo que esté haciendo
                viejo.tr = None
            del viejo
            _vaciar()
        try:
            self.modelo = Modelo(fase)
            print(f"{NOMBRE} desplegado en {time.time() - t0:.0f} s.", flush=True)
        except Exception as e:  # noqa: BLE001 — se muestra en la página
            self.error = f"no se pudo desplegar {NOMBRE}: {e}"
            print(self.error, flush=True)
        self.cargando, self.fase = False, None

    def resumen(self):
        m = self.modelo
        return {"listo": m is not None, "cargando": self.cargando, "fase": self.fase, "fases": FASES,
                "error": self.error, "nombre": NOMBRE,
                "parametros": m.parametros if m else None, "capas": m.capas if m else None}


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
            if self.path == "/api/estado":
                return self._enviar(estado.resumen())
            self._enviar({"error": "no existe"}, codigo=404)

        def _leer(self):
            n = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(min(n, 200_000)) or b"{}")

        def do_POST(self):
            if self.path not in ("/api/probar", "/api/entrenar", "/api/desplegar"):
                return self._enviar({"error": "no existe"}, codigo=404)
            try:
                pedido = self._leer()
            except (ValueError, json.JSONDecodeError):
                return self._enviar({"error": "no pude leer el pedido"}, codigo=400)
            if self.path == "/api/desplegar":
                estado.desplegar()
                return self._enviar(estado.resumen())
            pares = parsear(pedido.get("texto", ""))
            if len(pares) < 2:
                return self._enviar({"error": "escribí al menos 2 preguntas con su respuesta"}, codigo=400)
            m = estado.modelo
            if m is None:
                return self._enviar({"error": "el modelo todavía se está cargando, probá en unos segundos"}, codigo=503)
            if self.path == "/api/probar":
                return self._enviar(m.recomendar(pares))
            tareas = [a for a in pedido.get("tareas", []) if a in S.TRAIN][:2]
            if not tareas:
                return self._enviar({"error": "no sé con qué entrenar"}, codigo=400)
            # respuesta en partes: una línea JSON por evento (la conexión se cierra al final)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def avisar(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()
            try:
                m.entrenar(pares, tareas, avisar)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001 — se muestra en la página
                try:
                    avisar({"tipo": "error", "error": str(e)})
                except OSError:
                    pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", type=int, default=8000)
    ap.add_argument("--sin-navegador", action="store_true")
    a = ap.parse_args()
    estado = Estado()
    estado.desplegar()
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
