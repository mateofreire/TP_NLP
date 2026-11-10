"""Gradientes por documento, comprimidos con CountSketch.

Problema: el gradiente de un documento tiene ~162 millones de números (650 MB).
Para el chequeo de mitades necesitamos poder armar MUCHAS particiones al azar
(distintos tamaños n, R repeticiones), y recalcular gradientes para cada una
sería carísimo. La solución es guardar, para cada documento, una versión
comprimida de su gradiente de k números (k = 16384 -> 64 KB).

CountSketch: a cada parámetro se le asigna al azar (con semilla fija) una de k
"cajas" y un signo +1/-1. La versión comprimida de un vector es, en cada caja,
la suma con signo de los parámetros asignados a ella. Propiedades clave:
  * es LINEAL: comprimir el promedio = promediar los comprimidos. Por eso el
    gradiente de cualquier subconjunto de documentos se obtiene promediando sus
    vectores comprimidos, sin volver a pasar por el modelo;
  * preserva los productos internos en esperanza (variante de Johnson-
    Lindenstrauss), con un error en el coseno del orden de sqrt(2/k) ~ 0.01.
Es la misma idea de proyección aleatoria que usan TRAK y LESS.

Se guardan dos grupos de parámetros por separado (ver survey, Sec. 5.4):
  * "embed": embed_in + embed_out (embedding y unembedding)
  * "body":  todo lo demás (los 12 bloques transformer y las LayerNorm)
Como los grupos son disjuntos, el sketch de "todos los parámetros" es la suma
de los dos.
"""
import torch

EMBED_PARAMS = ("gpt_neox.embed_in.weight", "embed_out.weight")


def param_group(name):
    return "embed" if name in EMBED_PARAMS else "body"


class CountSketch:
    def __init__(self, model, k=16384, seed=0, device="cpu"):
        assert k <= 32768, "los índices se guardan en int16"
        self.k, self.device = k, device
        gen = torch.Generator().manual_seed(seed)
        self.items = []
        for name, p in model.named_parameters():
            n = p.numel()
            idx = torch.randint(0, k, (n,), generator=gen).to(torch.int16)
            sgn = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.int8) * 2 - 1)
            self.items.append((p, idx.to(device), sgn.to(device), param_group(name)))

    @torch.no_grad()
    def __call__(self):
        """Comprime los .grad actuales del modelo. Devuelve {"embed": (k,), "body": (k,)}."""
        out = {g: torch.zeros(self.k, device=self.device) for g in ("embed", "body")}
        for p, idx, sgn, group in self.items:
            if p.grad is not None:
                out[group].index_add_(0, idx.long(), p.grad.reshape(-1).float() * sgn)
        return {g: v.cpu() for g, v in out.items()}


def doc_ids(tok, text, max_tokens, rng=None):
    """Tokens de un documento, recortados a max_tokens.

    Si el documento es más largo, se toma una VENTANA AL AZAR (rng con semilla
    fija) en lugar del comienzo. Motivo (EXPERIMENTOS.md): el comienzo de un
    archivo de código suele ser licencia, comentarios e imports, y el de una
    página web, encabezados; no son representativos del subdominio.
    Sin rng se toma el comienzo (comportamiento del primer experimento)."""
    ids = tok(text)["input_ids"]
    if len(ids) > max_tokens:
        start = rng.randrange(len(ids) - max_tokens + 1) if rng is not None else 0
        ids = ids[start:start + max_tokens]
    return ids


def lm_loss(model, ids, device):
    """Pérdida promedio por token de una secuencia (la misma del preentrenamiento)."""
    t = torch.tensor([ids], device=device)
    return model(input_ids=t, labels=t).loss


def answer_loss(model, tok, prompt, answer, device, max_len=2048):
    """Pérdida promedio por token SOLO sobre los tokens de la respuesta.

    Los tokens del prompt reciben la etiqueta -100, que la función de pérdida
    ignora. Si el total supera max_len, se recorta el prompt por la izquierda
    (la respuesta se conserva entera salvo que ella sola supere max_len)."""
    p_ids = tok(prompt)["input_ids"]
    a_ids = tok(answer)["input_ids"][:max_len - 1]
    p_ids = p_ids[-(max_len - len(a_ids)):] if len(p_ids) + len(a_ids) > max_len else p_ids
    ids = torch.tensor([p_ids + a_ids], device=device)
    labels = torch.tensor([[-100] * len(p_ids) + a_ids], device=device)
    return model(input_ids=ids, labels=labels).loss, len(a_ids)


def exact_mean_gradient(model, id_lists, device, group="body"):
    """Gradiente promedio EXACTO (sin comprimir) de un conjunto de secuencias.
    Se usa solo para verificar que el sketch preserva los cosenos."""
    params = [p for n, p in model.named_parameters() if param_group(n) == group]
    acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    for ids in id_lists:
        model.zero_grad(set_to_none=True)
        lm_loss(model, ids, device).backward()
        for a, p in zip(acc, params):
            a += p.grad / len(id_lists)
    model.zero_grad(set_to_none=True)
    return torch.cat([a.reshape(-1) for a in acc])
