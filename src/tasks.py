"""Generadores de tareas sintéticas (T1-T7, más T6-código).

Cada ejemplo es un dict con:
  - task:        nombre de la tarea
  - prompt:      texto que ve el modelo
  - answer:      continuación correcta (con espacio inicial si corresponde)
  - distractors: continuaciones incorrectas (3 en casi todas -> azar 25%;
                 1 en T7 -> azar 50%)
"""
import json
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# T1: completar código Python  (control positivo)
# ---------------------------------------------------------------------------
ARITH = {"add": " +", "subtract": " -", "multiply": " *", "divide": " /"}
COMP = {"is_greater": " >", "is_less": " <", "is_equal": " ==", "is_different": " !="}
VAR_PAIRS = [("a", "b"), ("x", "y"), ("m", "n"), ("p", "q"),
             ("left", "right"), ("first", "second")]
LIST_ARGS = ["items", "values", "nums", "elements"]
LOOP_IDX = ["i", "j", "k"]


def gen_t1():
    """Enumera todas las combinaciones (80 ejemplos únicos)."""
    ex = []
    # operadores aritméticos y de comparación
    for table in (ARITH, COMP):
        for fname, op in table.items():
            for a, b in VAR_PAIRS:
                ex.append(dict(prompt=f"def {fname}({a}, {b}):\n    return {a}",
                               answer=op,
                               distractors=[o for o in table.values() if o != op]))
    # primer / último elemento
    for which, ans in (("first", "0"), ("last", "-1")):
        for arg in LIST_ARGS:
            other = "-1" if ans == "0" else "0"
            ex.append(dict(prompt=f"def get_{which}({arg}):\n    return {arg}[",
                           answer=ans, distractors=[other, "1", "2"]))
    # índice del loop
    for arr in ("nums", "values", "scores", "prices"):
        for idx in LOOP_IDX:
            ex.append(dict(
                prompt=(f"def total({arr}):\n    s = 0\n"
                        f"    for {idx} in range(len({arr})):\n        s += {arr}["),
                answer=idx,
                distractors=[v for v in LOOP_IDX if v != idx] + ["0"]))
    # máximo / mínimo
    for fname in ("maximum", "minimum"):
        for a, b in VAR_PAIRS:
            ans, other = (a, b) if fname == "maximum" else (b, a)
            ex.append(dict(
                prompt=f"def {fname}({a}, {b}):\n    if {a} > {b}:\n        return",
                answer=f" {ans}", distractors=[f" {other}", " 0", " None"]))
    for e in ex:
        e["task"] = "t1_code"
    return ex


# ---------------------------------------------------------------------------
# T2: rastreo de variables en lenguaje natural  (posible transferencia)
# ---------------------------------------------------------------------------
NAMES = ["John", "Mary", "Tom", "Anna", "Paul", "Kate", "Mark", "Lucy", "Jack", "Emma"]
COLORS = ["red", "blue", "green", "yellow", "black", "white"]
OBJECTS = ["box", "ball", "book", "key", "cup", "hat"]
FILLERS = ["{a} talks to {b}.", "{a} smiles at {b}.", "{a} waves at {b}.", "{a} looks at {b}."]


def _t2_story(rng, n_transfers):
    """Devuelve (texto, objeto, poseedor_final, personas, último_nombre)."""
    people = rng.sample(NAMES, 4)
    item = f"{rng.choice(COLORS)} {rng.choice(OBJECTS)}"
    intro = rng.sample(people, 4)
    holder = rng.choice(people)
    story = [f"{intro[0]}, {intro[1]}, {intro[2]} and {intro[3]} are in a room.",
             f"{holder} has the {item}."]
    events = []
    for _ in range(n_transfers):
        new = rng.choice([p for p in people if p != holder])
        events.append(f"{holder} gives the {item} to {new}.")
        holder = new
    for _ in range(rng.randint(1, 2)):
        x, y = rng.sample(people, 2)
        events.insert(rng.randint(0, len(events)), rng.choice(FILLERS).format(a=x, b=y))
    text = " ".join(story + events)
    last = [w.strip(".,") for w in text.split() if w.strip(".,") in people][-1]
    return text, item, holder, people, last


def gen_t2(n_per_level, rng, levels=(0, 1, 2), max_last=0.25, prefix=""):
    """1 objeto, 0/1/2 traspasos (n_per_level de cada uno) y 1-2 oraciones de relleno.

    - n_transfers = 0 es el diagnóstico: solo hay que leer "X has the item".
    - Las 4 personas se presentan al inicio: respuesta y distractores aparecen
      siempre, así "elegir un nombre mencionado" vale 25% (azar).
    - Las oraciones de relleno mencionan personas sin mover el objeto, y la
      coincidencia "respuesta = último nombre" se limita a `max_last` por nivel.
    - `prefix`: ejemplos resueltos para la versión few-shot.
    """
    ex = []
    for k in levels:
        got, n_last = 0, 0
        while got < n_per_level:
            text, item, holder, people, last = _t2_story(rng, k)
            is_last = holder == last
            if is_last and n_last >= max_last * n_per_level:
                continue  # cupo de "respuesta = último nombre" lleno: descartar
            n_last += is_last
            got += 1
            ex.append(dict(task="t2_tracking", n_transfers=k,
                           prompt=prefix + text + f"\nQuestion: Who has the {item}?\nAnswer:",
                           answer=f" {holder}",
                           distractors=[f" {p}" for p in people if p != holder]))
    return ex


def t2_fewshot_prefix(rng, n_shots=3):
    """Ejemplos resueltos FIJOS (se generan con su propia semilla en build_all)."""
    shots = []
    for k in (1, 2, 1)[:n_shots]:
        text, item, holder, _, _ = _t2_story(rng, k)
        shots.append(f"{text}\nQuestion: Who has the {item}?\nAnswer: {holder}\n\n")
    return "".join(shots)


# ---------------------------------------------------------------------------
# T6: recuperación clave-valor en contexto  (posible transferencia)
# ---------------------------------------------------------------------------
def gen_t6(n, rng):
    """'Lisa's number is 7. ... Lisa's number is' -> ' 7'.

    Los 4 valores aparecen en el contexto (los distractores son los otros 3) y la
    clave consultada ocupa cada posición 1-4 el mismo número de veces, así que
    ni "valor mencionado" ni "último valor" superan el azar.
    Guarda `keys` y `vals` para construir la gemela en código (T6-código)."""
    ex = []
    for i in range(n):
        people = rng.sample(NAMES, 4)
        vals = rng.sample(range(10), 4)
        ctx = " ".join(f"{p}'s number is {v}." for p, v in zip(people, vals))
        q = i % 4
        ex.append(dict(task="t6_kv", query_pos=q, keys=people, vals=vals,
                       prompt=f"{ctx} {people[q]}'s number is",
                       answer=f" {vals[q]}",
                       distractors=[f" {v}" for j, v in enumerate(vals) if j != q]))
    return ex


def gen_t6_code(t6):
    """Gemela de T6 en sintaxis Python: MISMAS claves, valores, posición y respuesta.
    Permite comparar ejemplo a ejemplo: ¿Python transfiere la habilidad
    (mejoran ambas) o solo la forma superficial (mejora solo esta)?"""
    ex = []
    for e in t6:
        keys = [k.lower() for k in e["keys"]]
        ctx = "".join(f"{k} = {v}\n" for k, v in zip(keys, e["vals"]))
        ex.append(dict(e, task="t6_code",
                       prompt=f"{ctx}result = {keys[e['query_pos']]}\nassert result =="))
    return ex


# ---------------------------------------------------------------------------
# T7: concordancia sujeto-verbo con atractor (estilo BLiMP)  (tarea neutra)
# ---------------------------------------------------------------------------
NOUNS = [("key", "keys"), ("book", "books"), ("dog", "dogs"), ("teacher", "teachers"),
         ("car", "cars"), ("painting", "paintings"), ("doctor", "doctors"),
         ("window", "windows"), ("student", "students"), ("bottle", "bottles")]
PREPS = ["near", "behind", "next to", "with"]
REL_VERBS = ["found", "liked", "saw", "mentioned", "described", "bought"]
ANIMATE = [("teacher", "teachers"), ("doctor", "doctors"), ("student", "students"),
           ("friend", "friends"), ("neighbor", "neighbors")]
VERBS = [(" is", " are"), (" was", " were"), (" has", " have")]


def gen_t7(n, rng):
    """Concordancia con sujeto LEJOS del verbo y atractores de número opuesto.
    2 opciones: azar = 50%. Dos construcciones, mitad y mitad:
      - relativa:   'The key that the teachers found'                -> ' is'
      - doble prep: 'The key near the cabinets with the books'       -> ' is'
    """
    ex = []
    for i in range(n):
        subj, a1, a2 = rng.sample(NOUNS, 3)
        plural = i % 2 == 1                       # mitad singular, mitad plural
        s_w = subj[1] if plural else subj[0]
        opp = 0 if plural else 1                  # atractores con número opuesto
        if (i // 2) % 2 == 0:
            kind = "relative"
            agent = rng.choice([x for x in ANIMATE if x != subj])  # quien hace la acción
            prompt = f"The {s_w} that the {agent[opp]} {rng.choice(REL_VERBS)}"
        else:
            kind = "double_prep"
            p1, p2 = rng.sample(PREPS, 2)
            prompt = f"The {s_w} {p1} the {a1[opp]} {p2} the {a2[opp]}"
        sg, pl = rng.choice(VERBS)
        ans, wrong = (pl, sg) if plural else (sg, pl)
        ex.append(dict(task="t7_agreement", subj_plural=plural, kind=kind,
                       prompt=prompt, answer=ans, distractors=[wrong]))
    return ex


# ---------------------------------------------------------------------------
# T3: cerrar paréntesis  (estructura anidada sin sintaxis de código)
# ---------------------------------------------------------------------------
PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}


def gen_t3(n, rng, max_shortcut=0.25):
    """'( [ { } ]' -> ' )'. 4 cierres posibles: azar = 25%.

    Atajo a controlar: "cerrar el último símbolo de apertura que aparece".
    La respuesta correcta es la apertura NO cerrada más reciente (tope de la
    pila), que coincide con el atajo solo si la secuencia termina en apertura.
    Limitamos esa coincidencia a `max_shortcut` (25% = azar)."""
    ex, n_short = [], 0
    while len(ex) < n:
        length = rng.randint(6, 12)
        stack, seq = [], []
        for t in range(length):
            remaining = length - t
            can_close = len(stack) >= 2 or (len(stack) == 1 and remaining > 1)
            if stack and can_close and (len(stack) >= 3 or rng.random() < 0.5):
                seq.append(PAIRS[stack.pop()])
            else:
                o = rng.choice(list(PAIRS))
                stack.append(o)
                seq.append(o)
        if not stack:
            continue
        ans = PAIRS[stack[-1]]
        last_open = [c for c in seq if c in PAIRS][-1]
        shortcut = PAIRS[last_open] == ans
        if shortcut and n_short >= max_shortcut * n:
            continue
        n_short += shortcut
        ex.append(dict(task="t3_brackets", depth=len(stack), shortcut_ok=shortcut,
                       prompt=" ".join(seq), answer=f" {ans}",
                       distractors=[f" {c}" for c in PAIRS.values() if c != ans]))
    return ex


# ---------------------------------------------------------------------------
# T4: aritmética de un dígito  (control positivo de DM Mathematics)
# ---------------------------------------------------------------------------
T4_SHOTS = [(2, 5), (6, 1), (3, 3)]


def gen_t4(rng):
    """'3 + 4 =' -> ' 7', con 3 ejemplos resueltos FIJOS adelante (formato).
    Todas las sumas a + b con a, b en 0-9 salvo las de los ejemplos (97).
    Distractores: valores cercanos (a distancia 1-3), con la correcta en una
    posición al azar entre las 4 opciones ordenadas."""
    prefix = "".join(f"{a} + {b} = {a + b}\n" for a, b in T4_SHOTS)
    ex = []
    for a in range(10):
        for b in range(10):
            if (a, b) in T4_SHOTS:
                continue
            ans = a + b
            # la correcta ocupa cada posición (1.a a 4.a, ordenando las 4 opciones)
            # con igual frecuencia: así "elegir un valor del medio" no es un atajo
            while True:
                r = rng.randrange(4)
                below = sorted(rng.sample(range(1, 4), r)) if r else []
                above = sorted(rng.sample(range(1, 4), 3 - r)) if r < 3 else []
                if all(ans - d >= 0 for d in below):
                    break
            dist = [ans - d for d in below] + [ans + d for d in above]
            ex.append(dict(task="t4_arith", prompt=prefix + f"{a} + {b} =",
                           answer=f" {ans}",
                           distractors=[f" {x}" for x in dist]))
    return ex


# ---------------------------------------------------------------------------
# T5: conocimiento factual  (control negativo del lado de las tareas)
# ---------------------------------------------------------------------------
REGIONS = {
    "europe": {
        "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
        "Greece": "Athens", "Portugal": "Lisbon", "Ireland": "Dublin", "Norway": "Oslo",
        "Sweden": "Stockholm", "Finland": "Helsinki", "Denmark": "Copenhagen",
        "Poland": "Warsaw", "Austria": "Vienna", "Hungary": "Budapest",
        "Belgium": "Brussels", "Netherlands": "Amsterdam", "Czech Republic": "Prague",
        "Switzerland": "Bern", "Romania": "Bucharest", "Bulgaria": "Sofia",
        "Serbia": "Belgrade", "Croatia": "Zagreb", "Iceland": "Reykjavik", "Russia": "Moscow",
    },
    "americas": {
        "Argentina": "Buenos Aires", "Peru": "Lima", "Chile": "Santiago",
        "Colombia": "Bogota", "Venezuela": "Caracas", "Cuba": "Havana",
        "Mexico": "Mexico City", "Canada": "Ottawa", "Uruguay": "Montevideo",
        "Ecuador": "Quito", "Jamaica": "Kingston",
    },
    "asia_pacific": {
        "Japan": "Tokyo", "China": "Beijing", "India": "New Delhi", "Thailand": "Bangkok",
        "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Philippines": "Manila",
        "South Korea": "Seoul", "Afghanistan": "Kabul", "Pakistan": "Islamabad",
        "Australia": "Canberra", "New Zealand": "Wellington",
    },
    "africa_mideast": {
        "Egypt": "Cairo", "Kenya": "Nairobi", "Nigeria": "Abuja", "Turkey": "Ankara",
        "Iran": "Tehran", "Iraq": "Baghdad", "Saudi Arabia": "Riyadh", "Syria": "Damascus",
        "Lebanon": "Beirut", "Morocco": "Rabat", "Ethiopia": "Addis Ababa", "Ghana": "Accra",
    },
}
T5_TEMPLATES = ["The capital of {c} is", "The capital city of {c} is",
                "{c}'s capital city is"]


def gen_t5(rng):
    """Cada país con cada plantilla (59 x 3 = 177 ejemplos).
    Distractores: capitales de la MISMA región, para evitar el efecto techo."""
    ex = []
    for region in REGIONS.values():
        caps = list(region.values())
        for country, cap in region.items():
            for tpl in T5_TEMPLATES:
                others = rng.sample([c for c in caps if c != cap], 3)
                ex.append(dict(task="t5_factual", prompt=tpl.format(c=country),
                               answer=f" {cap}", distractors=[f" {o}" for o in others]))
    return ex


# ---------------------------------------------------------------------------
def build_all(out_dir="eval_sets", seed=0):
    """Genera todos los sets con semillas fijas y los guarda en JSONL.
    Los sets se commitean: son una variable FIJA del experimento."""
    rng = random.Random(seed)
    t2 = gen_t2(100, rng)
    # few-shot: mismos ejemplos de T2, con 3 ejemplos resueltos generados aparte
    prefix = t2_fewshot_prefix(random.Random(seed + 1000))
    t2_fs = [dict(e, task="t2_fewshot", prompt=prefix + e["prompt"]) for e in t2]
    t6 = gen_t6(200, rng)
    sets = {
        # diseño principal
        "t1_code": gen_t1(), "t3_brackets": gen_t3(200, rng), "t4_arith": gen_t4(rng),
        "t5_factual": gen_t5(rng), "t6_kv": t6, "t6_code": gen_t6_code(t6),
        "t7_agreement": gen_t7(200, rng),
        # exploratorio (resultado negativo: no mide rastreo en Pythia-160M)
        "t2_tracking": t2, "t2_fewshot": t2_fs,
    }
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for name, ex in sets.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for e in ex:
                f.write(json.dumps(e) + "\n")
        print(f"{name}: {len(ex)} ejemplos -> {out / f'{name}.jsonl'}")
    return sets


def load_task(name, eval_dir="eval_sets"):
    with open(Path(eval_dir) / f"{name}.jsonl") as f:
        return [json.loads(line) for line in f]