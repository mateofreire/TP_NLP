"""Generadores de tareas sintéticas (T1, T2, T5).

Cada ejemplo es un dict con:
  - task:        nombre de la tarea
  - prompt:      texto que ve el modelo
  - answer:      continuación correcta (con espacio inicial si corresponde)
  - distractors: 3 continuaciones incorrectas -> 4 opciones, azar = 25%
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


def gen_t2(n, rng, max_last=0.25):
    """1 objeto, 1-2 traspasos y 1-2 oraciones de relleno. Se pregunta quién lo tiene.

    Controles anti-atajo:
    - Las 4 personas se presentan al inicio: respuesta y distractores aparecen
      siempre, así "elegir un nombre mencionado" vale 25% (azar).
    - Las oraciones de relleno mencionan personas sin mover el objeto, y la
      coincidencia "respuesta = último nombre" se limita a `max_last` (25%).
    """
    ex, n_last = [], 0
    while len(ex) < n:
        people = rng.sample(NAMES, 4)
        item = f"{rng.choice(COLORS)} {rng.choice(OBJECTS)}"
        intro = rng.sample(people, 4)
        holder = rng.choice(people)
        story = [f"{intro[0]}, {intro[1]}, {intro[2]} and {intro[3]} are in a room.",
                 f"{holder} has the {item}."]
        events = []
        for _ in range(rng.randint(1, 2)):
            new = rng.choice([p for p in people if p != holder])
            events.append(f"{holder} gives the {item} to {new}.")
            holder = new
        for _ in range(rng.randint(1, 2)):
            x, y = rng.sample(people, 2)
            events.insert(rng.randint(0, len(events)), rng.choice(FILLERS).format(a=x, b=y))
        story += events
        text = " ".join(story)
        last = [w.strip(".,") for w in text.split() if w.strip(".,") in people][-1]
        is_last = holder == last
        if is_last and n_last >= max_last * n:
            continue  # cupo de "respuesta = último nombre" lleno: descartar
        n_last += is_last
        ex.append(dict(task="t2_tracking",
                       prompt=text + f"\nQuestion: Who has the {item}?\nAnswer:",
                       answer=f" {holder}",
                       distractors=[f" {p}" for p in people if p != holder]))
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
def build_all(out_dir="eval_sets", seed=0, n_t2=300):
    """Genera los tres sets con semilla fija y los guarda en JSONL.
    Los sets se commitean: son una variable FIJA del experimento."""
    rng = random.Random(seed)
    sets = {"t1_code": gen_t1(), "t2_tracking": gen_t2(n_t2, rng), "t5_factual": gen_t5(rng)}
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