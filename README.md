# TP de NLP (UdeSA): ¿la geometría de los gradientes predice la transferencia entre tareas?

Axel Fritz y Mateo Freire. Modelo: Pythia-160M (`EleutherAI/pythia-160m`, revisión
`step143000`), con réplica en Pythia-410M.

## El resultado en tres líneas

Entrenamos el modelo con práctica de una tarea A y medimos cuánto cambia otra tarea B. Antes de
entrenar, predecimos ese cambio con el producto interno entre la dirección en que se mueve el
modelo al entrenar con A y el gradiente de B. **Con pasos de entrenamiento chicos y usando la
dirección que realmente sigue Adam (m/√v), la predicción ordena bien la transferencia: Spearman
0,63 en 160M y 0,65 en 410M**, contra 0,31–0,39 de contar palabras compartidas (n-gramas), y casi
no cambia al estimar Adam con otros lotes (0,65 y 0,69). Al subir la tasa la predicción se degrada
de a poco: con 1e-6, donde el modelo ya gana aciertos, da 0,34 (apenas arriba de n-gramas), y con
1e-5 ya no les gana.

El informe está en [informe/informe.pdf](informe/informe.pdf) y el póster en
[docs/poster/poster.pdf](docs/poster/poster.pdf).

![Resultado principal](figuras/7_conclusion.png)

## Cómo leer el trabajo

Los notebooks cuentan la historia en orden. Leen los resultados guardados en `results/`, así que
corren en una laptop sin GPU.

| # | Notebook | Qué cuenta |
|---|---|---|
| 1 | [1_h1_representatividad](notebooks/1_h1_representatividad.ipynb) | El gradiente de un tipo de texto es una dirección estable |
| 2 | [2_h2_alineacion](notebooks/2_h2_alineacion.ipynb) | Esa dirección se alinea con las tareas de su dominio (solo en el bloque formal) |
| 3 | [3_h3_subdominios](notebooks/3_h3_subdominios.ipynb) | Entrenar con texto de un subdominio: resultados inestables (antecedente) |
| 4 | [4_cambio_de_enfoque](notebooks/4_cambio_de_enfoque.ipynb) | Por qué se cambió: entrenar empeoraba todo; barrido de configuración; entrenar con la tarea sí funciona |
| 5 | [5_cordura](notebooks/5_cordura.ipynb) | El daño a otras tareas no es un bug, es olvido; elección de la tasa |
| 6 | [6_entre_tareas](notebooks/6_entre_tareas.ipynb) | La H3 entre tareas: la geometría predice con pasos chicos (0,39–0,43) |
| 7 | [7_adam_y_trayectoria](notebooks/7_adam_y_trayectoria.ipynb) | **El resultado principal:** con la dirección de Adam sube a 0,63–0,65; qué pasa con pasos grandes |
| 8 | [8_hasta_donde_llega](notebooks/8_hasta_donde_llega.ipynb) | Hasta dónde llega: otros lotes, tasa 1e-6, LoRA, tasa que baja a cero, ε de Adam, elegir datos; resumen de todo el trabajo |
| 9 | [9_selector](notebooks/9_selector.ipynb) | TP de ingeniería, parte B: un selector de datos de entrenamiento y su validación |
| 10 | [10_antes_y_despues](notebooks/10_antes_y_despues.ipynb) | TP de ingeniería, parte A: seguir la recomendación (SciQ para ARC-Easy) y ver qué cambia, pregunta por pregunta |

Para el detalle:
- [EXPERIMENTOS.md](EXPERIMENTOS.md): bitácora con fecha. Antes de correr cada experimento se
  escribe ahí qué resultado cuenta como éxito; los resultados se agregan después.
- [SPEC.md](SPEC.md): receta de todo el trabajo (configs, criterios, resultados y trampas conocidas).
- [LITERATURA.md](LITERATURA.md): trabajos relacionados y caminos sin probar.
- [survey/main.pdf](survey/main.pdf): el survey (marco teórico e hipótesis iniciales).
- [figuras/](figuras/): figuras para el informe (`uv run python scripts/figuras.py`).

## Instalar

Hace falta [uv](https://docs.astral.sh/uv/). Las versiones quedan fijadas en `uv.lock`; torch y
transformers son las mismas que en Kaggle.

```bash
uv sync --python 3.12
```

## Un comando por experimento

Cada experimento es un archivo en `configs/` que dice cada etapa: qué comando corre, qué
archivos produce, si necesita GPU y cuánto tarda.

```bash
uv run python -m tp_research lista
uv run python -m tp_research run configs/gate.yaml               # reproduce las tablas desde lo ya calculado
uv run python -m tp_research run configs/gate.yaml --no-cache    # recalcula todo
uv run python -m tp_research run configs/gate.yaml --etapas tabla
```

**Sin `--no-cache`**, una etapa cuyos archivos ya existen no se vuelve a correr. Los resultados
están en el repo (`results/`, `task_sets*/`), así que en una laptop el comando reproduce las
tablas en segundos.

**Con `--no-cache`**, cada etapa se recalcula desde cero. Lo calculado antes se aparta (sufijo
`.cache`) y al final se compara contra lo nuevo, con la tolerancia que declara el config:
tablas y conjuntos de datos, igualdad exacta; pérdidas por ejemplo en GPU, 0,05 nats (fp16 en
GPU no es determinista).

| Config | Qué es | Notebook | GPU (T4) |
|---|---|---|---|
| `h3_vs_original.yaml` | Los 3 experimentos con subdominios contra el modelo original | 4 | — |
| `barrido.yaml` | Barrido de la configuración de entrenamiento (16 corridas de 5M tokens) | 4 | ~95 min en 2 × T4 |
| `gate.yaml` | Entrenar con SciQ y comparar aciertos contra el original | 4 | ~35 min |
| `comparar_opciones.yaml` | ¿Mostrar las opciones empeora al modelo? (exploratorio) | 4 | ~4 min |
| `cordura.yaml` | Tasa 0, texto general y escalera de tasas | 5 | ~70 min en 2 × T4 |
| `cordura_respuesta.yaml` | Escalera con pérdida solo en la respuesta | 5 | sí |
| `cordura_mezcla.yaml` | Escalera con 50% de texto general | 5 | sí |
| `h3t.yaml` | H3 entre tareas, tasa 1e-5 (incluye datos, flechas y n-gramas) | 6 | sí (~9 min por entrenamiento) |
| `h3t_lr1e-07.yaml` | H3 entre tareas, tasa 1e-7 | 6 | sí (~9 min por entrenamiento) |
| `h3t_mezcla.yaml` | H3 entre tareas, tasa 1e-5 + 50% texto general | 6 | sí |
| `h3t_410m.yaml` | Réplica con Pythia-410M (y su escalera de cordura) | 5, 6 | sí (~27 min por entrenamiento) |
| `h3t_adam.yaml` | Predicción con la dirección de Adam (160M y 410M) | 7 | ~17 + 46 min |
| `h3t_trayectoria.yaml`, `h3t_trayectoria_s1.yaml` | Flechas sobre una trayectoria común (2 semillas) | 7 | ~1,6–2 h cada una |
| `datos_h3_50m.yaml` | Texto de los 4 subdominios (`data/h3_50m`) | — | sin GPU, ~3–4 h e internet |

Análisis sin config (sin GPU): `scripts/geometria_vs_ngramas.py`, `scripts/analyze_adam_1e5.py`,
`scripts/compare_trayectoria_semillas.py`, `scripts/figuras.py`.

## Selector de datos (TP de ingeniería)

Dada una tarea objetivo, ordena las tareas candidatas para entrenar según la predicción de la
geometría (Pythia-160M) y muestra lo que se midió al entrenar. Criterios y validación en
[INGENIERIA.md](INGENIERIA.md); la historia, en los notebooks 9 (selector) y 10 (antes y después).

```bash
python -m tp_research elegir --objetivo arc_easy            # ranking (ε = 1e-3, tasa 1e-7)
python -m tp_research validar                               # cuánto acierta, por régimen
python scripts/ejemplo_arc_easy_train.py data/selector/arc_easy_train.jsonl
python -m tp_research agregar candidata arc_easy_train data/selector/arc_easy_train.jsonl
python scripts/selector_pagina.py                           # rearma docs/selector/index.html
python scripts/verificar_selector.py                        # chequea V1, V2 y la predicción
python scripts/validar_v3.py --calcular                     # V3: flechas de la laptop contra Kaggle
python scripts/antes_despues.py                             # parte A: ARC-Easy antes y después de SciQ
```

Las páginas `docs/selector/index.html` y `docs/antes_despues/index.html` se abren directo en el
navegador. Agregar una tarea corre el modelo (CPU, MPS o CUDA): una candidata de unas 2000
preguntas tarda unos 7 minutos en una Mac M4.

## Demo en vivo (AI Fest)

Una página local para probar el selector. Corre en la laptop, en CPU, sin GPU ni internet una vez
bajado el modelo (la primera vez descarga Pythia-160M, unos 300 MB).

```bash
uv run python demo/servidor.py          # abre http://localhost:8000 en el navegador
```

Tiene tres pestañas:
- **Probá con tu tarea**: escribís preguntas con su respuesta (`pregunta | respuesta`, en inglés) y
  el selector recomienda con cuál de las 6 tareas entrenar. Calcula el gradiente de esas respuestas
  en Pythia-160M en el momento (2 o 3 segundos para 8 preguntas).
  Con "Entrenar y comparar" entrena el modelo unos segundos con la recomendada y con la última
  (10 pasos, tasa 3e-6) y muestra cuánto más seguro quedó de esas respuestas. Necesita
  `data/h3t/*_train.npy` (se crean con `scripts/prepare_h3t.py`); tarda unos 25 segundos en una Mac M4.
- **Tareas conocidas**: para las 10 tareas evaluadas, el ranking predicho al lado del efecto que se
  midió al entrenar.
- **Antes y después**: ARC-Easy antes y después de entrenar con la tarea recomendada (SciQ), pregunta
  por pregunta.

## Correr en Kaggle

1. Subir el repo como dataset privado (`kaggle datasets create -p <carpeta> --dir-mode zip`).
2. Si el experimento entrena con texto general, agregar también el dataset con `data/h3_50m`.
3. Usar `scripts/kaggle_run/run.py` como kernel, con GPU T4 × 2 e internet. Arriba del archivo
   se elige el config (`CONFIG`), si se recalcula todo (`NO_CACHE`) y las etapas de cada GPU
   (`GPU0`, `GPU1`).
4. El kernel deja `results/` en su salida. Al bajarla, la comparación con lo cacheado está en el
   log.

Los kernels que se usaron en cada experimento están en `scripts/kaggle_*`.

## Qué no es reproducible tal cual

- **Los tres experimentos con subdominios (2M, 20M, 50M) quedan como exploratorios.** Sus tablas
  se recalculan desde las pérdidas por ejemplo de `results/h3*/runs`, pero no se vuelven a
  entrenar.
- **Los textos de entrenamiento (`data/`) no están en el repo** (pesan GB). Se recrean con
  `scripts/fetch_*` y `scripts/prepare_*`. PubMed y el snapshot de arXiv cambian con el tiempo,
  así que una descarga nueva no da exactamente los mismos documentos.
- **Reentrenar en GPU no reproduce bit a bit** (por ejemplo, la condición del issue dio 92,0% y
  89,6% con la misma semilla). Las conclusiones no cambian.

## Estructura

| Carpeta | Contenido |
|---|---|
| `notebooks/` | la historia, en orden (1–8) |
| `results/` | tablas, resúmenes y pérdidas por ejemplo de cada experimento |
| `figuras/` | figuras para el informe |
| `informe/` | el informe (LaTeX, formato ACL) y su PDF |
| `docs/poster/` | el póster A0 y el script que lo arma (`construir.py`) |
| `configs/`, `tp_research/` | un archivo por experimento y el comando que los corre |
| `src/` | código común: sketch de gradientes, tareas, entrenamiento, aciertos |
| `scripts/` | un script por paso; `scripts/kaggle_*` son los kernels de Kaggle |
| `task_sets_v3/` | las 10 tareas evaluadas (enfoque nuevo) |
| `task_sets/`, `task_sets_v1/` | versiones de las tareas de la fase de subdominios |

Por fase: la de subdominios usa `src/h1.py`, `src/h2.py`, `src/h3*.py`, `scripts/*h3*` (sin `h3t`),
`scripts/fetch_*`, `scripts/compute_*sketches.py`; el enfoque nuevo usa `src/entrenamiento.py`,
`src/aciertos.py`, `src/tareas_v3.py`, `scripts/gate.py`, `scripts/*cordura*`, `scripts/*h3t*`,
`scripts/*adam*`, `scripts/*trayectoria*` y `scripts/geometria_vs_ngramas.py`.
