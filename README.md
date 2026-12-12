# Trabajos prácticos de NLP (UdeSA): TP científico y TP de ingeniería

**Axel Fritz y Mateo Freire.**

Este repositorio contiene **los dos trabajos prácticos**. Comparten modelo, código y resultados,
porque el segundo usa lo que descubrió el primero:

| | TP científico | TP de ingeniería |
|---|---|---|
| **Qué es** | Una investigación: antes de entrenar un modelo con una tarea, ¿se puede predecir qué otras tareas van a mejorar? | Una herramienta: decís en qué querés que mejore el modelo y te recomienda con qué datos entrenarlo |
| **Qué mirar** | [informe.pdf](informe.pdf) y [poster.pdf](poster.pdf) | **[La demo, que corre en tu computadora](#correr-la-demo)** |
| **Para ver cómo se hizo** | Notebooks [1 a 8](#notebooks-del-tp-científico) | Notebooks [9 y 10](#notebooks-del-tp-de-ingeniería) |
| **En este README** | [TP científico](#tp-científico) | [TP de ingeniería](#tp-de-ingeniería) |

Qué carpeta corresponde a cada uno está en [Qué archivo es de cada TP](#qué-archivo-es-de-cada-tp).

---

# TP de ingeniería

## Qué es

Si querés que un modelo de lenguaje mejore en algo, tenés que elegir con qué datos entrenarlo.
Probar uno por uno es lento y necesita GPU. Este TP es un **selector de datos**: a partir de
unas pocas preguntas con su respuesta, recomienda con cuál de 6 conjuntos de datos conviene
entrenar, **sin entrenar nada**.

Cómo funciona, en tres pasos:

1. **Tus preguntas.** Calcula hacia dónde habría que mover los parámetros del modelo (Pythia-160M)
   para que responda mejor esas preguntas. Es una dirección, una "flecha". Tarda 1 o 2 segundos.
2. **Los datos.** Para cada conjunto de datos ya está calculado hacia dónde mueve al modelo
   entrenar con él.
3. **La recomendación.** Compara las flechas. El conjunto cuya flecha más coincide con la de tus
   preguntas es el recomendado.

Que esa comparación predice qué entrenamiento ayuda es el resultado del TP científico. Lo propio del
TP de ingeniería es convertirlo en algo que se puede usar:

- **[La demo](demo/)**: una página para probar el selector con temas armados o con preguntas
  propias. Después entrena el modelo en el momento para ver si la recomendación se cumple.
- **[El selector](src/selector.py)**: la biblioteca y los comandos de terminal, que también permiten
  [agregar tareas nuevas](#otras-formas-de-usar-el-selector).
- **La validación**: contra entrenamientos ya hechos con cada conjunto de datos, el selector
  acierta el mejor en 8 de 10 tareas (con pasos de entrenamiento chicos; en 5 de 10 con pasos
  intermedios). Los criterios se escribieron antes de medir y están en
  los [notebooks 9 y 10](#notebooks-del-tp-de-ingeniería), incluidos los que no se cumplieron.

## Correr la demo

**Qué hace falta:** una computadora con 8 GB de memoria o más, unos 2 GB de disco (más en Linux,
donde PyTorch incluye las librerías para GPU) e internet la primera vez. **No hace falta GPU** ni
tener Python instalado.

**1. Instalá [uv](https://docs.astral.sh/uv/getting-started/installation/)**, que se encarga de
Python y de las dependencias. Después cerrá la terminal y abrí una nueva.

```bash
# Mac o Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Bajá el repositorio y entrá a la carpeta.**

```bash
git clone https://github.com/mateofreire/TP_NLP.git
cd TP_NLP
```

Sin git: en GitHub, botón verde **Code → Download ZIP**, descomprimilo y abrí la terminal en esa
carpeta.

**3. Instalá las dependencias** (una sola vez).

```bash
uv sync --python 3.12
```

**4. Corré la demo.**

```bash
uv run python demo/servidor.py
```

Se abre sola en el navegador; si no, entrá a **http://localhost:8000**. La primera vez descarga el
modelo (unos 620 MB) y la pantalla de carga queda esperando hasta que termine. Las siguientes
arranca en unos segundos y no necesita internet. Para cerrarla: **Ctrl+C** en la terminal.

### Qué probar

![La demo: la flecha de las preguntas y las de los 6 conjuntos de datos](demo/captura.png)

1. **Elegí un tema.** Recomendamos empezar por **Ciencias**, donde el resultado se ve más claro.
2. Tocá **¿Con qué entreno?** La flecha azul son tus preguntas. La verde fuerte es el conjunto de
   datos recomendado; las verdes claras también ayudarían; las naranjas ayudarían menos o
   empeorarían.
3. Tocá **Entrenar y comparar**. Entrena el modelo de verdad dos veces, con el conjunto recomendado
   y con el último de la lista, y muestra cuánto más seguro queda de tus respuestas con cada uno.
   Dura unos 45 segundos. En Ciencias da alrededor de 2,3× contra 1,1×.
4. Probá **Las mías** con tus preguntas: en inglés, con respuestas cortas y al menos dos.

Es un entrenamiento de segundos con un modelo chico, hecho para mostrar la idea. Con temas que no se
parecen a ninguno de los 6 conjuntos de datos la diferencia es chica y a veces sale al revés. La
evidencia de que el selector funciona es la validación del
[notebook 9](notebooks/9_selector.ipynb). Qué calcula exactamente la demo y cómo leer sus números está en
[demo/COMO_FUNCIONA.md](demo/COMO_FUNCIONA.md).

### Si algo falla

| Qué pasa | Qué hacer |
|---|---|
| `uv: command not found` o "no se reconoce" | Cerrá la terminal y abrí una nueva después de instalar uv |
| "El puerto 8000 está ocupado" | `uv run python demo/servidor.py --puerto 8001` y entrá a http://localhost:8001 |
| "no se pudo desplegar Pythia-160M" | Falló la descarga del modelo: revisá la conexión y volvé a correr el comando |
| Va muy lento | Cerrá otros programas: usa hasta unos 4,5 GB de memoria |

La probamos en Mac (con GPU y simulando no tenerla, donde el entrenamiento tarda el doble). En
Windows y Linux usa las mismas dependencias, pero no la probamos.

## Notebooks del TP de ingeniería

Se pueden leer en GitHub, con los resultados ya a la vista. Para ejecutarlos (tardan segundos), con las
dependencias ya instaladas (pasos 1 a 3 de [Correr la demo](#correr-la-demo)):

```bash
uv run jupyter lab notebooks
```

| # | Notebook | Qué cuenta |
|---|---|---|
| 9 | [9_selector](notebooks/9_selector.ipynb) | Cómo se armó el selector de datos, cómo se validó y qué decisiones tiene la demo |
| 10 | [10_antes_y_despues](notebooks/10_antes_y_despues.ipynb) | Seguir una recomendación (entrenar con SciQ para mejorar en ARC-Easy) y ver qué cambia, pregunta por pregunta |

## Otras formas de usar el selector

Desde la terminal, con las dependencias ya instaladas:

```bash
uv run python -m comandos elegir --objetivo arc_easy   # con qué entrenar para mejorar en ARC-Easy
uv run python -m comandos validar                      # cuánto acierta el selector
uv run python scripts/verificar_selector.py            # chequea que la validación se reproduce
```

Para ARC-Easy, el primero del ranking es `arc_easy_train`: un conjunto que agregamos como ejemplo y
con el que no entrenamos. De los 6 originales, el primero es SciQ.

Agregar un conjunto de datos propio (este ejemplo baja las preguntas de ARC-Easy; tarda unos 7
minutos en una Mac M4):

```bash
uv run python scripts/ejemplo_arc_easy_train.py data/selector/arc_easy_train.jsonl
uv run python -m comandos agregar candidata arc_easy_train data/selector/arc_easy_train.jsonl
```

También hay dos páginas que se abren directo en el navegador, sin instalar nada (hay que
descargarlas, GitHub no las muestra):
[results/selector/index.html](results/selector/index.html), con el ranking predicho contra lo medido
para 10 tareas, y [results/antes_despues/index.html](results/antes_despues/index.html), con el antes
y después del notebook 10. Se rearman con `scripts/selector_pagina.py` y `scripts/antes_despues.py`.

---

# TP científico

## La pregunta y el resultado

**¿La geometría de los gradientes predice la transferencia entre tareas?** Todo con Pythia-160M
(`EleutherAI/pythia-160m`, revisión `step143000`) y réplica en Pythia-410M.

Entrenamos el modelo con práctica de una tarea A y medimos cuánto cambia otra tarea B. Antes de
entrenar, predecimos ese cambio con el producto interno entre la dirección en que se mueve el
modelo al entrenar con A y el gradiente de B. **Con pasos de entrenamiento chicos y usando la
dirección que realmente sigue Adam (m/√v), la predicción ordena bien la transferencia: Spearman
0,63 en 160M y 0,65 en 410M**, contra 0,31–0,39 de contar palabras compartidas (n-gramas), y casi
no cambia al estimar Adam con otros lotes (0,65 y 0,69). Al subir la tasa la predicción se degrada
de a poco: con 1e-6, donde el modelo ya gana aciertos, da 0,34 (apenas arriba de n-gramas), y con
1e-5 ya no les gana.

El trabajo completo está en **[informe.pdf](informe.pdf)** y resumido en **[poster.pdf](poster.pdf)**.

![Resultado principal](results/figuras/7_conclusion.png)

## Notebooks del TP científico

Cuentan la historia completa, en orden, y se pueden leer en GitHub con los resultados ya a la vista.

**Los 10 notebooks se pueden ejecutar** en una laptop, sin GPU y sin bajar nada más que el repo:

```bash
uv sync --python 3.12      # una sola vez
uv run jupyter lab notebooks
```

Leen los resultados guardados en `results/` y con eso rehacen las tablas, las figuras y los veredictos. Lo
que no repiten es el cálculo de gradientes ni el entrenamiento, que se hicieron una vez y se pueden
rehacer con los comandos de [Reproducir los experimentos](#reproducir-los-experimentos).

La mayoría tarda segundos; el 6 tarda unos 3 minutos y el 8, unos 6.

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

Para el detalle:
- [EXPERIMENTOS.md](EXPERIMENTOS.md): bitácora con fecha. Antes de correr cada experimento se
  escribe ahí qué resultado cuenta como éxito; los resultados se agregan después.
- [SPEC.md](SPEC.md): receta de todo el trabajo (configs, criterios, resultados y trampas conocidas).
- [survey.pdf](survey.pdf): el survey (marco teórico e hipótesis iniciales).

## Reproducir los experimentos

Se instala igual que la demo (pasos 1 a 3 de [Correr la demo](#correr-la-demo)). Las versiones quedan
fijadas en `uv.lock`; torch y transformers son las mismas que en Kaggle.

### Un comando por experimento

Cada experimento es un archivo en `configs/` que dice cada etapa: qué comando corre, qué
archivos produce, si necesita GPU y cuánto tarda.

```bash
uv run python -m comandos lista
uv run python -m comandos run configs/gate.yaml               # reproduce las tablas desde lo ya calculado
uv run python -m comandos run configs/gate.yaml --no-cache    # recalcula todo
uv run python -m comandos run configs/gate.yaml --etapas tabla
```

**Sin `--no-cache`**, una etapa cuyos archivos ya existen no se vuelve a correr. Los resultados
están en el repo (`results/`, `tareas/`), así que en una laptop el comando reproduce las
tablas en segundos.

Hay dos excepciones, porque `data/` no está en el repo:

- `cordura.yaml`, `cordura_mezcla.yaml` y `cordura_respuesta.yaml` empiezan por preparar los textos de
  entrenamiento. Para usar solo lo ya calculado, agregar `--etapas analisis`.
- `datos_h3_50m.yaml` solo baja datos, así que no tiene resultados guardados para mostrar.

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
| `h3t_trayectoria_crudas.yaml` | Repite la trayectoria guardando también las flechas crudas | 7, 8 | ~2,3 h |
| `h3t_adam_s1.yaml` | Réplica de la predicción de Adam con otros lotes (160M y 410M) | 8 | ~20 + 45 min |
| `h3t_lr1e-06.yaml` | H3 entre tareas, tasa 1e-6 | 8 | sí (~9 min por entrenamiento) |
| `h3t_lora.yaml` | H3 entre tareas, entrenando con LoRA | 8 | sí (~9 min por entrenamiento) |
| `h3t_coseno.yaml` | H3 entre tareas, tasa que baja a cero | 8 | sí (~9 min por entrenamiento) |
| `h3t_eps.yaml` | H3 entre tareas con ε = 1e-3 en Adam, y flechas con varios ε | 8 | sí (~9 min por entrenamiento, más ~20 de flechas) |
| `datos_h3_50m.yaml` | Texto de los 4 subdominios (`data/h3_50m`) | — | sin GPU, ~3–4 h e internet |

Análisis sin config (sin GPU): `scripts/geometria_vs_ngramas.py`, `scripts/analyze_adam_1e5.py`,
`scripts/compare_trayectoria_semillas.py`, `scripts/figuras.py`.

### Correr en Kaggle

1. Subir el repo como dataset privado (`kaggle datasets create -p <carpeta> --dir-mode zip`).
2. Si el experimento entrena con texto general, agregar también el dataset con `data/h3_50m`.
3. Usar `scripts/kaggle_run/run.py` como kernel, con GPU T4 × 2 e internet. Arriba del archivo
   se elige el config (`CONFIG`), si se recalcula todo (`NO_CACHE`) y las etapas de cada GPU
   (`GPU0`, `GPU1`).
4. El kernel deja `results/` en su salida. Al bajarla, la comparación con lo cacheado está en el
   log.

Los kernels que se usaron en cada experimento están en `scripts/kaggle_*`.

### Qué no es reproducible tal cual

- **Los tres experimentos con subdominios (2M, 20M, 50M) quedan como exploratorios.** Sus tablas
  se recalculan desde las pérdidas por ejemplo de `results/h3*/runs`, pero no se vuelven a
  entrenar.
- **Los textos de entrenamiento (`data/`) no están en el repo** (pesan GB). Se recrean con
  `scripts/fetch_*` y `scripts/prepare_*`. PubMed y el snapshot de arXiv cambian con el tiempo,
  así que una descarga nueva no da exactamente los mismos documentos.
- **Reentrenar en GPU no reproduce bit a bit** (por ejemplo, la condición del issue dio 92,0% y
  89,6% con la misma semilla). Las conclusiones no cambian.

---

# Qué archivo es de cada TP

| Archivo o carpeta | TP | Contenido |
|---|---|---|
| `demo/` | **Ingeniería** | la demo: servidor, página y los textos con los que entrena |
| `src/selector.py` | **Ingeniería** | el selector de datos |
| `comandos/` (`elegir`, `validar`, `agregar`) | **Ingeniería** | los comandos del selector |
| `scripts/selector_pagina.py`, `antes_despues.py`, `verificar_selector.py`, `validar_v3.py`, `ejemplo_arc_easy_train.py` | **Ingeniería** | páginas, validación y ejemplo |
| `results/selector/`, `results/antes_despues/` | **Ingeniería** | sus resultados y las dos páginas |
| `notebooks/9_…` y `10_…` | **Ingeniería** | cómo se hizo |
| `informe.pdf`, `poster.pdf` | Científico | las versiones finales |
| `survey.pdf` | Científico | el survey (marco teórico e hipótesis iniciales) |
| `notebooks/1_…` a `8_…` | Científico | la historia completa |
| `EXPERIMENTOS.md`, `SPEC.md` | Científico | bitácora y receta |
| `configs/`, `comandos/` (`lista`, `run`) | Científico | un archivo por experimento y el comando que los corre |
| el resto de `src/`, `scripts/` y `results/` | Científico | código y resultados de los experimentos |
| `tareas/v3/` | Científico | las 10 tareas evaluadas (`tareas/v2/` y `tareas/v1/` son versiones anteriores) |

El TP de ingeniería usa del científico el cálculo de gradientes (`src/sketch.py`), las flechas ya
calculadas y los efectos medidos (`results/h3t*`).

Código del TP científico por fase: la de subdominios usa `src/h1.py`, `src/h2.py`, `src/h3*.py`, `scripts/*h3*` (sin `h3t`),
`scripts/fetch_*`, `scripts/compute_*sketches.py`; el enfoque nuevo usa `src/entrenamiento.py`,
`src/aciertos.py`, `src/tareas_v3.py`, `scripts/gate.py`, `scripts/*cordura*`, `scripts/*h3t*`,
`scripts/*adam*`, `scripts/*trayectoria*` y `scripts/geometria_vs_ngramas.py`.
