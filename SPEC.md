# Experiments Spec — ¿La geometría de los gradientes predice la transferencia entre tareas?

Receta del trabajo completo, en el orden en que se hizo. Cada paso dice qué config o
comando corre, qué produce, qué criterio se fijó antes de correrlo y qué dio. El código ya
existe en este repo y está probado; este documento no repite fórmulas que el código
implementa, salvo las que definen un criterio. La bitácora `EXPERIMENTOS.md` registra, con
fecha, cada decisión tomada antes de correr y cada resultado.

**Resultado principal** (figura `figuras/7_conclusion.png`). Con pasos de entrenamiento chicos (tasa 1e-7), el producto interno
entre la dirección que sigue Adam al entrenar con una tarea A (m/√v) y el gradiente de la
respuesta de otra tarea B predice el orden de cuánto ayuda A a B: Spearman medio por tarea
evaluada **0,63 en Pythia-160M y 0,65 en Pythia-410M**, contra 0,31–0,39 de una línea de base
por palabras compartidas (n-gramas), y se mantiene al estimar Adam con otros lotes (0,65 y
0,69). La predicción se degrada de a poco al subir la tasa: con 1e-6, la primera tasa en la que
el modelo gana aciertos, da 0,34 (apenas arriba de n-gramas, 0,28), y con 1e-5 cae a 0,13;
recalcularla a lo largo de un entrenamiento da entre 0,28 y 0,43 según la corrida, alrededor
de n-gramas. Sumar ε = 1e-3 a la división de Adam sube la predicción a 0,79 (160M, 1e-7), y
usada para elegir con qué tarea entrenar acierta la mejor en 7 de 10 casos.

## 0. Reglas generales

- **Modelos.** `EleutherAI/pythia-160m`, revisión `step143000`. Réplica con
  `EleutherAI/pythia-410m`, misma revisión. Cada corrida arranca de esos pesos con un estado
  de AdamW nuevo.
- **Gradientes.** Comprimidos con CountSketch (`src/sketch.py`, k = 16384, semilla 0), solo
  el grupo `body` (bloques transformer, sin embeddings). Conserva productos internos
  (coseno exacto 0,4092 contra comprimido 0,4084). No se cambia en ningún experimento.
- **Pérdida de una tarea.** −log p de la respuesta, solo sobre los tokens de la respuesta, en
  nats, promediada por ejemplo.
- **Entorno.** Python 3.12 con [uv](https://docs.astral.sh/uv/): `uv sync --python 3.12`
  (versiones fijadas en `uv.lock`). Todo se corre desde la raíz del repo.
- **Un comando por experimento.** Cada experimento es un archivo en `configs/`:
  ```bash
  uv run python -m tp_research lista
  uv run python -m tp_research run configs/<x>.yaml              # usa lo ya calculado
  uv run python -m tp_research run configs/<x>.yaml --no-cache   # recalcula todo
  ```
  Sin `--no-cache`, una etapa cuyas salidas ya existen no se corre: como `results/` está en
  el repo, cada config reproduce sus tablas en segundos sin GPU. Con `--no-cache` se
  recalcula y se compara contra lo guardado (tablas: igualdad exacta; pérdidas por ejemplo
  en GPU: 0,05 nats, porque fp16 en GPU no es determinista).
- **Cómputo.** Todo lo que entrena o calcula gradientes de tareas corre en Kaggle (2 × T4)
  con `scripts/kaggle_run/run.py` (arriba del archivo: `CONFIG`, `NO_CACHE`, etapas por
  GPU). Los análisis y los notebooks corren en una laptop.
- **Credenciales.** Kaggle lee su token de `~/.kaggle/access_token`. Nunca se copia al repo
  ni a un log.
- **Orden y ceguera.** Cada criterio se escribe en `EXPERIMENTOS.md` antes de correr el paso
  que lo evalúa, y no se cambia después de ver un resultado. Lo que se decide después de
  mirar se marca como exploratorio.
- **Signos.** Efecto = pérdida del original − pérdida del entrenado: **positivo = ayudó**.
  (Única excepción: `results/vs_original/` y `results/barrido/`, donde positivo = peor.)

## 1. Mapa del trabajo

| Fase | Pregunta | Dónde |
|---|---|---|
| 1. Subdominios (antecedente) | ¿El gradiente de un tipo de texto (arXiv, PubMed, matemática, Python) predice a qué tareas ayuda entrenar con ese texto? | §3; notebooks 1–3 |
| 2. Arreglar el entrenamiento | ¿Por qué entrenar empeoraba todo? ¿Funciona entrenar para el examen? | §4; notebook 4 |
| 3. Cordura | ¿El daño a otras tareas es un bug o es olvido? ¿Qué tasa usar? | §5; notebook 5 |
| 4. H3 entre tareas | ¿La geometría del modelo original predice cuánto ayuda practicar A a la tarea B? | §6–7; notebook 6 |
| 5. Adam y trayectoria | ¿Mejora la predicción con la dirección que sigue Adam? ¿Y con pasos grandes? | §8–9; notebook 7 |
| 6. Hasta dónde llega | ¿Depende de los lotes de Adam? ¿Qué pasa con 1e-6, LoRA y una tasa que baja a cero? ¿Por qué funciona Adam (ε)? ¿Sirve para elegir datos? | §10; notebook 8 |

## 2. Datos

### 2.1 Tareas evaluadas (en el repo)

`task_sets_v3/*.jsonl`: 10 tareas, hasta 500 ejemplos cada una, con campos `id, half,
prompt, answer` y, en opción múltiple, `options` (no se muestran en el prompt) y `correct`.
**Mitad A**: gradiente de evaluación de la tarea. **Mitad B**: medir efectos y aciertos.

| Tarea | Qué es | Ejemplos resueltos en el prompt | Aciertos |
|---|---|---|---|
| `sciq` | ciencia escolar, con párrafo de apoyo | 3 | 4 opciones |
| `arc_easy` | exámenes reales de ciencia, sin apoyo | 3 | 4 opciones |
| `pubmedqa` (`pqa_labeled`) | abstract médico → yes / no / maybe | 3 (uno de cada) | 3 opciones |
| `medmcqa` | exámenes de medicina | 3 | 4 opciones |
| `gsm8k` | matemática con solución paso a paso | 3 | número final (≈ 0% en 160M) |
| `aqua_rat` | matemática con opciones y razonamiento | 3 | 5 opciones |
| `humaneval`, `mbpp` | código Python | 0 | — (solo pérdida) |
| `hellaswag` | completar una situación | 0 | 4 finales |
| `lambada` | última palabra de un pasaje de novela | 0 | palabra exacta |

Aciertos de opción múltiple: se puntúa cada opción por su log-probabilidad después de
`Answer:` y gana la más probable (`src/aciertos.py`). v3 = prompts de v2 + campos para contar
aciertos + PubMedQA con ejemplos yes/no/maybe (`scripts/build_tareas_v3.py`, etapa
`tareas_v3` de `configs/gate.yaml`). **No se muestran las opciones en el prompt** (ver §4.4).

`task_sets/` (v2) y `task_sets_v1/` son las versiones de la fase 1.

### 2.2 Datos de entrenamiento (no están en el repo: `data/` pesa GB)

| Carpeta | Contenido | Script |
|---|---|---|
| `data/h3t/` | práctica de las 6 tareas de entrenamiento, formato de evaluación sin ejemplos resueltos, sin ejemplos que compartan un 13-grama con cualquier pregunta evaluada; secuencias de 512 tokens partidas en `_train` (entrenar), `_grad` (500, flecha de entrenamiento) y `_eval` (200, curva) | `scripts/prepare_h3t.py` (etapa `datos` de `configs/h3t.yaml`) |
| `data/gate/` | práctica de SciQ y ARC-Easy para la condición del issue | `scripts/prepare_gate.py` |
| `data/h3_50m/` | texto de los 4 subdominios (fase 1 y barrido) | `configs/datos_h3_50m.yaml` (necesita internet y un kernel de Kaggle para arXiv) |
| `data/cordura/` | texto general de entrenamiento para la mezcla (de `data/h3_50m`) | `scripts/prepare_cordura.py` |

Las 6 tareas de entrenamiento son las que tienen práctica suficiente: SciQ, PubMedQA
(`pqa_artificial`), MedMCQA, GSM8K, AQuA-RAT y HellaSwag. **Advertencia:** PubMed y el
snapshot de arXiv cambian con el tiempo; una descarga nueva no da los mismos documentos.

## 3. Fase 1: subdominios (antecedente)

Se mantiene porque H1 y H2 validan las herramientas (el sketch y la confiabilidad de las
flechas) que usa todo lo demás. La H3 de esta fase queda como exploratoria.

### 3.1 H1 — representatividad

```bash
python scripts/compute_sketches.py --verify
jupyter nbconvert --to notebook --execute --inplace notebooks/1_h1_representatividad.ipynb
```

Gradiente de 2000 documentos por subdominio (64–512 tokens, ventana al azar con semilla
fija); se parte cada subdominio en dos mitades de n documentos, 20 particiones por n.
**Criterio** (n = 1000 por mitad): (a) el peor coseno entre mitades de un mismo subdominio
supera al mejor coseno contra cualquier otro; (b) cada mitad identifica a su subdominio en
el 100% de las particiones. **Resultado: se cumple** (entre mitades 0,88–0,93, contra otros
≤ 0,80, identificación 100%). `results/h1/`.

### 3.2 H2 — alineación subdominio–tarea

```bash
python scripts/compute_task_sketches.py
jupyter nbconvert --to notebook --execute --inplace notebooks/2_h2_alineacion.ipynb
```

Alineación relativa corregida cos(g_T, g_D − c) / √(f_D · f_T) (`src/h2.py`). **Criterio:**
suma S de la alineación de las 8 tareas con su subdominio emparejado, contra las 2520
asignaciones posibles; p < 0,05. **Resultado: se cumple** (S = 0,534, p = 0,0036), pero solo
por el bloque formal (GSM8K, AQuA-RAT, HumanEval con Matemática/Python). `results/h2/`.

### 3.3 H3 con subdominios (exploratoria)

Continuar el preentrenamiento con texto de cada subdominio (2M, 20M y 50M tokens; lote 8,
tasa 2e-5) y comparar contra una condición `base`. ρ = 0,12 (2M), 0,56 (20M), 0,29 (50M):
inestable. Comparado contra el modelo original (`configs/h3_vs_original.yaml`), entrenar
empeoraba casi todas las tareas (50/50 celdas en 2M, 58/60 en 20M, 43/50 en 50M): la
pregunta medía "qué texto daña menos", no "qué texto ayuda". Esto motivó la fase 2.
Detalle en `notebooks/3_h3_subdominios.ipynb` y `EXPERIMENTOS.md`.

## 4. Fase 2: arreglar el entrenamiento (issue #4)

### 4.1 El problema (sin GPU)

`configs/h3_vs_original.yaml` → `results/vs_original/`. Además de empeorar todo, la pérdida en
texto reservado **subía** después del calentamiento y tardaba 1000–3000 pasos en volver: el
experimento de 2M (488 pasos) terminó entero adentro de esa subida.

### 4.2 Barrido de configuración

`configs/barrido.yaml` (~95 min en 2 × T4) → `results/barrido/`. 16 configuraciones
(tasa 1e-6, 3e-6, 1e-5, 2e-5 × lote 8 o 64 × calentamiento 200k o 1M tokens), 5M tokens de
texto general.

**Criterio:** la pérdida en texto reservado nunca supera la inicial en más de 0,002; entre
las que cumplen, la de menor pérdida final. **Resultado:** fallan solo las de lote 8 con
tasa ≥ 1e-5; ninguna de lote 64 sube. Elegida: **tasa 1e-5, lote 64 (8 × 8 por acumulación),
calentamiento 200k tokens**. Aun así el texto general no mejora las tareas (cambio medio
+0,07, peor), lo que lleva a entrenar con práctica de tareas.

### 4.3 Condición del issue: entrenar para el examen

`configs/gate.yaml` (~35 min) → `results/gate/`. Práctica de SciQ (2194 secuencias, 3 pasadas,
config del barrido). **Criterio:** más aciertos que el original en SciQ (mitad B), McNemar
exacto, p < 0,05. **Resultado: se cumple**, 80,8% → 89,6%, gana en 31 y pierde en 9,
p = 0,0007 (verificado desde cero con `--no-cache`; la primera corrida dio 92,0%). Efectos
secundarios: ayuda a ARC-Easy, daña PubMedQA (54,2% → 37,3%) y LAMBADA (34,8% → 20,0%).

### 4.4 Opciones visibles (exploratorio)

`configs/comparar_opciones.yaml` → `results/comparar_opciones/`. Mostrar las opciones en el
prompt baja ARC-Easy de 44,8% a 28,4% (p < 0,001) y no cambia MedMCQA. **Decisión:** no se
muestran.

## 5. Fase 3: cordura y elección de la tasa

| Config | Qué corre | Salida |
|---|---|---|
| `cordura.yaml` | tasa 0; texto general a 1e-6 y 1e-5; SciQ y GSM8K a 1e-7, 1e-6, 3e-6, 1e-5 | `results/cordura/` |
| `cordura_respuesta.yaml` | lo mismo con pérdida solo en la respuesta (`--answer-only`) | `results/cordura_respuesta/` |
| `cordura_mezcla.yaml` | lo mismo con 50% de texto general agregado (`--mix-text 0.5`) | `results/cordura_mezcla/` |
| `h3t_410m.yaml` (etapas de cordura) | SciQ y GSM8K a 1e-7 y 1e-6 con 410M | `results/cordura_410m/` |

Todas: 6582 secuencias, lote 64, calentamiento 200k. Análisis: `scripts/analyze_cordura.py
[--out <carpeta>]`. Medidas: `propia` (mejora de la tarea entrenada), `texto` (suba de
pérdida en texto general; positivo = olvido), `otras` (cambio medio en las otras 9 tareas).

**Criterios.** (1) Con tasa 0 ninguna pérdida cambia más de 1e-4. (2) Entrenar con texto
general a 1e-5 no sube el texto general más de 0,01. (3) Tasa elegida: la más alta en la que,
para SciQ y GSM8K, `propia` > 2 errores estándar y `texto` < 0,05.

**Resultados.** (1) y (2) se cumplen: no hay bug. El daño crece de forma ordenada con la tasa
(texto con SciQ: 0,00 → 0,06 → 0,17 → 0,43): es olvido. **Tasa elegida: 1e-7** (160M y 410M);
a esa tasa la tarea mejora en pérdida pero no en aciertos. Pérdida solo en la respuesta: no
sirve (en SciQ olvida más). Mezcla: pasa el criterio a 1e-5, pero el daño a las otras tareas
solo baja a 1/3–1/2 (queda la interferencia del formato `Answer:`).

## 6. Fase 4: H3 entre tareas

### 6.1 Diseño (igual en todos los regímenes)

- **Filas:** 6 tareas de entrenamiento (§2.2). **Columnas:** 10 tareas evaluadas (mitad B).
- **Entrenamiento:** una corrida por tarea A y semilla (0 y 1), 6582 secuencias de 512
  (≈ 3,4M tokens), lote 64, calentamiento 200k, AdamW (0,9; 0,95), weight decay 0,01,
  recorte 1,0, fp16. `scripts/gate.py --task <A> --n-seqs 6582 --data-dir data/h3t`.
- **Flecha de entrenamiento de A:** gradiente de la pérdida de lenguaje (todos los tokens) en
  las 500 secuencias `<A>_grad.npy`. **Flecha de evaluación de B:** gradiente de la pérdida
  de la respuesta en la mitad A de B. Las dos con el modelo original
  (`scripts/h3t_flechas.py`, salida `flechas.npz`, `confiabilidad.json`).
- **Predicción:** P[A, B] = ⟨flecha de entrenamiento de A, flecha de evaluación de B⟩
  (aproximación de primer orden: ΔL_B ≈ −η ⟨g_B, paso⟩). Se calcula antes de entrenar.
- **Efecto:** E[A, B] = pérdida de B en el original − en el entrenado con A (mitad B, solo
  respuesta, promedio de ejemplos y semillas).
- **Línea de base:** fracción de los 4-gramas de B presentes en los datos de A
  (`scripts/h3t_ngramas.py`, `prediccion_ngramas.csv`).

**Criterio principal** (`scripts/analyze_h3t.py`, función `within_column_test`). Para cada
columna B, Spearman entre P[·, B] y E[·, B] sobre las filas A ≠ B (5 o 6); se promedia sobre
las 10 columnas (ρ medio). Nula: permutar P dentro de cada columna, 20.000 veces. **Chequeo de
intervención:** entrenar con A mejora A a más de 2 errores estándar, en las 6. **Respaldada**
si ρ medio > 0, p < 0,05 y la intervención pasa. Secundarios: coseno, n-gramas, sin SciQ, sin
PubMedQA, aciertos, Spearman global.

### 6.2 Regímenes

| Config | Régimen | Salida |
|---|---|---|
| `h3t.yaml` | 160M, tasa 1e-5 (incluye datos, n-gramas y flechas) | `results/h3t/` |
| `h3t_lr1e-07.yaml` | 160M, tasa 1e-7 (reusa la predicción de `results/h3t`) | `results/h3t_lr1e-07/` |
| `h3t_mezcla.yaml` | 160M, tasa 1e-5 + 50% texto general | `results/h3t_mezcla/` |
| `h3t_410m.yaml` | 410M, tasa 1e-7, con sus propias flechas | `results/h3t_410m/` |

Cada corrida tarda ~9 min en una T4 (160M) y ~27 min (410M).

### 6.3 Resultados

| Régimen | Intervención | ρ medio (p) | n-gramas | Veredicto |
|---|---|---|---|---|
| 160M, 1e-5 | falla en PubMedQA | −0,05 (0,64) | 0,33 | no respaldada |
| **160M, 1e-7** | ok | **0,39 (0,005)** | 0,31 | **respaldada** |
| 160M, 1e-5 + mezcla | falla en PubMedQA | 0,17 (0,14) | 0,30 | no respaldada |
| 410M, 1e-7 | falla en MedMCQA | 0,43 (0,002) | 0,39 | réplica formal no cumplida |

PubMedQA falla porque su práctica (`pqa_artificial`) tiene 93% de "yes" y ningún "maybe".

## 7. Geometría contra n-gramas (sin GPU)

`python scripts/geometria_vs_ngramas.py` → `results/geometria_vs_ngramas.json`. **Criterio:**
Spearman parcial por columna de P con E descontando los n-gramas, promedio > 0 con p < 0,05
en 160M y 410M (tasa 1e-7). Secundario: ρ(P) − ρ(n-gramas) con IC 95% por bootstrap de
ejemplos. **Resultado: la geometría aporta** (parcial 0,47, p = 0,003; 0,30, p = 0,04), **pero
no predice claramente mejor** (diferencias +0,08 y +0,05, intervalos que incluyen 0).

## 8. Fase 5a: predicción con la dirección de Adam (resultado principal)

`configs/h3t_adam.yaml` (~20 min 160M, ~45 min 410M en una T4) → `results/h3t_adam/`.

- Para cada tarea A, con el modelo original y en fp32: gradiente promedio de 20 lotes de 64
  secuencias de `<A>_train.npy`; m = promedio, v = promedio de los cuadrados (lo que estima
  Adam con β2 = 0,95); **d_A = m/(√v + 1e-8)** (`scripts/h3t_flechas_adam.py`).
- P_adam[A, B] = ⟨d_A, flecha de evaluación de B⟩. **Control:** P_m con m sin dividir (mismos
  datos), para separar el efecto de Adam del cambio de datos. El weight decay se ignora: es
  igual para todas las A y no cambia el orden dentro de una columna.
- Se reusan los efectos ya medidos a 1e-7 (160M y 410M). No se entrena de nuevo.

**Criterio:** en los dos modelos, ρ(P_adam) > ρ original (0,39 y 0,43) con p < 0,05.
**Resultado: se cumple.**

| Predicción | 160M | 410M |
|---|---|---|
| Gradiente crudo | 0,39 | 0,43 |
| Control m (sin dividir por √v) | 0,39 | 0,49 |
| **Dirección de Adam** | **0,63 (p < 0,001)** | **0,65 (p < 0,001)** |
| n-gramas | 0,31 | 0,39 |

Adam − crudo: +0,24 [0,14; 0,37] y +0,22 [0,18; 0,26] (bootstrap). Parcial descontando
n-gramas: 0,72 y 0,69. En 160M toda la mejora viene de dividir por √v (el control no mejora).

**Con pasos grandes** (`python scripts/analyze_adam_1e5.py` → `resumen_1e-5.json`, sin GPU):
las mismas flechas contra los efectos a 1e-5 dan 0,13 (sin mezcla) y 0,22 (con mezcla),
debajo de n-gramas (0,33 y 0,30). **No predice.**

## 9. Fase 5b: flechas sobre una trayectoria común

`configs/h3t_trayectoria.yaml` y `configs/h3t_trayectoria_s1.yaml` (~2 h cada una) →
`results/h3t_trayectoria{,_s1}/`.

1. Corrida de referencia: las 6 tareas mezcladas en partes iguales (6582 secuencias), tasa
   1e-5, 102 pasos; pesos guardados en los pasos 25, 50, 75 y 102 (`scripts/trayectoria.py`).
2. En cada punto k ∈ {0, 25, 50, 75, 102}: dirección de Adam de cada A y flecha de evaluación
   de cada B, recalculadas con esos pesos.
3. P_tray[A, B] = Σ_k ⟨d_A^k, e_B^k⟩. Se contrasta con los efectos a 1e-5 (sin y con mezcla).

**Criterio:** en cada conjunto de efectos, p < 0,05 y ρ por encima de n-gramas.
**Resultado: parcial.** Semilla 0: 0,32 sin mezcla (empata con n-gramas 0,33) y 0,43 con mezcla
(p = 0,002). Réplica con semilla 1 (`scripts/compare_trayectoria_semillas.py`): 0,28 y 0,32;
se replica por poco con mezcla. Cada punto solo es muy irregular, y con 1e-5 el ruido de
estimar Adam con 20 lotes (0,06–0,08 en ρ) es del mismo tamaño que las diferencias.

**Semilla 0 repetida y flecha cruda recalculada** (`configs/h3t_trayectoria_crudas.yaml` →
`results/h3t_trayectoria_crudas/`; análisis `scripts/analyze_trayectoria_crudas.py`). Se vuelve a
correr la semilla 0 guardando también m (sin dividir por √v) en cada punto. **Criterio:** Adam
recalculada menos cruda recalculada > 0,10 con y sin mezcla: la mejora es de Adam; < 0,10 en los
dos: es de recalcular; un caso de cada lado: mixto. **Resultado: mixto** (+0,22 sin mezcla,
−0,05 con mezcla). Además, la misma corrida repetida dio 0,30 y 0,28 en vez de 0,32 y 0,43: la GPU
no reproduce bit a bit y eso alcanza para mover el resultado 0,15. De las tres corridas con
mezcla (0,43, 0,32, 0,28) solo la primera supera a n-gramas con claridad: **con pasos grandes
la trayectoria común no da un resultado estable.**

## 10. Fase 6: hasta dónde llega el resultado

Todo en 160M salvo donde se indica, con el diseño de §6.1 y las predicciones calculadas en el
modelo original. Criterios declarados en EXPERIMENTOS.md el 2026-12-04, antes de correr.

| Config / script | Pregunta | Criterio declarado | Resultado |
|---|---|---|---|
| `h3t_adam_s1.yaml` (160M y 410M) | ¿Depende de los 20 lotes de Adam? | con lotes de semilla 1, ρ > crudo y > n-gramas con p < 0,05 en los dos modelos | **se replica**: 0,65 y 0,69 (antes 0,63 y 0,65); Spearman 0,98 entre predicciones |
| `h3t_lr1e-06.yaml` | ¿Predice con una tasa en la que el modelo gana aciertos? | intervención ok; Adam p < 0,05 y > n-gramas | **se sostiene con reservas**: Adam 0,34 (p = 0,013) > n-gramas 0,28; SciQ 80,8% → 87,2%; falla la intervención de PubMedQA |
| `h3t_lora.yaml` (exploratorio) | ¿LoRA aprende sin alejarse? | se mira aprender, olvidar y ρ | **paso grande**: SciQ 90,8%, olvida 0,11–0,15 nats; Adam 0,07 < n-gramas 0,28 |
| `h3t_coseno.yaml` | ¿Bajar la tasa a cero conserva la predicción? | Adam p < 0,05 y > 0,34 por más de 0,05 | **no concluyente** (falla PubMedQA): Adam 0,42, SciQ 84,0% |
| `h3t_eps.yaml` | ¿Importa imitar el ε del optimizador? | con efectos de ε = 1e-3, flecha ε = 1e-3 > flecha ε = 1e-8 por más de 0,05 | **importa el ε, no copiarlo**: 0,79 contra 0,65, y también 0,79 contra 0,63 entrenando con ε = 1e-8 |
| `scripts/analyze_seleccion.py` (sin GPU) | ¿Sirve para elegir con qué tarea entrenar? | en 160M con 1e-7 y 1e-6, Adam mejor que el azar y que n-gramas | **sirve**: ganancia 0,87 (7/10 la mejor), 0,56 con 1e-6, 0,85 en 410M; en aciertos, menos de un punto |

Mirado después de ver el resultado (no declarado): la flecha con ε = 1e-3 mejora también en los
otros regímenes (1e-6: 0,34 → 0,47; tasa a cero: 0,42 → 0,56; 1e-5: 0,13 → 0,19).

## 11. Resultados esperados y obtenidos

| Pregunta | Esperado (declarado antes) | Obtenido |
|---|---|---|
| H1 | se cumple en los 4 subdominios | se cumple |
| H2 (subdominios) | p < 0,05 | p = 0,0036, solo el bloque formal |
| H3 subdominios | ρ > 0, p < 0,05 | 2M no, 20M sí, 50M no: exploratoria |
| Barrido | alguna config sin subida | lote 64; elegida 1e-5 / 64 / 200k |
| Condición del issue | aciertos SciQ > original, p < 0,05 | 80,8% → 89,6%, p = 0,0007 |
| Cordura: tasa 0 / texto | sin cambios / texto no empeora | se cumplen: no hay bug |
| Cordura: tasa | la más alta sin olvido | 1e-7 (160M y 410M) |
| H3 entre tareas, 1e-7 | ρ > 0, p < 0,05, intervención ok | 0,39, p = 0,005: respaldada |
| H3 entre tareas, 1e-5 (sin / con mezcla) | ídem | −0,05 / 0,17: no |
| Réplica 410M | ídem | 0,43, pero falla la intervención de MedMCQA |
| Geometría vs n-gramas | parcial > 0 en los dos modelos | 0,47 / 0,30: aporta, no es claramente mejor |
| **Adam** | ρ > crudo en los dos modelos | **0,63 / 0,65: mejora** |
| Adam con 1e-5 | p < 0,05 y > n-gramas | 0,13 / 0,22: no |
| Trayectoria con 1e-5 | p < 0,05 y > n-gramas | 0,32–0,43: parcial, se replica por poco |
| Trayectoria: Adam o recalcular | diferencia > 0,10 en los dos regímenes | +0,22 / −0,05: mixto; la repetición da 0,30 / 0,28 |
| Adam con otros lotes | ρ > crudo y > n-gramas | 0,65 / 0,69: se replica |
| Tasa 1e-6 | intervención ok, Adam > n-gramas | 0,34 > 0,28, falla PubMedQA: se sostiene con reservas |
| LoRA (exploratorio) | — | 0,07: se comporta como un paso grande |
| Tasa que baja a cero | Adam > 0,34 + 0,05 | 0,42, falla PubMedQA: no concluyente |
| ε de Adam | flecha ε = 1e-3 > ε = 1e-8 + 0,05 | 0,79 / 0,65 (y 0,79 / 0,63 con ε = 1e-8): importa |
| Elegir datos | mejor que azar y n-gramas | 0,87 / 0,56 contra 0,70 / 0,46: sirve |

**Conclusión.** La geometría de gradientes predice la transferencia entre tareas en el
régimen donde la aproximación de primer orden es válida (pasos chicos), siempre que la
dirección de A se calcule como la recorre Adam, y el resultado no depende de los lotes con que
se estima. La predicción se degrada de a poco a medida que el modelo se aleja del original: con
1e-6 todavía supera a n-gramas por poco, y con 1e-5 ni Adam ni recalcular sobre una trayectoria
común lo hacen de forma estable. Lo que importa de Adam es cómo repondera las coordenadas (ε =
1e-3 sube la predicción a 0,79). Sirve para elegir datos, aunque la ganancia en aciertos es chica.

## 12. Trampas conocidas

Cada fila costó un experimento. Quien rehaga el trabajo debería evitarlas desde el principio.

| Trampa | Síntoma | Qué hacer |
|---|---|---|
| Lote chico (8) con tasa alta | la pérdida sube después del calentamiento | lote 64 por acumulación |
| Comparar solo entre condiciones | "qué daña menos" en vez de "qué ayuda" | comparar siempre contra el modelo original |
| Mostrar las opciones en el prompt | un modelo de 160M acierta menos | puntuar opciones ocultas por log-probabilidad |
| Ejemplos resueltos todos "yes" en PubMedQA | el modelo se sesga a "yes" | un ejemplo por etiqueta |
| Práctica de PubMedQA `pqa_artificial` | 93% "yes": entrenar con PubMedQA empeora PubMedQA | reportarlo; un split balanceado evitaría la falla |
| Tasa 1e-5 con datos de una sola tarea | olvido: las otras tareas y el texto general empeoran | 1e-7 para medir transferencia sin olvido |
| Predecir con el gradiente crudo | ρ ≈ 0,4 | usar la dirección de Adam, m/√v |
| Estimar Adam con 20 lotes | con 1e-5, ρ se mueve 0,06–0,08 con otros lotes (con 1e-7, 0,02–0,03) | con pasos grandes, no interpretar diferencias de ese tamaño |
| Una sola corrida con pasos grandes | repetir la trayectoria con la misma semilla movió ρ de 0,43 a 0,28 | varias corridas antes de concluir |
| Datos de entrenamiento desbalanceados | PubMedQA falla la intervención en 1e-6, 1e-5, LoRA y tasa a cero | revisar las etiquetas de la práctica antes de entrenar |
| Reentrenar en GPU | no reproduce bit a bit (92,0% → 89,6%) | tolerancia de 0,05 nats; varias semillas |
| Pocas filas por columna (5–6) | cada Spearman individual es ruido | decidir con el promedio y la nula por permutación |

## 13. Contingencias de cómputo

| Qué falla | Cómo se detecta | Qué se hace |
|---|---|---|
| El kernel no encuentra el código | `glob` vacío en el log | `run.py` busca en `/kaggle/input` y descomprime si el dataset quedó como zip |
| Se corta la sesión de Kaggle | faltan `.npz` en `runs/` | volver a lanzar: lo hecho se saltea (cache) |
| Falta de memoria en la T4 | `OutOfMemoryError` | bajar el micro-lote y subir la acumulación (410M usa 4 × 16) |
| `GradScaler` falla con "unscale FP16 gradients" | error al primer paso | cargar el modelo en float32; el cálculo va en fp16 con autocast |
| La API de arXiv corta (error 429) | log de `fetch_*` | usar el snapshot de Kaggle (`scripts/kaggle_h3_50m/arxiv`) |
| La descarga de resultados se corta | falta un archivo (pasó con `410m/flechas_adam.npz`) | repetir `kaggle kernels output`; las tablas P alcanzan para el análisis |

## 14. Entregables

- `EXPERIMENTOS.md`: declaraciones y resultados, con fecha.
- `notebooks/`, numerados en orden de lectura: `1_h1_representatividad`, `2_h2_alineacion`,
  `3_h3_subdominios` (fase 1); `4_cambio_de_enfoque`, `5_cordura`, `6_entre_tareas`,
  `7_adam_y_trayectoria`, `8_hasta_donde_llega` (fases 2–6). Leen `results/` y corren sin GPU.
- `figuras/`: figuras para el informe (`uv run python scripts/figuras.py`).
  `7_conclusion.png` resume el trabajo: cada predicción en cada régimen (1e-7, 1e-6 y 1e-5),
  con intervalos del 95% y la banda de lo que da el azar. Es la figura 1 del informe y la del
  final del notebook 8.
- `informe/`: el informe (LaTeX, formato ACL; `informe/informe.pdf`).
- `docs/poster/`: el póster A0 (`poster.pdf`; se arma con `docs/poster/construir.py`, que
  verifica cada número contra `results/`).
- `results/`: tablas, resúmenes y pérdidas por ejemplo de cada experimento.
- `LITERATURA.md`: trabajos relacionados y caminos sin probar.
