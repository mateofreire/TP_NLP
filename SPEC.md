# Experiments Spec — ¿La geometría de los gradientes predice la transferencia entre dominios?

Receta ejecutable. Cada paso dice qué comando correr, qué archivo produce y
cómo comprobar que salió bien. El código ya existe en este repo y está probado; este
documento no repite fórmulas que el código implementa, salvo las que definen un
criterio. La bitácora `EXPERIMENTOS.md` registra, con fecha, cada decisión tomada antes
de correr.

## 0. Reglas generales

- **Pregunta.** Si el gradiente promedio de un subdominio de texto D apunta en la misma
  dirección que el gradiente de una tarea T, ¿entrenar Pythia-160M con más de D mejora
  más a T? Se responde en tres pasos: H1 (el gradiente de un subdominio es una
  dirección estable), H2 (esa dirección se alinea con las tareas de su dominio) y H3
  (la alineación predice la mejora medida al entrenar).
- **Modelo.** `EleutherAI/pythia-160m`, revisión `step143000`, cargado en float32.
- **Gradientes.** Comprimidos con CountSketch (proyección aleatoria a k = 16384
  coordenadas, semilla 0), solo el grupo `body` (bloques transformer, sin embeddings).
- **Semillas.** Datos: 0. Entrenamiento: 0, 1, 2.
- **Entorno.** Python 3.12. `pip install -r requirements.txt`. Todos los comandos se
  corren desde la raíz del repo.
- **Credenciales.** Kaggle lee su token de `~/.kaggle/access_token`. Nunca se copia al
  repo ni a un log.
- **Cómputo.** H1, H2 y H3 (primer experimento) entran en una Mac con MPS o una GPU
  cualquiera. H3 (segundo experimento) necesita GPU: se corre en Kaggle (2 × T4).
- **Orden y ceguera.** Cada criterio se escribe en `EXPERIMENTOS.md` antes de correr el
  paso que lo evalúa. Nada de lo que sigue se cambia después de ver un efecto: ni el
  predictor, ni el criterio, ni los hiperparámetros, ni qué tareas o semillas se usan.
- **Si un archivo de salida ya existe, el script lo saltea.** Para rehacer un paso,
  borrar su salida.

## 1. Datos comunes

### 1.1 Tareas (ya en el repo, no se regeneran)

`task_sets/*.jsonl`: 10 tareas, hasta 500 ejemplos cada una, con campos `id, prompt,
answer, half`. Mitad A: gradiente de la tarea. Mitad B: medir el efecto del
entrenamiento. Origen de cada conjunto en `task_sets/_info.json`.

| Tarea | Subdominio emparejado |
|---|---|
| `sciq`, `arc_easy` | `arxiv` |
| `pubmedqa`, `medmcqa` | `pubmed` |
| `gsm8k`, `aqua_rat` | `math` |
| `humaneval`, `mbpp` | `python` |
| `hellaswag`, `lambada` | ninguno (control) |

Las 6 tareas cuyo prompt termina en `Answer:` llevan 3 ejemplos resueltos fijos al
principio (few-shot). La pérdida de una tarea se calcula solo sobre los tokens de la
respuesta.

Para regenerarlas desde cero: `python scripts/fetch_tasks.py` (requiere
`task_sets_v1/` para excluir los ejemplos del primer experimento de H2).
Comprobación: `python scripts/fetch_tasks.py --show` imprime un ejemplo por tarea.

### 1.2 Documentos para estimar gradientes

```bash
python scripts/fetch_domains.py
```

Produce `data/domains/{arxiv,pubmed,math,python}.jsonl`, 2400 documentos cada uno:

| Subdominio | Fuente |
|---|---|
| `arxiv` | API de arXiv, resúmenes más recientes de `cs.LG`, `cs.CL`, `cs.CV`, `cs.DS`, `quant-ph`, `cond-mat.mtrl-sci`, `hep-th`, `astro-ph.GA` |
| `pubmed` | E-utilities de NCBI, resúmenes desde 2024-01-01 |
| `math` | `open-web-math/open-web-math`, campo `text` |
| `python` | `codeparrot/codeparrot-clean-valid`, campo `content` |

`data/` no se commitea. **Advertencia:** la API de arXiv devuelve los resúmenes "más
recientes", así que rehacer esta descarga otro día da documentos distintos. Para
reproducir exactamente, pedir los archivos a los autores.

## 2. H1 — Representatividad

```bash
python scripts/compute_sketches.py --verify
jupyter nbconvert --to notebook --execute --inplace notebooks/h1_representatividad.ipynb
```

- `compute_sketches.py`: gradiente de 2000 documentos por subdominio, entre 64 y 512
  tokens; los más largos se recortan en una ventana al azar con semilla fija. Salida
  `data/sketches/<dominio>.npz` y `data/sketches/meta.json`. `--verify` compara un
  coseno exacto con el comprimido. Tiempo: ~20 min en Mac (MPS).
- Notebook: parte cada subdominio en dos mitades disjuntas de n documentos, 20
  particiones al azar por n. Salida en `results/h1/`.

**Criterio** (con n = 1000 por mitad): (a) el peor coseno entre mitades de un mismo
dominio supera al mejor coseno contra cualquier otro dominio; (b) cada mitad identifica
a su propio dominio en el 100 % de las particiones. Veredicto en `results/h1/verdict.csv`.

## 3. H2 — Alineación dominio–tarea

```bash
python scripts/compute_task_sketches.py
jupyter nbconvert --to notebook --execute --inplace notebooks/h2_alineacion.ipynb
```

- `compute_task_sketches.py`: gradiente de cada ejemplo de la mitad A y pérdida de la
  mitad B, con el mismo modelo, k y semilla que `data/sketches/meta.json`. Salida
  `data/sketches/tasks/<tarea>.npz`.
- Medida principal: alineación relativa corregida, cos(g_T, g_D − c) / √(f_D · f_T),
  con c el promedio de los gradientes de los 4 subdominios y f la confiabilidad de cada
  dirección (`src/h2.py`, `alignment(..., "relative", corrected=True)`).

**Criterio:** S = suma de la alineación de las 8 tareas emparejadas con su subdominio.
Se compara contra las 2520 formas de asignar las 8 tareas a los 4 subdominios con 2 por
subdominio (`src.h2.permutation_test`). **H2 se cumple si p < 0,05.** También se
reportan los aciertos sobre 8 y el test por grupo (prosa = arXiv + PubMed, formal =
Matemática + Python). Salida en `results/h2/`.

## 4. H3 — Predicción de la transferencia

### 4.1 Lo común a los dos experimentos

**Intervención.** Continuar el preentrenamiento desde `step143000`.
- `base`: los 4 subdominios en partes iguales.
- Condición D: la misma lista de secuencias que la base, con la mitad de las posiciones
  (α = 0,5) reemplazadas por secuencias de D. D pasa de 25 % a 62,5 % del texto.
- Para una semilla, todas las condiciones comparten orden, secuencias de la base y
  posiciones reemplazadas (`src.h3_train.build_sequences`).

**Hiperparámetros fijos** (el script se niega a correr con otros):

| Parámetro | Valor |
|---|---|
| Secuencias | 512 tokens, documentos concatenados con el token de fin de texto; un documento aporta como máximo 2048 tokens (ventana al azar) |
| Lote | 8 secuencias por paso, sin acumulación |
| Optimizador | AdamW, β = (0,9; 0,95), weight decay 0,01, estado nuevo en cada corrida |
| Tasa | 2e-5, calentamiento lineal en 50 pasos, después constante |
| Recorte de gradiente | norma 1,0 |

**Datos de entrenamiento.** Distintos de los de `data/domains/`. Se descarta todo
documento que comparta una secuencia de 13 tokens con cualquier ejemplo de las tareas
(ambas mitades). Las últimas 200 secuencias de cada subdominio se reservan para
evaluar.

**Medición.** Después de cada corrida, y una vez con el modelo sin entrenar
(`pretrained`), en float32: pérdida de cada ejemplo de la mitad B de cada tarea, y de
cada secuencia reservada de cada subdominio. Se guardan en `runs/<condición>_s<semilla>.npz`.
No se guardan pesos.

**Efecto.** E[D, T] = pérdida de T en `base` − pérdida de T en D, ejemplo a ejemplo,
promediada sobre semillas y después sobre ejemplos (`src.h3.improvements` y
`effect_tables`). E > 0: más D ayudó a T. SE = error estándar sobre ejemplos.

**Predicción.** P[D, T] = ⟨g_T, g_D − c⟩, con g los gradientes promedio de H1 y H2 y c
el promedio de los 4 subdominios (`src.h3.predictors`). Se calcula antes de entrenar.

**Chequeo de la intervención** (antes de mirar las tareas): para cada subdominio, D
tiene que bajar la pérdida de su propio texto reservado respecto de `base` en más de 2
SE. Si no pasa, H3 es no concluyente en ese experimento.

**Criterio principal.** Spearman entre P y E sobre los 40 pares (4 subdominios × 10
tareas). Test: se permutan las columnas (tareas) de P, 20.000 veces, semilla 0, p
unilateral (`src.h3.column_permutation_test`). **H3 queda respaldada si ρ > 0, p < 0,05
y el chequeo de la intervención pasa.**

### 4.2 Primer experimento: 2M tokens (Mac)

```bash
python scripts/fetch_domains.py --train
python scripts/prepare_h3_data.py
python scripts/train_h3.py --pilot
python scripts/train_h3.py --seeds 0
python scripts/train_h3.py
jupyter nbconvert --to notebook --execute --inplace notebooks/h3_transferencia.ipynb
```

| Paso | Produce | Comprobación |
|---|---|---|
| `fetch_domains.py --train` | `data/domains_train/*.jsonl` (arXiv 9000, PubMed 6000, Math 3000, Python 3000 docs; en OWM y Python se saltan los primeros 15.000 del dataset) | Ningún id ni texto en común con `data/domains/` |
| `prepare_h3_data.py` | `data/h3/<dominio>_{train,eval}.npy`, `data/h3/prep.json` | Cada subdominio tiene al menos 2928 secuencias de entrenamiento (976 de la base + 1952 de reemplazo) |
| `train_h3.py --pilot` | Velocidad (tokens/s) | 15 corridas de 488 pasos entran en el tiempo disponible |
| `train_h3.py --seeds 0` | 5 corridas + `pretrained` en `results/h3/runs/` | Imprime solo el chequeo de la intervención |
| `train_h3.py` | Semillas 1 y 2 | 15 archivos `.npz` |
| Notebook | `results/h3/` (efectos, predicción, `verdict.csv`, gráficos) | `verdict.csv` con ρ, p e IC |

Análisis secundarios (no deciden): coincidencia por tarea entre el subdominio predicho
como más útil y el medido; acuerdo de signo; predictores por coseno; control positivo
subdominio → subdominio (16 pares, `src.h3.domain_predictor`).

### 4.3 Segundo experimento: 20M tokens + `arxiv_visto` (Kaggle)

Cambia respecto del primero: 20M tokens por corrida (4882 pasos); una sexta condición,
`arxiv_visto` (resúmenes de 2015 a 2019, texto que Pythia ya vio en The Pile);
entrenamiento con pesos en float32 y cálculo en float16 (`torch.autocast` + `GradScaler`),
porque en float32 una corrida tarda más de una hora en una T4. La evaluación sigue en
float32. El criterio principal se calcula sobre los mismos 40 pares, sin `arxiv_visto`,
y con la predicción del primer experimento. `arxiv_visto` no entra en c.

**Paso 1. arXiv desde el snapshot de Kaggle** (la API corta con error 429).

```bash
uvx --python 3.12 --with six kaggle kernels push -p scripts/kaggle_h3_segundo/arxiv
uvx --python 3.12 --with six kaggle kernels output chinotastic/tp-nlp-h3-segundo-arxiv -p data/h3_segundo/arxiv_snapshot -o
python scripts/fetch_h3_segundo.py --arxiv-snapshot data/h3_segundo/arxiv_snapshot
```

El kernel (CPU) filtra `Cornell-University/arxiv` (versión del 2026-11-08) por fecha de
la primera versión y sortea con semilla 0: `arxiv`, 2024-01-01 a 2026-09-30, 9000 por
categoría; `arxiv_visto`, 2015-01-01 a 2019-12-31, 7300 por categoría. De
`arxiv_visto` se apartan 300 por categoría (2400) a `data/domains/arxiv_visto.jsonl`
para su gradiente.

**Paso 2. PubMed, Matemática y Python.**

```bash
python scripts/fetch_h3_segundo.py --only pubmed math python
```

PubMed: 2000 resúmenes por mes, de 2024-01 a 2026-09 (66.000). OWM y Python: se saltan
los primeros 15.000 documentos y se lee hasta ~17M tokens. Tiempo: ~25 min.
Salida: `data/h3_segundo/raw/<dominio>.jsonl`.

**Paso 3. Armar las secuencias.**

```bash
python scripts/prepare_h3_segundo.py
python scripts/ngramas_h3_segundo.py
```

`prepare_h3_segundo.py` excluye los documentos de `data/domains/` (por id en arXiv y
PubMed, por texto en los demás), descontamina y empaqueta. **Comprobación** en
`data/h3_segundo/prep.json`: cada subdominio de la base tiene al menos 29.295 secuencias
de entrenamiento y `arxiv_visto` al menos 19.530. Si `data/domains/` no está, se sigue
y la superposición se verifica después (ver contingencias).

`ngramas_h3_segundo.py`: comparación barata, sin modelo. P0[D, T] = proporción de las
secuencias distintas de 4 palabras de la mitad A de T (minúsculas, espacios
normalizados) que aparecen en los documentos de entrenamiento de D, menos el promedio
sobre los 4 subdominios de la base. Salida `results/h3_segundo/prediccion_ngramas.csv`.

**Paso 4. Subir datos y código a Kaggle.** Copiar a `data/h3_segundo/kaggle_dataset/repo/`
las carpetas `src/`, `scripts/`, `task_sets/`, `results/h3/`, los `.npy` de
`data/h3_segundo/` y `data/domains/`. Después:

```bash
uvx --python 3.12 --with six kaggle datasets version -p data/h3_segundo/kaggle_dataset -m "datos h3 segundo" --dir-mode zip
```

(La primera vez es `datasets create` en lugar de `datasets version`.)

**Paso 5. Entrenar.** En `scripts/kaggle_h3_segundo/gpu/run.py`, `MODE = "pilot"`:

```bash
uvx --python 3.12 --with six kaggle kernels push -p scripts/kaggle_h3_segundo/gpu
```

Comprobación: el log de cada GPU termina sin error y muestra la velocidad (esperado
~12.700 tokens/s, ~28 min por corrida). Después `MODE = "train"` y el mismo `push`. El
kernel corre dos procesos en paralelo: GPU 0 `pretrained`, `base`, `arxiv`, `pubmed`;
GPU 1 `math`, `python`, `arxiv_visto`; cada uno con semillas 0, 1 y 2. Tiempo: 9
corridas por GPU de 33–37 min, ~5,5 h de reloj (dentro del límite de 12 h por sesión).
Bajar los resultados:

```bash
uvx --python 3.12 --with six kaggle kernels output chinotastic/tp-nlp-h3-segundo -p data/h3_segundo/kaggle_train_output -o
```

y copiar `results_h3_segundo/runs/` y `config.json` a `results/h3_segundo/`.
Comprobación: 19 archivos `.npz` (18 corridas + `pretrained_s0`).

**Paso 6. Gradientes y predicción** (necesita `data/domains/` completo). `MODE = "geom"`,
mismo `push` y `output`. Corre `compute_sketches.py` para los 5 subdominios,
`compute_task_sketches.py` y `geom_h3_segundo.py`. Copiar a `results/h3_segundo/`:
`prediccion*.csv`, `reproduccion.json`, `arxiv_visto_check.json`, `geom_means.npz`.

- **Chequeo de reproducción:** `reproduccion.json` tiene que decir `"reproduce": true`
  (Pearson > 0,99 contra `results/h3/prediccion.csv`). Si no, para los 40 pares se usa
  la de `results/h3/`.
- **Chequeo de `arxiv_visto`:** `arxiv_visto_check.json` tiene que decir
  `"valido": true` (pérdida del modelo sin entrenar menor en `arxiv_visto` que en
  `arxiv`). Si no, la comparación de novedad se reporta como no informativa.

**Paso 7. Análisis.**

```bash
python scripts/analyze_h3_segundo.py
```

Salida `results/h3_segundo/resumen.json` y `verdict.csv`. Si falta un archivo de
predicción, el script hace el resto y avisa. Calcula, en este orden:

1. Chequeo de datos: la pérdida de PubMed y la de Matemática no son iguales (detecta
   un archivo copiado por error).
2. Chequeo de la intervención (5 subdominios).
3. **Criterio principal** (40 pares), IC 95 % por bootstrap sobre ejemplos (1000
   remuestreos) y coincidencias por tarea.
4. Secundarios, que no deciden el veredicto:
   - **Respuesta larga:** promedio del Spearman dentro de GSM8K, AQuA-RAT, HumanEval y
     MBPP; nula: permutar los subdominios dentro de cada tarea (20.000 veces). Se
     confirma si p < 0,05.
   - **n-gramas:** mismo test que el principal con P0. La geometría aporta algo sobre
     el solapamiento de palabras solo si su ρ es mayor.
   - **Novedad:** N[T] = E[arxiv, T] − E[arxiv_visto, T] con su SE; Spearman sobre los
     50 pares si hay predicción de `arxiv_visto`.
   - **Comparación entre experimentos:** Pearson y Spearman entre las matrices E de los
     dos experimentos (40 pares) y cociente de escala.
   - Predictores por coseno y control positivo subdominio → subdominio.

## 5. Resultados esperados

| Hipótesis | Esperado (declarado antes de correr) | Obtenido |
|---|---|---|
| H1 | Se cumple en los 4 subdominios | Se cumple: entre mitades 0,88–0,93, contra otros ≤ 0,80, identificación 100 % |
| H2 (primer exp., criterio de aciertos) | ≥ 5 de 8 | 4 de 8, p = 0,11: no se cumple |
| H2 (segundo exp., permutación) | p < 0,05 | S = 0,534, p = 0,0036: se cumple, concentrado en las tareas formales |
| H3 intervención | Cada D mejora su texto en > 2 SE | Pasa en los dos experimentos (13–40 SE) |
| H3 primer exp. (2M) | ρ > 0, p < 0,05 | ρ = 0,12, p = 0,26: no respaldada |
| H3 segundo exp. (20M) | ρ > 0, p < 0,05 | ρ = 0,56, p = 0,00015: respaldada |
| Respuesta larga | p < 0,05 | ρ medio 0,60, p = 0,021: confirmado |
| n-gramas | Menor ρ que la geometría | 0,515 contra 0,558: la geometría gana por poco |
| Novedad (SciQ, ARC) | N > 0 (el texto nuevo ayuda más) | N < 0 en las dos; lectura pendiente del chequeo de `arxiv_visto` |

Patrón esperado por condición:

| Entrenar con | Ciencia (SciQ, ARC) | Biomédico (PubMedQA, MedMCQA) | Matemática (GSM8K, AQuA) | Código (HumanEval, MBPP) | Control (HellaSwag, LAMBADA) |
|---|---|---|---|---|---|
| `arxiv` | **Mejora** | Algo | Empeora | Empeora | — |
| `pubmed` | Algo | **Mejora** | Empeora | Empeora | — |
| `math` | — | — | **Mejora** | Algo | — |
| `python` | — | — | Algo | **Mejora** | — |
| `arxiv_visto` | Menos que `arxiv` | — | — | — | — |

Cómo se lee el criterio principal:

| Resultado | Lectura |
|---|---|
| Intervención pasa, ρ > 0, p < 0,05 | La geometría predice la transferencia |
| Intervención pasa, p ≥ 0,05 | El entrenamiento movió el modelo y la geometría no lo anticipó: negativo válido |
| Intervención no pasa | El entrenamiento fue demasiado débil: no concluyente |

## 6. Contingencias

| Qué falla | Cómo se detecta | Qué se hace |
|---|---|---|
| La API de arXiv corta (error 429) | Log de `fetch_h3_segundo.py` | Usar el snapshot de Kaggle (paso 1). Nunca lanzar dos procesos contra la API a la vez |
| PubMed da error de red | `reintento` en el log | El script reintenta solo; si falla un mes, volver a correr: saltea lo bajado |
| Un subdominio no llega a las secuencias necesarias | `prep.json` | Bajar más documentos del mismo período; nunca ampliar fechas fuera de lo declarado. `cs.DS` tiene solo 6184 resúmenes en el período: se usa lo que hay y se anota que las categorías no pesan igual |
| Falta `data/domains/` | `prepare_h3_segundo.py` avisa | Entrenar igual; cuando aparezca, contar cuántos documentos de entrenamiento coinciden por id o texto y reportarlo. En arXiv no puede haber (fechas disjuntas) ni en OWM/Python (se saltan los primeros 15.000) |
| El kernel no encuentra el código | `glob` vacío en el log | `run.py` ya busca en `/kaggle/input` y, si el dataset quedó como zip, lo descomprime |
| Se corta la sesión de Kaggle | Faltan `.npz` | Volver a lanzar: las corridas hechas se saltean |
| La descarga de resultados queda incompleta | Menos de 19 `.npz` | Repetir `kernels output` con `-o` |
| Falta de memoria en la T4 | `OutOfMemoryError` | No pasó con lote 8 × 512; si pasa, bajar a 4 y acumular 2 pasos, y anotarlo |
| `GradScaler` falla con "unscale FP16 gradients" | Error al primer paso | El modelo se cargó en float16: cargarlo con `torch_dtype=torch.float32` |
| No hay tiempo para las 3 semillas | Calendario | Analizar con las semillas completas (las 6 condiciones de esa semilla) y anotarlo |
| No se reproduce la predicción | `reproduccion.json` | Usar `results/h3/prediccion.csv` para los 40 pares y anotarlo |
| `arxiv_visto` no parece visto | `arxiv_visto_check.json` | Seguir; la novedad se reporta como no informativa |

## 7. Entregables

- `EXPERIMENTOS.md`: declaraciones y resultados, con fecha.
- `results/h1/`, `results/h2/` (más `*_primer_experimento/`).
- `results/h3/`: primer experimento.
- `results/h3_segundo/`: `runs/*.npz`, `config.json`, `efecto_*.csv`, `prediccion*.csv`,
  `resumen.json`, `verdict.csv`.
