# Experiments Spec — ¿La geometría de los gradientes predice la transferencia entre dominios?

> **Pendiente de alinear con `EXPERIMENTOS.md` (bitácora de Mateo, segundo experimento de H2
> declarado el 10/11):**
> 1. Las tareas pasan a tener prompts *few-shot* y ejemplos nuevos en `task_sets/`; los
>    viejos quedaron en `task_sets_v1/`. Este spec usa siempre la versión vigente de
>    `task_sets/`.
> 2. Los documentos de dominio se recortan en una ventana al azar, no en su comienzo. Este
>    spec hereda esa regla para `data/grad/`.
> 3. **A decidir:** la bitácora usa como medida principal la alineación centrada *corregida*
>    por confiabilidad; este spec propone la *sin corregir* como principal (sección 2.2).
>    Hay que elegir una sola antes de entregar.

## 0. Reglas generales

- **Objetivo.** Medir si el coseno entre el gradiente de un subdominio de datos y el
  gradiente de una tarea predice cuánto mejora esa tarea al continuar el preentrenamiento
  de Pythia-160M con más de ese subdominio.
- **Hardware.** 1 GPU con 16 GB de memoria o más (probado en Kaggle, T4). Ningún paso con
  modelo corre en CPU salvo las pruebas de humo con Pythia-70M.
- **Credenciales.** Se leen de variables de entorno o de `~/.kaggle/access_token`. Nunca
  se escriben en el repo ni en logs.
- **Semillas.** Toda aleatoriedad (muestreo de datos, orden, inicialización) usa una
  semilla explícita. Semilla de datos: 0. Semillas de entrenamiento: 0, 1, 2.
- **Punto de partida.** El repo `juanwisz/alineamiento-gradientes-pythia` ya contiene el
  código de descarga (`src/domains.py`, `src/tasks.py`), de gradientes (`src/sketch.py`) y
  los conjuntos de tareas (`task_sets/*.jsonl`). Reutilizarlo; no reescribir lo que existe.

## 1. Datos

### 1.1 Subdominios de entrenamiento

| Nombre | Fuente | Filtro |
|---|---|---|
| `arxiv` | API de arXiv | Resúmenes enviados desde 2024-01-01. Categorías `cs.LG`, `cs.CL`, `cs.CV`, `cs.DS`, `quant-ph`, `cond-mat.mtrl-sci`, `hep-th`, `astro-ph.GA`, en partes iguales |
| `pubmed` | E-utilities de NCBI | Resúmenes publicados desde 2024-01-01 |
| `math` | `open-web-math/open-web-math` (Hugging Face) | Ninguno |
| `python` | `codeparrot/codeparrot-clean-valid` (Hugging Face), campo `content` | Ninguno |
| `arxiv_visto` | API de arXiv | Resúmenes enviados entre 2015-01-01 y 2019-12-31, mismas 8 categorías en partes iguales |

Las funciones de descarga ya existen en `src/domains.py`; `arxiv_visto` reutiliza
`fetch_arxiv` cambiando el rango de fechas.

### 1.2 Cantidades

Cada subdominio se descarga en dos conjuntos **disjuntos** (sin documentos en común,
verificado por `id`):

| Conjunto | Para qué | Cantidad |
|---|---|---|
| `data/grad/<nombre>.jsonl` | Calcular el gradiente del subdominio | 2000 documentos de entre 64 y 512 tokens |
| `data/train/<nombre>.jsonl` | Entrenar | Al menos 10M tokens (tokenizador de Pythia) después de descontaminar |

Por qué 10M: la condición con más texto de un mismo subdominio usa 8,75M tokens de él
(3,75M de la base más 5M del reemplazo; ver sección 3). Los 10M dejan margen.

Si `data/grad/` ya existe de corridas anteriores (H1 y H2), se conserva tal cual y
`data/train/` se descarga excluyendo esos `id`.

### 1.3 Tareas de evaluación

Las 10 tareas están en `task_sets/*.jsonl` (versión vigente, con *few-shot*; ver `EXPERIMENTOS.md`): `sciq`, `arc_easy`, `pubmedqa`, `medmcqa`,
`gsm8k`, `aqua_rat`, `humaneval`, `mbpp`, `hellaswag`, `lambada`. No se modifican.

Cada tarea ya está partida en dos mitades disjuntas; se leen con
`src.tasks.load_task(nombre, half="A")` y `half="B"`:
- mitad **A**: se usa para calcular el gradiente de la tarea;
- mitad **B**: se usa para medir el cambio después de entrenar.

### 1.4 Texto general

1000 documentos de `monology/pile-uncopyrighted`, partición de validación, semilla 0,
guardados en `data/general.jsonl`. Se usa solo para la regla del piloto (sección 3) y
nunca para entrenar.

### 1.5 Descontaminación

Se hace sobre `data/train/` antes de cualquier entrenamiento.

1. Normalizar todo el texto: minúsculas y cualquier secuencia de espacios en blanco
   reemplazada por un espacio.
2. Partir en palabras por espacios.
3. Armar el conjunto de todas las secuencias de 13 palabras seguidas que aparecen en
   cualquier ejemplo (prompt y respuesta) de las 10 tareas, ambas mitades.
4. Borrar de `data/train/` todo documento que contenga al menos una de esas secuencias.
   Nunca se borra un ejemplo de evaluación.
5. Guardar en `results/decontam.csv` cuántos documentos y tokens se borraron por
   subdominio. Si un subdominio pierde más del 5 % de sus documentos, anotarlo como
   advertencia en el informe y seguir.
6. Si después de borrar quedan menos de 10M tokens, descargar más y repetir.

### 1.6 Chequeo de `arxiv_visto`

Con Pythia-160M (`step143000`), sin entrenar, calcular la pérdida media por token sobre
500 documentos de `data/grad/arxiv_visto.jsonl` y 500 de `data/grad/arxiv.jsonl`.

- Si la pérdida de `arxiv_visto` es menor, el control es válido.
- Si no lo es, se sigue igual, pero en el informe la comparación `arxiv` contra
  `arxiv_visto` se marca como no informativa.

Guardar el resultado en `results/arxiv_visto_check.json`.

## 2. Medición geométrica (etapas 1 y 2)

No entrena. Reutiliza `scripts/compute_sketches.py` y `scripts/compute_task_sketches.py`
sin cambiar sus parámetros: modelo `EleutherAI/pythia-160m`, revisión `step143000`,
CountSketch con `k = 16384` y semilla 0, documentos de 64 a 512 tokens, recortados en una ventana al azar con semilla fija.

### 2.1 Qué se calcula

- **Gradiente de cada subdominio:** promedio de los gradientes de los 2000 documentos de
  `data/grad/<nombre>.jsonl`, con la pérdida de preentrenamiento (todos los tokens).
- **Gradiente de cada tarea:** promedio sobre la mitad A, con la pérdida **solo sobre los
  tokens de la respuesta** (`src.sketch.answer_loss`).
- Si los archivos de `data/sketches/` ya existen para los 4 subdominios y las 10 tareas,
  no se recalculan. Solo falta `arxiv_visto`.

### 2.2 Predictores

Todos se calculan para los 5 subdominios × 10 tareas = 50 pares, usando solo el grupo
de parámetros `body` (sin las matrices de embedding).

Sea `c` el promedio de los gradientes de **los 4 subdominios de la base** (`arxiv`,
`pubmed`, `math`, `python`). `arxiv_visto` **no** entra en `c`, porque no forma parte de
la mezcla base.

| Nombre | Fórmula | Rol |
|---|---|---|
| `P1_centrado` | cos(g_T, g_D − c) | **Predictor principal** |
| `P2_crudo` | cos(g_T, g_D) | Referencia: cuánto del alineamiento viene de la dirección común |
| `P3_producto` | ⟨g_T, g_D − c⟩ | Lo que dice literalmente la aproximación de primer orden |
| `P1_todos` | `P1_centrado` con todos los parámetros (`body` + `embed`) | Secundario |
| `P0_ngramas` | Ver 2.3 | Comparación barata |

`src/h2.py` tiene una corrección por confiabilidad (`corrected=True`). Los predictores de
esta tabla se calculan **sin** esa corrección (`corrected=False`); la versión corregida se
reporta aparte como secundaria.

Salida: `results/geom/predictores.csv` con columnas `dominio, tarea, predictor, valor`.

### 2.3 Comparación barata (`P0_ngramas`)

Para cada par (D, T): proporción de secuencias distintas de 4 palabras de la mitad A de
T (prompt y respuesta, normalizadas igual que en 1.5) que aparecen al menos una vez en
`data/train/<D>.jsonl`. No usa el modelo.

### 2.4 Chequeos que ya están hechos y uno que falta

- H1 (representatividad) y H2 (alineación) ya se corrieron para los 4 subdominios; sus
  resultados están en `results/h1_primer_experimento/` y `results/h2_*/`. No se repiten.
- Falta correr el chequeo de mitades de H1 (`src.h1.split_half`) para `arxiv_visto`. Si su
  coseno entre mitades con n = 1000 es menor que 0,8, anotarlo como advertencia.

## 3. Entrenamiento (etapa 3)

### 3.1 Armado de las secuencias

1. Para cada subdominio, tokenizar los documentos de `data/train/<nombre>.jsonl` en el
   orden del archivo, agregar el token de fin de texto al final de cada uno,
   concatenar todo y cortar en bloques de 2048 tokens. Descartar el último bloque si
   queda incompleto.
2. Mezclar los bloques de cada subdominio una sola vez con semilla 0 y guardar ese orden.
   Todas las condiciones toman bloques **desde el principio** de esa lista. Así, los
   bloques de la base que se conservan en una condición son los mismos en todas.

### 3.2 Condiciones

Presupuesto por corrida: K = 305 pasos × 32 secuencias × 2048 tokens = 19,99M tokens,
es decir 9760 secuencias.

| Condición | Secuencias por subdominio |
|---|---|
| `base` | 2440 de cada uno de `arxiv`, `pubmed`, `math`, `python` |
| `+D` (D = `arxiv`, `pubmed`, `math`, `python`) | 1830 de cada subdominio de la base, más 2440 adicionales de D (D usa sus primeras 4270) |
| `+arxiv_visto` | 1830 de cada subdominio de la base, más 2440 de `arxiv_visto` |

Esto es α = 25 %: 2440 de 9760 secuencias son el reemplazo.

Dentro de cada corrida, las 9760 secuencias se mezclan con la semilla de entrenamiento
(0, 1 o 2). Los datos son idénticos entre semillas; solo cambia el orden.

### 3.3 Hiperparámetros

| Parámetro | Valor |
|---|---|
| Modelo inicial | `EleutherAI/pythia-160m`, revisión `step143000` |
| Optimizador | AdamW, β = (0,9; 0,95), ε = 1e-8, weight decay 0,01, estado nuevo |
| Velocidad de aprendizaje | La elegida en el piloto (3.4) |
| Calentamiento | Lineal de 0 al valor elegido en los primeros 30 pasos; después constante |
| Secuencias por paso | 32 de 2048 tokens, procesadas en 8 tandas de 4 acumulando el gradiente (en una T4 no entran tandas de 8) |
| Recorte de gradiente | Norma máxima 1,0 |
| Precisión | Pesos en fp32: cargar con `torch_dtype=torch.float32`, porque si no `transformers` carga Pythia en fp16 y `GradScaler` falla con "Attempting to unscale FP16 gradients". Cálculo en fp16 con `torch.autocast` y `GradScaler` (la T4 no soporta bf16) |
| Atención | `attn_implementation="sdpa"` |

### 3.4 Piloto de calibración

1. Entrenar `+python`, semilla 0, con velocidad 1e-5 y, por separado, con 6e-5.
2. Para cada una medir, antes y después de entrenar:
   - la pérdida en el dominio: 500 documentos de `data/grad/python.jsonl`;
   - la pérdida en texto general: `data/general.jsonl`.
3. Elegir la velocidad **más baja** que cumpla las dos condiciones:
   - la pérdida en el dominio baja al menos 1 % relativo;
   - la pérdida en texto general no sube más de 2 % relativo.
4. Si ninguna cumple, aplicar la contingencia de la sección 7.
5. Guardar todo en `results/piloto.json`. La corrida con la velocidad elegida cuenta como
   la corrida `+python`, semilla 0, del experimento principal; no se repite.

### 3.5 Orden de las corridas y chequeo de poder

Las corridas se hacen en este orden. Cada sesión de GPU ejecuta como máximo 6 corridas y
guarda los resultados de cada una apenas termina, así un corte de sesión pierde a lo
sumo una corrida.

1. Piloto (2 corridas).
2. `base`, semillas 0, 1 y 2.
3. **Chequeo de poder.** Con las 3 semillas de la base, calcular para cada tarea σ_T, el
   desvío estándar entre semillas de la pérdida media de la mitad B. Si en `+python`
   semilla 0 ni MBPP ni HumanEval bajan más de 2σ_T respecto de la base, el
   experimento no tiene poder: aplicar la contingencia de la sección 7 antes de seguir.
4. `+arxiv`, `+pubmed`, `+math`, semilla 0.
5. Las 4 condiciones de subdominio, semillas 1 y 2.
6. `+arxiv_visto`, semillas 0, 1 y 2.

Total: 19 corridas (18 del diseño más la corrida descartada del piloto).

No se guardan los pesos de los modelos entrenados, solo las mediciones de la sección 4.

## 4. Evaluación

Después de cada corrida, y una vez para el modelo sin entrenar (`inicial`), medir con
el modelo en modo evaluación y fp16:

| Qué | Sobre qué | Cómo |
|---|---|---|
| Pérdida de cada tarea | Mitad B de las 10 tareas | `src.sketch.answer_loss`, un valor por ejemplo |
| Pérdida en cada dominio | 500 documentos de `data/grad/<nombre>.jsonl`, los 5 subdominios | Pérdida media por token |
| Pérdida en texto general | `data/general.jsonl` | Pérdida media por token |

Salida: `results/eval/<condicion>_s<semilla>.csv` con columnas
`conjunto, id_ejemplo, perdida, n_tokens`.

## 5. Análisis

### 5.1 Efecto de cada condición

Para cada condición D, tarea T y ejemplo i de la mitad B: promediar la pérdida sobre las 3
semillas, restar la de la base (también promediada) y promediar sobre los ejemplos.
Eso da Δ_{D,T}. Negativo = la tarea mejoró.

σ_T es el desvío estándar entre semillas de la pérdida media de T, combinado entre las 6
condiciones. "Mejora" quiere decir Δ_{D,T} < −2σ_T.

Una tarea está **en el piso** si ninguna de las 5 condiciones la mueve más de 2σ_T en
ninguna dirección. Se excluye del test principal y se reporta aparte.

### 5.2 Test principal

1. Para cada tarea T que no esté en el piso, calcular la correlación de Spearman, a lo
   largo de los 5 subdominios, entre `P1_centrado` y −Δ_{D,T}.
2. El estadístico S es el promedio de esas correlaciones entre tareas.
3. **Distribución bajo azar:** repetir 10.000 veces, con semilla 0, mezclando al azar
   las etiquetas de los subdominios dentro de cada tarea, cada tarea por separado, y
   recalcular S.
4. p = (1 + cantidad de mezclas con S ≥ S real) / 10.001. Es un test de una cola.
5. Repetir los pasos 1 a 4 con `P0_ngramas` en lugar de `P1_centrado`.

**Criterio:** la geometría predice la transferencia si p < 0,05 **y** S con `P1_centrado`
es mayor que S con `P0_ngramas`.

### 5.3 Análisis secundarios

- El mismo test con `P2_crudo`, `P3_producto`, `P1_todos` y la versión corregida.
- El mismo test incluyendo las tareas en el piso.
- Correlación de Spearman sobre los 50 pares juntos, con intervalo de confianza por
  bootstrap sobre los ejemplos (1000 remuestreos). Es la versión del survey; se reporta
  pero no decide nada.
- **Novedad:** Δ de `+arxiv` contra Δ de `+arxiv_visto` en SciQ y ARC-Easy. Solo si el
  chequeo de la sección 1.6 dio válido.
- **Advertencia:** si `+math` mejora más de la mitad de las tareas, reportar la norma de
  ‖g_math − c‖ comparada con la de los otros subdominios.

### 5.4 Gráficos

1. Dispersión de los 50 pares: `P1_centrado` en el eje x, −Δ en el eje y, con un color
   por tarea.
2. Matriz 5 × 10 de Δ_{D,T}, marcando las celdas con mejora.
3. Pérdida en texto general por condición, para mostrar que ninguna dañó al modelo.

## 6. Resultados esperados

### 6.1 Por condición

| Entrenar con | Ciencia (SciQ, ARC) | Biomédico (PubMedQA, MedMCQA) | Matemática (GSM8K, AQuA) | Código (HumanEval, MBPP) | Control (HellaSwag, LAMBADA) |
|---|---|---|---|---|---|
| `+arxiv` | **Mejora** | Algo | — | — | — |
| `+pubmed` | Algo | **Mejora** | — | — | — |
| `+math` | — | — | **Mejora** | Algo (sugerido por H2 y la literatura) | — |
| `+python` | — | — | Algo (Aryabumi et al.) | **Mejora** | — |
| `+arxiv_visto` | Menos que `+arxiv` | — | — | — | — |

### 6.2 Cómo se lee el resultado principal

| Resultado | Lectura |
|---|---|
| p < 0,05 y le gana a `P0_ngramas` | La geometría predice la transferencia |
| p < 0,05 pero no le gana a `P0_ngramas` | Predice, pero no aporta nada sobre el solapamiento de palabras |
| p ≥ 0,05 y la diagonal mejora | El entrenamiento funcionó y la geometría no lo anticipa: resultado negativo válido |
| La diagonal no mejora | El entrenamiento no movió nada: no concluyente |

## 7. Contingencias

| Qué falla | Cómo se detecta | Qué se hace |
|---|---|---|
| Ninguna velocidad del piloto cumple | Regla de 3.4 | Si las dos dañan el texto general, probar 3e-6. Si ninguna baja el dominio, probar 1e-4. Un solo intento extra; si falla, seguir con 1e-5 y anotarlo |
| Falta de poder | Chequeo de 3.5 | Subir a K = 763 pasos (50M tokens), manteniendo α. Si sigue sin poder, subir α a 50 %. Rehacer todo desde el paso 2 de 3.5 |
| La sesión de GPU se corta | La corrida no guardó resultados | Repetir solo esa corrida en la sesión siguiente |
| Se acaba la cuota semanal de GPU | Aviso de Kaggle | Seguir con la cuenta del otro autor, o esperar la semana siguiente respetando el orden de 3.5 |
| Falta de memoria | `OutOfMemoryError` | Bajar a tandas de 2 secuencias, acumulando 16 tandas hasta llegar a 32 |
| No hay tiempo para todo | Calendario | Se analiza lo que haya, respetando el orden de 3.5. Sin las 3 semillas de la base no hay σ_T; en ese caso se reporta Δ sin criterio de mejora |
| Descontaminación borra más del 5 % | `results/decontam.csv` | Seguir y anotarlo |
| `arxiv_visto` no parece visto | Chequeo de 1.6 | Seguir y marcar la comparación de novedad como no informativa |
| Un subdominio no llega a 10M tokens | Conteo de 1.2 | Descargar más (ampliar fechas en `arxiv`/`pubmed` hacia atrás, nunca antes de 2024) |

## 8. Ejecución

### 8.1 Dónde corre cada cosa

| Paso | Necesita GPU | Dónde |
|---|---|---|
| Descarga, descontaminación, `P0_ngramas` (secciones 1 y 2.3) | No | Cualquier máquina. El resultado (`data/`) se sube como dataset privado de Kaggle |
| Gradientes de `arxiv_visto` y chequeo 1.6 (sección 2) | Sí | Notebook de Kaggle con GPU que monta ese dataset |
| Entrenamiento y evaluación (secciones 3 y 4) | Sí | Notebooks de Kaggle con GPU, como máximo 6 corridas por sesión |
| Análisis (sección 5) | No | Cualquier máquina |

### 8.2 Tiempo estimado

Medido con una prueba de humo en Kaggle el 10/11/2026: Pythia-160M en fp32, autocast fp16,
tandas de 4 secuencias de 2048 (las tandas de 8 y 16 no entran en memoria), 10,3 GB de
pico.

| Qué | Tiempo |
|---|---|
| Entrenamiento de 1 corrida (20M tokens, 1 T4) | 24,5 min (13.600 tokens/s) |
| Evaluación de 1 corrida (~8.500 ejemplos) | ~2 min |
| 19 corridas | ~8,5 h de GPU |

Kaggle asigna 2 T4 por sesión. Correr **una corrida por GPU en paralelo** (dos procesos,
`CUDA_VISIBLE_DEVICES=0` y `=1`) baja el total a ~4,5 h de reloj, y la cuota semanal de
Kaggle se descuenta por hora de sesión, no por GPU.

### 8.3 Entregables

- `results/decontam.csv`, `results/arxiv_visto_check.json`
- `results/geom/predictores.csv`
- `results/piloto.json`
- `results/eval/*.csv` (19 archivos más `inicial`)
- `results/analisis/test_principal.json` con S, p y el criterio para `P1_centrado` y
  `P0_ngramas`
- Los 3 gráficos de 5.4 en `results/analisis/`
- `results/env.json` con las versiones de Python, torch y transformers usadas
