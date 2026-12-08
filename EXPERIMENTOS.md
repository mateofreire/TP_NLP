# Bitácora de experimentos

Registro de lo que se corrió, qué dio y qué se decidió cambiar, en orden cronológico.
Cada cambio de método se declara acá **antes** de volver a correr; el historial de
commits de este archivo es la evidencia de ese orden.

Modelo en todos los experimentos: Pythia-160M, checkpoint `step143000`, en float32.
Gradientes comprimidos con CountSketch (k = 16384, semilla 0), sin embeddings.

---

## H1 — Representatividad (2026-11-06): se cumple

**Pregunta.** ¿El gradiente promedio de un subdominio es una dirección estable?

**Método.** 2000 documentos por subdominio. Cada subdominio se parte en dos mitades
disjuntas de *n* documentos y se compara el coseno entre los gradientes de las mitades,
con 20 particiones al azar por cada *n*.

**Criterio (fijado antes de correr).** Con el *n* más grande: (a) el peor coseno entre
mitades de un dominio supera al mejor coseno contra cualquier otro dominio; (b) cada
mitad identifica a su propio dominio en el 100% de las particiones.

**Resultado (n = 1000 por mitad).** H1 se corrió dos veces. La primera (2026-11-06)
recortaba cada documento largo en su comienzo. La segunda (2026-11-10) es la **final**:
se rehízo con ventanas al azar, por el cambio B declarado para el segundo experimento de
H2 (ver más abajo), y es la que está en `results/h1/` y en el notebook
`1_h1_representatividad.ipynb`. Las dos cumplen el criterio.

| Subdominio | Entre mitades (media / peor) | Contra otros (mejor) | Identificación |
|---|---|---|---|
| **Final, ventana al azar (2026-11-10)** | | | |
| Ciencia (arXiv) | 0,917 / 0,905 | 0,768 | 100% |
| Biomédico (PubMed) | 0,929 / 0,922 | 0,768 | 100% |
| Matemática (OpenWebMath) | 0,893 / 0,876 | 0,798 | 100% |
| Código Python | 0,904 / 0,892 | 0,798 | 100% |
| **Primera corrida, comienzo del documento (2026-11-06)** | | | |
| Ciencia (arXiv) | 0,917 / 0,905 | 0,766 | 100% |
| Biomédico (PubMed) | 0,929 / 0,919 | 0,766 | 100% |
| Matemática (OpenWebMath) | 0,901 / 0,891 | 0,776 | 100% |
| Código Python | 0,893 / 0,884 | 0,776 | 100% |

*(Corregido el 2026-11-13: hasta esta fecha la tabla mostraba solo la primera corrida,
aunque la final es la segunda. Ninguna conclusión cambia.)*

Se cumplió en el primer intento, sin modificaciones. Otros resultados (de la primera
corrida, salvo que se indique):

- El sketch preserva los cosenos: 0,4092 exacto contra 0,4084 comprimido.
- Robusto a incluir los embeddings (0,909 contra 0,908) y a centrar los gradientes (4/4).
- Modelo de ruido: la señal de un documento es ~1% de su gradiente; hacen falta entre
  ~700 y ~1150 documentos para que dos mitades tengan coseno 0,9.
- Los subdominios comparten una dirección común grande y forman dos grupos:
  prosa (arXiv–PubMed, coseno 0,75) y formal (Matemática–Python, 0,74; 0,78 en la
  corrida final).

Resultados: `results/h1/` (final) y `results/h1_primer_experimento/` (primera corrida).

---

## H2 — Alineación dominio–tarea, primer experimento (2026-11-06): no se cumple

**Pregunta.** ¿El gradiente de cada subdominio está más alineado con las tareas de su
propio dominio que con las demás?

**Método.** 10 tareas, hasta 500 ejemplos cada una, partidas en mitad A (gradiente) y
mitad B (reservada para H3). Gradiente de la pérdida solo sobre la respuesta correcta.
Medida: alineación relativa corregida, cos(g_T, g_D − c) / √(f_D · f_T), donde *c* es la
dirección común de los cuatro subdominios y *f* la confiabilidad de cada dirección.

**Criterio (fijado antes de correr).** En al menos 5 de las 8 tareas emparejadas, el
dominio emparejado es el más alineado de los cuatro (por azar: 2; P(≥ 5 | azar) = 0,027).

**Resultado: 4 de 8 (P(≥ 4 | azar) = 0,11). No se cumple.**

| | SciQ | ARC | PubMedQA | MedMCQA | GSM8K | AQuA | HumanEval | MBPP | HellaSwag | LAMBADA |
|---|---|---|---|---|---|---|---|---|---|---|
| arXiv | **−0,01** | **0,05** | −0,03 | 0,12 | −0,10 | −0,13 | −0,23 | −0,03 | −0,03 | 0,10 |
| PubMed | 0,01 | 0,08 | **−0,06** | **0,14** | −0,13 | −0,12 | −0,18 | −0,01 | 0,04 | 0,01 |
| Matemática | −0,01 | −0,09 | 0,06 | −0,18 | **0,16** | **0,18** | 0,21 | 0,06 | 0,01 | 0,01 |
| Python | 0,02 | −0,05 | 0,04 | −0,09 | 0,08 | 0,10 | **0,22** | **−0,01** | −0,01 | −0,14 |

(En negrita, los pares emparejados.) Aciertos: MedMCQA, GSM8K, AQuA-RAT, HumanEval.
El resultado no cambia sin la corrección por confiabilidad ni incluyendo embeddings;
con la alineación cruda (sin restar la dirección común) da 2 de 8.

Resultados: `results/h2_primer_experimento/`. Ejemplos usados: `task_sets_v1/`.

### Diagnóstico (análisis posterior, exploratorio)

1. **Las tareas de respuesta corta miden formato.** Pérdida por token del modelo base:
   PubMedQA 8,40 (1 token de respuesta), SciQ 6,16 (2), ARC-Easy 5,86 (4), MedMCQA 5,17 (5).
   LAMBADA, también de respuesta corta pero de texto natural, tiene 2,96. Una pérdida
   tan alta indica que el modelo no sabe qué *tipo* de respuesta sigue a `Answer:`;
   su gradiente apunta a aprender el formato, no el contenido del dominio. Las cuatro
   tareas de respuesta larga (63–76 tokens) son las que mejor se alinean.
2. **Los documentos de dominio se recortaban en su comienzo** (primeros 512 tokens). En
   un archivo de código eso suele ser licencia, comentarios e imports. Hipótesis no
   verificada: puede explicar que MBPP se alinee más con Matemática que con Python.
3. **Dominios hermanos y criterio de todo o nada.** El criterio exige ganarle también al
   dominio hermano (coseno ~0,75 en H1) y descarta la magnitud de la alineación.
   Un test de permutación sobre esta misma matriz da p = 0,020 para la suma de la
   diagonal y p = 0,029 por grupo (prosa/formal). **Es un análisis hecho después de ver
   los datos: no cuenta como evidencia a favor de H2.** Indica que el criterio original
   era poco sensible, y motiva el cambio C.

Otros hallazgos: las tareas del mismo tipo comparten dirección (SciQ–ARC 0,71;
GSM8K–AQuA 0,69; AQuA–HumanEval 0,57), salvo PubMedQA–MedMCQA (−0,14).

---

## H2 — Segundo experimento: cambios declarados el 2026-11-10, antes de correr

El objetivo de H2 no cambia. Cambia **cómo se mide**, por las tres razones del
diagnóstico. Cada cambio se aplica por una regla general, no tarea por tarea.

### A. Prompts few-shot en las tareas de pregunta–respuesta

Se anteponen 3 ejemplos resueltos, fijos para toda la tarea, en las tareas cuyo prompt
termina en `Answer:`: SciQ, ARC-Easy, PubMedQA, MedMCQA, GSM8K y AQuA-RAT. Las de
continuación natural (HumanEval, MBPP, HellaSwag, LAMBADA) no cambian.

*Por qué:* con ejemplos en el contexto, el formato de la respuesta queda resuelto y la
pérdida (y su gradiente) pasa a depender del contenido. La regla es el formato del
prompt, no el resultado anterior: GSM8K y AQuA-RAT, que ya habían acertado, también
reciben el cambio.

### B. Ventana aleatoria en los documentos de dominio

Los documentos de más de 512 tokens se recortan en una ventana al azar (semilla fija)
en lugar de su comienzo. Se recalculan los cuatro subdominios y se vuelve a correr H1.

### C. Criterio: test de permutación sobre el contraste de la diagonal

S = suma de la alineación de cada una de las 8 tareas emparejadas con su dominio. Se
compara con las 2520 asignaciones posibles de las tareas a los dominios (2 por dominio).
**H2 se cumple si p < 0,05.** Se reporta también el criterio original (aciertos sobre 8)
y el test por grupo.

*Advertencia:* este criterio se eligió después de ver el primer experimento, donde da
p = 0,020. Por eso se evalúa sobre **ejemplos nuevos**.

### Ejemplos nuevos

Las tareas usan ejemplos que no se usaron en el primer experimento: otro split del
dataset (SciQ, AQuA-RAT, MBPP) o el mismo split excluyendo los ya usados. HumanEval
tiene solo 164 ejemplos y se reutiliza: queda como limitación. El origen de cada
conjunto se registra en `task_sets/_info.json`.

### Lo que no cambia

Modelo, checkpoint, sketch (k y semilla), documentos de cada subdominio, lista de
tareas, emparejamiento tarea–dominio, pérdida solo sobre la respuesta correcta, medida
de alineación (relativa corregida) y umbral de confiabilidad (0,3).

### Chequeos fijados de antemano

- **Few-shot:** la pérdida de SciQ, ARC-Easy, PubMedQA y MedMCQA tiene que bajar
  claramente respecto del primer experimento. Si no baja, el diagnóstico del formato
  era incorrecto, cualquiera sea el resultado de H2.
- **H1:** tiene que seguir cumpliéndose con las ventanas aleatorias.

### Lo que no se va a hacer

Elegir capas, checkpoints o variantes de la medida según cuál dé mejor resultado;
sacar tareas que fallen; correr más variantes si esta no da. Si el segundo experimento
no cumple el criterio, H2 se reporta como no cumplida en ambos, con el diagnóstico.

---

## H2 — Resultado del segundo experimento

- Fecha: 2026-11-10
- Chequeo few-shot (pérdida antes → después): PubMedQA 8,40 → 2,70; SciQ 6,16 → 4,12;
  ARC-Easy 5,86 → 5,12; MedMCQA 5,17 → 4,66. Baja clara en las dos primeras, moderada
  en las otras dos.
- H1 con ventanas aleatorias: se cumple. Entre mitades 0,893–0,929 (peor caso 0,876);
  máximo entre dominios 0,798 (Matemática–Python; antes 0,776); identificación 100%.
- S = 0,534; p (permutación) = 0,0036 (9 de 2520); IC 95% = (0,138; 0,766)
- Criterio original: 4 de 8 (igual que en el primer experimento)
- Test por grupo (prosa/formal): p = 0,014
- Robustez: p < 0,005 en las cinco variantes de la medida.
- Conclusión: H2 se cumple según el criterio declarado, pero de forma parcial. El
  efecto está concentrado en el bloque formal: GSM8K, AQuA-RAT y HumanEval se alinean
  con Matemática y Python, y no con arXiv ni PubMed. Las cuatro tareas de prosa (SciQ,
  ARC-Easy, PubMedQA, MedMCQA) no muestran alineación con ningún subdominio. Dentro de
  cada grupo los dominios no se distinguen tarea por tarea.
- Sobre el diagnóstico: el few-shot redujo la pérdida (el formato era un problema real)
  pero no generó alineación en las tareas de prosa, así que el formato no era la causa
  de esa falta de alineación. La ventana aleatoria no cambió el resultado de MBPP.
  De las tres causas propuestas, la que explicaba el primer resultado era la tercera:
  el criterio de aciertos no detectaba una estructura que existe a nivel de grupo.

---

## H3 — Predicción de la transferencia: diseño declarado el 2026-11-10, antes de entrenar

**Pregunta.** ¿La alineación geométrica entre un subdominio D y una tarea T predice
cuánto mejora T al aumentar la proporción de D en el entrenamiento?

### Intervención

Continuación del preentrenamiento de Pythia-160M (`step143000`), una corrida por
condición y por semilla, todas desde el mismo checkpoint.

- **Base:** los 4 subdominios en partes iguales.
- **Condición D** (una por subdominio): la misma secuencia de entrenamiento que la
  base, con una fracción α = 0,5 de las posiciones reemplazada por texto de D. La
  proporción de D pasa de 25% a 62,5%.
- Para una misma semilla, todas las condiciones comparten el orden, las secuencias de
  la base y las posiciones reemplazadas. Lo único que cambia son los textos
  reemplazados.
- 3 semillas (0, 1, 2): 15 corridas.

### Variables fijas

Presupuesto de 2M de tokens por corrida, secuencias de 512 tokens, lote de 8, AdamW
(tasa 2e-5 constante tras 50 pasos de calentamiento, betas 0,9/0,95, weight decay
0,01, recorte de gradiente 1,0). El script rechaza corridas con otra configuración.

*Presupuesto y tasa se fijan antes de ver ningún efecto. Si el piloto de velocidad
muestra que 15 corridas no entran en el tiempo disponible, se reduce el presupuesto
de tokens antes de empezar y se anota acá.*

### Datos de entrenamiento

- Documentos **distintos** de los usados para estimar los gradientes (H1 y H2).
- Descontaminación: se descarta todo documento que comparta un 13-grama con algún
  ejemplo de las tareas.
- 200 secuencias de cada subdominio se reservan para evaluar y no se usan al entrenar.

### Medición

E[D, T] = pérdida de T en la base − pérdida de T en la condición D, sobre la mitad B
de cada tarea (no usada para calcular gradientes), comparando ejemplo a ejemplo y
promediando sobre semillas. Pérdida solo sobre la respuesta, con los mismos prompts
que en H2.

### Predicción

P[D, T] = ⟨g_T, g_D − c⟩, el producto interno entre el gradiente de la tarea (mitad A)
y la dirección del subdominio relativa a la dirección común. Sale de la expansión de
primer orden (survey, ec. 5) y está calculada con los gradientes de H1 y H2, **antes**
de entrenar.

### Criterio

Correlación de Spearman entre P y E sobre los 40 pares (4 subdominios × 10 tareas).
**H3 queda respaldada si ρ > 0 y p < 0,05** en un test de permutación de las tareas
(se permutan las columnas de la matriz de predicción).

Análisis secundarios, que no deciden el veredicto: coincidencia por tarea entre el
subdominio predicho como más útil y el medido; acuerdo de signo; comparación con los
predictores basados en coseno; control positivo subdominio → subdominio (16 pares).

### Chequeo de la intervención (se mira antes que las tareas)

Para cada subdominio, la condición D tiene que tener menor pérdida que la base en el
texto reservado de D, con una diferencia mayor que 2 errores estándar. Se revisa al
terminar la semilla 0, **sin mirar las tareas**. Si no se cumple, el entrenamiento fue
demasiado débil: se aumenta la intensidad una vez (tokens o tasa), se anota acá y se
empieza de nuevo. Si en el análisis final el chequeo no pasa, H3 se reporta como no
concluyente.

### Predicciones concretas que dejó H2

1. Python mejora GSM8K casi tanto como Matemática.
2. arXiv y PubMed mejoran las tareas formales menos que la base (efecto negativo).
3. En las tareas de prosa, los cuatro subdominios dan efectos parecidos.

### Lo que no se va a hacer

Cambiar el predictor principal, el criterio o las variables fijas después de ver los
efectos; descartar tareas, subdominios o semillas; repetir con otra configuración si
el resultado no es el esperado.

---

## H3 — Resultado

- Fecha: 2026-11-11
- Configuración final: 2M tokens, α = 0,5, tasa 2e-5 (sin cambios respecto de lo declarado).
- Chequeo de la intervención: pasa. Mejora en texto reservado del propio dominio (3 semillas):
  arXiv 0,099; PubMed 0,076; Matemática 0,069; Python 0,057 (13 a 35 errores estándar).
- Spearman ρ = 0,123; p = 0,255; IC 95% = [0,057; 0,212]
- Coincidencias por tarea: 4 de 10 (MedMCQA, GSM8K, AQuA-RAT, LAMBADA)
- Control positivo subdominio → subdominio: ρ = 0,768
- Predicciones de H2: (1) no se cumple: Python → GSM8K −0,050, Matemática → GSM8K +0,057;
  (2) se cumple: arXiv y PubMed tienen efecto negativo en las 4 tareas formales;
  (3) no se cumple: las tareas de prosa son las de mayor diferencia entre subdominios.
- Predictores secundarios: coseno relativo corregido ρ = 0,247 (p = 0,056); no se
  cambia el predictor principal.
- Conclusión: H3 no queda respaldada. La intervención funcionó y la geometría predice
  la transferencia entre subdominios (control positivo), pero no el efecto sobre las
  tareas. En las tareas de respuesta larga, el efecto medido sigue el emparejamiento
  tarea–dominio (cada dominio mejora sus tareas y empeora las demás); la geometría
  había predicho una transferencia más amplia entre dominios similares
  (Matemática–Python), que el entrenamiento no mostró.
- Análisis posterior (exploratorio): ρ = 0,51 en las tareas de respuesta larga y
  −0,14 en las de respuesta corta. Los efectos de los cuatro subdominios promedian
  negativo en las diez tareas (la teoría de primer orden predice cero), lo que indica
  efectos de curvatura que el predictor no contempla.

---

## H3 — Segundo experimento: diseño declarado el 2026-11-11, antes de entrenar

El primer experimento dio un resultado negativo con la intervención funcionando: el
entrenamiento movió el modelo, pero la predicción geométrica no anticipó qué tareas
mejoraron. El segundo experimento hace tres preguntas que el primero deja abiertas:

1. **¿El negativo se sostiene con 10 veces más entrenamiento?** Con 2M tokens los
   efectos sobre las tareas son chicos (milésimas de nat)¹. Si el negativo se debía al
   ruido, con más entrenamiento la correlación debería subir. Si se mantiene, el
   negativo es más firme. Advertencia de antemano: la predicción sale de una expansión
   de primer orden, que es más exacta cuanto más chico es el cambio del modelo; con
   más entrenamiento la predicción puede empeorar por esa razón.
   ¹ *Corrección del 12/11, después de correr: decir "milésimas" fue un error de
   lectura. En el primer experimento los efectos van de centésimas (tareas de
   respuesta larga) a décimas de nat (tareas de respuesta corta). No cambia el diseño
   ni el análisis.*
2. **¿Importa que el texto sea nuevo para el modelo?** (pregunta del survey) Se agrega
   un quinto subdominio, `arxiv_visto`: resúmenes de arXiv de 2015 a 2019, anteriores
   al corte de The Pile, con que se entrenó Pythia.
3. **¿La geometría le gana a algo barato?** Se agrega una comparación que no usa el
   modelo: cuántas palabras comparten la tarea y el subdominio.

### Qué cambia respecto del primer experimento

| | Primer experimento | Segundo |
|---|---|---|
| Presupuesto por corrida | 2M tokens (488 pasos) | 20M tokens (4882 pasos) |
| Condiciones | base + 4 subdominios | base + 4 subdominios + `arxiv_visto` |
| Corridas | 15 | 18 (6 condiciones × 3 semillas) |
| Hardware | Mac (MPS), cálculo en float32 | Kaggle (T4), pesos en float32 y cálculo en float16 con `torch.autocast` y `GradScaler` |
| Documentos de entrenamiento | los de `data/domains_train/` | descargados de nuevo, en mayor cantidad (ver abajo) |

El cambio de precisión es necesario por tiempo: en float32 una corrida de 20M tokens
en una T4 tarda más de una hora. Los pesos y el optimizador siguen en float32. La
evaluación (pérdidas de las tareas y de los dominios) se hace en float32, igual que
en el primer experimento.

### Lo que no cambia

Modelo y checkpoint; α = 0,5 (la proporción de D en su condición pasa de 25% a
62,5%); tasa 2e-5 constante tras 50 pasos de calentamiento; AdamW (0,9/0,95), weight
decay 0,01, recorte 1,0; secuencias de 512 tokens, lote de 8; armado de las
secuencias (`build_sequences`): para una semilla, todas las condiciones comparten
orden, secuencias de la base y posiciones reemplazadas; descontaminación por
13-gramas; 200 secuencias de cada subdominio reservadas para evaluar; tareas, mitades
A y B y prompts de H2; medición E[D, T]; **predictor principal P = ⟨g_T, g_D − c⟩**;
**criterio principal** (Spearman sobre los 40 pares de los 4 subdominios de la base,
test de permutación de las tareas, respaldada si ρ > 0 y p < 0,05); chequeo de la
intervención (mismo criterio: mejora en su propio texto reservado mayor que 2 errores
estándar).

El criterio principal se calcula **sobre los mismos 40 pares** que el primer
experimento, para que los dos resultados se puedan comparar directamente.
`arxiv_visto` no entra en el criterio principal ni en la dirección común c.

### Datos

- **Documentos nuevos** (`scripts/fetch_h3_segundo.py`), distintos de los usados para
  estimar los gradientes (excluidos contra `data/domains/` por id en arXiv y PubMed, y por
  texto idéntico en OpenWebMath y Python):
  - arXiv: resúmenes de las mismas 8 categorías con primera versión entre 2024-01-01 y
    2026-09-30; 9000 por categoría al azar (semilla 0), del snapshot de metadatos de
    arXiv en Kaggle (`Cornell-University/arxiv`, versión del 2026-11-08). Se usa el
    snapshot porque la API corta por límite de consultas (error 429).
  - PubMed: resúmenes publicados entre 2024-01 y 2026-09, pedidos por mes.
  - OpenWebMath y Python (`codeparrot/codeparrot-clean-valid`): se saltan los primeros
    15.000 documentos del dataset (igual que el primer experimento) y se leen hasta
    juntar ~17M tokens.
  - `arxiv_visto`: igual, con primera versión entre 2015-01-01 y 2019-12-31, 7300 por
    categoría. 300 por categoría (2400), elegidos al azar con semilla 0,
    se apartan para estimar su gradiente; el resto es para entrenar.
- Si los documentos de gradiente de H1/H2 (`data/domains/`) no están disponibles al
  preparar los datos, se entrena igual y la superposición se verifica después, por id
  y por texto; se reporta cuántos documentos de entrenamiento coinciden. En arXiv no
  puede haber (los de gradiente son de noviembre de 2026; los de entrenamiento terminan
  en septiembre) y en OpenWebMath y Python tampoco (se saltan los primeros 15.000).
- Hacen falta 29.296 secuencias de 512 tokens por subdominio de la base (~15M tokens)
  y 19.531 de `arxiv_visto` (~10M), más las 200 reservadas para evaluar.
- La condición `arxiv_visto` reemplaza las mismas posiciones que las demás
  condiciones, con secuencias de `arxiv_visto` sorteadas por separado; el sorteo de la
  base no cambia.

### Gradientes

Se recalculan en Kaggle los sketches de los 4 subdominios y de las 10 tareas con los
mismos documentos, ejemplos y parámetros que H1 y H2 (`compute_sketches.py`,
`compute_task_sketches.py`), y se agrega `arxiv_visto`. **Chequeo de reproducción:**
la predicción P de los 40 pares tiene que coincidir con `results/h3/prediccion.csv`
(correlación > 0,99). Si no coincide, se usa la de `results/h3/` para los 40 pares y
se anota.

### Chequeo de `arxiv_visto` (antes de mirar efectos)

La pérdida del modelo sin entrenar en los 2400 documentos de gradiente de
`arxiv_visto` tiene que ser menor que en los 2000 de `arxiv`. Si no lo es, el control
de novedad se reporta como no informativo.

### Análisis secundarios declarados (no deciden el veredicto)

1. **Respuesta larga (confirmatorio del análisis exploratorio del primer
   experimento).** En GSM8K, AQuA-RAT, HumanEval y MBPP: promedio sobre las 4 tareas
   del Spearman entre P y E dentro de cada tarea (4 subdominios). Test: se permutan los
   subdominios dentro de cada tarea, de forma independiente (20.000 permutaciones),
   p unilateral. Se considera confirmado si p < 0,05.
2. **Comparación barata, n-gramas.** P0[D, T] = proporción de las secuencias distintas
   de 4 palabras de la mitad A de T (prompt y respuesta; minúsculas, espacios
   normalizados) que aparecen al menos una vez en los documentos de entrenamiento de
   D, menos el promedio de esa proporción sobre los 4 subdominios de la base (igual
   que P, es relativa a la base). Se reporta el mismo Spearman y test que el criterio
   principal. Lectura: la geometría aporta algo sobre el solapamiento de palabras solo
   si su ρ es mayor que el de P0.
3. **Novedad.** Para cada tarea, N[T] = E[arxiv, T] − E[arxiv_visto, T], comparando
   ejemplo a ejemplo y promediando sobre semillas, con su error estándar. Hipótesis del
   survey: el texto nuevo ayuda más (N > 0), sobre todo en SciQ y ARC-Easy. También el
   valor predicho P[arxiv_visto, T] contra el medido E[arxiv_visto, T], y el Spearman
   sobre los 50 pares.
4. **Comparación entre experimentos.** Correlación entre la matriz E del primer
   experimento y la del segundo (40 pares): si el patrón de efectos se mantiene al
   escalar el entrenamiento.
5. Los mismos predictores secundarios que el primer experimento (cosenos) y el
   control positivo subdominio → subdominio.

### Tiempo y qué se hace si no alcanza

Dos sesiones de Kaggle independientes: (a) entrenamiento: semilla 0 de las 6
condiciones, después semillas 1 y 2, repartidas entre las 2 GPUs; (b) gradientes y
predicción. La predicción no depende del entrenamiento, y el entrenamiento no usa la
predicción: se pueden correr en cualquier orden. Si el
jueves 12/11 a las 18:00 no están las 3 semillas, el análisis se hace con las semillas
completas que haya (todas las condiciones de esa semilla) y se anota.

### Lo que no se va a hacer

Cambiar el predictor principal, el criterio, α, la tasa o el presupuesto después de ver
efectos; descartar tareas, subdominios o semillas completas; repetir con otra
configuración si el resultado no es el esperado. Si el chequeo de la intervención no
pasa con 20M tokens, H3 se reporta como no concluyente en este experimento.

---

## H3 — Resultado del segundo experimento

- Fecha: 2026-11-12. 18 corridas en Kaggle (2 × T4), 3 semillas completas, ~33–37 min
  por corrida. Configuración sin cambios respecto de lo declarado.
- **Predicción usada:** la de `results/h3/prediccion.csv`, calculada por el primer
  experimento antes de entrenar (mismo predictor, mismos gradientes). No se pudo
  recalcular porque faltan en esta copia los documentos de gradiente
  (`data/domains/`); la declaración prevé este caso. Quedaban pendientes por la misma
  razón el chequeo de reproducción, la predicción de `arxiv_visto`, el chequeo de
  `arxiv_visto` y los predictores secundarios por coseno: ver la actualización del
  13/11 más abajo.
- Chequeo de la intervención: pasa. Mejora en el propio texto reservado, en errores
  estándar: arXiv 32, PubMed 30, Matemática 17, Python 27, `arxiv_visto` 40.
- **Criterio principal: Spearman ρ = 0,558; p = 0,00015 (20.000 permutaciones);
  IC 95% = [0,43; 0,59]. H3 queda respaldada en este experimento.**
- Coincidencias por tarea: 5 de 10 (ARC-Easy, MedMCQA, GSM8K, AQuA-RAT, LAMBADA).
- Respuesta larga (confirmatorio): ρ medio dentro de cada tarea = 0,60; p = 0,021.
  Se confirma lo que el primer experimento había mostrado de forma exploratoria.
- Comparación barata (n-gramas): ρ = 0,515; p = 0,0024. Empatan con la geometría
  (0,558 contra 0,515): la diferencia no se testeó y con 40 pares está dentro del
  ruido. *(Corregido el 13/11: antes decía "la geometría le gana por poco".)* Las dos predicciones se parecen poco entre sí (ρ = 0,38), y
  cada una sigue correlacionando con el efecto descontando la otra (Spearman parcial:
  geometría 0,46; n-gramas 0,39; análisis no declarado, exploratorio). En el primer
  experimento los n-gramas daban ρ = 0,22 (p = 0,38).
- Comparación entre experimentos: la matriz de efectos se parece poco a la del primero
  (Spearman 0,38) y no es más grande (mediana de |E| 0,8 veces la del primero). Diez
  veces más entrenamiento cambió el efecto sobre el texto de cada dominio, no el tamaño
  del efecto sobre las tareas.
- Novedad: N = E[arxiv] − E[arxiv_visto] es negativo en SciQ (−0,20 ± 0,035) y en
  ARC-Easy (−0,05 ± 0,03): el texto viejo ayudó **más** que el nuevo, al revés de lo
  esperado. El chequeo de `arxiv_visto` dio válido (ver la actualización del 13/11).
- Conclusión provisoria: con 2M tokens la geometría no predijo la transferencia
  (ρ = 0,12); con 20M sí (ρ = 0,56), con la misma predicción calculada antes de
  entrenar. La advertencia de la declaración (que más entrenamiento podía empeorar la
  aproximación de primer orden) no se cumplió. Una lectura posible, no verificada: con
  2M tokens los efectos sobre las tareas eran sobre todo ruido de corrida, y la
  geometría solo se ve cuando el entrenamiento es suficiente. El acierto es por grupo
  y por tarea de respuesta larga; dentro de las tareas de prosa sigue fallando a veces
  (SciQ, HellaSwag) y en código predice Matemática donde gana Python.

### Actualización del 13/11: gradientes recalculados

Llegaron los documentos de gradiente de H1/H2 (`data/domains/`). Se corrió la sesión
de gradientes en Kaggle (`MODE = "geom"`) y se rehízo el análisis. Ningún número del
criterio principal cambia.

- **Superposición entrenamiento–gradiente** (verificación declarada): arXiv, Matemática
  y Python, 0 documentos. PubMed, 262 de 66.000 (0,4 %) coinciden por id y texto. No se
  excluyeron porque `data/domains/` no estaba al preparar los datos; no se reentrena.
- **Chequeo de reproducción: no pasa.** La predicción recalculada correlaciona 0,95
  (Pearson; Spearman 0,96) con la de `results/h3/`, por debajo del umbral declarado de
  0,99. Causa probable, no verificada: la de `results/h3/` se calculó en MPS (Mac) y
  esta en CUDA (T4). Según lo declarado, el criterio principal sigue con
  `results/h3/prediccion.csv` (`results/h3_segundo/prediccion.csv`). La recalculada
  queda en `prediccion_recalculada.csv` y se usa solo para `arxiv_visto` y como
  robustez: con ella el criterio principal da ρ = 0,570, p = 0,0001.
- **Chequeo de `arxiv_visto`: válido.** Pérdida del modelo sin entrenar: `arxiv_visto`
  3,26 ± 0,009 contra `arxiv` 3,81 ± 0,013. El modelo conoce mejor el texto de 2015–2019,
  así que la comparación de novedad es informativa. Sigue teniendo una limitación del
  diseño: viejo contra nuevo también cambia los temas (por ejemplo, el peso de modelos
  de lenguaje en `cs.CL` y `cs.LG`), así que N < 0 en SciQ no se puede atribuir solo a
  la novedad.
- **Predicción de `arxiv_visto` contra lo medido:** Spearman −0,006 sobre las 10
  tareas. La geometría no anticipa el perfil de `arxiv_visto`: predice algo muy distinto
  de `arxiv` (por ejemplo, PubMedQA +42 contra −17), pero los efectos medidos de los dos
  se parecen. Sobre los 50 pares (con `arxiv_visto`): ρ = 0,42, p = 0,0026.
- **Predictores por coseno:** coseno relativo ρ = 0,53, corregido ρ = 0,52 (los dos
  p = 0,0002); coseno crudo, sin restar la dirección común, ρ = −0,12 (p = 0,91). Restar
  la dirección común es lo que hace funcionar a la predicción.
- **Control positivo subdominio → subdominio:** ρ = 0,74.

### Análisis exploratorios del 13/11 (decididos después de ver los resultados)

No deciden nada; responden dos objeciones a la lectura del resultado.
`scripts/exploratorio_h3_segundo.py`, salida `results/h3_segundo/exploratorio.json`.

1. **¿El acierto es solo "prosa contra formal"?** Predictor de familia: +1 si el
   subdominio y la tarea son de la misma familia, −1 si no, 0 en las tareas de control.
   Solo con eso, ρ = 0,21 (p = 0,037). La geometría descontando la familia sigue en
   ρ = 0,53 (Spearman parcial); la familia descontando la geometría queda en −0,05. La
   geometría captura bastante más que la familia. Pero **dentro de cada familia no
   distingue a los hermanos**: en 12 de 20 comparaciones (arXiv contra PubMed y
   Matemática contra Python, en cada tarea) ordena igual que el efecto medido; por azar,
   10 (p = 0,25). Coincide con H2.
2. **¿La geometría es mejor que los n-gramas?** Diferencia de ρ = 0,043, IC 95 %
   [−0,06; 0,11] por bootstrap sobre los ejemplos. No se distinguen: empatan. El
   intervalo solo cubre el ruido de medición del efecto, no la incertidumbre de las
   predicciones, así que es optimista.

---

## H3 — Tercer experimento (50M tokens): diseño declarado el 2026-11-13, antes de entrenar

**Pregunta.** ¿El resultado del segundo experimento se sostiene con 2,5 veces más
entrenamiento? Con 2M tokens la predicción no funcionó (ρ = 0,12) y con 20M sí
(ρ = 0,56). Este experimento agrega un tercer punto a esa curva. Se decidió después de
ver los dos anteriores; por eso se declara completo antes de entrenar y se reportan los
tres experimentos, salga lo que salga.

### Qué cambia respecto del segundo experimento

| | Segundo | Tercero |
|---|---|---|
| Presupuesto por corrida | 20M tokens (4882 pasos) | 50M tokens (97.656 secuencias, redondeadas a múltiplo de 4; 12.207 pasos) |
| Condiciones | base + 4 subdominios + `arxiv_visto` | base + 4 subdominios |
| Corridas | 18 | 15 (5 condiciones × 3 semillas) |
| Secuencias necesarias por subdominio | 29.295 | 73.242 (24.414 de la base + 48.828 de reemplazo), más 200 reservadas |

`arxiv_visto` queda afuera: lo que tenía que mostrar ya lo mostró con 20M (el chequeo
dio válido y la geometría no anticipa su perfil), y no entra en el criterio principal.

### Lo que no cambia

Todo lo demás del segundo experimento: modelo y checkpoint; α = 0,5; tasa 2e-5
constante tras 50 pasos de calentamiento; AdamW (0,9/0,95), weight decay 0,01, recorte
1,0; secuencias de 512 tokens, lote de 8; pesos en float32 y cálculo en float16;
evaluación en float32; armado de las secuencias (`build_sequences`); descontaminación
por 13-gramas; exclusión de los documentos de gradiente (`data/domains/`, que ahora sí
está); 200 secuencias reservadas por subdominio; tareas, mitades y prompts; medición
E[D, T]; **predictor principal P = ⟨g_T, g_D − c⟩, la misma predicción de
`results/h3/prediccion.csv`**; **criterio principal** (Spearman sobre los 40 pares, test
de permutación de las tareas, respaldada si ρ > 0, p < 0,05 y el chequeo de la
intervención pasa).

### Datos

Documentos nuevos, en `data/h3_50m/` (los de 20M no se tocan):

- arXiv: mismas 8 categorías y mismas fechas (2024-01-01 a 2026-09-30), del mismo
  snapshot de Kaggle, hasta 22.000 por categoría al azar (semilla 0). Disponibles:
  cs.LG 128.496, cs.CV 74.689, cs.CL 49.567, quant-ph 43.183, cond-mat.mtrl-sci 21.983,
  hep-th 20.016, astro-ph.GA 18.618, cs.DS 6.184. Las cuatro últimas se toman enteras,
  así que pesan algo menos que en el segundo experimento: es una diferencia de mezcla
  entre los dos experimentos y se reporta como limitación. Si el snapshot de Kaggle se
  actualizó desde el 2026-11-08, se usa la versión vigente (las fechas de los resúmenes
  no cambian).
- PubMed: 4000 resúmenes por mes, de 2024-01 a 2026-09.
- OpenWebMath y Python: se saltan los primeros 15.000 documentos y se lee hasta juntar
  40M tokens.

Los datos se empezaron a bajar el 13/11, antes de escribir esta declaración y sin
haber entrenado nada con ellos.

### Cómo se lee el resultado

| Resultado | Lectura |
|---|---|
| Intervención pasa, ρ > 0, p < 0,05 | La señal se sostiene con más entrenamiento: el resultado de 20M no fue suerte |
| Intervención pasa, p ≥ 0,05 | La predicción funciona en una franja de entrenamiento: con más, el modelo se aleja del punto donde se calcularon los gradientes y la aproximación de primer orden deja de servir |
| Intervención no pasa | No concluyente |

### Análisis secundarios (no deciden el veredicto)

1. Curva de ρ en 2M, 20M y 50M. Solo descriptiva: con 3 puntos no se testea una
   tendencia.
2. n-gramas recalculados con los documentos de entrenamiento de 50M; mismo test.
3. Respuesta larga (mismo test que en el segundo experimento).
4. Predictor de familia y comparación dentro de cada familia (los análisis
   exploratorios del 13/11, ahora declarados de antemano).
5. Comparación de la matriz E con la de los experimentos anteriores.
6. Predictores por coseno y control positivo subdominio → subdominio.

### Tiempo

~1,5 h por corrida en una T4. Dos sesiones de Kaggle, 2 GPUs en paralelo: (a) semillas
0 y 1 (10 corridas, más el modelo sin entrenar), (b) semilla 2 (5 corridas). Si una
sesión se corta, se relanza: las corridas hechas se saltean. Si no se completan las 3
semillas, el análisis se hace con las semillas completas y se anota.

### Lo que no se va a hacer

Cambiar el predictor, el criterio, α, la tasa o el presupuesto después de ver efectos;
descartar tareas, subdominios o semillas completas; correr 100M u otra configuración si
el resultado no es el esperado.

---

## H3 — Resultado del tercer experimento (50M tokens)

- Fecha: 2026-11-16. 15 corridas completas (5 condiciones × 3 semillas) en dos sesiones de
  Kaggle, ~66–77 min cada una. Análisis: `scripts/analyze_h3_50m.py`; salida en
  `results/h3_50m/` (`resumen.json`, `verdict.csv`).
- Chequeo de la intervención: pasa. Mejora en el texto reservado del propio subdominio,
  en errores estándar: arXiv 45,6; PubMed 30,2; Matemática 12,9; Python 31,9.
- **Criterio principal: ρ = 0,288, p = 0,154 (IC por bootstrap de ejemplos 0,19–0,36);
  mejor subdominio acertado en 4 de 10 tareas. No respaldada.**
- Lectura según la tabla declarada (intervención pasa, p ≥ 0,05): la predicción funciona
  en una franja de entrenamiento y deja de servir con más.

### Secundarios (declarados, no deciden)

1. Curva de ρ: 2M 0,12 · 20M 0,56 · 50M 0,29. Descriptiva.
2. n-gramas recalculados con los documentos de 50M: ρ = 0,10, p = 0,29. Geometría menos
   n-gramas: 0,19, IC 95 % (0,07; 0,29). Con 50M la geometría le gana al predictor barato,
   aunque ninguno de los dos pasa el criterio.
3. Respuesta larga (GSM8K, AQuA, HumanEval, MBPP): ρ medio dentro de tarea 0,80,
   p = 0,0016 (con 20M: 0,60, p = 0,021).
4. Familia: G (prosa/formal) ρ = 0,33, p = 0,005. Parcial de la geometría descontando la
   familia 0,17; de la familia descontando la geometría 0,23. Dentro de familia: 10 de 20
   (azar). Con 50M lo que acierta la geometría en el cuadro completo es casi todo familia.
5. Comparación de E: Spearman de E(50M) con E(2M) 0,58; con E(20M) 0,17. Escala (mediana
   |E|): 0,71 veces la de 2M y 0,89 la de 20M.
6. Coseno relativo corregido 0,45 (p = 0,019); relativo 0,44 (p = 0,023); crudo 0,22
   (p = 0,15); predicción recalculada 0,25 (p = 0,23). Control subdominio → subdominio en
   `resumen.json`.

### Lectura

El resultado de 20M no se sostiene con 2,5 veces más entrenamiento. Dos explicaciones
compatibles con los datos, que este diseño no separa:

- La de la tabla declarada: con más entrenamiento el modelo se aleja del punto donde se
  calcularon los gradientes y la aproximación de primer orden deja de valer.
- Que el patrón de 20M fuera en parte propio de esa muestra: el patrón de efectos de 50M
  se parece al de 2M (0,58) y casi nada al de 20M (0,17). Los tres experimentos usan
  documentos de entrenamiento distintos, así que parte de la variación entre ellos puede
  venir de los datos y no del presupuesto.

Lo que se mantiene en 20M y 50M: en las tareas formales de respuesta larga la geometría
ordena bien los subdominios, y no distingue entre subdominios hermanos.

---

## H3 — Comparación contra el modelo original (2026-11-19, por el issue #4)

Análisis posterior, sin cómputo nuevo: los tres experimentos ya guardaban el modelo
original (`pretrained_s0.npz`), pero todos los efectos se midieron contra la mezcla.
Script: `scripts/compare_pretrained.py`. Salida: `results/vs_original/`.
Cambio = pérdida del entrenado − pérdida del original (positivo = peor).

**Tareas.** Entrenar empeora casi todo, en los tres experimentos. Celdas con cambio
claro (más de 2 errores estándar):

| Experimento | Pasos | Empeora | Mejora |
|---|---|---|---|
| 2M | 488 | 50 de 50 | ninguna |
| 20M | 4.882 | 58 de 60 | Matemática → AQuA (−0,07) |
| 50M | 12.207 | 43 de 50 | Matemática → AQuA (−0,13); Python → HumanEval (−0,04) y MBPP (−0,03) |

Mezcla contra el original: LAMBADA +1,70 / +0,98 / +0,79; SciQ +0,61 / +0,90 / +0,58;
MedMCQA +0,44 / +0,42 / +0,42 (2M / 20M / 50M).

**Texto reservado del propio dominio.**
- Con 2M, Matemática (+0,08) y Python (+0,07) quedan **peor** que el original incluso en
  su propio texto.
- Con 20M y 50M los cuatro dominios mejoran en su propio texto (−0,11 a −0,38 a 50M).

**Curva de entrenamiento** (mezcla, 50M, media de 3 semillas):
- Pasos 0–50: 2,77.
- Pasos 50–200: 2,88.
- Pasos 1000–3000: 2,83.
- Pasos 3000–6000: 2,77.
- Pasos 6000 en adelante: 2,73.

La pérdida sube después del calentamiento y recién vuelve al valor inicial cerca del paso
3.000–6.000. Con lote 8 × 512, el experimento de 2M terminó entero dentro de esa subida,
y el de 20M termina cuando la pérdida vuelve.

**Lectura.**
- El "efecto" de H3 medido contra la mezcla compara qué texto empeora menos, no cuál
  ayuda.
- En 2M ni siquiera el propio dominio mejoró: ese experimento midió sobre todo el golpe
  inicial del entrenamiento.
- Esto no cambia los veredictos declarados, pero sí cómo leerlos: los tres experimentos
  de H3 quedan como exploratorios, como pide el issue.

---

## Barrido de la configuración de entrenamiento: declarado el 2026-11-19, antes de correr

**Por qué.**
- Con la configuración de H3 (tasa 2e-5, lote de 8, 50 pasos de calentamiento), la
  pérdida sube después del calentamiento y tarda ~3.000–6.000 pasos en volver (sección
  anterior).
- Hipótesis, no verificada: el lote es ~500 veces más chico que el del preentrenamiento
  de Pythia (~2M tokens por paso). AdamW, recién creado, da pasos de tamaño parecido sin
  importar cuánto ruido tiene el gradiente, así que con lotes chicos los pasos son casi
  todo ruido.
- El issue #4 pide encontrar una configuración donde la pérdida en texto reservado baje
  desde el principio, antes de cualquier experimento nuevo.

**Qué se corre.**
- Entrenamiento sobre la mezcla (los 4 subdominios en partes iguales, datos de
  `data/h3_50m`), 5M de tokens, semilla 0.
- Grilla de 16 configuraciones:
  - Tasa: 1e-6, 3e-6, 1e-5, 2e-5.
  - Lote efectivo: 8 o 64 secuencias de 512 (64 = 8 × 8 por acumulación de gradiente).
  - Calentamiento: 200k o 1M de tokens.
- Después del calentamiento la tasa queda constante, como en H3. El resto, igual que H3.
- Código: `src/entrenamiento.py` y `scripts/barrido_entrenamiento.py`.

**Medición.**
- Pérdida por token en 200 secuencias reservadas (50 por subdominio, las primeras de cada
  `*_eval.npy`):
  - antes de entrenar;
  - cada ~131k tokens;
  - al final.
- Al final, además, las tareas (mitad B) y las 800 secuencias reservadas, igual que en
  H3, contra el modelo original.

**Criterio de elección (fijado antes de correr).**
- Una configuración "no sube" si la pérdida reservada de la mezcla no supera la inicial en
  más de 0,002 en ningún punto de la curva.
- Entre las que no suben se elige la de menor pérdida reservada final. Esa es la que se usa
  en lo que sigue.
- Si ninguna cumple, no se elige ninguna. Se anota y se prueba otra cosa antes de seguir;
  la primera opción es bajar más la tasa.

**Lo que no se decide con esto.**
- El barrido elige cómo entrenar. No dice nada sobre H3.
- Las tareas se miran y se reportan, pero no entran en el criterio.

## Barrido de la configuración de entrenamiento: resultado

- Fecha: 2026-11-19. 16 corridas en Kaggle (2 × T4), ~1,5 h en total. Resultados en
  `results/barrido/` (`tabla.csv`, `resumen.json`).
- **Elegida (criterio declarado): tasa 1e-5, lote efectivo 64, calentamiento 200k
  tokens.**
  - Pérdida reservada de la mezcla: 2,77 → 2,76.
  - Texto reservado contra el original: −0,098.
- **Causa del bache: el lote chico.**
  - Las 8 configuraciones con lote 64 no suben en ningún punto.
  - Con lote 8 suben las de tasa 1e-5 (+0,004 a +0,005) y 2e-5 (+0,07 a +0,08; la
    configuración de H3 es la de 2e-5, lote 8, calentamiento de 50 pasos).
  - El calentamiento casi no cambia nada.
- **Tareas contra el original** (no entran en el criterio):
  - Con la elegida, mejoran 3 de 10 y el cambio medio es +0,07 (peor).
  - Las que menos empeoran las tareas son las de tasa baja con lote 64: con 1e-6 y 3e-6
    mejoran 7–9 de 10, con cambio medio −0,01 a −0,03.
  - Entrenar con texto general sigue sin mejorar los exámenes. Por eso el paso que sigue
    entrena con ejemplos de la tarea.

---

## Condición del issue #4: declarada el 2026-11-19, antes de correr

**Qué se pide.** Un modelo entrenado que le gane al original en una tarea, contando
aciertos.

**Datos.**
- Split de entrenamiento de SciQ (11.679 ejemplos), en el formato de evaluación de
  `task_sets_v3` sin ejemplos resueltos: prompt + respuesta, separados por fin de texto y
  empaquetados en secuencias de 512.
- Se descartan los que comparten un 13-grama con cualquier ejemplo de evaluación (289).
- Quedan 2.194 secuencias para entrenar (~1,1M tokens) y 200 reservadas para la curva.
- `scripts/prepare_gate.py`.

**Entrenamiento.**
- Configuración elegida por el barrido: tasa 1e-5, lote 64, calentamiento 200k tokens.
- 3 pasadas por los datos (~100 pasos), semilla 0.
- Se guardan los pesos.

**Medición.**
- Mitad B de `task_sets_v3` (250 preguntas de SciQ), aciertos por opción múltiple como en
  `src/aciertos.py`.
- El original se evalúa igual, en la misma corrida.

**Criterio.** Se cumple si en SciQ el entrenado tiene más aciertos que el original con
p < 0,05 en un test de McNemar exacto (preguntas que uno acierta y el otro no).

**Secundario (no decide).**
- La misma receta con el split de entrenamiento de ARC-Easy (240 secuencias).
- Aciertos y pérdida en las demás tareas.
- Aciertos de GSM8K por generación, en el original y en el modelo de SciQ.

## Condición del issue #4: resultado

- Fecha: 2026-11-19. Una corrida en Kaggle (2 × T4). Resultados en `results/gate/`.
  Pesos del modelo entrenado con SciQ: `data/gate/kaggle_output/pesos/` (no se commitean).
- **Se cumple.** SciQ: aciertos 80,8% → 92,0%. Gana en 33 preguntas, pierde en 5;
  p < 0,001 (McNemar exacto).
- Curva:
  - La pérdida en ejemplos reservados de SciQ baja desde el primer punto (3,09 → 2,46).
  - La del texto general sube (2,96 → 3,36): el modelo olvida.

**Secundarios (no deciden).**
- Otras tareas, con el modelo de SciQ:
  - ARC-Easy +6,8 puntos (p = 0,08).
  - LAMBADA −13 puntos (p < 0,001).
  - PubMedQA −15 puntos (p = 0,006; su pérdida pasa de 1,5 a 5,3).
  - HellaSwag +2,8 (p = 0,12).
  - MedMCQA, AQuA y GSM8K sin cambios claros. GSM8K: 0,8% → 2,4% (2 contra 6
    preguntas), en el piso, como se esperaba.
- ARC-Easy entrenado con su propio split (240 secuencias, ~11 pasos): sin efecto
  (28,4% → 24,4%, p = 0,23). Son muy pocos pasos para concluir algo.

**Observaciones.**
- Con las opciones visibles en el prompt (task_sets_v3), el original acierta 28,4% en
  ARC-Easy y 24,8% en MedMCQA, casi azar (25%).
- En el análisis exploratorio de H2 con los prompts de la versión 2 (sin opciones
  visibles), el mismo modelo acertaba 41% en ARC-Easy, aunque sobre otras preguntas.
  Mostrar las opciones parece empeorar a un modelo de este tamaño. Habría que compararlo
  sobre las mismas preguntas antes de decidir el formato.
- Entrenar con una tarea transfiere a otras, en las dos direcciones: ayuda a ARC y
  perjudica a PubMedQA y LAMBADA. Es justo lo que mediría una H3 de transferencia entre
  tareas.

### Opciones visibles o no (exploratorio, 2026-11-19, decidido después de ver la condición)

- Mismas 250 preguntas (mitad B), mismas opciones, misma forma de puntuar. Solo cambia si
  el prompt muestra las opciones. Script: `scripts/comparar_opciones.py`. Salida:
  `results/comparar_opciones/`.

| Modelo | Tarea | Sin opciones | Con opciones | Solo sin / solo con acierta | p |
|---|---|---|---|---|---|
| Original | ARC-Easy | 44,8% | 28,4% | 72 / 31 | < 0,001 |
| Original | MedMCQA | 21,6% | 24,8% | 29 / 37 | 0,39 |
| Entrenado con SciQ | ARC-Easy | 48,8% | 35,2% | 63 / 29 | < 0,001 |
| Entrenado con SciQ | MedMCQA | 22,0% | 24,8% | 32 / 39 | 0,48 |

- En ARC-Easy, mostrar las opciones baja los aciertos 14–16 puntos, en los dos modelos.
- En MedMCQA el modelo está en el azar (25%) con los dos formatos.
- Lectura posible, no verificada: con la lista a la vista, el modelo tiende a copiar
  cualquiera de las opciones, y el puntaje deja de distinguir la correcta. Un modelo de
  160M no sabe usar la lista.
- lm-evaluation-harness evalúa ARC sin mostrar las opciones, quizás por lo mismo.

**Decisión (2026-11-19).**
- ARC-Easy y MedMCQA vuelven al prompt de la versión 2, sin opciones visibles. En
  `task_sets_v3/`, todas las tareas tienen el mismo prompt que en la versión 2 salvo
  PubMedQA (ejemplos resueltos yes, no, maybe).
- Siguen agregados los campos para contar aciertos.
- La condición del issue #4 sigue valiendo: SciQ no cambió de formato, y sus datos de
  entrenamiento y sus preguntas son los mismos.
- Los números de ARC-Easy y MedMCQA de esa corrida (la evaluación y el entrenamiento
  secundario con ARC) usaron el formato con opciones y quedan reemplazados por los de la
  tabla de arriba.

## H3 de transferencia entre tareas (declarada el 2026-11-19, antes de entrenar)

Pregunta: ¿la geometría de gradientes del modelo original predice cuánto ayuda (o
perjudica) entrenar con una tarea A a otra tarea B? Reemplaza a la H3 de subdominios
(arxiv, pubmed, math, python) como H3 principal; aquella queda como antecedente.

**Diseño.**
- Tareas de entrenamiento (6): SciQ, PubMedQA (`pqa_artificial`), MedMCQA, GSM8K,
  AQuA-RAT y HellaSwag, con sus splits de práctica en Hugging Face. Datos:
  `scripts/prepare_h3t.py` -> `data/h3t/` (formato de evaluación sin ejemplos resueltos;
  se descartan ejemplos que comparten un 13-grama con cualquier pregunta evaluada).
- Tareas evaluadas (10): las de siempre, mitad B de `task_sets_v3`.
- Entrenamiento: mismo presupuesto para todas, 6582 secuencias de 512 tokens (≈ 3,37M
  tokens), tasa 1e-5, lote 64, calentamiento 200k tokens (lo elegido en el barrido),
  semillas 0 y 1. SciQ y GSM8K tienen menos datos (1694 y 1254 secuencias) y se recorren
  ≈ 4 y ≈ 5 veces; el resto, menos de una vez.
- Script de entrenamiento y evaluación: `scripts/gate.py --n-seqs 6582 --data-dir data/h3t
  --out results/h3t`.

**Predicción (con el modelo original, antes de entrenar).** `scripts/h3t_flechas.py`.
- Flecha de entrenamiento de A: gradiente de la pérdida de lenguaje en 500 secuencias de
  práctica de A reservadas (no se entrenan).
- Flecha de evaluación de B: gradiente de la pérdida de la respuesta en la mitad A de
  `task_sets_v3`.
- P[A, B] = producto interno de las dos, con el mismo CountSketch de H1/H2 (k = 16384,
  semilla 0, parámetros "body").

**Efecto medido.** E[A, B] = pérdida de la respuesta de B en el original − en el modelo
entrenado con A (mitad B, promedio de ejemplos y de las 2 semillas). Positivo = ayudó.

**Criterio principal.** `scripts/analyze_h3t.py`.
- Para cada tarea evaluada B, Spearman entre P[·, B] y E[·, B] sobre las tareas de
  entrenamiento A ≠ B (5 o 6 valores). Se promedia sobre las 10 B.
- Nula: permutar P entre las tareas de entrenamiento, por separado en cada columna
  (20.000 veces).
- Respaldada si el promedio es > 0 con p < 0,05 y pasa el chequeo de intervención:
  entrenar con A baja la pérdida de A a más de 2 errores estándar, en las 6 tareas. Si
  el chequeo falla, el resultado no se interpreta (el entrenamiento no movió nada).

**Secundarios (no cambian el veredicto).**
- Coseno en vez de producto interno.
- Línea de base barata: proporción de 4-gramas de B que aparecen en los datos de A
  (`scripts/h3t_ngramas.py`, calculada el 2026-11-19 antes de entrenar). Si predice igual
  o mejor que los gradientes, la geometría no aporta más que el solapamiento de texto.
- Sin la fila de SciQ: el modelo entrenado con SciQ ya se vio en la condición del issue
  #4 (mismos datos y misma mitad B), así que esa fila no es del todo ciega.
- Aciertos en vez de pérdida.
- Spearman global sobre todos los pares A ≠ B.

**Riesgos conocidos.** Con 5–6 filas por columna el Spearman es muy ruidoso; el promedio
sobre 10 columnas y la nula por permutación lo compensan en parte. Las columnas no son
independientes (las mismas 6 corridas aparecen en todas).

### Verificación desde cero del gate (2026-11-19, Kaggle, `--no-cache`)

- Se recalculó todo `configs/gate.yaml` desde cero.
- **Modelo original: idéntico** en todas las tareas salvo ARC-Easy y MedMCQA. Ahí lo
  guardado era de la corrida con opciones visibles, ya descartada; la diferencia es el
  cambio de formato, no ruido.
- **Modelo entrenado con SciQ: no se reproduce bit a bit.** Pérdida de SciQ 1,451 → 1,502;
  aciertos 92,0% → 89,6%. Mismos datos, misma semilla: el entrenamiento en GPU no es
  determinista y las diferencias se acumulan en 306 pasos. La tolerancia de 0,05 nats por
  ejemplo vale para evaluar un modelo fijo, no para volver a entrenarlo.
- **La condición del issue #4 se sigue cumpliendo:** 80,8% → 89,6%, gana en 31 y pierde
  en 9, p = 0,0007 (McNemar exacto).
- Los resultados de `results/gate/` se reemplazan por los de esta corrida (formato sin
  opciones, el decidido). Los anteriores quedan en `results/gate_opciones_visibles/`.
- La variación entre corridas de entrenamiento se va a medir con las 2 semillas de la H3
  de transferencia entre tareas.

### H3 de transferencia entre tareas — resultado (2026-11-19)

- 12 corridas en Kaggle (6 tareas × 2 semillas), más flechas y original. Salida:
  `results/h3t/`. Análisis: `scripts/analyze_h3t.py`.
- **Chequeo de intervención: falla en PubMedQA.** Entrenar con PubMedQA *empeora*
  PubMedQA (−0,48 nats, −4,6 errores estándar). Las otras 5 pasan (13 a 43 errores
  estándar). Causa: `pqa_artificial` tiene 93% de respuestas "yes" y ningún "maybe"; la
  evaluación (`pqa_labeled`) tiene 136 yes, 87 no y 26 maybe. El entrenamiento le enseña a
  decir "yes": mejora los yes (+0,58), empeora los no (−0,86) y mucho los maybe (−4,75).
  Error de diseño nuestro al elegir el split, no del método.
- **Criterio principal: no respaldada.** ρ medio = −0,05, p = 0,64. Según lo declarado,
  con el chequeo fallado el resultado ni siquiera se interpreta; igual, sin la fila de
  PubMedQA tampoco hay señal (sin SciQ: ρ = 0,00).
- **Secundarios.**
  - n-gramas: ρ = 0,33, p = 0,014. La línea de base barata predice mejor que los
    gradientes.
  - Coseno: ρ = 0,20, p = 0,09.
  - Aciertos: ρ = −0,01. Global: −0,16.
- **Patrón general:** casi todo el efecto fuera de la diagonal es negativo. Entrenar con
  una tarea ayuda a esa tarea y perjudica a las demás (la excepción es SciQ → ARC-Easy,
  +1,0). El producto interno de gradientes predice casi todo positivo, así que no capta
  ese daño.
- Confiabilidad de las flechas: las de entrenamiento 0,93–0,998; las de evaluación más
  bajas en LAMBADA (0,13), HumanEval (0,23), HellaSwag (0,38), AQuA-RAT (0,45) y MedMCQA
  (0,50).

## Chequeos de cordura del entrenamiento y escalera de tasas (declarado el 2026-11-20, antes de correr)

Motivo: los tutores sospechan bugs en el entrenamiento. En la H3 entre tareas, entrenar
con cualquier tarea empeora mucho el texto general (curva "mezcla": 2,96 -> 3,38 con SciQ,
3,71 con GSM8K) y casi todas las demás tareas. Hay que separar "bug" de "olvido esperable".

**Corridas** (`configs/cordura.yaml`; datos con `scripts/prepare_cordura.py`; todas con
lote 64, calentamiento 200k tokens, semilla 0, 6582 secuencias salvo donde se indica):
- `original`: el modelo sin entrenar.
- `cero`: SciQ con tasa 0 y 640 secuencias. Recorre todo el código de entrenamiento sin
  cambiar los pesos.
- `texto_lr1e-05`, `texto_lr1e-06`: texto general de los 4 subdominios (parecido al
  preentrenamiento de Pythia), evaluado en secuencias reservadas.
- Escalera: SciQ y GSM8K con tasas 1e-7, 1e-6, 3e-6 y 1e-5 (8 corridas).

**Medidas** (`scripts/analyze_cordura.py`): cuánto mejora la tarea propia, cuánto
empeora el texto general (pérdida media en las secuencias reservadas de los 4
subdominios) y cuánto cambian las otras 9 tareas.

**Criterios.**
1. Con tasa 0, ninguna pérdida cambia más de 1e-4 nats por ejemplo. Si falla: bug en el
   código de entrenamiento o de evaluación.
2. Entrenando con texto general a 1e-5, la pérdida en texto general no sube más de 0,01
   nats. Si sube: bug (o el optimizador rompe el modelo aunque los datos sean los de
   siempre).
3. Tasa elegida: la más alta en la que, para SciQ y GSM8K, la tarea propia mejora a más de
   2 errores estándar y el texto general empeora menos de 0,05 nats. Si ninguna cumple,
   bajar la tasa no alcanza y hay que cambiar los datos (pérdida solo en la respuesta,
   mezclar texto general, o pasar los ejemplos a prosa), uno por vez.

## Chequeos de cordura — resultado (2026-11-20)

Kaggle, 2 × T4, unos 70 min. Tabla en `results/cordura/tabla.csv`, criterios en
`results/cordura/resumen.json`. "Texto" = cuánto sube la pérdida en texto general
(positivo = empeora); "otras" = cambio medio en las otras tareas (positivo = ayudó);
"propia" = mejora en la tarea entrenada (en nats, con su error estándar).

| Corrida | Texto | Otras | Propia (EE) | Aciertos SciQ |
|---|---|---|---|---|
| cero (tasa 0) | 0,000 | 0,000 | 0,000 | 80,8% → 80,8% |
| texto 1e-6 | −0,062 | +0,035 | — | — |
| texto 1e-5 | −0,088 | −0,051 | — | — |
| SciQ 1e-7 | +0,002 | +0,088 | 0,66 (0,04) | 80,8% → 80,4% |
| SciQ 1e-6 | +0,063 | +0,007 | 1,68 (0,09) | 80,8% → 86,8% |
| SciQ 3e-6 | +0,168 | −0,306 | 2,17 (0,12) | 80,8% → 90,0% |
| SciQ 1e-5 | +0,432 | −0,802 | 2,41 (0,13) | 80,8% → 90,0% |
| GSM8K 1e-7 | +0,000 | +0,014 | 0,20 (0,007) | — |
| GSM8K 1e-6 | +0,081 | −0,205 | 0,53 (0,015) | — |
| GSM8K 3e-6 | +0,249 | −0,708 | 0,72 (0,017) | — |
| GSM8K 1e-5 | +0,707 | −1,936 | 0,87 (0,021) | — |

**Criterios.**
1. Se cumple: con tasa 0 ninguna pérdida cambia (diferencia máxima exactamente 0) y los
   aciertos quedan iguales. El camino entrenamiento → evaluación no toca los pesos por
   su cuenta.
2. Se cumple: entrenar con texto general a 1e-5 *mejora* el texto general (−0,088 nats).
   Con datos parecidos al preentrenamiento, el optimizador no rompe el modelo.
3. Tasa elegida: **1e-7**. Es la única en la que el texto general empeora menos de
   0,05 nats con las dos tareas. Con 1e-6 queda apenas afuera (0,063 y 0,081).

**Lectura.** No aparece un bug. El daño crece de forma suave y ordenada con la tasa
(texto general: 0,00 → 0,06 → 0,17 → 0,43 con SciQ), que es lo que se espera del
olvido. La tasa 1e-5 elegida en el barrido era demasiado alta: los efectos de la H3
entre tareas, medidos a 1e-5, están dominados por ese olvido. Con 1e-7 el olvido
desaparece y hasta ayuda un poco a las otras tareas, pero los aciertos de SciQ no
mejoran (80,4%): la condición del issue #4 no se cumpliría con esa tasa. Hay una
tensión entre "aprender la tarea" y "no olvidar"; cambiar los datos (criterio 3) es lo
que podría permitir una tasa más alta.

## Segunda ronda tras la cordura (declarada el 2026-11-20, antes de correr)

Dos experimentos en paralelo, en kernels de Kaggle separados.

### A. H3 entre tareas con tasa 1e-7

Motivo: la cordura mostró que a 1e-5 los efectos de la H3 entre tareas son sobre todo
olvido. 1e-7 es la tasa que eligió el criterio 3.

**Diseño.** Igual que "H3 de transferencia entre tareas" (mismos datos `data/h3t`, mismas
6 tareas de entrenamiento, 6582 secuencias, lote 64, calentamiento 200k tokens, semillas 0
y 1), salvo la tasa: **1e-7**. Corridas en `results/h3t_lr1e-07` (`configs/h3t_lr1e-07.yaml`).
La predicción (flechas, coseno, n-gramas) no depende de la tasa: se reusa la de
`results/h3t`. Análisis: `python scripts/analyze_h3t.py --out results/h3t_lr1e-07`.

**Criterio principal:** el mismo que la H3 entre tareas (Spearman medio por columna > 0
con p < 0,05 y chequeo de intervención en las 6 tareas).

**Secundarios (no cambian el veredicto).**
- Los mismos que antes (coseno, n-gramas, sin SciQ, aciertos, global).
- Sin PubMedQA: ya sabemos que su chequeo de intervención falló a 1e-5 por un error
  nuestro de diseño (`pqa_artificial`, 93% "yes"). Se informa el criterio principal
  recalculado con las otras 5 filas, como secundario.
- Riesgo esperado: con 1e-7 los efectos sobre otras tareas son chicos (en la cordura,
  +0,09 y +0,01 nats en promedio). Si el chequeo de intervención pasa pero la correlación
  entre semillas de E es baja, el resultado se informa como "sin señal", no como evidencia
  en contra.

### B. Pérdida solo en la respuesta

Motivo: el criterio 3 de la cordura dejó solo 1e-7, donde SciQ no gana aciertos. Primer
cambio de datos de la lista: que la pérdida cuente solo los tokens de la respuesta (lo
que viene después de "Answer:" hasta el fin de texto), así el modelo no reaprende el
formato ni el texto de las preguntas. Implementado en `src/entrenamiento.py`
(`answer_labels`) y `scripts/gate.py --answer-only`.

**Diseño.** Igual que la escalera de la cordura (datos `data/cordura`, 6582 secuencias,
lote 64, calentamiento 200k tokens, semilla 0), con `--answer-only`, tasas 1e-6, 3e-6 y
1e-5, para SciQ y GSM8K (6 corridas + el original). Salida en `results/cordura_respuesta`
(`configs/cordura_respuesta.yaml`). Análisis: `python scripts/analyze_cordura.py --out
results/cordura_respuesta`.

Nota: en SciQ la respuesta es ~3% de los tokens (el párrafo de apoyo y la pregunta
quedan afuera), en GSM8K ~48%. Con el mismo número de secuencias, SciQ entrena con muchos
menos tokens con pérdida.

**Criterio.** Se aplica el criterio 3 de la cordura (la tarea propia mejora a más de 2
errores estándar y el texto general empeora menos de 0,05 nats, en SciQ y GSM8K). El
cambio **sirve** si la tasa más alta que cumple es 1e-6 o más (sin el cambio era 1e-7).
Secundario: a esa tasa, aciertos de SciQ contra el original (McNemar exacto, p < 0,05).
Si no sirve, el siguiente cambio es mezclar texto general en el entrenamiento.

## Segunda ronda — resultados (2026-11-24)

### A. H3 entre tareas con tasa 1e-7: **respaldada**

`results/h3t_lr1e-07/resumen.json`.
- Chequeo de intervención: pasa en las 6 tareas (entrenar con A mejora A a 2,4–28,8
  errores estándar; PubMedQA es la más justa, 2,4).
- **Criterio principal: Spearman medio 0,39, p = 0,005.** Respaldada.
- Secundarios: coseno 0,45 (p = 0,0008); n-gramas 0,31 (p = 0,018); sin PubMedQA 0,52
  (p = 0,0006); sin SciQ 0,41 (p = 0,006); en aciertos 0,18 (p = 0,17, no significativo);
  global sobre todos los pares A ≠ B 0,47.
- Los efectos se repiten entre semillas: Spearman 0,999 entre las dos semillas, sobre los
  pares A ≠ B (calculado después de ver los resultados).

**Lectura.** Con 1e-5 (olvido) la H3 no aparecía (ρ = −0,05); con 1e-7 aparece. El
producto interno predice el cambio de pérdida para pasos chicos (aproximación de primer
orden), así que es esperable que funcione justo donde el modelo se mueve poco: es un
resultado sobre el régimen de tasas bajas, no sobre cualquier entrenamiento. Los
gradientes predicen algo mejor que los n-gramas (0,39–0,45 contra 0,31), pero la
diferencia entre las dos no se testeó. En aciertos no hay señal: a 1e-7 los aciertos casi
no se mueven.

### B. Pérdida solo en la respuesta: **no sirve**

`results/cordura_respuesta/tabla.csv`. Ninguna tasa cumple el criterio 3.

| Corrida | Texto (sin cambio → con cambio) | Propia | Aciertos SciQ |
|---|---|---|---|
| SciQ 1e-6 | 0,063 → 0,078 | 1,68 → 2,12 | 86,8% → 90,0% |
| SciQ 3e-6 | 0,168 → 0,269 | 2,17 → 2,41 | 90,0% → 90,8% |
| SciQ 1e-5 | 0,432 → 0,936 | 2,41 → 2,33 | 90,0% → 90,8% |
| GSM8K 1e-6 | 0,081 → 0,065 | 0,53 → 0,56 | — |
| GSM8K 3e-6 | 0,249 → 0,196 | 0,72 → 0,74 | — |
| GSM8K 1e-5 | 0,707 → 0,662 | 0,87 → 0,89 | — |

**Lectura.** En SciQ aprende más rápido la tarea, pero olvida *más* el texto general: todo
el gradiente se concentra en pocos tokens (3% de cada secuencia). En GSM8K mejora un poco
pero no alcanza (1e-6 sigue en 0,065 > 0,05). Siguiente cambio declarado: mezclar texto
general en el entrenamiento.

## Mezcla de texto general (declarada el 2026-11-24, antes de correr)

Motivo: segundo cambio de datos de la lista del criterio 3 de la cordura (la pérdida solo
en la respuesta no sirvió). Idea: si el modelo sigue viendo texto parecido al
preentrenamiento mientras aprende la tarea, debería olvidar menos.

**Diseño.** Igual que la escalera de la cordura (pérdida completa, como en la cordura
original, para cambiar una sola cosa), pero a las 6582 secuencias de la tarea se le
**agregan** 6582 secuencias de texto general (`data/cordura/texto_train.npy`, de los
`_train` de los 4 subdominios; no se solapa con el texto con el que se evalúa), barajadas
juntas: 50% de texto, `scripts/gate.py --mix-text 0.5`. La tarea se ve lo mismo que antes;
el entrenamiento dura el doble de pasos. SciQ y GSM8K, tasas 1e-6, 3e-6 y 1e-5, semilla 0.
Salida en `results/cordura_mezcla` (`configs/cordura_mezcla.yaml`). Análisis:
`python scripts/analyze_cordura.py --out results/cordura_mezcla`.

**Criterio.** El de la cordura: el cambio **sirve** si la tasa más alta en la que la tarea
propia mejora a más de 2 errores estándar y el texto general empeora menos de 0,05 nats
(en SciQ y en GSM8K) es 1e-6 o más. Secundario: a esa tasa, aciertos de SciQ contra el
original (McNemar exacto). Si sirve, el paso siguiente es rehacer la H3 entre tareas a
esa tasa y con esta mezcla. Si no, queda el tercer cambio (pasar los ejemplos a prosa).

## Mezcla de texto general — resultado (2026-11-24)

`results/cordura_mezcla/tabla.csv`. "Otras" = cambio medio en las otras 9 tareas
(negativo = empeoran).

| Corrida | Texto (sin mezcla → con mezcla) | Otras (sin → con) | Propia (sin → con) | Aciertos SciQ (sin → con) |
|---|---|---|---|---|
| SciQ 1e-6 | +0,063 → −0,049 | +0,007 → +0,003 | 1,68 → 1,76 | 86,8% → 88,0% |
| SciQ 3e-6 | +0,168 → −0,062 | −0,306 → −0,112 | 2,17 → 2,13 | 90,0% → 89,2% |
| SciQ 1e-5 | +0,432 → −0,058 | −0,802 → −0,278 | 2,41 → 2,42 | 90,0% → 90,0% |
| GSM8K 1e-6 | +0,081 → −0,044 | −0,205 → −0,157 | 0,53 → 0,58 | — |
| GSM8K 3e-6 | +0,249 → −0,058 | −0,708 → −0,329 | 0,72 → 0,74 | — |
| GSM8K 1e-5 | +0,707 → −0,058 | −1,936 → −0,771 | 0,87 → 0,92 | — |

**Criterio: se cumple.** Tasa elegida **1e-5**: con la mezcla el texto general no empeora en
ninguna tasa (mejora ~0,05) y la tarea propia aprende igual que sin mezcla. Aciertos de
SciQ a 1e-5: 80,8% → 90,0% (McNemar p = 0,0002).

**Lectura (con cautela).** El criterio medía el olvido solo con texto general, y la mezcla
entrena con texto de las mismas fuentes (sin repetir secuencias): que ese texto no empeore
es en parte esperable. La medida más honesta del olvido son las otras tareas: la mezcla
reduce el daño a un tercio o la mitad (SciQ 1e-5: −0,80 → −0,28; GSM8K: −1,94 → −0,77),
pero no lo elimina. Lo que queda es probablemente la interferencia del formato
"Answer:", que la mezcla no toca. Siguiente paso declarado: rehacer la H3 entre tareas a
1e-5 con esta mezcla.

## H3 entre tareas con mezcla (declarada el 2026-11-24, antes de correr)

Motivo: con 1e-7 la H3 entre tareas quedó respaldada, pero ahí el modelo casi no aprende
(los aciertos no se mueven). La mezcla de texto general permite 1e-5 sin olvidar el texto
general. Pregunta: ¿la predicción sigue funcionando cuando el modelo aprende de verdad?

**Diseño.** Igual que la H3 entre tareas (`data/h3t`, 6 tareas de entrenamiento, 6582
secuencias de la tarea, lote 64, calentamiento 200k tokens, semillas 0 y 1, tasa 1e-5),
agregando 6582 secuencias de texto general (`data/cordura/texto_train.npy`, mismo que en la
mezcla de la cordura) barajadas juntas: `gate.py --mix-text 0.5 --text-file
data/cordura/texto_train.npy`. Corridas en `results/h3t_mezcla`
(`configs/h3t_mezcla.yaml`). La predicción se reusa de `results/h3t`. Análisis:
`python scripts/analyze_h3t.py --out results/h3t_mezcla`.

**Criterio principal:** el mismo de la H3 entre tareas (Spearman medio por columna > 0 con
p < 0,05 y chequeo de intervención en las 6 tareas).

**Secundarios (no cambian el veredicto):** los mismos que a 1e-7 (coseno, n-gramas, sin
PubMedQA, sin SciQ, aciertos, global).

**Qué esperamos y por qué.** La predicción es de primer orden (pasos chicos). A 1e-5 el
modelo se mueve mucho más, así que puede fallar aunque a 1e-7 funcione; además, las otras
tareas todavía empeoran por el formato "Answer:" compartido. Si ese daño fuera igual para
todas las tareas de entrenamiento no afectaría al criterio (el Spearman es por columna), pero
si depende de A (p. ej. GSM8K daña más que SciQ) puede tapar la señal. Si falla, la conclusión
es que la geometría del modelo original predice la transferencia solo en el régimen de
pasos chicos.

## H3 entre tareas con mezcla — resultado (2026-11-24)

`results/h3t_mezcla/resumen.json`. **No respaldada** según el criterio declarado.
- Chequeo de intervención: falla por PubMedQA (entrenar con PubMedQA mejora PubMedQA a
  solo 0,4 errores estándar; el resto, 14–44). Es el mismo problema de diseño de
  `pqa_artificial` (93% "yes") que ya había fallado a 1e-5 sin mezcla.
- Criterio principal: Spearman medio 0,17, p = 0,14.
- Secundarios: sin PubMedQA 0,35 (p = 0,02, intervención ok en las otras 5); coseno 0,27
  (p = 0,03); n-gramas 0,30 (p = 0,02); sin SciQ 0,22 (p = 0,11); aciertos −0,05; global
  −0,21.

**Lectura.** Más débil que a 1e-7 (0,39, p = 0,005) y sin ventaja sobre los n-gramas.
El daño de formato sigue fuerte y depende de la tarea entrenada: la columna de PubMedQA
cae de −1,8 a −4,0 nats cuando se entrena con SciQ, MedMCQA, GSM8K o AQuA-RAT, algo que el
producto interno no predice (para GSM8K → PubMedQA predice el mayor beneficio). Conclusión
con los tres experimentos: la geometría de gradientes del modelo original predice la
transferencia entre tareas en el régimen de pasos chicos (1e-7); cuando el modelo se mueve
lo suficiente para ganar aciertos, la interferencia de formato domina y la predicción deja
de superar a una línea de base de solapamiento de texto.

## Réplica de la H3 entre tareas con Pythia-410M (declarada el 2026-11-24, antes de correr)

Motivo: el único resultado positivo de la H3 entre tareas (tasa 1e-7) es con un solo
modelo. Si se repite en un modelo 2,5 veces más grande, no es una casualidad de 160M.

**Diseño.** Todo igual que "A. H3 entre tareas con tasa 1e-7" (datos `data/h3t`, 6 tareas,
6582 secuencias, lote efectivo 64, calentamiento 200k tokens, semillas 0 y 1, tasa 1e-7),
con `EleutherAI/pythia-410m` revisión `step143000`. La tasa queda fija en 1e-7 para que sea
una réplica (no se elige con la escalera). Lote 64 = micro-lote 4 × acumulación 16 (para
que entre en una T4; el resultado matemático es el mismo lote). La predicción se recalcula
con 410M: `h3t_flechas.py --model EleutherAI/pythia-410m --out results/h3t_410m` (mismo
CountSketch k = 16384, semilla 0, parámetros "body"; ahora son 24 bloques). Config:
`configs/h3t_410m.yaml`. Análisis: `analyze_h3t.py --out results/h3t_410m --pred
results/h3t_410m`.

**Criterio principal:** el mismo (Spearman medio por columna > 0 con p < 0,05 y chequeo de
intervención en las 6 tareas). Secundarios: los mismos (incluido sin PubMedQA). La réplica
**se cumple** si el criterio principal se cumple; si solo se cumple sin PubMedQA, se informa
como réplica parcial.

**Chequeo de olvido (secundario, no cambia el veredicto).** Escalera corta con 410M en
`results/cordura_410m`: original, SciQ y GSM8K a 1e-7 y 1e-6 (pérdida completa, sin
mezcla), con `analyze_cordura.py --out results/cordura_410m`. Sirve para saber si con 410M
1e-7 también está en el régimen sin olvido.

### Réplica con Pythia-410M — resultado (2026-11-25)

Corrió completa en Kaggle (2×T4; ~27 min por entrenamiento, flechas 32 min). Confiabilidad
entre semillas: Spearman ≥ 0,97 en las 6 filas.

**Veredicto según lo declarado: no se cumple.** Falla el chequeo de intervención en
MedMCQA: entrenar con MedMCQA no mejora MedMCQA (−0,007 ± 0,013, −0,6 EE). Las otras 5
tareas mejoran la propia entre 12 y 23 EE. Como el chequeo falla en MedMCQA (no en
PubMedQA), tampoco hay réplica parcial.

| Medida | 160M (1e-7) | 410M (1e-7) |
|---|---|---|
| Spearman medio por columna (producto interno) | 0,39 (p = 0,005) | **0,43 (p = 0,002)** |
| Coseno | 0,45 | 0,51 (p < 0,001) |
| Sin PubMedQA | 0,52 | 0,56 (p < 0,001) |
| n-gramas (no depende del modelo) | 0,31 | 0,39 (p = 0,003) |
| Aciertos | sin señal | 0,22 (p = 0,12) |
| Intervención | ok | falla en MedMCQA |

Lectura (no declarada antes, es exploratoria):
- La correlación se repite y es algo más fuerte. Pero n-gramas también sube y la ventaja
  de la geometría sobre n-gramas es chica (0,43 contra 0,39), menor que en 160M (0,39
  contra 0,31).
- La falla de MedMCQA la anticipa la propia geometría: con 410M el producto interno de
  MedMCQA consigo misma es negativo (−15,8; con 160M era +11,2 y MedMCQA mejoraba). O sea,
  la flecha de entrenamiento (pérdida de lenguaje sobre el texto) apunta en contra de la
  flecha de evaluación (pérdida de la respuesta). El chequeo de intervención supone que
  entrenar con A siempre ayuda a A, y eso no vale para MedMCQA en 410M.
- No se cambia el veredicto por esto: el criterio se fijó antes.

**Olvido con 410M** (`results/cordura_410m`, positivo en "texto" = empeora el texto
general): a 1e-7, SciQ +0,013 y GSM8K +0,005 (casi nada); a 1e-6, +0,070 y +0,079. La
escalera vuelve a elegir 1e-7: 410M también está en el régimen sin olvido a esa tasa.

## Geometría contra n-gramas (declarado el 2026-11-25, antes de calcular)

Motivo: con 410M la geometría (0,43) apenas supera a los n-gramas (0,39). Si la geometría
solo repite lo que ya dice el parecido de vocabulario entre tareas, el resultado positivo
de la H3 entre tareas no muestra nada propio de los gradientes. No hay cómputo nuevo: se
usan las tablas ya medidas de 160M (`results/h3t_lr1e-07`, predicción `results/h3t`) y
410M (`results/h3t_410m`). Los n-gramas son los mismos para los dos modelos
(`results/h3t/prediccion_ngramas.csv`).

**Criterio principal.** Para cada tarea evaluada B, Spearman parcial entre P[·, B] y
E[·, B] descontando N[·, B] (n-gramas), sobre las tareas de entrenamiento A ≠ B; se
promedia sobre las 10 columnas. Nula: permutar P dentro de cada columna dejando N y E fijos
(20.000 veces). Por modelo:
- **la geometría aporta** si el promedio es > 0 con p < 0,05 en los dos modelos;
- **no aporta** si el promedio es ≤ 0 en los dos;
- cualquier otro caso es **no concluyente**.

**Secundario.** Diferencia ρ(geometría) − ρ(n-gramas) (promedio por columna) con
intervalo del 95% por bootstrap sobre los ejemplos de evaluación (2000 remuestreos; P y N
fijos). Solo mide el ruido de la evaluación, no el de la elección de tareas.

**Qué sigue según el resultado.** Si es no concluyente o "no aporta" en un solo modelo, la
causa más probable es la poca cantidad de filas (5 por columna). Entonces se amplía la
tabla de 160M a 1e-7 entrenando también con las tareas que hoy solo se evalúan (si tienen
datos de entrenamiento), con el mismo diseño, y se repite este análisis (declarado aparte
antes de correr).

Script: `scripts/geometria_vs_ngramas.py`. Salida: `results/geometria_vs_ngramas.json`.

### Geometría contra n-gramas — resultado (2026-11-25)

**Veredicto según lo declarado: la geometría aporta** más allá de los n-gramas, en los dos
modelos. No hace falta ampliar la tabla.

| | 160M | 410M |
|---|---|---|
| Spearman parcial medio (geometría descontando n-gramas) | **0,47 (p = 0,003)** | **0,30 (p = 0,04)** |
| ρ geometría − ρ n-gramas | 0,08 | 0,05 |
| IC 95% de esa diferencia (bootstrap de ejemplos) | [−0,07; 0,21] | [−0,07; 0,16] |

Lectura:
- Lo que la geometría ordena bien no es lo mismo que lo que ordenan los n-gramas: una vez
  descontado el parecido de vocabulario, sigue quedando correlación con la transferencia.
- Pero la geometría **no es claramente mejor predictor** que los n-gramas: la diferencia
  entre las dos correlaciones simples no es distinguible de cero (el intervalo incluye 0).
  Son señales en parte distintas, de fuerza parecida.
- 410M queda justo en el límite (p = 0,04) y depende de pocas columnas (HellaSwag,
  LAMBADA, MBPP, MedMCQA, HumanEval); en 4 de 10 columnas el parcial es negativo. Con 5–6
  filas por columna cada Spearman parcial es muy ruidoso.

Salida: `results/geometria_vs_ngramas.json`.

## Predicción adaptada a Adam (declarado el 2026-11-25, antes de correr)

Motivo (LITERATURA.md, punto 2 y camino A): entrenamos con AdamW pero la predicción usa el
gradiente crudo, como si fuera descenso simple. Adam divide cada coordenada del paso por la
raíz de su segundo momento, así que el modelo se mueve en otra dirección. LESS (Xia et al.,
2024) corrige esto para elegir datos. Hipótesis: con la dirección de Adam la predicción de
la H3 entre tareas a 1e-7 mejora.

**Diseño.** Sin entrenar de nuevo: se reusan los efectos E ya medidos (160M:
`results/h3t_lr1e-07/efecto.csv`; 410M: `results/h3t_410m/efecto.csv`) y las flechas de
evaluación ya calculadas (`flechas.npz` de `results/h3t` y `results/h3t_410m`). Para cada
tarea de entrenamiento A, con el modelo original de cada tamaño, en precisión fp32:
- 20 lotes de 64 secuencias de `data/h3t/<A>_train.npy` (orden al azar con semilla 0; son
  datos del tipo que ve el entrenamiento; si una tarea tiene menos de 1280, como GSM8K con
  1254, se vuelve a recorrer como al entrenar: corrección del 2026-11-25 tras un error del
  primer kernel, antes de ver resultados), gradiente de la pérdida de lenguaje promedio de
  cada lote, en todos los parámetros;
- m = promedio de los 20 gradientes de lote; v = promedio de sus cuadrados, coordenada por
  coordenada (lo que estima el segundo momento de Adam con β2 = 0,95, que promedia unos 20
  pasos);
- dirección de Adam d = m / (√v + 1e-8), comprimida con el mismo CountSketch (k = 16384,
  semilla 0, "body").
P_adam[A, B] = ⟨d_A, flecha de evaluación de B⟩. Control: P_m[A, B] = ⟨m_A, flecha de
evaluación de B⟩ (mismos datos sin la división de Adam), para separar el efecto de Adam del
cambio de datos. Se ignora el término de weight decay: es igual para todas las A, así que
no cambia el orden dentro de una columna.

**Criterio principal.** Spearman medio por columna entre P_adam y E (mismo test que la H3
entre tareas, 20.000 permutaciones). **Adam mejora la predicción** si, en los dos modelos,
ρ(P_adam) > ρ(producto interno original) (0,39 en 160M; 0,43 en 410M) y p < 0,05. Si
ρ(P_adam) ≤ ρ original en los dos, **no mejora**. Otro caso: **no concluyente**.

**Secundarios.** (1) Control P_m. (2) Coseno de d con la flecha de evaluación, comparado
con el coseno actual (0,45 y 0,51). (3) IC 95% de ρ(P_adam) − ρ(original) por bootstrap de
ejemplos. (4) Parcial descontando n-gramas. (5) Signo de P_adam[MedMCQA, MedMCQA] en 410M
(hoy negativo, y entrenar con MedMCQA no la mejoró).

Script: `scripts/h3t_flechas_adam.py` (GPU, Kaggle) y `scripts/analyze_adam.py`. Config:
`configs/h3t_adam.yaml`. Salida: `results/h3t_adam/`.

## Predicción adaptada a Adam — resultado

Kernel `chinotastic/tp-nlp-h3t-adam-run` (versión 3), 17 min en 160M y 46 min en 410M.
Salida en `results/h3t_adam/` (`resumen.json`). Falta en el repo
`410m/flechas_adam.npz` (la descarga de Kaggle se cortó); las tablas P están completas.

**Criterio principal: se cumple, Adam mejora la predicción.**

| Predicción | 160M ρ (p) | 410M ρ (p) |
|---|---|---|
| Producto interno original | 0,39 (0,005) | 0,43 (0,001) |
| Coseno original | 0,45 (0,001) | 0,51 (< 0,001) |
| **Dirección de Adam** | **0,63 (< 0,001)** | **0,65 (< 0,001)** |
| Adam, coseno | 0,65 | 0,66 |
| Control m (mismos datos, sin dividir por √v) | 0,39 | 0,49 |
| n-gramas (referencia) | 0,31 | 0,39 |

Secundarios:
1. **Control m.** En 160M da lo mismo que el original (0,39): los datos nuevos no
   explican la mejora, la explica la división de Adam. En 410M m sube a 0,49, así que
   ahí una parte (0,06 de 0,22) viene de los datos y el resto de Adam.
2. **Coseno.** Con Adam el coseno casi no agrega (0,65 contra 0,63; 0,66 contra 0,65). La
   ventaja que tenía el coseno sobre el producto interno crudo era, al menos en parte, la
   escala que Adam ya corrige.
3. **IC 95% de ρ(Adam) − ρ(original)** (bootstrap de ejemplos): 160M +0,24 [0,14; 0,37];
   410M +0,22 [0,18; 0,26]. Ninguno toca el cero.
4. **Parcial descontando n-gramas:** 0,72 (160M) y 0,69 (410M), contra 0,47 y 0,30 con
   la predicción original. Ahora la geometría le gana claramente al conteo de palabras.
5. **MedMCQA sobre sí misma en 410M:** pasa de negativa (−15,8) a positiva. Pero el efecto
   medido de entrenar con MedMCQA sobre MedMCQA fue chico y no significativo (−0,6 EE), así
   que la versión Adam ya no "anticipa" esa falla: predice que ayuda y no ayudó. La columna
   de MedMCQA en 410M baja de 0,6 a 0,5.

Por columna (Spearman, 6 tareas de entrenamiento): con Adam mejoran sobre todo las columnas
que antes salían negativas (SciQ −0,3 → 0,9 y PubMedQA −0,1 → 0,4 en 160M; SciQ −0,1 → 0,8
en 410M). Empeoran HumanEval y MBPP (0,43 → 0,20 en 160M; MBPP 0,49 → 0,20 en 410M), dos
tareas donde casi nada cambia al entrenar y el orden es mayormente ruido.

**Lectura.** La predicción de primer orden funcionaba a medias porque suponía descenso
simple: el modelo se entrena con Adam, que reescala cada coordenada. Con la dirección que
Adam realmente sigue, la misma idea (producto interno con la flecha de evaluación) pasa de
0,39–0,43 a 0,63–0,65 y le gana a n-gramas con margen. Límites: (a) sigue siendo un análisis
sobre los efectos ya medidos con 6 tareas de entrenamiento (6 puntos por columna); (b) v se
estimó con 20 lotes del modelo original, no con el promedio móvil real de la corrida;
(c) todo vale para tasa 1e-7: no dice nada todavía sobre pasos grandes (1e-5).

## Flechas de Adam con pasos grandes (declarado el 2026-11-25, antes de calcular)

Pregunta: la predicción cruda fallaba con tasa 1e-5 (ρ = −0,05 sin mezcla; 0,17 con 50%
de texto general). ¿Era también por ignorar a Adam, o porque con pasos grandes la cuenta
de primer orden deja de valer? Sin GPU: se cruzan las flechas de Adam de 160M ya
calculadas (`results/h3t_adam/160m/prediccion_adam.csv`, del modelo original) con los
efectos ya medidos a 1e-5: `results/h3t/efecto.csv` (sin mezcla) y
`results/h3t_mezcla/efecto.csv` (con mezcla). Expectativa previa: mejora modesta, porque
la corrección de Adam no arregla que el modelo se aleje del punto donde se calcularon las
flechas.

Limitación conocida: en la corrida con mezcla la mitad de cada lote era texto general, y
las flechas de Adam se calcularon solo con la tarea. Es la misma simplificación que ya
tenía la predicción cruda en ese experimento.

**Criterio principal** (mismo test de siempre: Spearman medio por columna, 20.000
permutaciones). En cada uno de los dos conjuntos de efectos, "predice" si ρ(P_adam) tiene
p < 0,05 **y** supera a n-gramas en ese conjunto (0,33 sin mezcla; 0,30 con mezcla).
- **Adam predice con pasos grandes**: predice en los dos.
- **Parcial**: predice en uno solo (se dice cuál).
- **No predice**: en ninguno.

**Secundarios.** (1) IC 95% de ρ(Adam) − ρ(original) por bootstrap de ejemplos. (2)
Parcial descontando n-gramas. (3) Control m. (4) Con mezcla, sin la columna y fila de
PubMedQA (falló la intervención ahí).

Script: `scripts/analyze_adam_1e5.py`. Salida: `results/h3t_adam/resumen_1e-5.json`.

## Flechas de Adam con pasos grandes — resultado

`results/h3t_adam/resumen_1e-5.json`. **No predice** según el criterio declarado: en ninguno
de los dos conjuntos llega a p < 0,05 ni supera a n-gramas.

| Predicción | 1e-5 sin mezcla ρ (p) | 1e-5 con mezcla ρ (p) |
|---|---|---|
| Producto interno original | −0,05 (0,64) | 0,17 (0,14) |
| Dirección de Adam | 0,13 (0,20) | 0,22 (0,08) |
| Adam, coseno | 0,19 (0,11) | 0,26 (0,04) |
| Control m (sin Adam) | −0,05 | 0,16 |
| n-gramas | 0,33 (0,01) | 0,30 (0,02) |

Secundarios: (1) ρ(Adam) − ρ(original): sin mezcla +0,19, IC 95% [0,06; 0,22]; con mezcla
+0,05 [−0,06; 0,13]. (2) Parcial descontando n-gramas: 0,21 y 0,29. (3) El control m no
cambia nada respecto del original. (4) Con mezcla y sin PubMedQA: 0,34 (p = 0,03), lo
mismo que la predicción original sin PubMedQA (0,35) y que n-gramas.

**Lectura.** La corrección de Adam ayuda algo también con pasos grandes (sin mezcla la
mejora no incluye el cero), pero no alcanza: con tasa 1e-5 las flechas, aun corregidas,
no le ganan al conteo de palabras. Eso separa las dos causas: con pasos chicos la falla
principal era ignorar a Adam (0,39 → 0,63); con pasos grandes lo que domina es que el
modelo se aleja del punto donde se calcularon las flechas y aparece la interferencia de
formato. Para predecir en ese régimen habría que recalcular las flechas durante el
entrenamiento (camino B de LITERATURA.md) o linealizar desde un punto ya ajustado (camino F).

## Flechas sobre una trayectoria común (declarado el 2026-11-30, antes de correr)

Pregunta: con tasa 1e-5 las flechas fallan aun corregidas por Adam (0,13 y 0,22), y la
explicación propuesta es que el modelo se aleja del punto donde se calcularon. ¿Mejora la
predicción si las flechas se recalculan en varios puntos de un entrenamiento? (camino B de
LITERATURA.md, versión barata).

Por qué una trayectoria común y no la de cada tarea (estilo TracIn): para recalcular sobre
el entrenamiento de A hay que entrenar con A, y en ese caso ya se puede medir el efecto
directamente; la predicción no ahorraría nada. Con una sola corrida de referencia la
predicción sigue costando un entrenamiento en vez de seis.

**Diseño.** Pythia-160M (step143000).
1. **Corrida de referencia:** las 6 tareas de entrenamiento mezcladas en partes iguales
   (6582 secuencias en total, mismo presupuesto que cada corrida de una tarea; orden al
   azar con semilla 0), tasa 1e-5, lote 64, calentamiento 200k tokens, mismo
   `src/entrenamiento.py`. 102 pasos. Se guardan los pesos en los pasos 25, 50, 75 y 102.
2. **Flechas en cada punto k** (k = 0 es el original; se reusan las ya calculadas:
   `results/h3t_adam/160m/flechas_adam.npz` y `results/h3t/flechas.npz`): dirección de Adam
   d_A^k de cada tarea A, igual que en "Predicción adaptada a Adam" (20 lotes de 64 de
   `<A>_train.npy`, m/(√v + 1e-8), fp32); flecha de evaluación e_B^k de cada tarea B,
   igual que en `h3t_flechas.py` (gradiente de la pérdida de la respuesta, mitad A,
   promediado). Todo con el mismo CountSketch.
3. **Predicción:** P_tray[A, B] = Σ_k ⟨d_A^k, e_B^k⟩ sobre k = 0, 25, 50, 75, 102 (pesos
   iguales: la tasa es constante salvo los primeros 6 pasos).

Se contrasta con los efectos ya medidos con tasa 1e-5: `results/h3t/efecto.csv` (sin
mezcla) y `results/h3t_mezcla/efecto.csv` (con mezcla).

**Criterio principal** (mismo test: Spearman medio por columna, 20.000 permutaciones). En
cada conjunto de efectos, "predice" si ρ(P_tray) tiene p < 0,05 **y** supera a n-gramas
(0,33 sin mezcla; 0,30 con mezcla).
- **La trayectoria común predice con pasos grandes**: predice en los dos.
- **Parcial**: en uno solo (se dice cuál).
- **No predice**: en ninguno.

**Secundarios.** (1) ρ de cada punto solo (k = 25, 50, 75, 102): dice si alcanza con
linealizar desde un punto ya ajustado (camino F). (2) IC 95% de ρ(P_tray) − ρ(Adam en el
original) por bootstrap de ejemplos. (3) Parcial descontando n-gramas. (4) Versión con
coseno sumado. (5) Con mezcla, sin PubMedQA.

**Limitaciones conocidas.** La corrida de referencia ve las 6 tareas a la vez, no cada A
sola; y no tiene texto general, aunque uno de los conjuntos de efectos sí lo tenía.

Scripts: `scripts/trayectoria.py` (GPU) y `scripts/analyze_trayectoria.py`. Config:
`configs/h3t_trayectoria.yaml`. Salida: `results/h3t_trayectoria/`.

## Flechas sobre una trayectoria común — resultado

Corrida en Kaggle (2 × T4, ~1,6 h). La corrida de referencia bajó la pérdida de
entrenamiento de 3,26 a 2,61 en 102 pasos. Análisis: `results/h3t_trayectoria/resumen.json`.

| Predicción | 1e-5 sin mezcla | 1e-5 con mezcla |
|---|---|---|
| Adam en el original (k = 0 solo) | 0,13 (p = 0,20) | 0,22 (p = 0,08) |
| **Trayectoria (suma de 5 puntos)** | **0,32 (p = 0,016)** | **0,43 (p = 0,002)** |
| Trayectoria con coseno | 0,27 (p = 0,04) | 0,38 (p = 0,007) |
| n-gramas | 0,33 (p = 0,014) | 0,30 (p = 0,022) |

**Veredicto: parcial.** Predice con mezcla (0,43, p = 0,002, por encima de n-gramas). Sin
mezcla es significativa pero empata con n-gramas (0,32 contra 0,33), así que no cumple.

Secundarios:
1. **Cada punto solo**: sin mezcla 0,28 / 0,09 / 0,28 / 0,17 (k = 25, 50, 75, 102); con
   mezcla 0,45 / 0,07 / 0,26 / 0,25. Muy irregular: el punto 50 casi no predice en ninguno
   de los dos y el 25 solo iguala o supera a la suma. No hay un punto que alcance siempre
   (camino F no queda respaldado); la suma gana por promediar.
2. **Trayectoria menos Adam en el original**: +0,19 [0,16; 0,27] sin mezcla y +0,21
   [0,12; 0,27] con mezcla. La mejora es clara en los dos.
3. **Parcial descontando n-gramas**: 0,37 y 0,48.
4. Coseno sumado: algo peor que el producto interno (0,27 y 0,38).
5. **Sin PubMedQA**: con mezcla 0,42 (p = 0,007), no depende de PubMedQA. Sin mezcla (no
   declarado, se reporta igual) cae a 0,16 (p = 0,22).

Lectura: recalcular las flechas a lo largo de un entrenamiento recupera buena parte de lo
que se perdía con pasos grandes (de 0,13–0,22 a 0,32–0,43), lo que respalda que el
problema era que el modelo se aleja del punto original. Pero el resultado es frágil: cada
punto por separado da números muy distintos, sin mezcla no supera a n-gramas y sin
PubMedQA se cae. Con pasos grandes la geometría aporta algo propio (parcial 0,37–0,48),
pero no alcanza para decir que predice mejor que el parecido de vocabulario en todos los
casos.

## Réplica de la trayectoria común con otra semilla (declarado el 2026-12-01, antes de correr)

Pregunta: el único resultado positivo con pasos grandes (0,43 con mezcla) viene de una sola
corrida, y cada punto por separado dio números muy distintos (0,07 a 0,45). ¿Se repite con
otra semilla, o fue suerte?

**Diseño.** Igual que "Flechas sobre una trayectoria común", cambiando solo la semilla 0 por
la 1 en: el orden y la elección de las secuencias de la corrida de referencia, la semilla
de torch al entrenar y los 20 lotes con que se estima la dirección de Adam (también en el
punto 0, que ahora se recalcula). El CountSketch sigue con semilla 0, así que las flechas
son comparables entre las dos corridas. Salida: `results/h3t_trayectoria_s1/`.

**Criterio principal** (mismo test y mismo umbral que el original):
- **Se replica**: con mezcla, ρ(P_tray) con p < 0,05 y por encima de n-gramas (0,30).
- **No se replica**: no cumple eso.
Sin mezcla se reporta igual (en el original empató con n-gramas).

**Secundarios.** (1) ρ de cada punto solo: si el punto 50 vuelve a caer, los saltos son del
modelo y no del ruido de los lotes. (2) Correlación entre las dos semillas de la
predicción P_tray (entradas de la tabla 6 × 10). (3) Suma de los 10 puntos de las dos
corridas. (4) Parcial descontando n-gramas.

## Réplica de la trayectoria común con otra semilla — resultado

Corrida en Kaggle (~2 h). Pérdida de entrenamiento 3,31 → 2,57. Salida:
`results/h3t_trayectoria_s1/` (`resumen.json` y `comparacion.json`).

| Predicción | Semilla 0, sin mezcla | Semilla 1, sin mezcla | Semilla 0, con mezcla | Semilla 1, con mezcla |
|---|---|---|---|---|
| Adam en el original (k = 0) | 0,13 | 0,21 | 0,22 | 0,28 (p = 0,03) |
| **Trayectoria** | 0,32 (p = 0,016) | 0,28 (p = 0,03) | 0,43 (p = 0,002) | **0,32 (p = 0,017)** |
| n-gramas | 0,33 | 0,33 | 0,30 | 0,30 |

**Veredicto: se replica**, por poco. Con mezcla la trayectoria vuelve a ser significativa y
supera a n-gramas (0,32 contra 0,30). Sin mezcla vuelve a no superarlos (0,28 contra 0,33).

Secundarios:
1. **Cada punto solo** (k = 25, 50, 75, 102): sin mezcla 0,04 / 0,32 / 0,36 / 0,37; con
   mezcla 0,15 / 0,20 / 0,26 / 0,30. El patrón no se parece al de la semilla 0 (ahí el punto
   50 era el peor y el 25 el mejor). Los saltos entre puntos son ruido de la corrida y de
   los lotes, no una propiedad del modelo en ese momento.
2. **Spearman entre las predicciones de las dos semillas**: 0,86. La tabla de predicción
   es bastante estable; lo que se mueve es su orden fino dentro de cada columna.
3. **Suma de los 10 puntos (dos semillas)**: 0,34 (p = 0,011) sin mezcla y 0,42
   (p = 0,003) con mezcla.
4. **Parcial descontando n-gramas**: 0,38 y 0,42 (semilla 0: 0,37 y 0,48).

Un dato no previsto pero importante: **la predicción de Adam en el original también depende
de la semilla**. Solo cambiar los 20 lotes con que se estima m/√v mueve ρ de 0,13 a 0,21
(sin mezcla) y de 0,22 a 0,28 (con mezcla); las flechas de las dos semillas tienen coseno
0,98. Por eso la ganancia de la trayectoria sobre el original se achica con la semilla 1
(+0,07 [0,04; 0,14] y +0,04 [−0,03; 0,12]; con mezcla el IC cruza el cero).

Lectura: la trayectoria común con mezcla predice un poco mejor que n-gramas en las dos
semillas, pero el 0,43 de la primera corrida fue en parte suerte; el valor razonable está
entre 0,32 y 0,43 (0,42 sumando las dos). La geometría sigue aportando algo propio
(parcial ~0,4). El ruido de estimar la dirección de Adam con 20 lotes es del mismo orden que
las diferencias que estamos midiendo con tasa 1e-5; con tasa 1e-7 (0,63–0,65) las
diferencias son mucho más grandes que ese ruido.

## Limpieza del repositorio para la entrega (2026-12-02)

No cambia ningún resultado. Ordena el repo para que se lea como una historia.

- **Notebooks numerados en orden de lectura:** `1_h1_representatividad`, `2_h2_alineacion`,
  `3_h3_subdominios` (antes `h3_transferencia`) y cuatro nuevos para el enfoque nuevo:
  `4_cambio_de_enfoque`, `5_cordura`, `6_entre_tareas`, `7_adam_y_trayectoria`. Los nuevos solo
  leen `results/`, recalculan los números principales con las funciones de los scripts y los
  comparan con lo guardado (coinciden).
- **Figura del resultado principal:** `figuras/7_conclusion.png` (`scripts/figuras.py`,
  función `conclusion`; la misma figura cierra el notebook 7). Cada predicción en cada
  régimen con IC 95% por bootstrap de las preguntas evaluadas (1000 remuestreos, los mismos
  para todas las predicciones de un régimen) y la banda del 95% de la nula por permutación
  dentro de columnas (−0,30 a 0,30). Con tasa 1e-7, el IC de Adam (160M [0,60; 0,70], 410M
  [0,56; 0,72]) no se superpone con los de n-gramas ni gradiente crudo. El IC solo mide el
  ruido de las preguntas evaluadas, no el de estimar Adam con 20 lotes. Análisis hecho
  después de ver los resultados: es una presentación, no una prueba nueva.
- **Borrado** (queda en el historial de git): `PROPUESTA_ISSUE4.md` (ya implementada),
  `results/gate_opciones_visibles/` (formato descartado), `results/h2_opciones/` con
  `scripts/exploratorio_h2_opciones.py` y `scripts/kaggle_h2_opciones/` (exploración previa al
  issue #4), `scripts/exploratorio_h3_segundo.py`, `scripts/kaggle_smoke/` (prueba de humo),
  `requirements.txt` (desactualizado; se instala con `uv`) y `docs/bitacora.html` (repetía esta
  bitácora).
- `README.md` pasa a ser la puerta de entrada (resultado, figura, orden de lectura) y `SPEC.md`
  describe todo el trabajo, no solo la fase de subdominios.

## Réplica de la predicción de Adam con otros lotes (declarado el 2026-12-04, antes de correr)

Motivo: la predicción con la dirección de Adam (0,63 en 160M y 0,65 en 410M, tasa 1e-7) usa
m y v estimados con 20 lotes elegidos con semilla 0. En la réplica de la trayectoria vimos
que cambiar solo esos lotes movió la predicción en el original entre 0,06 y 0,08 con tasa
1e-5. Con tasa 1e-7 ese ruido no está medido.

**Diseño.** Igual que "Predicción adaptada a Adam" (mismos efectos, mismas flechas de
evaluación, mismo CountSketch con semilla 0), cambiando solo la semilla que elige los 20
lotes de 64 secuencias: semilla 1 (`h3t_flechas_adam.py --semilla 1`). 160M y 410M. Config
`configs/h3t_adam_s1.yaml`, kernel `scripts/kaggle_h3t_adam_s1/`, salida
`results/h3t_adam_s1/`.

**Criterio principal.** Se replica si, en los dos modelos, el Spearman medio por columna con
semilla 1 es mayor que el del gradiente crudo (0,39 y 0,43) y que el de n-gramas (0,31 y
0,39), con p < 0,05. Si queda por debajo del crudo en alguno, no se replica. Otro caso: parcial.

**Secundarios.** (1) Diferencia entre semillas del Spearman medio. (2) Spearman entre las
predicciones de las dos semillas (60 celdas). (3) Coseno entre las direcciones de Adam de las
dos semillas, por tarea. (4) Spearman medio de la suma de las predicciones de las dos semillas.

## Réplica de la predicción de Adam con otros lotes — resultado

Kernel `chinotastic/tp-nlp-h3t-adam-s1-run`. Análisis `scripts/analyze_adam_s1.py`, salida
`results/h3t_adam_s1/resumen.json`.

**Criterio principal: se replica.**

| Predicción | 160M ρ (p) | 410M ρ (p) |
|---|---|---|
| Adam, lotes de semilla 0 | 0,63 (< 0,001) | 0,65 (< 0,001) |
| **Adam, lotes de semilla 1** | **0,65 (< 0,001)** | **0,69 (< 0,001)** |
| Suma de las dos | 0,64 | 0,67 |
| Cruda (referencia) | 0,39 | 0,43 |
| n-gramas (referencia) | 0,31 | 0,39 |

Secundarios: (1) diferencia entre semillas +0,02 (160M) y +0,03 (410M). (2) Spearman entre
las predicciones de las dos semillas: 0,98 en los dos modelos. (3) Coseno entre las
direcciones de las dos semillas en 160M: 0,93 (PubMedQA) a 0,998 (GSM8K); en 410M no se puede
calcular porque falta `results/h3t_adam/410m/flechas_adam.npz`.

**Lectura.** Con tasa 1e-7, elegir otros lotes mueve la predicción 0,02–0,03, contra una
mejora de Adam de 0,22–0,24: el ruido de estimar la dirección es diez veces más chico que el
efecto. Con tasa 1e-5 el mismo cambio movía 0,06–0,08, del tamaño de las diferencias medidas.

## Flechas crudas sobre la trayectoria común (declarado el 2026-12-04, antes de correr)

Motivo: con tasa 1e-5, recalcular la dirección de Adam en 5 puntos subió la predicción de
0,13–0,22 (Adam en el original) a 0,28–0,43. No sabemos cuánto de eso viene de recalcular y
cuánto de usar Adam, porque nunca recalculamos la flecha cruda.

**Diseño.** Se repite la trayectoria común con semilla 0 (misma corrida de referencia, mismos
puntos 0, 25, 50, 75 y 102, mismos lotes) y en cada punto se guarda también m, el promedio de
los gradientes de los mismos 20 lotes sin dividir por √v. m es la flecha cruda: en el original
de 160M con tasa 1e-7 dio lo mismo que la cruda de siempre (0,39). Predicción cruda
recalculada: Σ_k ⟨m_A^k, e_B^k⟩. Config `configs/h3t_trayectoria_crudas.yaml`, kernel
`scripts/kaggle_h3t_trayectoria_crudas/`, salida `results/h3t_trayectoria_crudas/`.

**Criterio principal.** Con y sin mezcla, Spearman medio por columna de la cruda recalculada
contra el de Adam recalculada de esta misma corrida. Si Adam recalculada supera a la cruda
recalculada por más de 0,10 en los dos casos, la mejora de la trayectoria viene sobre todo de
Adam; si la diferencia es menor a 0,10 en los dos, viene sobre todo de recalcular. Otro caso:
mixto.

**Secundarios.** (1) Cruda recalculada contra cruda en el original (−0,05 y 0,17). (2) Adam
recalculada de esta corrida contra la de la corrida original de semilla 0 (0,32 y 0,43): la
GPU no reproduce bit a bit, así que mide cuánto cambia por eso. (3) Cada punto por separado.

## Flechas crudas sobre la trayectoria común — resultado

Kernel `chinotastic/tp-nlp-h3t-trayectoria-crudas-run`. Análisis
`scripts/analyze_trayectoria_crudas.py`, salida `results/h3t_trayectoria_crudas/resumen_crudas.json`.
Chequeo: en el paso 0 la cruda da −0,05 y Adam 0,13 sin mezcla, iguales a los valores ya
publicados en el original.

**Criterio principal: mixto.**

| Predicción (suma de 5 puntos) | Sin mezcla ρ (p) | Con mezcla ρ (p) |
|---|---|---|
| Adam recalculada, esta corrida | 0,30 (0,025) | 0,28 (0,037) |
| Cruda recalculada, esta corrida | 0,08 (0,30) | 0,33 (0,014) |
| Adam − cruda | +0,22 | −0,05 |
| Adam recalculada, corrida original de semilla 0 | 0,32 | 0,43 |
| n-gramas | 0,33 | 0,30 |

Secundarios: (1) recalcular la cruda la sube de −0,05 a 0,08 sin mezcla y de 0,17 a 0,33 con
mezcla. (2) **Repetir la misma corrida con la misma semilla cambió Adam recalculada de 0,43 a
0,28 con mezcla** (y de 0,32 a 0,30 sin mezcla): la GPU no reproduce bit a bit y esa diferencia
alcanza para mover el resultado 0,15. (3) Cada punto por separado vuelve a saltar (con mezcla,
Adam de −0,01 a 0,26; cruda de 0,02 a 0,37).

**Lectura.** Con pasos grandes la trayectoria común no da un resultado estable: tres corridas
de Adam recalculada dieron 0,43, 0,32 y 0,28 con mezcla, y ninguna de las seis cifras de
esta corrida supera con claridad a n-gramas. Sin mezcla Adam aporta sobre la cruda (+0,22);
con mezcla no. El 0,43 de la primera corrida fue en buena parte suerte.

## Tasa intermedia 1e-6 (declarado el 2026-12-04, antes de correr)

Motivo: la predicción con la dirección de Adam funciona con tasa 1e-7 (0,63), donde el modelo
casi no aprende (SciQ 80,8% → 80,4%), y no con 1e-5 (0,13), donde aprende y olvida. Con 1e-6
la escalera de la cordura dio SciQ 86,8% y un olvido de texto general de 0,063 nats. ¿La
predicción se sostiene donde el modelo ya aprende algo?

**Diseño.** Igual que la H3 entre tareas con 1e-7 (160M, 6 tareas × semillas 0 y 1, 6582
secuencias, lote 64, calentamiento 200k tokens) con tasa 1e-6. Las predicciones no cambian:
cruda (`results/h3t`), Adam (`results/h3t_adam/160m`) y n-gramas. Config
`configs/h3t_lr1e-06.yaml`, kernel
`scripts/kaggle_h3t_lr1e-06/`, salida `results/h3t_lr1e-06/`.

**Criterio principal.** Chequeo de intervención como antes (cada tarea mejora en sí misma a
más de 2 errores estándar). Con la dirección de Adam, Spearman medio por columna con p < 0,05
y por encima de n-gramas: **se sostiene**. Con p ≥ 0,05: **no se sostiene**. Con p < 0,05 pero
debajo de n-gramas: **parcial**.

**Secundarios.** (1) Cruda y coseno. (2) Aciertos de cada tarea sobre sí misma. (3) Parcial
descontando n-gramas.

## Tasa intermedia 1e-6 — resultado

Corrida en Kaggle el 2026-12-04 (`results/h3t_lr1e-06/`).

**Chequeo de intervención: falla en PubMedQA** (−0,11 ± 0,06), igual que con 1e-5 y por la
misma causa conocida (el subconjunto de entrenamiento desbalanceado hacia "yes"). Las otras
cinco tareas mejoran en sí mismas a más de 2 errores estándar (SciQ 1,66, GSM8K 0,53, AQuA-RAT
0,39, MedMCQA 0,33, HellaSwag 0,17).

**Criterio principal (Spearman medio por columna, 20.000 permutaciones):**

| Predicción | Todas las filas | Sin PubMedQA |
|---|---|---|
| Adam | **0,34** (p = 0,013) | 0,44 (p = 0,006) |
| Cruda | 0,07 (p = 0,34) | 0,19 (p = 0,14) |
| N-gramas | 0,28 (p = 0,03) | 0,25 (p = 0,07) |

Adam con p < 0,05 y por encima de n-gramas: **se sostiene**, con dos reservas. El chequeo de
intervención falla en una fila, y la ventaja sobre n-gramas con todas las filas es chica
(0,05), del tamaño del ruido de estimar la dirección de Adam (0,02 a 0,03 con pasos chicos).

**Secundarios.** (1) Coseno 0,33 (p = 0,016). (2) Aciertos: SciQ sube de 80,8% a 87,2% en las
dos semillas (McNemar p = 0,0025); en las otras tareas los cambios no son significativos. (3)
Por columna con Adam: SciQ 0,6, MedMCQA 0,8, GSM8K 0,7, LAMBADA 0,66, y negativas en PubMedQA
(−0,5) y MBPP (−0,37).

**Lectura.** Es el primer régimen donde el modelo gana aciertos (SciQ +6,4 puntos) y la
predicción de Adam sigue siendo significativa. Baja de 0,63 (1e-7) a 0,34 (1e-6) y a 0,13
(1e-5): la predicción se degrada de a poco a medida que el modelo se aleja, en vez de romperse
de golpe. La cruda ya no sirve con 1e-6 (0,07), así que la corrección de Adam importa más acá
que con 1e-7.

## Entrenar con LoRA (declarado el 2026-12-04, antes de correr)

Motivo: Biderman et al. (2024) muestran que LoRA aprende menos pero olvida menos que ajustar
todos los parámetros. Si olvida menos, el modelo podría aprender sin alejarse tanto, y la
predicción de primer orden podría seguir valiendo.

**Diseño.** Igual que la H3 entre tareas (160M, 6 tareas × semillas 0 y 1, 6582 secuencias,
lote 64, calentamiento 200k tokens) entrenando con LoRA: rango 16, alpha 32, sin dropout, en
todas las capas lineales (`query_key_value`, `dense`, `dense_h_to_4h`, `dense_4h_to_h`; 2,4M
parámetros entrenables, 1,4%), tasa 1e-4, mismo AdamW. Los adaptadores se fusionan antes de
evaluar (`gate.py --lora 16`). La tasa 1e-4 es la usual para LoRA y no se ajustó.
Predicciones: las mismas del modelo completo (cruda, Adam, n-gramas). Limitación declarada:
esas predicciones suponen que se mueven todos los parámetros; con LoRA el movimiento queda en
un subespacio de rango bajo, así que es la misma clase de desajuste que corregimos con Adam.
Por eso este experimento es **exploratorio**. Config `configs/h3t_lora.yaml`, kernel `scripts/kaggle_h3t_lora/`,
salida `results/h3t_lora/`.

**Lo que se mira.** (1) Si aprende: aciertos de SciQ contra el original (McNemar). (2) Si
olvida: pérdida en texto general reservado. (3) Spearman medio de Adam, cruda y n-gramas
contra los efectos con LoRA.

## Entrenar con LoRA — resultado

Corrida en Kaggle el 2026-12-04 (`results/h3t_lora/`). La primera corrida falló porque peft
pedía un torchao más nuevo que el de Kaggle; la segunda lo desinstala antes de correr.

**(1) Aprende.** SciQ sube de 80,8% a 90,8% y 90,4% (semillas 0 y 1, McNemar p < 0,001). Las
seis tareas mejoran en sí mismas salvo PubMedQA (−0,25 ± 0,09, la causa conocida), así que el
chequeo de intervención falla en esa fila.

**(2) Olvida.** Con SciQ la pérdida en texto general sube 0,11 a 0,15 nats y con GSM8K 0,24 a
0,32, entre lo que daba ajustar todo con 3e-6 y con 1e-5. Con LoRA y tasa 1e-4 el modelo no
olvida menos para lo que aprende.

**(3) Predicción.** Adam 0,07 (p = 0,33), cruda 0,07 (p = 0,31), n-gramas 0,28 (p = 0,03).
La predicción no funciona, igual que con pasos grandes.

**Lectura (exploratorio).** LoRA con la tasa usual se comporta como un paso grande: aprende,
olvida y la cuenta de primer orden deja de servir. No extiende el régimen donde funciona la
predicción. No probamos tasas de LoRA más chicas.

## Entrenar con SGD (declarado el 2026-12-04, antes de correr)

Motivo: atribuimos la mejora de la predicción (0,39 → 0,63 en 160M) a que la flecha cruda
supone que el modelo se mueve según el gradiente, cuando en realidad entrenamos con AdamW. Si
esa explicación es correcta, al entrenar con SGD (que sí se mueve según el gradiente) debería
pasar lo contrario: la flecha cruda tendría que predecir tan bien o mejor que la de Adam.

**Diseño.** Igual que la H3 entre tareas con 1e-7 (160M, 6 tareas × semillas 0 y 1, 6582
secuencias, lote 64, calentamiento 200k tokens, pérdida sobre todos los tokens) cambiando
AdamW por SGD sin momento, sin weight decay y sin recorte de gradiente (`gate.py --sgd`). El
recorte se saca porque los gradientes de un lote miden entre 7 y 37 (norma de la flecha
cruda), así que con recorte 1,0 se recortarían siempre, y eso divide cada paso por la norma
del lote y cambia el tamaño relativo de cada tarea. La tasa se elige para que el cambio de
primer orden en la propia tarea sea del mismo tamaño que con Adam 1e-7: la diagonal de
`prediccion_adam.csv` es entre 33 y 414 veces la de `prediccion.csv` (mediana cerca de 115),
así que la tasa es **1e-5**. No se ajusta después. Las predicciones no cambian: cruda
(`results/h3t`), Adam (`results/h3t_adam/160m`) y n-gramas. Config `configs/h3t_sgd.yaml`,
kernel `scripts/kaggle_h3t_sgd/`, salida `results/h3t_sgd/`.

**Criterio principal.** Antes, el chequeo de intervención (cada tarea mejora en sí misma a más
de 2 errores estándar); si falla, el resultado es **no concluyente**. Después, con los efectos
de SGD: cruda con p < 0,05 y Spearman medio mayor o igual que el de Adam menos 0,05: **se
sostiene** la explicación. Adam por encima de la cruda por más de 0,10: **no se sostiene** (la
dirección de Adam sería mejor por otra razón, por ejemplo porque reduce el ruido). Lo que
quede en el medio: **parcial**.

**Secundarios.** (1) N-gramas como control. (2) Correlación entre semillas de los efectos. (3)
Olvido de texto general.

## Entrenar con SGD — resultado

Corrida en Kaggle el 2026-12-04 (`results/h3t_sgd/`, análisis `scripts/analyze_sgd.py`,
salida `resumen_sgd.json`).

**Chequeo de intervención: falla en MedMCQA** (−0,035 ± 0,011: entrenar con MedMCQA la
empeora un poco). Las otras cinco mejoran a más de 2 errores estándar (SciQ 0,30, GSM8K 0,12,
PubMedQA 0,05, HellaSwag 0,025, AQuA-RAT 0,021). Los efectos son unas 5 veces más chicos que
con Adam 1e-7, y el olvido de texto general es mínimo (menos de 0,007 nats en las corridas de SciQ y GSM8K). Por el criterio
declarado el resultado es **no concluyente**.

**Lo medido igual (Spearman medio por columna, 20.000 permutaciones):**

| Predicción | Todas las filas | Sin PubMedQA |
|---|---|---|
| Cruda | 0,42 (p = 0,003) | 0,47 (p = 0,002) |
| Adam | 0,52 (p < 0,001) | 0,62 (p < 0,001) |
| N-gramas | 0,20 (p = 0,09) | 0,19 (p = 0,14) |

**Lectura (con la reserva de la intervención).** Con SGD la flecha cruda predice bien (0,42),
mucho mejor que con Adam a 1e-6 (0,07) y algo mejor que con Adam a 1e-7 (0,39), y n-gramas
queda debajo. Eso va en la dirección de la explicación. Pero la dirección de Adam sigue
ganando por 0,10, justo en el borde del umbral de "no se sostiene" (más de 0,10). Por lo
tanto, la ventaja de la dirección de Adam no se explica solo por modelar el optimizador: una
parte parece venir de dividir por √v en sí, que le baja el peso a las coordenadas con
gradientes grandes y ruidosos, y eso ayuda aunque se entrene con SGD. No lo podemos afirmar
con más fuerza porque la intervención falla en una fila y la diferencia está en el umbral.

## Elegir datos con la predicción (declarado el 2026-12-04, antes de calcular)

Motivo: reunión con los tutores. ¿Sirve la predicción para la decisión práctica de elegir con
qué entrenar? Sin GPU, con los efectos ya medidos.

**Diseño.** Para cada tarea evaluada B y cada régimen (160M con 1e-7, 1e-6 y 1e-5; 410M con
1e-7; 160M con SGD), cada predictor (Adam, cruda, n-gramas) elige la tarea de entrenamiento
A ≠ B con la predicción más alta. Medida por columna: ganancia normalizada
(efecto de la elegida − media de los efectos) / (mejor efecto − media), que vale 1 si elige
la mejor y 0 en promedio si elige al azar. Se promedia sobre las 10 columnas. Nula: el mismo
promedio con las predicciones permutadas dentro de cada columna (20.000 veces). También se
reportan los aciertos de la elegida (`efecto_aciertos.csv`) y cuántas veces acierta la mejor.
Script `scripts/analyze_seleccion.py`.

**Criterio.** Adam elige mejor que al azar (p < 0,05) y con ganancia mayor que n-gramas en
160M con 1e-7 y 1e-6: **sirve para elegir**. Mejor que al azar pero sin superar a n-gramas:
**parcial**. Si no supera al azar: **no sirve**.

## Modelo de muestra (declarado el 2026-12-04, antes de elegir)

Motivo: mostrar un modelo entrenado con datos elegidos por la predicción. Objetivo: ARC-Easy,
que nunca se usa para entrenar. Con la tasa 1e-6 (donde el modelo gana aciertos), la
predicción de Adam (`results/h3t_adam/160m/prediccion_adam.csv`, columna `arc_easy`) elige la
tarea de entrenamiento; se entrena con ella igual que en "Tasa intermedia 1e-6" (semilla 0) y
se guardan los pesos. Se reportan aciertos en ARC-Easy y en la tarea de entrenamiento, original
contra entrenado (McNemar), y unos ejemplos de antes y después. Como control, lo mismo con la
tarea que elige n-gramas si es distinta. Es una demostración: no cambia ningún veredicto.

## Modelo de muestra — resultado

La predicción de Adam elige SciQ para ARC-Easy (n-gramas también, así que no hubo control).
Es la elección correcta: con tasa 1e-6, SciQ es la tarea que más mejora ARC-Easy (efecto 1,11
nats). Entrenado con SciQ, tasa 1e-6, semilla 0 (`results/demo_arc/`; pesos en la salida del
kernel `chinotastic/tp-nlp-h3t-coseno-run`, `demo_modelo/sciq_lr1e-06_demo`):

| Tarea (mitad B) | Original | Entrenado | Gana / pierde | p (McNemar exacto) |
|---|---|---|---|---|
| ARC-Easy (objetivo) | 44,8% | 48,8% | 17 / 7 | 0,064 |
| SciQ (entrenamiento) | 80,8% | 87,6% | 21 / 4 | 0,0009 |
| HellaSwag | 25,2% | 28,0% | 8 / 1 | 0,039 |
| PubMedQA | 54,2% | 39,4% | 62 / 99 | 0,004 |
| MedMCQA | 21,6% | 20,4% | 5 / 8 | 0,58 |
| AQuA-RAT | 26,2% | 22,2% | 5 / 10 | 0,30 |
| LAMBADA | 34,8% | 32,4% | 7 / 13 | 0,26 |

ARC-Easy sube 4 puntos, pero con 250 preguntas no alcanza significancia (p = 0,064). La
probabilidad media de la respuesta correcta sube de 0,42 a 0,45. PubMedQA cae 15 puntos porque el
modelo cambia de sesgo: el original contesta casi siempre "yes" (acierta 94% de las "yes" y 8%
de las "no"); el entrenado contesta casi siempre "no" (21% y 79%). Ninguno de los dos entiende
la pregunta; el cambio de sesgo es lo que mueve el número. Ejemplos de ARC-Easy que el original erraba y el
entrenado acierta (probabilidad de la correcta, antes → después):

- "¿Qué lista ordena unidades de longitud de menor a mayor?" angstrom, km, unidad
  astronómica, año luz: 0,01 → 0,59.
- "¿Qué representan 12,0 gramos?" masa: 0,06 → 0,58.
- "Una ventaja de la reproducción sexual" mayor diversidad genética: 0,28 → 0,78.
- "¿Qué aprenden los científicos de las rocas sedimentarias?" cómo cambió una especie: 0,41 → 0,90.

Lectura: sirve como demostración de punta a punta (la predicción elige, se entrena, el modelo
mejora en la tarea objetivo sin haberla visto), con la reserva de que la mejora en ARC-Easy es
chica y el costo en PubMedQA es grande.

## Hiperparámetro ε de Adam (declarado el 2026-12-04, antes de correr)

Motivo: reunión con los tutores (probar hiperparámetros de Adam) y el resultado de SGD, donde
la dirección de Adam le ganó a la cruda aunque se entrenó sin Adam. Con ε grande, Adam divide
por √v + ε y se parece a SGD en las coordenadas con √v < ε. Si lo que importa es modelar el
optimizador, la predicción "ajustada" m/(√v + ε) tiene que ganarle a la de siempre
m/(√v + 1e-8) cuando se entrena con ese ε.

**Diseño.** Igual que la H3 entre tareas con 1e-7 (160M, 6 tareas × 2 semillas) entrenando con
AdamW con ε = 1e-3 (por defecto 1e-8). La flecha de Adam se recalcula con los mismos 20 lotes
de semilla 0 y se guardan sketches de m/(√v + ε) para ε = 1e-8, 1e-6, 1e-5, 1e-4 y 1e-3, más
los cuantiles de √v para interpretar la escala. Config `configs/h3t_eps.yaml`, kernel
`scripts/kaggle_h3t_eps/`, salida `results/h3t_eps/`.

**Criterio.** Chequeo de intervención como siempre (si falla, **no concluyente**). Con los
efectos de ε = 1e-3: si la predicción con ε = 1e-3 supera a la de ε = 1e-8 por más de 0,05,
**el ajuste al optimizador importa**; si queda a menos de 0,05, **empate**; si queda debajo por
más de 0,05, **no importa** (dividir por √v ayuda por sí mismo). Secundario: la misma
comparación con los efectos de siempre (AdamW ε = 1e-8, `results/h3t_lr1e-07`), donde se
espera lo contrario.

## Hiperparámetro ε de Adam — resultado

Intervención: pasa (las 6 tareas mejoran sobre sí mismas). Con ε = 1e-3 los pasos son más
chicos que con 1e-8 (SciQ sobre sí misma 0,14 nats contra 0,66): en la mayoría de las
coordenadas √v es menor que 1e-3 (mediana entre 7e-5 y 1,2e-4 según la tarea), así que Adam
divide por ε y no por √v. `scripts/analyze_eps.py`, `results/h3t_eps/resumen_eps.json`.

| Predicción (flecha de A) | Efectos con ε = 1e-3 | Efectos con ε = 1e-8 (h3t_lr1e-07) |
|---|---|---|
| m/(√v + 1e-8) (la de siempre) | 0,65 | 0,63 |
| m/(√v + 1e-6) | 0,65 | 0,65 |
| m/(√v + 1e-5) | 0,65 | 0,65 |
| m/(√v + 1e-4) | 0,71 | 0,70 |
| m/(√v + 1e-3) | **0,79** | **0,79** |
| cruda | 0,50 | 0,39 |
| n-gramas | 0,25 | 0,31 |

Todas con p ≤ 0,0005 salvo n-gramas. **Veredicto declarado: el ajuste al optimizador importa**
(0,79 contra 0,65, diferencia 0,14 > 0,05). Pero el secundario contradice la explicación que
motivó el experimento: se esperaba que con los efectos de ε = 1e-8 ganara la flecha de 1e-8, y
también gana la de 1e-3 (0,79 contra 0,63). Lo que mejora la predicción no es copiar el ε del
entrenamiento: la flecha con ε = 1e-3 predice mejor siempre.

Mirado después (no declarado), la flecha con ε = 1e-3 contra la de siempre en los demás
regímenes: tasa 1e-6 de 0,34 a 0,47; SGD de 0,52 a 0,70; tasa 1e-5 de 0,13 a 0,19 (p = 0,10,
sigue sin predecir). En cada régimen mejora en 5 o 6 columnas de 10 y empeora en 1 o 2.

Lectura: sumar ε = 1e-3 apaga las coordenadas donde el gradiente casi nunca se mueve (√v muy
chico). Ahí m/√v vale cerca de ±1 aunque la señal sea ruido, y la flecha de siempre les da el
mismo peso que a las coordenadas importantes. Con ε grande la flecha queda a mitad de camino
entre Adam y el gradiente crudo, y eso predice mejor que cualquiera de los dos extremos (el
extremo ε → ∞ es la cruda, 0,39). Reservas: ε = 1e-3 es el mayor valor probado, así que el
óptimo puede estar más arriba; son 6 tareas de entrenamiento y un solo modelo (160M); y el
valor de ε se eligió de una grilla de 5, aunque 1e-3 era el declarado de antemano.

## Tasa que baja a cero (declarado el 2026-12-04, antes de correr)

Motivo: reunión con los tutores (schedulers). Con tasa 1e-6 constante la predicción baja a
0,34. Si la tasa baja hasta cero con forma de coseno después del calentamiento, el modelo
recorre menos distancia y la predicción podría mantenerse más alta, a costa de aprender menos.

**Diseño.** Igual que "Tasa intermedia 1e-6" (tope 1e-6, mismo calentamiento) con coseno hasta
cero al final (`gate.py --coseno`). Config `configs/h3t_coseno.yaml`, kernel
`scripts/kaggle_h3t_coseno/`, salida `results/h3t_coseno/`.

**Criterio.** Chequeo de intervención como siempre. Adam con p < 0,05 y por encima de 0,34 (lo
de 1e-6 constante) por más de 0,05: **extiende el régimen**. A menos de 0,05: **igual**.
Secundario: aciertos de SciQ contra el original y contra 1e-6 constante (87,2%).

## Elegir datos con la predicción — resultado

`results/seleccion/resumen.json` (`scripts/analyze_seleccion.py`). Ganancia normalizada media
sobre las 10 tareas evaluadas (1 = siempre la mejor, 0 = al azar), p por permutación, y cuántas
veces elige la mejor:

| Régimen | Adam | Cruda | N-gramas |
|---|---|---|---|
| 160M 1e-7 | **0,87** (p < 0,001; 7/10) | 0,52 (p = 0,007; 5/10) | 0,70 (p < 0,001; 7/10) |
| 160M 1e-6 | **0,56** (p = 0,003; 5/10) | 0,23 (p = 0,13; 4/10) | 0,46 (p = 0,014; 5/10) |
| 160M 1e-5 | 0,50 (p = 0,011; 5/10) | 0,07 (p = 0,37; 4/10) | 0,46 (p = 0,021; 5/10) |
| 410M 1e-7 | **0,85** (p < 0,001; 7/10) | 0,79 (p < 0,001; 6/10) | 0,61 (p = 0,002; 6/10) |
| 160M SGD | **0,83** (p < 0,001; 6/10) | 0,43 (p = 0,057; 4/10) | 0,61 (p = 0,008; 4/10) |

Veredicto con el criterio declarado: **sirve para elegir** (Adam mejor que al azar y que
n-gramas en 160M con 1e-7 y 1e-6). Las ventajas sobre n-gramas son de 0,10 a 0,24 y no tienen
test propio, así que son orientativas.

**Aciertos.** El cambio de aciertos de la tarea elegida, promediado sobre las tareas con
aciertos, es chico en todos los regímenes (menos de 1 punto). Con 1e-6: elegida por Adam
−0,6 puntos, por n-gramas −1,6, al azar −1,2, la mejor por pérdida +0,7. Con 1e-5: Adam −2,6,
n-gramas −4,9, al azar −4,2. Elegir con Adam reduce el daño, pero la mayoría de las tareas
entrenadas no mejora en aciertos a otras.

**Lectura.** Para la pregunta práctica (con qué tarea entreno si quiero mejorar B), la
dirección de Adam elige la mejor 7 de 10 veces con pasos chicos y sigue por encima del azar
con 1e-5, aunque ahí su Spearman no era significativo: acertar la mejor es más fácil que
ordenar las seis.

## Tasa que baja a cero — resultado

`scripts/analyze_coseno.py`, `results/h3t_coseno/resumen_coseno.json`. **Chequeo de
intervención: falla en PubMedQA** (−0,10 ± 0,05), igual que con 1e-6 constante y por la misma
razón (el subconjunto de entrenamiento es 93% "yes"). Las otras 5 tareas mejoran sobre sí
mismas. **Veredicto declarado: no concluyente.**

| Predicción | Coseno a cero | 1e-6 constante | Coseno sin PubMedQA | Constante sin PubMedQA |
|---|---|---|---|---|
| Adam | 0,42 (p = 0,002) | 0,34 | 0,57 (p = 0,0005) | 0,44 |
| cruda | 0,15 | 0,07 | 0,33 | |
| n-gramas | 0,29 | 0,28 | 0,26 | |

SciQ: 80,8% → 84,0% en las dos semillas (con tasa constante, 87,2%).

Lectura: bajar la tasa a cero sube la predicción de Adam 0,08 (0,13 sin PubMedQA) a cambio de
aprender menos (SciQ gana 3,2 puntos en vez de 6,4). Es lo esperado si lo que rompe la
predicción es la distancia que recorre el modelo: el coseno recorre menos. No se puede separar
de "entrenar menos": una tasa constante más baja probablemente daría lo mismo. Mirado después,
con la flecha de ε = 1e-3 (ver la sección anterior) la predicción sube a 0,56 (0,60 sin
PubMedQA).

## Elegir datos: prueba con ARC-Easy completo (declarado el 2026-12-07, antes de correr)

Motivo: el modelo de muestra mejoró ARC-Easy de 44,8% a 48,8%, pero con 250 preguntas no es
significativo (p = 0,064) y no hay contra qué comparar la elección. Es la demostración para
el proyecto de ingeniero: hace falta mostrar que elegir con la predicción le gana a elegir
mal o al azar.

**Diseño.** Las 6 tareas de entrenamiento, cada una con 2 semillas, entrenadas igual que en
"Tasa intermedia 1e-6" (160M, tasa 1e-6 constante, 6582 secuencias). Se evalúan aciertos en
ARC-Easy completo: las 2376 preguntas del test menos la mitad A (250, se usó para calcular la
predicción que elige) y menos las 3 que son ejemplo resuelto del prompt, en total 2123
(`scripts/prepare_arc_completo.py`, `task_sets_arc_completo/`). Mismo prompt y misma forma de
contar aciertos que siempre. Config `configs/arc_completo.yaml`, salida
`results/arc_completo/`.

La predicción de Adam (la de siempre y la de ε = 1e-3 coinciden en el orden de los
extremos) ordena la columna ARC-Easy así: SciQ (la **elegida**), GSM8K, PubMedQA, AQuA-RAT,
HellaSwag, MedMCQA (la **peor**). "Al azar" = el promedio de las 5 no elegidas.

**Criterio** (aciertos promediando las 2 semillas; McNemar exacto pregunta a pregunta con
semilla 0 y con semilla 1 por separado):
1. **Mejora:** la elegida le gana al original con p < 0,05 en las dos semillas.
2. **La elección importa:** la elegida le gana a la peor con p < 0,05 en las dos semillas, y
   supera al promedio de las 5 no elegidas.
Si se cumplen las dos, **la demostración funciona**; si solo la 1, **mejora pero la elección
no se distingue**; si no se cumple la 1, **no alcanza**. Secundario: Spearman entre la
predicción y la ganancia en aciertos de las 6 tareas (6 puntos, solo descriptivo).

## Elegir datos: prueba con ARC-Easy completo — resultado (2026-12-08)

**Veredicto: mejora pero la elección no se distingue.** Corrió en Kaggle
(`chinotastic/tp-nlp-arc-completo-run`, versión 2; la 1 quedó horas en cola sin GPU).
Análisis en `scripts/analyze_arc_completo.py`, números en `results/arc_completo/resumen.json`.

Original: 44,5% de aciertos en las 2123 preguntas.

| Tarea (orden de la predicción) | Predicción | Semilla 0 | Semilla 1 | Ganancia media |
|---|---|---|---|---|
| SciQ (elegida) | 48975 | 46,4% | 46,3% | +1,9 puntos |
| GSM8K | 8336 | 43,2% | 42,8% | −1,5 |
| PubMedQA | 8251 | 44,6% | 44,3% | 0,0 |
| AQuA-RAT | 3728 | 42,3% | 42,0% | −2,3 |
| HellaSwag | 632 | 44,7% | 44,5% | +0,1 |
| MedMCQA (peor) | −6808 | 45,6% | 45,8% | +1,2 |

1. **Mejora: se cumple.** SciQ le gana al original en las dos semillas (McNemar p = 0,008 y
   p = 0,016; gana 142 y 138 preguntas, pierde 100 y 100).
2. **La elección importa: no se cumple.** SciQ supera al promedio de las no elegidas (46,3%
   contra 44,0%), pero contra MedMCQA la diferencia no es significativa (p = 0,36 y 0,59).
   MedMCQA, la que la predicción ponía última, también mejora ARC-Easy.

Spearman entre predicción y ganancia en las 6 tareas: 0,03. En aciertos, la predicción acierta
el primer lugar y nada más del orden.

Lectura: la tarea elegida mejora ARC-Easy de forma real y repetible entre semillas, pero chica
(+1,9 puntos; el +4 del modelo de muestra sobre 250 preguntas era en parte ruido). Que la
predicción ordene bien la pérdida (0,79 con ε = 1e-3) no se traslada a ordenar aciertos:
coincide con lo que ya se veía en "Elegir datos con la predicción", donde en aciertos la
diferencia era chica. Para el proyecto de ingeniero sirve como demostración de que la
herramienta propone algo que funciona, pero no como prueba de que elegir con ella le gane a
otras opciones razonables.
