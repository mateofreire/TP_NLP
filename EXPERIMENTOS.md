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

**Resultado (n = 1000 por mitad).**

| Subdominio | Entre mitades (media / peor) | Contra otros (mejor) | Identificación |
|---|---|---|---|
| Ciencia (arXiv) | 0,917 / 0,905 | 0,766 | 100% |
| Biomédico (PubMed) | 0,929 / 0,919 | 0,766 | 100% |
| Matemática (OpenWebMath) | 0,901 / 0,891 | 0,776 | 100% |
| Código Python | 0,893 / 0,884 | 0,776 | 100% |

Se cumplió en el primer intento, sin modificaciones. Otros resultados:

- El sketch preserva los cosenos: 0,4092 exacto contra 0,4084 comprimido.
- Robusto a incluir los embeddings (0,909 contra 0,908) y a centrar los gradientes (4/4).
- Modelo de ruido: la señal de un documento es ~1% de su gradiente; hacen falta entre
  ~700 y ~1150 documentos para que dos mitades tengan coseno 0,9.
- Los subdominios comparten una dirección común grande y forman dos grupos:
  prosa (arXiv–PubMed, coseno 0,75) y formal (Matemática–Python, 0,73).

Resultados: `results/h1_primer_experimento/`.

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
