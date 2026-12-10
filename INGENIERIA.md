# TP de ingeniería: elegir con qué entrenar, y ver qué cambia

Se trabajó en la rama `rama_ingeniería` y está mergeado en `main`. Se apoya en el resultado del TP
científico (ver README y el informe): con pasos chicos, el producto interno entre la dirección de
Adam de una tarea A y el gradiente de la respuesta de una tarea B ordena bien cuánto ayuda entrenar
con A a B (ρ = 0,63 y 0,65), y usado para elegir acierta la mejor tarea en 7 de 10 casos.

Igual que en EXPERIMENTOS.md, **cada criterio se escribe acá antes de correr**, y los resultados
se agregan después en una sección aparte sin cambiar el criterio.

## Parte B: selector de datos de entrenamiento (declarado el 2026-12-10, antes de programar)

**Qué es.** Una herramienta que, dada una tarea objetivo, ordena las tareas candidatas para
entrenar según la predicción de la geometría, y muestra al lado lo que realmente pasó cuando se
entrenó (si se midió). Tres piezas:

1. **Biblioteca** (`src/selector.py`). Carga las flechas ya calculadas de Pythia-160M: dirección
   de Adam de las 6 tareas de entrenamiento con ε = 1e-8 (`results/h3t_adam/160m/flechas_adam.npz`)
   y con ε = 1e-3 (`results/h3t_eps/flechas/flechas_adam.npz`, mismos 20 lotes), y flechas de
   evaluación de las 10 tareas (`results/h3t/flechas.npz`). Calcula la predicción, el ranking y
   la validación contra los efectos medidos (1e-7, 1e-6 y 1e-5). Permite **agregar tareas
   nuevas**: una candidata (textos de práctica en `.jsonl`) o un objetivo (pares pregunta y
   respuesta en `.jsonl`), calculando sus flechas con el mismo modelo, el mismo CountSketch
   (k = 16384, semilla 0, grupo `body`) y la misma receta que el TP científico.
2. **Comando**: `python -m tp_research elegir --objetivo <tarea>`, `... validar` y
   `... agregar {candidata,objetivo} <nombre> <archivo.jsonl>`.
3. **Página** (`docs/selector/index.html`): un archivo HTML autocontenido para elegir el objetivo
   y ver el ranking contra los efectos medidos, sin servidor.

Alcance: solo Pythia-160M (las direcciones de Adam de 410M no se conservaron: falta
`results/h3t_adam/410m/flechas_adam.npz`).

**Criterios de validación.**

- **V1, reproducción.** Con ε = 1e-8, la validación del selector reproduce exactamente
  `results/seleccion/resumen.json` en los tres regímenes de 160M: ganancia normalizada 0,868,
  0,557 y 0,501, y "elige la mejor" 7/10, 5/10 y 5/10 (diferencia < 1e-9 en la ganancia).
  Si no coincide, hay un error en la herramienta y no se sigue.
- **V2, ε por defecto.** Se calcula la misma validación con ε = 1e-3. El selector usa ε = 1e-3
  por defecto si su ganancia es mayor o igual que la de ε = 1e-8 con 1e-7 **y** con 1e-6; si no,
  usa 1e-8. (El ε = 1e-3 predijo mejor el orden completo en el TP científico, pero elegir la mejor
  es otra medida, así que se decide con esta regla y no por arrastre.)
- **V3, flechas nuevas en la laptop.** La flecha de evaluación de ARC-Easy recalculada con la
  herramienta (mitad A, mismos ejemplos, en la laptop) tiene coseno ≥ 0,999 con la guardada, y
  el ranking que da el selector para ARC-Easy es idéntico. La dirección de Adam de SciQ
  recalculada con la herramienta (mismos 20 lotes de semilla 0 de `data/h3t/sciq_train.npy`,
  regenerado con `scripts/prepare_h3t.py --only sciq`) tiene coseno ≥ 0,99 con la guardada
  (la original se calculó en GPU; se tolera la diferencia numérica). Si el cálculo de la
  dirección de Adam con 20 lotes no entra en un tiempo razonable en la laptop (más de una
  hora), se valida con los primeros 5 lotes contra una referencia de 5 lotes calculada igual, y
  se documenta que una candidata completa conviene calcularla en Kaggle.

## Parte B: resultado (2026-12-10)

Todo se verifica con `python scripts/verificar_selector.py` (sin GPU, menos de un minuto).

- **V1, se cumple.** Con ε = 1e-8 el selector da ganancia 0,868, 0,557 y 0,501 y elige la mejor
  7/10, 5/10 y 5/10, con diferencia 0 contra `results/seleccion/resumen.json`. La predicción
  coincide con `results/h3t_adam/160m/prediccion_adam.csv` salvo redondeo de float32 (diferencia
  relativa máxima 5e-6).
- **V2: el defecto queda en ε = 1e-3.** Ganancia 0,981 (elige la mejor 8/10) contra 0,868 con
  1e-7, y 0,574 (5/10) contra 0,557 con 1e-6. Con 1e-5, que no entraba en la regla, es peor:
  0,403 contra 0,501. La página lo advierte: con pasos grandes la predicción sirve poco
  con cualquier ε.
- **V3, flecha de evaluación de ARC-Easy: no se cumple como se declaró.** El coseno con la
  guardada es 0,988 (no llega a 0,999). No es un error de la herramienta: la CPU y la GPU de la
  Mac (MPS) coinciden entre sí hasta 1e-5, y SciQ (0,988) y GSM8K (0,991) dan lo mismo, así que la
  diferencia es sistemática entre la laptop y la GPU de Kaggle (probablemente otra precisión u otro orden de
  las sumas). Lo que importa para usarla sí se mantiene: con ε = 1e-3 el ranking de ARC-Easy
  recalculado es idéntico al guardado (Spearman 0,94 con ε = 1e-8) y la tarea recomendada es la
  misma en los tres casos (SciQ y GSM8K también). Consecuencia: las flechas nuevas calculadas en
  la laptop sirven para ordenar, pero los números no son intercambiables bit a bit con los de
  Kaggle.
- Se reproduce con `python scripts/validar_v3.py --calcular` (unos 6 minutos; resultado en
  `results/selector/v3.json`). Las flechas de evaluación se calculan en CPU (menos de un minuto cada
  una): en la GPU de la Mac la memoria crece con cada largo de pregunta distinto y las 250 preguntas
  de SciQ llegan a 28 GiB.
- **V3, dirección de Adam de SciQ: se cumple.** Los 20 lotes entran en la laptop (2,8 minutos en
  MPS, no hizo falta la variante de 5 lotes). Coseno 0,9986 con ε = 1e-8 y 0,9992 con ε = 1e-3;
  la fila de SciQ ordena los 10 objetivos igual que la guardada (Spearman 1,000).
- **Prueba de punta a punta.** Se agregó como candidata ARC-Easy *train* (2251 preguntas, split
  que el TP científico no usó; `scripts/ejemplo_arc_easy_train.py` arma el archivo): 8 textos
  descartados por compartir 13-gramas con las tareas, 142 secuencias, 7 minutos. Para el objetivo
  ARC-Easy queda primera (2,82e4), arriba de SciQ (2,34e4), que es lo esperable de entrenar con
  preguntas del mismo tipo. Entre las 6 candidatas medidas recomienda SciQ, que fue la mejor
  medida. Para GSM8K con 1e-6 recomienda AQuA-RAT, también la mejor medida.

Conclusión: la parte B funciona y queda validada, con la salvedad de V3 (flechas de la laptop
casi iguales, no iguales, a las de Kaggle).

## Parte A: antes y después (declarado el 2026-12-10, antes de mirar las preguntas)

**Qué es.** Seguir la recomendación del selector y ver qué cambia, pregunta por pregunta. Para
el objetivo ARC-Easy el selector recomienda SciQ. Se usa la tasa 1e-6: con 1e-7 los aciertos casi
no cambian, así que no habría nada que mostrar, y con 1e-5 la predicción ya no sirve.

**Cambio respecto de la idea inicial: no se reentrena.** La idea era reentrenar con SciQ en
Kaggle. No hace falta: las corridas del TP científico con tasa 1e-6
(`results/h3t_lr1e-06/runs/original.npz`, `sciq_s0.npz` y `sciq_s1.npz`) guardan, para cada una
de las 250 preguntas de la mitad B de ARC-Easy, si el modelo acierta y la probabilidad que le da
a la respuesta correcta (entre las opciones). Con eso y el texto de `task_sets_v3/arc_easy.jsonl`
alcanza. Lo único que se sabía de antemano es el promedio: +3,8 puntos en aciertos (media de las
dos semillas), y que PubMedQA baja 13,7 puntos.

**Pieza.** `scripts/antes_despues.py` arma `docs/antes_despues/index.html`: resumen, un gráfico
de la probabilidad de la correcta antes contra después (un punto por pregunta), y la lista de
preguntas que pasan de error a acierto y al revés, con su texto y sus opciones. Muestra también
PubMedQA como costo, con el mismo gráfico. Los números salen a `results/antes_despues/resumen.json`.

**Criterios** (cada uno, en las dos semillas por separado):

- **A1, más preguntas ganadas que perdidas.** En ARC-Easy, las preguntas que pasan de error a
  acierto superan a las que pasan de acierto a error. Se informa la prueba de McNemar exacta
  (dos colas); se dice que la mejora "se distingue del azar" solo si p < 0,05.
- **A2, el cambio es el mismo con otra semilla.** Las preguntas ganadas con la semilla 0 y con la
  semilla 1 se solapan más de lo que daría el azar (hipergeométrica, p < 0,05). Si no, el cambio
  pregunta por pregunta es ruido aunque el promedio suba.
- **A3, sube la probabilidad de la correcta.** La probabilidad de la respuesta correcta aumenta
  en más de la mitad de las preguntas (prueba de signos, p < 0,05). Esto es lo más cercano a lo
  que predice la geometría (baja la pérdida de la respuesta) visto pregunta por pregunta.

Si A1 falla, el antes y después muestra que la recomendación no se nota en las preguntas, y se
documenta así; la parte B queda por sí sola.

## Parte A: resultado (2026-12-10)

`python scripts/antes_despues.py` → `results/antes_despues/resumen.json` y
`docs/antes_despues/index.html`. ARC-Easy, 250 preguntas de la mitad B; el original acierta 44,8%.

| | Semilla 0 | Semilla 1 |
|---|---|---|
| Aciertos después | 48,4% | 48,8% |
| Preguntas ganadas / perdidas | 16 / 7 | 16 / 6 |
| McNemar (dos colas) | p = 0,093 | p = 0,052 |
| p(correcta) sube / baja | 133 / 117 (p = 0,34) | 135 / 115 (p = 0,23) |

- **A1: se cumple en el sentido declarado, pero la mejora no se distingue del azar** en ninguna
  semilla por separado (p = 0,09 y 0,05). Con 250 preguntas y unas 20 que cambian, no alcanza.
- **A2: se cumple, con mucha holgura.** 15 de las 16 preguntas ganadas son las mismas con las dos
  semillas; por azar se esperarían 1,9 (p < 0,001). Lo que gana el modelo no es ruido del
  entrenamiento: son preguntas concretas (por ejemplo "Which does 12.0 grams represent?", donde la
  probabilidad de "mass" pasa de 0,06 a 0,59).
- **A3: no se cumple.** La probabilidad de la respuesta correcta sube en 133 y 135 de 250
  preguntas, no muy lejos de la mitad. El promedio sube (+0,028 y +0,024) aunque suban poco más
  de la mitad de las preguntas. La predicción de la geometría
  es sobre la pérdida media; pregunta por pregunta el cambio va en las dos direcciones.

**Exploratorio (no declarado): qué le pasa a PubMedQA.** Baja de 54,2% a 40,6% (las dos
semillas). Mirando por respuesta correcta, el original contesta casi siempre "yes" (acierta 94%
de las preguntas cuya respuesta es yes y 8% de las que son no), y después de entrenar con SciQ
pasa a contestar sobre todo "no" (24% y 78%; semilla 1: 22% y 82%). El costo es un cambio de
respuesta por defecto más que una pérdida de conocimiento médico: el modelo no sabía PubMedQA
antes, y tampoco después. Y el selector no lo anticipa: con PubMedQA como objetivo pone a SciQ
primera. Con 1e-7 acertaba, pero con 1e-6 la pérdida de PubMedQA empeora con todas las candidatas y
con SciQ más que con AQuA-RAT o HellaSwag. Es la intervención de PubMedQA que fallaba en el TP
científico con 1e-6; esto muestra qué hay detrás.

Conclusión de la parte A: seguir la recomendación del selector mejora ARC-Easy de forma
reproducible (las mismas preguntas con dos semillas), pero la mejora es chica (unas 9 preguntas
netas de 250) y por sí sola no llega a significancia. Coincide con el TP científico: lo que la
geometría predice es la pérdida, y en aciertos la ganancia de elegir bien es chica.
