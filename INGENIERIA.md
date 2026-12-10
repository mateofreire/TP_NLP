# TP de ingeniería: elegir con qué entrenar, y ver qué cambia

Rama `rama_ingeniería`. Se apoya en el resultado del TP científico (ver README y el informe): con
pasos chicos, el producto interno entre la dirección de Adam de una tarea A y el gradiente de la
respuesta de una tarea B ordena bien cuánto ayuda entrenar con A a B (ρ = 0,63 y 0,65), y usado
para elegir acierta la mejor tarea en 7 de 10 casos.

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

## Parte A: antes y después (se declara cuando la parte B esté validada)

Idea: tomar el par con transferencia predicha alta (candidato: SciQ → ARC-Easy), reentrenar con
SciQ en Kaggle y comparar, pregunta por pregunta, cómo responde el modelo original y el
ajustado en ARC-Easy.
