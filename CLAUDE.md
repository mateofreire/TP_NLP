# Guía del repo para agentes (y personas)

TP de NLP (UdeSA), Axel Fritz y Mateo Freire. Pregunta: ¿la geometría de los gradientes
de Pythia-160M (`EleutherAI/pythia-160m`, revisión `step143000`) predice la transferencia
al entrenar? Todo está en español.

## Por dónde empezar

1. Esta guía (estado y mapa).
2. [EXPERIMENTOS.md](EXPERIMENTOS.md): registro cronológico. Regla del proyecto: **antes de
   correr cada experimento se escribe ahí qué resultado cuenta como éxito**; los
   resultados se agregan después en una sección aparte, sin cambiar el criterio.
3. [README.md](README.md): instalar y correr (`python -m tp_research run configs/<x>.yaml`).
4. [SPEC.md](SPEC.md): diseño original (H1–H3 con subdominios).

## Estado de las hipótesis

| Hipótesis | Veredicto | Sección de EXPERIMENTOS.md |
|---|---|---|
| H1 — la dirección del gradiente de un subdominio es estable (representativa) | Se cumple | "H1 — Representatividad" |
| H2 — el gradiente de cada subdominio se alinea con las tareas de su dominio | Parcial: solo el bloque formal (GSM8K, AQuA-RAT, HumanEval con Matemática/Python) | "H2 — Resultado del segundo experimento" |
| H3 subdominios — el producto interno predice la transferencia subdominio → tarea | Mixto: 2M no, 20M sí, 50M no. Exploratorio | "H3 — Resultado…" (tres experimentos) |
| Condición del issue #4 — un modelo entrenado le gana al original en aciertos | Se cumple: SciQ 80,8% → 89,6–92,0%, p < 0,001 | "Condición del issue #4" y "Verificación desde cero del gate" |
| H3 entre tareas — el producto interno predice la transferencia tarea → tarea | No respaldada (ρ = −0,05); n-gramas predicen mejor (ρ = 0,33) | "H3 de transferencia entre tareas — resultado" |
| Cordura del entrenamiento — ¿hay bugs o es olvido? | Sin bug: es olvido, crece con la tasa. Tasa elegida 1e-7 (1e-5 era demasiado alta) | "Chequeos de cordura — resultado" |

Problema abierto: con la tasa 1e-5 (la del barrido) entrenar con cualquier tarea hace
olvidar: el texto general empeora 0,4–0,7 nats y las otras tareas también. Los chequeos
de cordura descartaron un bug: con tasa 0 nada cambia, y entrenar con texto general lo
mejora. Con 1e-7 no hay olvido pero los aciertos tampoco suben. Todas las tareas
comparten el formato "Question: … Answer:", así que entrenar con una cambia lo que el
modelo espera después de "Answer:". Siguiente paso: rehacer la H3 entre tareas con 1e-7
y/o cambiar los datos (pérdida solo en la respuesta, mezclar texto general, prosa).

## Código vigente

- `src/sketch.py`: gradientes comprimidos (CountSketch k = 16384, semilla 0, parámetros
  "body"). Lo usan H1, H2 y H3; no cambiarlo sin declarar.
- `src/tasks.py`, `src/tareas_v3.py`, `task_sets_v3/`: las 10 tareas de evaluación
  (mitad A para gradientes, mitad B para medir efectos). v3 = prompts de v2 + campos para
  contar aciertos + PubMedQA con ejemplos yes/no/maybe.
- `src/entrenamiento.py`: entrenamiento (AdamW 0,9/0,95, lote = 8 × acumulación, fp16,
  curva en texto reservado). Config elegida en el barrido: tasa 1e-5, lote 64,
  calentamiento 200k tokens.
- `src/aciertos.py`: aciertos (opciones por log-prob, LAMBADA, GSM8K).
- `scripts/gate.py`: entrena con una tarea y evalúa todo. Lo usan la condición del issue,
  la H3 entre tareas y los chequeos de cordura (`--n-seqs`, `--data-dir`, `--out`, `--name`).
- `scripts/h3t_*.py`, `analyze_h3t.py`, `prepare_h3t.py`: H3 entre tareas.
- `scripts/*cordura*.py`: chequeos de cordura.
- `tp_research/`: el comando único. `configs/`: un archivo por experimento.
- `scripts/kaggle_*/`: el kernel de Kaggle de cada experimento (todo lo de GPU corre ahí).

## Histórico (no usar para trabajo nuevo)

- `task_sets_v1/`, `task_sets/` (v2): versiones anteriores de las tareas.
- `src/h3.py`, `src/h3_segundo.py`, `src/h3_train.py`, `scripts/train_h3*.py`,
  `*_h3_segundo.py`, `*_h3_50m.py`: las tres H3 con subdominios.
- `results/gate_opciones_visibles/`: el gate con un formato de prompt descartado.
- `PROPUESTA_ISSUE4.md`: propuesta inicial de cambios por el issue #4; ya implementada.

## Datos

`data/` no está en el repo (pesa GB). Se recrea con `scripts/fetch_*` y
`scripts/prepare_*`; cada config dice qué script produce qué. Los resultados chicos
(`results/`, pérdidas por ejemplo en `.npz`) sí están, así que las tablas se reproducen
sin GPU. Pendiente: subir `data/` a un cache en Hugging Face (issue #4).

## Convenciones

- Toda decisión de diseño se declara en EXPERIMENTOS.md antes de ver resultados.
- Efecto = pérdida del original − pérdida del entrenado (positivo = ayudó), en la mitad B.
- Nada de cómputo pesado en laptop: GPU = Kaggle (2 × T4).
