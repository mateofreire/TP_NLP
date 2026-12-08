# Guía del repo para agentes (y personas)

TP de NLP (UdeSA), Axel Fritz y Mateo Freire. Pregunta: ¿la geometría de los gradientes
de Pythia-160M (`EleutherAI/pythia-160m`, revisión `step143000`) predice la transferencia
al entrenar? Todo está en español.

## Por dónde empezar

1. Esta guía (estado y mapa).
2. `notebooks/`, numerados en orden de lectura (1–7): la historia completa, sin GPU.
3. [EXPERIMENTOS.md](EXPERIMENTOS.md): registro cronológico. Regla del proyecto: **antes de
   correr cada experimento se escribe ahí qué resultado cuenta como éxito**; los
   resultados se agregan después en una sección aparte, sin cambiar el criterio.
4. [README.md](README.md): instalar y correr (`python -m tp_research run configs/<x>.yaml`).
5. [SPEC.md](SPEC.md): receta de todo el trabajo (fases, configs, criterios, resultados y
   trampas conocidas).
6. [LITERATURA.md](LITERATURA.md): papers relacionados, qué explican de nuestros
   resultados y caminos sin probar (A–F).

## Estado de las hipótesis

| Hipótesis | Veredicto | Sección de EXPERIMENTOS.md |
|---|---|---|
| H1 — la dirección del gradiente de un subdominio es estable (representativa) | Se cumple | "H1 — Representatividad" |
| H2 — el gradiente de cada subdominio se alinea con las tareas de su dominio | Parcial: solo el bloque formal (GSM8K, AQuA-RAT, HumanEval con Matemática/Python) | "H2 — Resultado del segundo experimento" |
| H3 subdominios — el producto interno predice la transferencia subdominio → tarea | Mixto: 2M no, 20M sí, 50M no. Exploratorio | "H3 — Resultado…" (tres experimentos) |
| Condición del issue #4 — un modelo entrenado le gana al original en aciertos | Se cumple: SciQ 80,8% → 89,6–92,0%, p < 0,001 | "Condición del issue #4" y "Verificación desde cero del gate" |
| H3 entre tareas — el producto interno predice la transferencia tarea → tarea | Con tasa 1e-5: no (ρ = −0,05, dominado por olvido). **Con tasa 1e-7: respaldada** (ρ = 0,39, p = 0,005; coseno 0,45; n-gramas 0,31) | "H3 de transferencia entre tareas — resultado" y "Segunda ronda — resultados" |
| Cordura del entrenamiento — ¿hay bugs o es olvido? | Sin bug: es olvido, crece con la tasa. Tasa elegida 1e-7 (1e-5 era demasiado alta) | "Chequeos de cordura — resultado" |
| Pérdida solo en la respuesta (para subir la tasa sin olvido) | No sirve: en SciQ olvida más | "Segunda ronda — resultados", B |
| H3 entre tareas a 1e-5 con 50% de texto general | No respaldada (ρ = 0,17, p = 0,14; falla la intervención de PubMedQA). Sin PubMedQA 0,35 (p = 0,02), igual que n-gramas | "H3 entre tareas con mezcla — resultado" |
| Réplica de la H3 entre tareas (1e-7) con Pythia-410M | No se cumple lo declarado: falla la intervención en MedMCQA (entrenar con MedMCQA no la mejora; la geometría lo anticipa con producto interno propio negativo). La correlación se repite: ρ = 0,43 (p = 0,002), pero n-gramas da 0,39 | "Réplica con Pythia-410M — resultado" |
| Geometría contra n-gramas (H3 entre tareas, 1e-7) | La geometría aporta información propia: parcial descontando n-gramas 0,47 (p = 0,003) en 160M y 0,30 (p = 0,04) en 410M. Pero no predice claramente mejor: la diferencia de correlaciones (0,05–0,08) no se distingue de cero | "Geometría contra n-gramas — resultado" |
| Predicción adaptada a Adam (flecha de A = m/√v, como LESS) | **Mejora**: ρ = 0,63 (160M) y 0,65 (410M), contra 0,39 y 0,43; IC de la diferencia lejos de cero; parcial descontando n-gramas 0,72 y 0,69. El control sin dividir por √v no mejora en 160M | "Predicción adaptada a Adam — resultado" |
| Flechas de Adam con tasa 1e-5 (sin y con mezcla) | No predice: 0,13 (p = 0,20) y 0,22 (p = 0,08), debajo de n-gramas (0,33 y 0,30). Mejora algo sobre la cruda, pero con pasos grandes domina que el modelo se aleja | "Flechas de Adam con pasos grandes — resultado" |
| Flechas sobre una trayectoria común (tasa 1e-5) | Parcial: con mezcla predice (0,43, p = 0,002, n-gramas 0,30); sin mezcla 0,32, empata con n-gramas (0,33). Mejora +0,19–0,21 sobre Adam en el original. Cada punto solo es muy irregular | "Flechas sobre una trayectoria común — resultado" |
| Réplica de la trayectoria común (semilla 1) | Se replica por poco: con mezcla 0,32 (p = 0,017) contra n-gramas 0,30; sin mezcla 0,28, debajo. Suma de las dos semillas 0,34 y 0,42. Cambiar solo los lotes de Adam mueve ρ en el original 0,06–0,08 | "Réplica de la trayectoria común con otra semilla — resultado" |
| Tasa intermedia 1e-6 | Se sostiene con reservas: Adam 0,34 (p = 0,013) > n-gramas 0,28; SciQ 80,8% → 87,2%. Falla la intervención de PubMedQA | "Tasa intermedia 1e-6 — resultado" |
| Entrenar con SGD | No concluyente (falla MedMCQA). Cruda 0,42, Adam 0,52: la división por √v ayuda aunque no se entrene con Adam | "Entrenar con SGD — resultado" |
| Entrenar con LoRA | Se comporta como un paso grande: aprende y olvida; Adam 0,07 < n-gramas 0,28 | "Entrenar con LoRA — resultado" |
| Elegir datos con la predicción | Sirve para elegir: Adam logra 0,87 de la mejora posible (1e-7, elige la mejor 7/10), arriba de n-gramas en todos los regímenes. En aciertos la diferencia es chica | "Elegir datos con la predicción — resultado" |
| ε de Adam (flecha m/(√v + ε)) | **La flecha con ε = 1e-3 predice mejor siempre**: 0,79 contra 0,63 (1e-7), 0,47 contra 0,34 (1e-6), 0,70 contra 0,52 (SGD). No por copiar el ε del entrenamiento: gana también entrenando con ε = 1e-8 | "Hiperparámetro ε de Adam — resultado" |
| Tasa que baja a cero (coseno, tope 1e-6) | No concluyente (falla PubMedQA). Adam 0,42 contra 0,34 constante, aprendiendo menos (SciQ 84,0%) | "Tasa que baja a cero — resultado" |
| Modelo de muestra (ARC-Easy) | La predicción elige SciQ (la mejor real); ARC-Easy 44,8% → 48,8% (p = 0,064), SciQ 80,8% → 87,6% | "Modelo de muestra — resultado" |
| Elegir datos: ARC-Easy completo | Mejora pero la elección no se distingue: SciQ sube ARC-Easy 44,5% → 46,3% (p < 0,02 en las 2 semillas), pero MedMCQA (la peor según la predicción) también sube (+1,2) y Spearman en aciertos es 0,03 | "Elegir datos: prueba con ARC-Easy completo — resultado" |
| Mezclar 50% de texto general | Cumple el criterio (tasa 1e-5 sin olvido de texto general); las otras tareas empeoran 1/3–1/2 de lo que empeoraban, no cero | "Mezcla de texto general — resultado" |

Conclusión actual: la geometría de gradientes predice la transferencia entre tareas solo con
pasos chicos (tasa 1e-7). Con tasa 1e-5 + mezcla de texto el modelo aprende pero la
interferencia del formato "Answer:" domina y la predicción no supera a los n-gramas.
Con 410M (misma tasa) la correlación se repite (0,43) pero no la réplica formal: falla la
intervención de MedMCQA y la ventaja sobre n-gramas se achica (0,43 contra 0,39).
Descontando los n-gramas la geometría sigue prediciendo (en los dos modelos): mide algo
distinto del parecido de vocabulario, aunque no algo más fuerte.
Con la dirección que sigue Adam (gradiente dividido por la raíz del segundo momento) la
predicción sube a 0,63–0,65 en los dos modelos y ahora sí le gana con margen a n-gramas:
el problema era tratar a Adam como descenso simple. Sigue valiendo solo para tasa 1e-7: con
1e-5 las flechas de Adam tampoco le ganan a n-gramas.
Recalculando las flechas en 5 puntos de una corrida de referencia (todas las tareas
mezcladas) la predicción con 1e-5 sube a 0,32–0,43: con mezcla le gana a n-gramas, sin
mezcla empata. Confirma que el problema era alejarse del original, pero es frágil: con otra
semilla, con mezcla da 0,32 (apenas sobre n-gramas 0,30), y el ruido de estimar la dirección
de Adam con 20 lotes es del mismo tamaño que las diferencias con tasa 1e-5.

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
- `scripts/geometria_vs_ngramas.py`: geometría descontando n-gramas (160M y 410M, sin GPU).
- `scripts/h3t_flechas_adam.py` (GPU), `scripts/analyze_adam.py` y `scripts/analyze_adam_1e5.py`: predicción con la dirección de Adam (1e-7 y 1e-5).
- `scripts/trayectoria.py` (GPU) y `scripts/analyze_trayectoria.py`: flechas sobre una
  trayectoria común (`train(..., on_step=...)` en `src/entrenamiento.py` guarda los puntos).
- `trayectoria.py --semilla`, `analyze_trayectoria.py <carpeta>` y
  `scripts/compare_trayectoria_semillas.py`: réplica con semilla 1.
- `scripts/figuras.py`: figuras del informe en `figuras/` (sin GPU). `7_conclusion.png` es la
  figura del resultado principal (la misma del final del notebook 7).
- `notebooks/1_…` a `7_…`: la historia en orden. 1–3: fase de subdominios; 4–7: enfoque nuevo
  (cambio de enfoque, cordura, H3 entre tareas, Adam y trayectoria). Solo leen `results/`
  (el 3 escribe además `results/h3*/` y `results/h3_comparacion/`).
- `scripts/*cordura*.py`: chequeos de cordura (`--out` elige la carpeta de resultados).
- `gate.py --answer-only`: pérdida solo en la respuesta (`answer_labels` en `src/entrenamiento.py`).
- `tp_research/`: el comando único. `configs/`: un archivo por experimento.
- `scripts/kaggle_*/`: el kernel de Kaggle de cada experimento (todo lo de GPU corre ahí).

## Histórico (no usar para trabajo nuevo)

- `task_sets_v1/`, `task_sets/` (v2): versiones anteriores de las tareas.
- `src/h3.py`, `src/h3_segundo.py`, `src/h3_train.py`, `scripts/train_h3*.py`,
  `*_h3_segundo.py`, `*_h3_50m.py`: las tres H3 con subdominios.
- Borrado en la limpieza del 2026-12-02 (queda en el historial de git): `PROPUESTA_ISSUE4.md`,
  `results/gate_opciones_visibles/`, `results/h2_opciones/` y sus scripts, `kaggle_smoke/`,
  `exploratorio_h3_segundo.py`, `requirements.txt` (se usa `uv`) y `docs/bitacora.html`.

## Datos

`data/` no está en el repo (pesa GB). Se recrea con `scripts/fetch_*` y
`scripts/prepare_*`; cada config dice qué script produce qué. Los resultados chicos
(`results/`, pérdidas por ejemplo en `.npz`) sí están, así que las tablas se reproducen
sin GPU. Pendiente: subir `data/` a un cache en Hugging Face (issue #4).

## Convenciones

- Toda decisión de diseño se declara en EXPERIMENTOS.md antes de ver resultados.
- Efecto = pérdida del original − pérdida del entrenado (positivo = ayudó), en la mitad B.
- Nada de cómputo pesado en laptop: GPU = Kaggle (2 × T4).
