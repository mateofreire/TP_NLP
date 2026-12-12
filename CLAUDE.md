# Guía del repo para agentes (y personas)

TP de NLP (UdeSA), Axel Fritz y Mateo Freire. Pregunta: ¿la geometría de los gradientes
de Pythia-160M (`EleutherAI/pythia-160m`, revisión `step143000`) predice la transferencia
al entrenar? Todo está en español.

## Por dónde empezar

1. Esta guía (estado y mapa).
2. `notebooks/`, numerados en orden de lectura: 1–8 son el TP científico y 9–10 el TP de
   ingeniería, todo sin GPU.
   El informe (`informe.pdf`) y el póster (`poster.pdf`) cuentan lo mismo.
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
| Réplica de la H3 entre tareas (1e-7) con Pythia-410M | No se cumple lo declarado: falla la intervención en MedMCQA (entrenar con MedMCQA no la mejora; la flecha cruda tiene producto interno propio negativo, pero la de Adam lo tiene positivo, así que queda sin explicar). La correlación se repite: ρ = 0,43 (p = 0,002), pero n-gramas da 0,39 | "Réplica con Pythia-410M — resultado" |
| Geometría contra n-gramas (H3 entre tareas, 1e-7) | La geometría aporta información propia: parcial descontando n-gramas 0,47 (p = 0,003) en 160M y 0,30 (p = 0,04) en 410M. Pero no predice claramente mejor: la diferencia de correlaciones (0,05–0,08) no se distingue de cero | "Geometría contra n-gramas — resultado" |
| Predicción adaptada a Adam (flecha de A = m/√v, como LESS) | **Mejora**: ρ = 0,63 (160M) y 0,65 (410M), contra 0,39 y 0,43; IC de la diferencia lejos de cero; parcial descontando n-gramas 0,72 y 0,69. El control sin dividir por √v no mejora en 160M | "Predicción adaptada a Adam — resultado" |
| Flechas de Adam con tasa 1e-5 (sin y con mezcla) | No predice: 0,13 (p = 0,20) y 0,22 (p = 0,08), debajo de n-gramas (0,33 y 0,30). Mejora algo sobre la cruda, pero con pasos grandes domina que el modelo se aleja | "Flechas de Adam con pasos grandes — resultado" |
| Flechas sobre una trayectoria común (tasa 1e-5) | Parcial: con mezcla predice (0,43, p = 0,002, n-gramas 0,30); sin mezcla 0,32, empata con n-gramas (0,33). Mejora +0,19–0,21 sobre Adam en el original. Cada punto solo es muy irregular | "Flechas sobre una trayectoria común — resultado" |
| Réplica de la trayectoria común (semilla 1) | Se replica por poco: con mezcla 0,32 (p = 0,017) contra n-gramas 0,30; sin mezcla 0,28, debajo. Suma de las dos semillas 0,34 y 0,42. Con 1e-5, cambiar solo los lotes de Adam mueve ρ en el original 0,06–0,08 | "Réplica de la trayectoria común con otra semilla — resultado" |
| Réplica de Adam con otros lotes (1e-7) | **Se replica**: 0,65 (160M) y 0,69 (410M), contra 0,63 y 0,65; Spearman 0,98 entre las predicciones. Con 1e-7 el ruido de los lotes es 0,02–0,03 | "Réplica de la predicción de Adam con otros lotes — resultado" |
| Flechas crudas sobre la trayectoria (semilla 0 repetida) | Mixto: Adam − cruda +0,22 sin mezcla, −0,05 con mezcla. La repetición dio 0,30 y 0,28 (antes 0,32 y 0,43): la GPU no reproduce bit a bit; el 0,43 fue en buena parte suerte | "Flechas crudas sobre la trayectoria común — resultado" |
| Tasa intermedia 1e-6 | Se sostiene con reservas: Adam 0,34 (p = 0,013) > n-gramas 0,28; SciQ 80,8% → 87,2%. Falla la intervención de PubMedQA | "Tasa intermedia 1e-6 — resultado" |
| Entrenar con LoRA | Se comporta como un paso grande: aprende y olvida; Adam 0,07 < n-gramas 0,28 | "Entrenar con LoRA — resultado" |
| Elegir datos con la predicción | Sirve para elegir: Adam logra 0,87 de la mejora posible (1e-7, elige la mejor 7/10), arriba de n-gramas en todos los regímenes. En aciertos la diferencia es chica | "Elegir datos con la predicción — resultado" |
| ε de Adam (flecha m/(√v + ε)) | **La flecha con ε = 1e-3 predice mejor siempre**: 0,79 contra 0,63 (1e-7), 0,47 contra 0,34 (1e-6). No por copiar el ε del entrenamiento: gana también entrenando con ε = 1e-8 | "Hiperparámetro ε de Adam — resultado" |
| Tasa que baja a cero (coseno, tope 1e-6) | No concluyente (falla PubMedQA). Adam 0,42 contra 0,34 constante, aprendiendo menos (SciQ 84,0%) | "Tasa que baja a cero — resultado" |
| Mezclar 50% de texto general | Cumple el criterio (tasa 1e-5 sin olvido de texto general); las otras tareas empeoran 1/3–1/2 de lo que empeoraban, no cero | "Mezcla de texto general — resultado" |

Conclusión actual (la misma del informe, el póster y el notebook 8): con pasos chicos (tasa
1e-7) la geometría de gradientes predice qué tarea ayuda a cuál, siempre que la dirección de A
se calcule como la recorre Adam (m/√v): 0,63 en 160M y 0,65 en 410M, contra 0,31 y 0,39 de
n-gramas (parcial descontándolos 0,72 y 0,69), y 0,65 y 0,69 con otros lotes. Lo que se predice
es el orden de cuánto baja la pérdida de las respuestas; con 1e-7 los aciertos casi no cambian.
La predicción se degrada de a poco a medida que el modelo se aleja del original: con 1e-6 el
modelo gana aciertos (SciQ 80,8% → 87,2%) y Adam todavía supera a n-gramas por poco (0,34 contra
0,28, falla PubMedQA); con 1e-5 cae a 0,13 y ni Adam ni recalcular sobre una trayectoria común
(tres corridas: 0,28 a 0,43) superan a n-gramas de forma estable. LoRA con su tasa usual olvida
como un paso grande (0,07). Sumar ε = 1e-3 a la división de Adam sube la predicción a 0,79
(160M, 1e-7) con cualquier ε de entrenamiento: importa cómo repondera, no copiar el optimizador.
Para elegir con qué tarea entrenar, Adam acierta la mejor en 7 de 10 casos con 1e-7, pero la
ganancia en aciertos es de menos de un punto. La falla de MedMCQA en 410M queda sin explicar.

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
- `scripts/figuras.py`: figuras del informe en `results/figuras/` (sin GPU). `7_conclusion.png` es la
  figura del resultado principal (figura 1 del informe y la del final del notebook 8).
- `scripts/analyze_adam_s1.py`, `analyze_trayectoria_crudas.py`, `analyze_eps.py`,
  `analyze_coseno.py`, `analyze_seleccion.py` (sin GPU) y las configs `h3t_adam_s1`,
  `h3t_trayectoria_crudas`, `h3t_lr1e-06`, `h3t_lora`, `h3t_eps`, `h3t_coseno`: los experimentos
  de la fase "hasta dónde llega" (notebook 8). `gate.py --coseno` (tasa a cero) y `--lora`.
- `informe.pdf` y `poster.pdf`: versiones finales. Las fuentes (`informe/` en LaTeX, `docs/poster/`)
  se borraron el 2026-12-11; quedan en el historial de git.
- `notebooks/1_…` a `8_…`: la historia en orden. 1–3: fase de subdominios; 4–8: enfoque nuevo
  (cambio de enfoque, cordura, H3 entre tareas, Adam y trayectoria, hasta dónde llega). Solo leen `results/`
  (el 3 escribe además `results/h3*/` y `results/h3_comparacion/`).
- `scripts/*cordura*.py`: chequeos de cordura (`--out` elige la carpeta de resultados).
- `gate.py --answer-only`: pérdida solo en la respuesta (`answer_labels` en `src/entrenamiento.py`).
- `tp_research/`: el comando único. `configs/`: un archivo por experimento.
- TP de ingeniería (criterios y resultados en los notebooks 9 y 10):
  `src/selector.py` (selector de datos), comandos `elegir` / `validar` / `agregar`,
  `scripts/selector_pagina.py` → `results/selector/index.html`, `scripts/verificar_selector.py`,
  `scripts/validar_v3.py` (flechas de la laptop contra Kaggle). Notebooks 9 (selector) y 10 (antes y después).
  Lo agregado por el usuario se guarda en `results/selector/usuario.npz`.
  Antes y después: `scripts/antes_despues.py` → `results/antes_despues/index.html` (sin GPU, usa las
  corridas de `results/h3t_lr1e-06/runs/`).
- `demo/`: la demo en vivo del TP de ingeniería (`servidor.py`, `index.html`). `demo/datos/` tiene los
  lotes con los que entrena, para que ande con solo clonar el repo. Los detalles están en
  `demo/COMO_FUNCIONA.md`. El README distingue qué es de cada TP.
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
