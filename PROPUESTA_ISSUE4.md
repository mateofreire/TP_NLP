# Propuesta de cambios por el issue #4 (histórico: ya implementada, ver EXPERIMENTOS.md)

## 1. ¿Tiene razón el issue? Verificado contra el código y los datos

| Afirmación | Veredicto | Evidencia |
|---|---|---|
| Entrenar empeora casi todas las tareas respecto del modelo original | **Correcta** | Recalculado desde `results/*/runs/pretrained_s0.npz`: la columna "base" coincide con su tabla (LAMBADA +1,70 / +0,98 / +0,79; SciQ +0,61 / +0,90 / +0,58…). |
| Solo mejoran Matemática→AQuA y Python→HumanEval/MBPP | **Correcta, con un matiz** | En 50M también la mezcla mejora AQuA (−0,02). PubMedQA y ARC casi no empeoran a 50M (+0,01 a +0,07 en arXiv, Python y la mezcla). |
| Nadie compara contra el modelo original | **Correcta** | `src/h3.py:37` mide todo como base − condición. |
| ARC-Easy y MedMCQA no muestran las opciones | **Correcta** | `src/tasks.py:54` y `:66`: el prompt es solo `Question: … Answer:`. |
| Los 3 ejemplos de PubMedQA responden "yes" | **Correcta** | Los tres ejemplos del prompt: yes, yes, yes. El conjunto tiene 260 yes / 172 no / 65 maybe. |
| La pérdida de entrenamiento sube al principio y tarda en volver | **Correcta** | Mezcla, 50M, 3 semillas: 2,77 (pasos 0–50) → 2,88 (50–200) → 2,83 (1000–3000) → 2,77 (3000–6000) → 2,73 (final). Lo mismo con Matemática y Python. |

**Algo que el issue no dice y es importante.** Cada paso de entrenamiento procesa 8 × 512 = 4096 tokens. Entonces:
- El experimento de 2M (~490 pasos) terminó entero en la zona donde el modelo está peor que al empezar.
- El de 20M (~4900 pasos) termina justo cuando el modelo vuelve a donde empezó.
- El de 50M (~12.200 pasos) es el único que pasa ese punto.

Esto puede explicar por qué H3 dio cosas distintas en cada tamaño: a 2M y 20M estábamos midiendo sobre todo el "golpe" inicial.

## 2. Plan, en orden

### Paso 1: comparar contra el modelo original (casi gratis, sin GPU)
- **Qué hacer:** agregar la columna "modelo original" a las tablas de los tres experimentos, desde los `.npz` que ya tenemos. Se agrega a `scripts/analyze_h3_50m.py` y a los análisis de 2M y 20M.
- **Esfuerzo:** 1 hora.
- **Cómo se verifica:** reproduce la tabla del issue.

### Paso 2: medir aciertos (sin GPU para escribirlo, poca GPU para correrlo)
- **Opción múltiple** (SciQ, ARC, MedMCQA, PubMedQA, HellaSwag, AQuA):
  - Puntuar cada opción y contar si gana la correcta.
  - Ya existe: `option_loss` en `scripts/exploratorio_h2_opciones.py`. Se mueve a `src/eval.py`.
- **Prompts:** mostrar las opciones con letras en `fmt_arc` y `fmt_medmcqa`, y elegir los ejemplos de PubMedQA con una etiqueta de cada tipo.
  - Ojo: esto cambia los prompts y por lo tanto las flechas de H2. Los resultados viejos de H2 quedan como están; lo nuevo se declara como versión 3.
- **GSM8K, HumanEval y MBPP** (generar y chequear):
  - **Riesgo:** un modelo de 160M acierta casi 0% en estas tareas (en GSM8K, Pythia-160M ronda 1–2%). Medirlo por aciertos da un piso donde nada se mueve.
  - Propuesta: escribirlo, pero no usar estas tareas para la condición del paso 4. Para ellas, la pérdida sigue siendo el número principal.
- **Esfuerzo:** 1–2 días.
- **Kaggle:** ~1 h para evaluar el original y una corrida.

### Paso 3: arreglar el entrenamiento (barrido corto)
- **Configuraciones:**
  - Tasa de aprendizaje: {2e-6, 5e-6, 1e-5, 2e-5}.
  - Calentamiento: {50, 500} pasos.
  - Batch efectivo 64, por acumulación de gradiente (8 × 8).
  - Evaluar en texto reservado cada 100 pasos.
- **Criterio, a declarar antes de correr:** la pérdida en texto reservado no sube en ningún punto por encima del valor inicial.
- **Corridas:** 8 configuraciones de ~5M tokens. Cada una dura ~8 min, más las evaluaciones: ~1,5–2 h de Kaggle.
- **Agregar:** guardar los pesos de la corrida elegida.
- **Esfuerzo:** 1 día.

### Paso 4: la condición del issue
- **Qué pide:** un modelo entrenado que le gane al original en una tarea, contando aciertos.
- **Cómo:** entrenar con el split de entrenamiento de SciQ o ARC, en el mismo formato del test, con la configuración del paso 3.
- Esto casi seguro funciona: es entrenar para el examen. Sirve para probar que la cadena entrenar → medir anda, no para responder la pregunta del TP.
- **Kaggle:** ~30 min.

### Paso 5: qué pasa con H3 (discutir en la reunión antes de hacer)
Si entrenamos con ejemplos de tareas, la pregunta cambia:
- **Hoy:** ¿qué texto general ayuda a qué examen?
- **Con el cambio:** ¿qué práctica ayuda a qué examen?

Propuesta concreta que mantiene la idea del TP: **transferencia entre tareas.**
- Entrenar con la tarea A y medir la tarea B.
- Predecir con el producto de las flechas de A y B, que ya tenemos de H2.
- **Ventajas:**
  - Hay 10 tareas, así que son 90 pares en vez de 40.
  - Hay más variedad que con 4 subdominios, lo que también resuelve "pocos subdominios".
  - Los efectos van a ser positivos y grandes, no "qué daña menos".
- **Costo:** 10 corridas × 3 semillas. Si cada corrida es corta (~5M tokens), son ~4–5 h de Kaggle.

### Paso 6: reproducibilidad, en dos niveles
- **Ahora** (necesario para que alguien de afuera reproduzca las tablas):
  - `configs/*.yaml`.
  - Un punto de entrada, `python -m tp_research run config.yaml`.
  - Lock de versiones (`uv lock`).
  - README con comandos, tiempos y hardware.
  - Subir a Hugging Face lo chico: sketches, pérdidas por ejemplo e ids de PubMed más el script que los baja.
- **Negociar:** subir los pesos de todas las corridas, y el `--no-cache` completo con tolerancia verificada en T4.
  - Propuesta: los pesos solo de las corridas de los pasos 4 y 5.
  - Propuesta: el chequeo `--no-cache` sobre un solo experimento chico (el del paso 4), no sobre todos.
- **Esfuerzo:** 3–4 días el primer nivel. Conviene hacerlo **mientras** se hacen los pasos 2–4, no después: cada experimento nuevo nace ya como config.

## 3. Puntos a discutir con el profe
1. El issue está firmado como escrito por Fable 5.2 y "no verificado por un humano". ¿Qué partes suscribe?
2. ¿Acepta la transferencia entre tareas como nueva H3? Si no, ¿qué queda de la pregunta "texto general → tarea"?
3. Para tareas donde un modelo de 160M saca ~0% de aciertos, ¿acepta la pérdida como medida principal?
4. ¿Alcance de la reproducibilidad, dado el tiempo que queda?

## 4. Borrador de respuesta para el issue

> Gracias. Verificamos cada punto contra el código y los datos y todos se sostienen:
> - Recalculamos la tabla contra `pretrained_s0.npz` y coincide.
> - `fmt_arc` y `fmt_medmcqa` no muestran opciones.
> - Los tres ejemplos de PubMedQA son "yes".
> - La pérdida de entrenamiento sube después del calentamiento.
>
> Agregamos un dato: con lote de 8 × 512, el experimento de 2M (~490 pasos) termina entero en la zona donde el modelo está peor que al empezar, y el de 20M termina justo al volver. Eso puede explicar parte de la inestabilidad de H3 entre tamaños.
>
> Plan:
> 1. Columna del modelo original en todas las tablas.
> 2. Medición por aciertos en opción múltiple, con opciones visibles y etiquetas mezcladas en PubMedQA.
> 3. Barrido corto de tasa y calentamiento con batch efectivo 64 y evaluación cada 100 pasos.
> 4. La condición: un modelo entrenado con el split de entrenamiento de SciQ/ARC que le gane al original en aciertos.
>
> Dos preguntas:
> - Para GSM8K, HumanEval y MBPP, un modelo de 160M acierta ~0%. ¿Usamos la pérdida como medida principal ahí?
> - Si entrenamos con ejemplos de tareas, proponemos que la nueva H3 sea transferencia entre tareas: entrenar en A, medir en B, predecir con las flechas de A y B. ¿Le parece?
>
> Reproducibilidad: armamos configs, un punto de entrada, lock y README desde el paso 2. Proponemos subir a HF sketches, pérdidas y pesos solo de las corridas nuevas.
