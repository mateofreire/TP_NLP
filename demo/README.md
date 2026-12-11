# Demo en vivo del selector de datos (AI Fest)

Una página local para que cualquiera pruebe el selector. Corre en la laptop, sin internet
(la primera vez baja Pythia-160M, unos 300 MB, si no está en el cache).

## Instalar (una vez)

Descomprimí el zip **en la raíz del repo** (`TP_research/`). Quedan:

- `demo/servidor.py`, `demo/index.html` y este README;
- `data/h3t/*_train.npy`: los textos de práctica de las 6 bases. Solo los usa el botón
  "Entrenar y comparar"; sin ellos el resto anda igual.

La demo usa el código del repo tal cual (`src/selector.py`, `results/`), así que hace falta el
repo actualizado (`git pull`) y el entorno de siempre (`uv sync`).

## Correr

```bash
cd TP_research
uv run python demo/servidor.py
```

Abre http://localhost:8000 en el navegador. Tarda unos 10 segundos en cargar el modelo.
Para cortarla: Ctrl+C. Si dice que el puerto está ocupado, ya hay otra demo corriendo:
cortala, o usá `--puerto 8001`.

## Qué tiene

- **Probalo**: el visitante elige un tema (Ciencias, Matemática, Historia, Situaciones
  cotidianas o escribe sus propias preguntas en inglés). El modelo calcula el gradiente de esas
  respuestas en el momento (2 o 3 segundos) y recomienda con cuál de las 6 bases entrenar.
  **Entrenar y comparar** entrena unos segundos (5 pasos de AdamW, tasa 1e-5, en la GPU de la Mac
  si hay) con la recomendada y con la última, y muestra cuánto más seguro quedó el modelo de las
  respuestas correctas. Tarda unos 15 segundos en una Mac M4.
- **¿Acierta? Lo comprobamos**: para las 10 tareas del TP, lo que predice el selector al lado de
  lo que se midió al entrenar (tasa 1e-7). Acierta la mejor base en 8 de 10 (usa ε = 1e-3).
- **Antes y después de entrenar**: ARC-Easy antes y después de entrenar con SciQ (la recomendada),
  pregunta por pregunta.

## Recorrido para un visitante que no sabe nada

0. Antes: la demo abierta en "Probalo", con Ciencias elegido.
1. **La pregunta.** "Si querés que una IA sea mejor en algo, tenés que entrenarla con datos. Hay
   muchas bases de datos y probar cada una cuesta horas. Esto te dice cuál usar sin entrenar."
2. **Elegí un tema**: que toque Ciencias o Matemática. "Estas preguntas con su respuesta son lo
   que querés que el modelo haga bien."
3. **La recomendación** (columna derecha): "En 2 segundos hizo una cuenta y te dice: entrená con
   preguntas de ciencias. Abajo están las 6 bases ordenadas; la naranja empeoraría."
4. **¿Será cierto?**: que toque *Entrenar y comparar*. "Ahora se entrena de verdad, un ratito con
   la recomendada y otro con la última."
5. **El resultado**: "Con la recomendada quedó 3 veces más seguro de las respuestas correctas;
   con la otra, nada. La recomendación acertó."
6. Si se engancha: *Las mías* (escribe 2 o más preguntas en inglés con su respuesta), la pestaña
   *¿Acierta?* ("acierta la mejor en 8 de 10; al azar serían 2") y *Antes y después*.

**Si pregunta cómo sabe**: "Cada pregunta empuja al modelo para algún lado al aprender. Calculamos
para qué lado empujan tus preguntas y para qué lado empuja cada base. La que empuja para el mismo
lado es la que más ayuda."

**Si algo sale raro** (una pregunta en naranja, Historia con números chicos): "Es un entrenamiento
de segundos con un modelo chico; importa el promedio. Si el tema no se parece a ninguna base, la
diferencia es chica." Ciencias (3,3× contra 0,9×) y Matemática (1,5× contra 1,1×) son los que
mejor se ven.

## Ojo

El entrenamiento en vivo usa pasos grandes (1e-5), el régimen donde en el TP la predicción anda
peor. Lo probamos a mano con 4 temas y 2 tandas de datos: la recomendada ganó en Ciencias,
Matemática e Historia; en Situaciones cotidianas no. Es para mostrar, no un resultado del TP.
