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
  **Entrenar y comparar** entrena unos segundos (10 pasos de AdamW, tasa 3e-6, en la GPU de la Mac
  si hay) con la recomendada y con la última, y muestra cuánto más seguro quedó el modelo de las
  respuestas correctas. Tarda unos 25 segundos en una Mac M4.
- **¿Acierta? Lo comprobamos**: para las 10 tareas del TP, lo que predice el selector al lado de
  lo que se midió al entrenar (tasa 1e-7). Acierta la mejor base en 8 de 10 (usa ε = 1e-3).
- **Antes y después de entrenar**: ARC-Easy antes y después de entrenar con SciQ (la recomendada),
  pregunta por pregunta.

## Cómo funciona por dentro

Es la misma predicción del TP, con las flechas de Pythia-160M:

1. **La flecha de las preguntas del visitante se calcula en vivo.** Cada pregunta se arma con el
   formato de las tareas del TP (hasta 3 de las otras preguntas como ejemplos resueltos adelante) y
   se calcula el gradiente de la pérdida de las respuestas sobre el modelo original, comprimido con
   el mismo CountSketch (k = 16384, semilla 0, grupo `body`). Corre en CPU.
2. **Las flechas de las 6 bases ya están calculadas** (`results/`): la dirección de Adam
   m / (√v + ε) con ε = 1e-3, la que usa el selector por defecto.
3. **La recomendación** es el orden de los productos internos entre la flecha del visitante y la de
   cada base. "Recomendación pareja" aparece cuando las dos primeras quedan muy cerca.
4. **Entrenar y comparar** copia el modelo a la GPU de la Mac (si hay) y lo entrena dos veces
   desde el original, con la recomendada y con la última: 10 pasos de AdamW (tasa 3e-6, betas
   0,9 y 0,95), lotes de 4 secuencias de 512 tokens de `data/h3t/<base>_train.npy`, semilla 0.
   Después vuelve el modelo al original.
5. **El "×"** es e elevado a la baja media de la pérdida de las respuestas (en nats por token):
   cuántas veces más probabilidad le da el modelo a cada token de la respuesta correcta. 1× es
   igual que antes; menos de 1×, empeoró. También se muestra pregunta por pregunta.

Una diferencia con el TP: en la demo se mide el entrenamiento con **las mismas preguntas** que se
usaron para recomendar. En el TP la predicción se calcula con una mitad de las preguntas y el
efecto se mide con la otra. Para mostrar alcanza, pero los números de la demo no son una
validación.

Las pestañas "¿Acierta?" y "Antes y después" no calculan nada: leen los resultados guardados del
TP (`results/h3t_lr1e-07/`, `results/h3t_lr1e-06/` y `results/antes_despues/`).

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
diferencia es chica." Ciencias (3,2× contra 1,0×), Deportes (1,3× contra 0,7×) y Matemática
(1,3× contra 1,1×) son los que mejor se ven.

## Ojo

El entrenamiento en vivo usa tasa 3e-6, entre la 1e-6 y la 1e-5 del TP. La elegimos probando a mano
7 temas (Ciencias, Matemática, Historia, Situaciones cotidianas, Animales, Plata, Deportes) con 2
tandas de datos y tres configuraciones. Con 1e-5 y 5 pasos la recomendada mejoraba las respuestas en
9 de 14 casos (con Animales empeoraba: 0,7×); con 3e-6 y 10 pasos, en 13 de 14, y le ganó a la última
en 13 de 14. El caso flojo es Plata (problemas con dinero), donde todas las bases ayudan parecido.
Es para mostrar, no un resultado del TP.
