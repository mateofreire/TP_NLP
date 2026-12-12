# Demo en vivo del selector de datos (AI Fest)

Una sola pantalla para que cualquiera pruebe el selector. Corre en la laptop, sin internet
(la primera vez baja Pythia-160M, unos 300 MB, si no está en el cache).

## Instalar (una vez)

Descomprimí el zip **en la raíz del repo** (`TP_NLP/`). Quedan:

- `demo/servidor.py`, `demo/index.html` y este README;
- `data/h3t/*_train.npy`: los textos de práctica de las 6 bases. Solo los usa el botón
  "Entrenar y comparar"; sin ellos el resto anda igual.

La demo usa el código del repo tal cual (`src/selector.py`, `src/sketch.py`, `results/`), así que
hace falta el repo actualizado (`git pull`) y el entorno de siempre (`uv sync`).

## Correr

```bash
cd TP_NLP
uv run python demo/servidor.py
```

Abre http://localhost:8000. Tarda unos 5 segundos en desplegar el modelo. Para cortarla: Ctrl+C.
Si dice que el puerto está ocupado, ya hay otra demo corriendo: cortala, o usá `--puerto 8001`.
Si cambiaste `demo/servidor.py`, cortá la demo y volvé a correrla: la página se lee del disco en
cada visita, pero el servidor sigue con el código con el que arrancó (la página avisa si es viejo).

## Qué tiene

0. **Desplegar modelo** (arriba a la derecha): vuelve a cargar Pythia-160M y muestra las 4 fases
   reales que avisa el servidor: leer el modelo del disco (162 millones de números, 12 capas),
   armar la brújula (la compresión de gradientes en 16.384 números), cargar las flechas de las 6
   bases y copiar el modelo a la GPU de la Mac para entrenar. Cada fase se muestra al menos 1,25
   segundos para que se lea (en total unos 5 segundos; la carga real tarda unos 4). También aparece
   sola si abrís la página mientras el servidor arranca.
1. **Elegí un tema**: Ciencias, Matemática, Historia, Emociones, Charla o "Las
   mías" (preguntas en inglés con su respuesta). Se pueden borrar o sumar preguntas.
2. **¿Con qué entreno?**: el modelo calcula en el momento hacia dónde empujan esas respuestas al
   modelo (el gradiente de su pérdida, comprimido como en el TP) y lo compara con la flecha de Adam
   de cada una de las 6 bases. En pantalla: una brújula con tu flecha arriba (azul) y las 6 bases
   girando mientras calcula (mínimo 3,3 segundos, para que se vea). Cuando termina, cada flecha se
   acomoda: la más pegada a la tuya es la recomendada (verde fuerte), las verdes claras también
   ayudarían, las naranjas ayudarían menos o empeorarían. El ángulo muestra el orden, agrandado para que se lea; no
   es el ángulo real (los cosenos reales son chicos: el más alto, Ciencias con SciQ, da 0,12).
3. **Entrenar y comparar**: entrena desde el original con la recomendada y con la última (10 pasos
   de AdamW, tasa 3e-6, 4 textos por paso, en la GPU de la Mac). Arriba dice con qué lo entrena y
   qué trae cada ejemplo de esa base (por ejemplo, SciQ: un párrafo de ciencias, una pregunta y su
   respuesta corta), cuántos textos, ejemplos y palabras lee en total, y en qué paso va. Abajo, tres
   columnas que se encienden en orden en cada paso:
   1. **Lee 4 textos de la base**: los ejemplos reales que lee en ese paso (el servidor los manda).
   2. **Se corrige**: una grilla de 12 capas de números; al leer, el texto las atraviesa de abajo
      hacia arriba, y al corregirse muchos cuadraditos cambian de tono.
   3. **Prueba tus preguntas**: una barra por pregunta con cuántas veces más chance le da a la
      respuesta (verde la recomendada, naranja la última).
   Debajo, la curva del error en las respuestas y las dos tarjetas ("2,3×"). El entrenamiento real
   tarda unos 24 segundos; la página lo muestra más despacio (unos 44 segundos: los 3 primeros
   pasos de la recomendada lentos, el resto más rápido) y al final lo dice. Al terminar, las
   columnas 1 y 2 se van y queda el resumen por pregunta. Después, **las palabras que más
   probablemente diría**, antes y después, para una pregunta (se puede elegir otra).

## Cómo funciona por dentro

Es la misma predicción del TP, con las flechas de Pythia-160M:

1. **La flecha de las preguntas del visitante se calcula en vivo.** Cada pregunta se arma con el
   formato de las tareas del TP (hasta 3 de las otras preguntas como ejemplos resueltos adelante) y
   se calcula el gradiente de la pérdida de las respuestas sobre el modelo original, comprimido con
   el mismo CountSketch (k = 16384, semilla 0, grupo `body`). Corre en CPU.
2. **Las flechas de las 6 bases ya están calculadas** (`results/`): la dirección de Adam
   m / (√v + ε) con ε = 1e-3, la que usa el selector por defecto.
3. **La recomendación** es el orden de los productos internos entre la flecha del visitante y la de
   cada base. Si las dos primeras quedan muy cerca, la página avisa que es pareja.
4. **Entrenar y comparar** usa la copia del modelo en la GPU de la Mac (si hay; se hace al
   desplegar) y la entrena dos veces desde el original, con la recomendada y con la última: 10
   pasos de AdamW (tasa 3e-6, betas 0,9 y 0,95), lotes de 4 secuencias de 512 tokens de
   `data/h3t/<base>_train.npy`, semilla 0. Después vuelve el modelo al original.
5. **El "×"** es e elevado a la baja media de la pérdida de las respuestas (en nats por token):
   cuántas veces más probabilidad le da el modelo a cada token de la respuesta correcta. 1× es
   igual que antes; menos de 1×, empeoró. También se muestra pregunta por pregunta.

Una diferencia con el TP: en la demo se mide el entrenamiento con **las mismas preguntas** que se
usaron para recomendar. En el TP la predicción se calcula con una mitad de las preguntas y el
efecto se mide con la otra. Para mostrar alcanza, pero los números de la demo no son una
validación.

## Recorrido para un visitante que no sabe nada

0. Antes: la demo abierta, con Ciencias elegido y el 160M desplegado.
1. **La pregunta.** "Si querés que una IA sea mejor en algo, tenés que entrenarla con datos. Hay
   muchas bases de datos y probar cada una cuesta horas. Esto te dice cuál usar sin entrenar."
2. **Elegí un tema**: que toque Ciencias. "Estas preguntas con su respuesta son lo que querés que
   el modelo haga bien."
3. **¿Con qué entreno?**: que lo toque. Mientras giran las flechas: "Cada pregunta empuja al
   modelo para algún lado cuando aprende. La flecha azul es para dónde lo empujan tus preguntas.
   Las grises son las 6 bases." Cuando se acomodan: "La que quedó pegada a la tuya es la que más
   te va a ayudar. Las naranjas empujan para el otro lado: ayudarían menos o lo empeorarían."
4. **¿Será cierto?**: que toque *Entrenar y comparar*. "Ahora lo entrenamos de verdad, un ratito
   con la recomendada y otro con la última. Mirá: estos son los textos que lee de SciQ (párrafo,
   pregunta y respuesta). Trata de adivinar cada palabra; donde se equivoca, cambia un poquito sus
   números (la grilla del medio). Después prueba tus preguntas, sin aprender de ellas: las barras
   verdes crecen. Eso, diez veces."
5. **El resultado**: "Con la recomendada quedó más del doble de seguro de las respuestas
   correctas; con la otra, casi nada." Abajo: "Mirá *What force pulls objects toward the Earth?*:
   la chance de que diga *gravity* pasó de 8% a 31%. Con la otra base, 9%."
6. Si se engancha: que pruebe Matemática o escriba sus preguntas en "Las mías".

**Si algo sale raro** (una pregunta con ×0,8, Historia con números chicos): "Es un entrenamiento
de segundos con un modelo chico; importa el promedio. Si el tema no se parece a ninguna base, la
diferencia es chica."

## Lo que se probó (Mac M4, 160M)

| Tema | Recomendada | Última | Antes y después |
|---|---|---|---|
| Ciencias | SciQ 2,3× | AQuA-RAT 1,06× | *gravity* pasa de 7,8% a 31% (con la última, 9%); ya era la primera palabra |
| Matemática | AQuA-RAT 1,32× | MedMCQA 1,15× | ninguna respuesta se da vuelta; "8" entra entre las 5 más probables (4,7% → 6,5%) |
| Historia | SciQ 1,18× | GSM8K 0,96× | "1945" pasa a ser la primera palabra |
| Emociones | MedMCQA 1,30× | HellaSwag 1,14× | *happy* pasa de 2,5% a 6,3%; "sad" pasa a ser la primera palabra para la que perdió al perro |
| Charla | HellaSwag 1,07× | PubMedQA 0,97× | cambia poco: es el tema más flojo |

Tiempos: el cálculo de la recomendación tarda 1 a 3,5 segundos en CPU; el entrenamiento, 24 a 25
segundos en total (los dos), que la página muestra en unos 44. Con la Mac corta de memoria llegó a
55 segundos: cerrá lo que no uses.

## Ojo

- El entrenamiento en vivo usa tasa 3e-6, entre la 1e-6 y la 1e-5 del TP. La elegimos probando a
  mano 7 temas con 2 tandas de datos: con 3e-6 y 10 pasos la recomendada mejora las respuestas en
  13 de 14 casos y le gana a la última en 13 de 14. El caso flojo es Plata (problemas con dinero),
  donde todas las bases ayudan parecido. Es para mostrar, no un resultado del TP.
- Ciencias y Matemática usan respuestas de una palabra, para que se lean en "las palabras que más
  probablemente diría". Probamos lo mismo en Historia, Deportes y Situaciones cotidianas y empeoró:
  la recomendación salía al revés (Historia: MedMCQA 1,17× contra HellaSwag 1,28×; Cotidianas:
  GSM8K 0,98× contra MedMCQA 1,18×), porque con 8 palabras hay poca señal. Esos tres temas
  quedaron con las respuestas anteriores (después, Deportes y Situaciones cotidianas se cambiaron por
  Emociones y Charla, ver abajo). Con preguntas de una palabra, Ciencias pasó de 3,2× a
  2,3× y *gravity* ya no se da vuelta (ya era la primera).
- **Emociones y Charla reemplazan a Deportes y Situaciones cotidianas**, para que no todos los temas
  recomienden SciQ. Salieron de probar 24 temas (21 entrenados con las 6 bases, una corrida cada
  uno) y elegir los que mejor se ven: son ejemplos elegidos, no evidencia. En esos 21 la recomendada
  le ganó a la última en 17, pero fue la mejor de las 6 solo en 4 o 5, casi lo mismo que al azar. En
  Emociones, SciQ habría ayudado un poco más (1,35×) que la recomendada.
- Con 10 pasos las respuestas generadas casi nunca cambian: por eso la demo muestra las 5 palabras
  más probables y la chance de la correcta, que sí se mueven. Cuando la correcta pasa a ser la
  primera, lo dice.
- **Solo Pythia-160M.** El 410M se sacó: no está bajado, sus flechas de Adam existen solo con
  ε = 1e-8 (`results/h3t_adam_s1/410m`; el 160M usa ε = 1e-3, que predice mejor) y en la Mac de
  16 GB una prueba de memoria con un 410M de pesos al azar llegó a 13,8 GB usados con las otras
  demos abiertas.
