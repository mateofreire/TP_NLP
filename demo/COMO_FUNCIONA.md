# Cómo funciona la demo

Para correrla, ver el [README principal](../README.md#correr-la-demo). Acá está lo que conviene saber
para interpretar lo que muestra.

## Qué calcula

1. **Tu flecha** se calcula en el momento: es el gradiente de la pérdida de tus respuestas sobre el modelo
   original, comprimido a 16.384 números. Cada pregunta se arma con hasta 3 de las otras como ejemplos
   resueltos, igual que en el TP científico.
2. **Las flechas de las 6 bases** vienen calculadas: son la dirección de Adam, m / (√v + ε) con ε = 1e-3.
3. **La recomendación** es el orden de los productos internos entre tu flecha y cada una de las otras.
4. **Entrenar y comparar** entrena de verdad, dos veces y siempre desde el modelo original: 10 pasos de
   AdamW con tasa 3e-6 y 4 textos por paso. La página lo muestra más lento de lo que tarda.

## Cómo leer los números

- **"2,3×"** quiere decir que el modelo le da 2,3 veces más probabilidad a cada palabra de tus respuestas
  que antes de entrenar, en promedio. 1× es igual que antes; menos de 1×, empeoró.
- **El ángulo de las flechas muestra el orden, agrandado para que se lea.** Los ángulos reales son casi
  rectos: el coseno más alto que vimos, Ciencias con SciQ, es 0,12.
- **Las respuestas que el modelo escribiría casi no cambian** con 10 pasos. Por eso se muestran las 5
  palabras más probables y cuánto sube la correcta.

## Qué no prueba

- El efecto se mide con **las mismas preguntas** que se usaron para recomendar. En los experimentos se usan
  preguntas distintas para cada cosa.
- Los temas están **elegidos porque se ven bien**. En temas alejados de las 6 bases, la recomendada casi
  siempre le gana a la última, pero pocas veces es la mejor de las 6.

La validación del selector y las decisiones de la demo están en el
[notebook 9](../notebooks/9_selector.ipynb).
