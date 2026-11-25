# Literatura relacionada y caminos nuevos (2026-11-25)

Revisión hecha para destrabar el proyecto después de la réplica con 410M. Cada paper se
buscó y se confirmó que existe (título, autores, venue). Los marcados con (resumen) solo se
leyeron por su abstract o un resumen; el resto también por fragmentos del texto. Nada de
esto es un resultado nuestro: son ideas para probar, cada una se declara en
EXPERIMENTOS.md antes de correrla.

## Qué hacemos, en el idioma de la literatura

Nuestra predicción P[A, B] = ⟨gradiente de entrenamiento de A, gradiente de evaluación de
B⟩ en el modelo original es la **aproximación de primer orden de un paso de descenso**.
Es la misma cuenta que TracIn (Pruthi et al., 2020) hace para un ejemplo y que TAG
(Fifty et al., 2021) llama "afinidad entre tareas", y la que DoGE (Fan et al., 2024) usa
para pesar dominios de preentrenamiento. Comprimir con una proyección aleatoria es lo que
hacen TRAK (Park et al., 2023), LESS (Xia et al., 2024) y LoGra (Choe et al., 2024).

## Lo que la literatura explica de nuestros resultados

1. **Solo funciona con tasa 1e-7.** La cuenta de primer orden vale para un paso chico
   desde el punto donde se calcularon los gradientes. TracIn no usa solo el modelo
   inicial: suma el producto interno sobre varios checkpoints del entrenamiento, porque la
   geometría cambia mientras se entrena. Bae et al. (2022) muestran que las funciones de
   influencia en redes profundas responden a una pregunta "local" (un problema con
   penalización de alejarse del punto inicial), no al reentrenamiento completo; y Basu et
   al. (2021) que en redes profundas son frágiles. Con 1e-5 el modelo se aleja y nuestra
   predicción, calculada una sola vez al principio, deja de describirlo. Encaja con lo que
   vimos.
2. **Entrenamos con Adam y predecimos como si fuera descenso simple.** LESS (Xia et al.,
   2024) señala que las fórmulas clásicas suponen SGD y las adapta a Adam: el paso de Adam
   divide cada coordenada por la raíz de su segundo momento, así que la dirección en la
   que se mueve el modelo no es el gradiente. Un trabajo posterior sobre In-Run Data
   Shapley (Wang et al., 2025, la versión SGD) reporta que esa versión anda mal con Adam
   (arXiv 2602.00329, workshop, (resumen)). **Esto puede explicar por qué el coseno nos da
   mejor que el producto interno** (0,45 contra 0,39 en 160M; 0,51 contra 0,43 en 410M):
   con Adam el tamaño del paso casi no depende del tamaño del gradiente, y el coseno
   también ignora ese tamaño. LESS además usa coseno porque el producto interno favorece
   ejemplos cortos.
3. **El olvido domina con tasa alta.** Kalajdzievski (2024) mide que el olvido crece como
   una ley de potencias con los pasos y los parámetros entrenados, y que sigue a la
   pérdida de ajuste (resumen). Biderman et al. (2024) muestran que LoRA aprende menos pero
   olvida menos que el ajuste completo. Kumar et al. (2022) muestran que ajustar todo el
   modelo deforma lo aprendido en el preentrenamiento aun con tasa muy chica, y que
   entrenar primero solo la última capa lo reduce.
4. **La geometría y los n-gramas dicen cosas parecidas.** La literatura de transferencia
   entre tareas (Vu et al., 2020: 33 tareas; Pruksachatkun et al., 2020: 110 pares)
   encuentra que la similitud entre tareas y dominios predice bastante la transferencia, y
   usa como predictores embeddings de texto y de tarea. O sea, nuestra comparación justa
   no es solo contra n-gramas: también contra embeddings de texto.
5. **El ajuste puede ser casi lineal según el formato.** Malladi et al. (2023) encuentran
   que el ajuste de un modelo de lenguaje se comporta como un modelo lineal (régimen de
   "kernel") cuando la tarea se plantea como predecir una palabra con un prompt, y que
   algunas tareas no lo hacen. Puede explicar por qué unas columnas se predicen bien
   (HellaSwag, LAMBADA) y otras no.

## Caminos que no probamos (ordenados por costo y por cuánto informan)

**A. Predicción adaptada a Adam (barato, sin entrenar con las 6 tareas de nuevo).**
Como LESS: la flecha de entrenamiento de A pasa a ser el gradiente dividido por la raíz
del segundo momento de Adam (estimado en unos pasos de calentamiento con A). Se recalcula
P y se repite el análisis sobre los efectos que ya medimos en 160M y 410M. Pregunta: ¿la
versión Adam predice mejor que el producto interno simple y que el coseno? ¿Arregla la
fila de MedMCQA en 410M? Costo: un kernel de ~1 h.

**B. Primer orden con varios checkpoints, estilo TracIn (medio).** Repetir las corridas a
1e-5 guardando checkpoints y calcular P en cada uno; la predicción es la suma. Pregunta:
¿la H3 a 1e-5 falla porque la geometría cambia durante el entrenamiento? Si la suma por
checkpoints recupera la correlación, el problema era el punto de linealización, no la
idea. Costo: varias horas de Kaggle.

**C. Medir dónde se rompe la linealidad, estilo TAG (barato).** Dar un solo paso real de
Adam con A, a varias tasas (1e-7 a 1e-4), y medir cuánto cambia la pérdida de B. Comparar
con P. Da la curva "tasa contra calidad de la predicción" y dice desde qué tasa deja de
valer el primer orden. Sirve para el informe aunque no dé un resultado positivo.

**D. LoRA en vez de tasa minúscula (medio).** Biderman et al. (2024) y LESS sugieren que
con LoRA se aprende con menos olvido. Repetir la H3 entrenando LoRA (tasa típica 1e-4) y
calcular las flechas en el espacio de LoRA, como LESS. Pregunta: ¿hay un régimen donde el
modelo aprende de verdad y la predicción sigue valiendo?

**E. Predictor de embeddings de texto como segundo control (barato).** Como Vu et al.
(2020): similitud de embeddings entre los datos de A y las preguntas de B. Si la geometría
no le gana tampoco a esto, la conclusión del informe tiene que ser más modesta.

**F. Linealizar desde un punto ya ajustado (medio).** GradEx (Li et al., 2024) estima con
primer orden el resultado de ajustar con subconjuntos de tareas, con ~1% de error, pero
linealiza alrededor de un modelo entrenado primero con todas las tareas, no del original.
LESS también calienta el modelo antes de medir gradientes. Calcular P después de un
calentamiento corto en el formato "Answer:" podría sacar el efecto común del formato.

**No recomendado por ahora:** funciones de influencia con inversa de la curvatura (EK-FAC,
Grosse et al., 2023) o simuladores del entrenamiento (Simfluence, Guu et al., 2023): son
más caros y responden a otra pregunta (ejemplo por ejemplo, no tarea por tarea).

## Referencias

- Bae, J., Ng, N., Lo, A., Ghassemi, M., & Grosse, R. (2022). If influence functions are the answer, then what is the question? NeurIPS. https://arxiv.org/abs/2209.05364
- Bae, J., Lin, W., Lorraine, J., & Grosse, R. (2024). Training data attribution via approximate unrolling. NeurIPS. https://arxiv.org/abs/2405.12186 (resumen)
- Basu, S., Pope, P., & Feizi, S. (2021). Influence functions in deep learning are fragile. ICLR. https://arxiv.org/abs/2006.14651
- Biderman, D., et al. (2024). LoRA learns less and forgets less. TMLR. https://arxiv.org/abs/2405.09673
- Biderman, S., Schoelkopf, H., et al. (2023). Pythia: A suite for analyzing large language models across training and scaling. ICML. https://arxiv.org/abs/2304.01373
- Choe, S. K., et al. (2024). What is your data worth to GPT? LLM-scale data valuation with influence functions. https://arxiv.org/abs/2405.13954 (resumen)
- Engstrom, L., Feldmann, A., & Madry, A. (2024). DsDm: Model-aware dataset selection with datamodels. ICML. https://arxiv.org/abs/2401.12926
- Fan, S., Pagliardini, M., & Jaggi, M. (2024). DoGE: Domain reweighting with generalization estimation. ICML. https://arxiv.org/abs/2310.15393
- Fifty, C., et al. (2021). Efficiently identifying task groupings for multi-task learning. NeurIPS. https://arxiv.org/abs/2109.04617
- Grosse, R., et al. (2023). Studying large language model generalization with influence functions. https://arxiv.org/abs/2308.03296
- Guu, K., et al. (2023). Simfluence: Modeling the influence of individual training examples by simulating training runs. https://arxiv.org/abs/2303.08114
- Jin, X., & Ren, X. (2024). What will my model forget? Forecasting forgotten examples in language model refinement. ICML. https://arxiv.org/abs/2402.01865
- Kalajdzievski, D. (2024). Scaling laws for forgetting when fine-tuning large language models. https://arxiv.org/abs/2401.05605 (resumen)
- Kumar, A., et al. (2022). Fine-tuning can distort pretrained features and underperform out-of-distribution. ICLR. https://arxiv.org/abs/2202.10054
- Li, D., Zhang, Z., Wang, L., & Zhang, H. R. (2024). Scalable fine-tuning from multiple data sources: A first-order approximation approach. Findings of EMNLP. https://arxiv.org/abs/2409.19458
- Malladi, S., Wettig, A., Yu, D., Chen, D., & Arora, S. (2023). A kernel-based view of language model fine-tuning. ICML. https://arxiv.org/abs/2210.05643
- Ortiz-Jimenez, G., Favero, A., & Frossard, P. (2023). Task arithmetic in the tangent space. NeurIPS. https://arxiv.org/abs/2305.12827
- Park, S. M., et al. (2023). TRAK: Attributing model behavior at scale. ICML. https://arxiv.org/abs/2303.14186
- Pruksachatkun, Y., et al. (2020). Intermediate-task transfer learning with pretrained language models: When and why does it work? ACL. https://arxiv.org/abs/2005.00628
- Pruthi, G., Liu, F., Kale, S., & Sundararajan, M. (2020). Estimating training data influence by tracing gradient descent. NeurIPS. https://arxiv.org/abs/2002.08484
- Ren, Y., & Sutherland, D. J. (2025). Learning dynamics of LLM finetuning. ICLR. https://arxiv.org/abs/2407.10490 (resumen)
- Vu, T., et al. (2020). Exploring and predicting transferability across NLP tasks. EMNLP. https://arxiv.org/abs/2005.00770
- Wang, J. T., Mittal, P., Song, D., & Jia, R. (2025). Data Shapley in one training run. ICLR. https://arxiv.org/abs/2406.11011
- Xia, M., Malladi, S., Gururangan, S., Arora, S., & Chen, D. (2024). LESS: Selecting influential data for targeted instruction tuning. ICML. https://arxiv.org/abs/2402.04333

Revisión hecha con ayuda de un asistente de IA (Claude); cada referencia se buscó en la web.
