# Póster del TP: contexto para la sesión de diseño

Los números marcados PENDIENTE (LoRA) pueden llegar después; el póster se arma sin
ellos y se agregan si aportan. El informe se está actualizando en paralelo en otra sesión: no
editar `informe/`, `EXPERIMENTOS.md`, `scripts/` ni `figuras/`. Todo lo del póster va en
`docs/poster/` (figuras propias incluidas, generadas desde `results/` con un script propio en
esa carpeta).

## Qué hay que entregar

- Póster grande para imprimir: **A0 vertical (841 × 1189 mm)**, decidido por Axel.
- Salida: **PDF vectorial**. Texto como texto (fuentes embebidas), figuras como vectores. Nada
  rasterizado salvo logos que solo existan en PNG. Comprobar con `pdffonts` y `pdfimages -list`
  que no queden imágenes de mapa de bits inesperadas.
- Idioma: español rioplatense. Reglas de prosa de Axel (skill voz-axel): sin guiones como
  puntuación, sin "no es X, es Y", sin tics de AI, números con coma decimal.

## Material

- Informe: `informe/informe.tex` y `informe/secciones/*.tex` (fuente de verdad del contenido).
- Resultados y criterios: `EXPERIMENTOS.md`.
- Figuras vectoriales: `figuras/vector/*.pdf` y `*.svg` (salen de `scripts/figuras.py`, con
  texto editable). Para el póster conviene regenerarlas con tipografía más grande o rehacerlas
  con la paleta del póster: el script es la referencia de datos.
  - `5_resumen`: Spearman medio de cada predicción en cada régimen. Es la figura central.
  - `3_matriz_efectos`: tabla de efectos 6 × 10 (160M, 1e-7).
  - `4_por_tarea`: cruda contra Adam por tarea evaluada.
  - `2_aprender_olvidar` y `1_curvas`: aprender contra olvidar según la tasa.
  - `6_trayectoria`: recalcular las flechas con pasos grandes (límite, inestable).
- Historia completa, en orden de lectura: `notebooks/1_…` a `8_…` (`docs/bitacora.html` se borró en la limpieza del 2026-12-02).

## Historia en una línea

Predecir qué tarea de entrenamiento ayuda a cuál otra comparando gradientes funciona si se
modela cómo se mueve el modelo con Adam: la predicción sube de 0,39 a 0,63 (160M) y de 0,43 a
0,65 (410M), le gana al control de palabras compartidas y se mantiene con otros lotes. Funciona
con pasos chicos y se degrada a medida que el modelo se aleja: 0,63 (tasa 1e-7), 0,34 (1e-6,
donde SciQ ya sube de 80,8% a 87,2%), 0,13 (1e-5).

## Bloques de contenido (orden de lectura)

1. **Pregunta.** Si entreno con la tarea A, ¿cuánto mejora la tarea B? ¿Se puede saber antes
   de entrenar?
2. **Cómo predecimos.** Flecha de A (cómo se mueve el modelo) contra flecha de B (qué le sirve
   a B). Ejemplo de 3 perillas: con el gradiente crudo gana A1 (10 contra 6), con el
   movimiento real de Adam gana A2 (6 contra 1). Es el mejor candidato a diagrama propio.
3. **Cómo medimos.** 6 tareas de entrenamiento × 10 de evaluación, 2 semillas, Pythia 160M y
   410M; Spearman por columna con nula por permutación; control: n-gramas compartidos.
4. **Resultado central.** Adam 0,63–0,69 contra cruda 0,39–0,43 y n-gramas 0,31–0,39.
5. **Dónde se rompe.** Escalera de tasas 1e-7 → 1e-6 → 1e-5. Recalcular con pasos grandes da
   entre 0,28 y 0,43 según la corrida (inestable).
6. **Chequeos.** ε de Adam, LoRA (PENDIENTE, exploratorio), réplica con otros lotes.
7. **Límites.** 6 tareas de entrenamiento por columna, dos modelos chicos, pérdida en vez de
   aciertos como medida principal.

## Dirección visual (evitar el look genérico)

Lo que hay que evitar, porque es lo que sale por defecto: fondo crema con serif decorativa,
tarjetas con esquinas redondeadas y sombra, degradados, íconos o emojis de relleno, tres
columnas iguales con el mismo peso, títulos de sección tipo "Introducción / Métodos /
Resultados" sin jerarquía.

Propuesta (a decidir en la sesión de diseño):
- **Formato #betterposter (Mike Morrison):** el hallazgo central en lenguaje simple ocupa el
  centro en tipografía enorme, con la figura de resultado al lado; detalles en columnas
  laterales chicas. Encaja con un trabajo que tiene un solo mensaje fuerte.
- **Grilla suiza:** una grilla modular estricta, una sans de buena calidad (por ejemplo Inter,
  IBM Plex Sans o Source Sans 3, libres), un solo color de acento para "Adam" en todas las
  figuras y el texto, gris para "cruda", y un tercer tono para "n-gramas". Los colores deben
  coincidir entre figuras y texto.
- **Diagrama propio** del ejemplo de las 3 perillas, dibujado en vectores, como pieza visual
  principal del bloque 2.
- Números grandes como elemento gráfico (0,39 → 0,63).

## Herramientas

- Instalado: XeLaTeX y LuaLaTeX (`/Library/TeX/texbin`). No hay Typst.
- Plugins sugeridos (Axel decide si los instala): **betterposter** (LaTeX, A0/A1/A2, imprime
  y verifica) y **Make Poster** (PDF a cualquier tamaño).
- Alternativa con más control de diseño: HTML + CSS con `@page { size: 841mm 1189mm }`,
  figuras en SVG embebido, impreso a PDF con Chrome headless. Permite iterar mirando capturas.
- Antes de cualquier figura nueva: skill **dataviz** (paleta validada, sin doble eje).
- Para revisar el resultado: skill **design:design-critique**.

## Cómo verificar

- Imprimir a escala una franja al 100% (o ver el PDF al 100%): el cuerpo de texto tiene que
  leerse a 1,5 m (mínimo unos 24 pt en A0) y los títulos a 3 m.
- `pdffonts poster.pdf`: todas las fuentes embebidas.
- Ningún número del póster distinto de `EXPERIMENTOS.md` o del informe.
