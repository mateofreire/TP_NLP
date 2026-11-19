# TP de NLP (UdeSA): ¿la geometría de los gradientes predice la transferencia?

Axel Fritz y Mateo Freire. Modelo: Pythia-160M (`EleutherAI/pythia-160m`, revisión
`step143000`).

- **Qué se hizo y en qué orden:** [EXPERIMENTOS.md](EXPERIMENTOS.md). Antes de correr
  cada experimento se escribe ahí qué resultado cuenta como éxito.
- **Diseño:** [SPEC.md](SPEC.md).

## Instalar

Hace falta [uv](https://docs.astral.sh/uv/). Las versiones quedan fijadas en `uv.lock`.
torch y transformers son las mismas que en Kaggle.

```bash
uv sync --python 3.12
```

## Un comando por experimento

Cada experimento es un archivo en `configs/`. El archivo dice cada etapa: qué comando
corre, qué archivos produce, si necesita GPU y cuánto tarda.

```bash
uv run python -m tp_research lista
uv run python -m tp_research run configs/gate.yaml               # reproduce las tablas desde lo ya calculado
uv run python -m tp_research run configs/gate.yaml --no-cache    # recalcula todo
uv run python -m tp_research run configs/gate.yaml --etapas tabla
```

**Sin `--no-cache`**, una etapa cuyos archivos ya existen no se vuelve a correr. Los
resultados están en el repo (`results/`, `task_sets*/`), así que en una laptop el comando
reproduce las tablas en segundos.

**Con `--no-cache`**, cada etapa se recalcula desde cero. Lo calculado antes se aparta
(sufijo `.cache`) y al final se compara contra lo nuevo, con la tolerancia que declara
el config:
- Tablas y conjuntos de datos: igualdad exacta.
- Pérdidas por ejemplo en GPU: 0,05 nats. fp16 en GPU no es determinista.

Las etapas marcadas `gpu: true` no corren sin GPU. Para esas, ver
[Correr en Kaggle](#correr-en-kaggle).

| Config | Qué es | GPU (T4) | Sin GPU |
|---|---|---|---|
| `h3_vs_original.yaml` | Los 3 experimentos de H3 contra el modelo original (desde las pérdidas guardadas) | — | segundos |
| `barrido.yaml` | Barrido de la configuración de entrenamiento, 16 corridas de 5M tokens | ~95 min en 2 × T4 | tabla: segundos |
| `gate.yaml` | Condición del issue #4: entrenar con SciQ y comparar aciertos contra el original | ~16 + 17 min en 2 × T4 | datos: ~2 min; tabla: segundos |
| `comparar_opciones.yaml` | ¿Mostrar las opciones empeora al modelo? (exploratorio) | ~4 min | — |
| `datos_h3_50m.yaml` | Texto de los 4 subdominios para entrenar (`data/h3_50m`) | — | ~3–4 h; necesita internet y un kernel de Kaggle para arXiv |

**Dependencias entre experimentos:**
- `barrido` usa `data/h3_50m`.
- `comparar_opciones` usa los pesos que guarda la etapa `sciq` de `gate`.

## Correr en Kaggle

1. Subir el repo como dataset privado (`kaggle datasets create -p <carpeta> --dir-mode zip`).
2. Si el experimento entrena con los subdominios, agregar también el dataset con
   `data/h3_50m`.
3. Usar `scripts/kaggle_run/run.py` como kernel, con GPU T4 × 2 e internet.
   - Arriba del archivo se elige el config (`CONFIG`) y si se recalcula todo (`NO_CACHE`).
   - También se eligen las etapas de cada GPU (`GPU0`, `GPU1`).
4. El kernel deja `results/` en su salida. Al bajarla, la comparación con lo cacheado
   está en el log.

Los kernels que se usaron para cada experimento están en `scripts/kaggle_*`.

## Qué no es reproducible tal cual

- **Los tres experimentos de H3 (2M, 20M, 50M) quedan como exploratorios.** Sus tablas
  se recalculan desde las pérdidas por ejemplo que están en `results/h3*/runs`, pero no
  se vuelven a entrenar.
- **Los textos de entrenamiento (`data/`) no están en el repo.** Se recrean con los
  scripts de `scripts/fetch_*` y `scripts/prepare_*`.
  - PubMed y el snapshot de arXiv cambian con el tiempo, así que una descarga nueva no
    da exactamente los mismos documentos.
  - Falta subirlos a un cache en Hugging Face, como pide el issue #4. Requiere una
    cuenta del grupo.

## Estructura

- `src/`: código común. Gradientes y sketches, tareas, entrenamiento y aciertos.
- `scripts/`: un script por paso. `scripts/kaggle_*` son los kernels de Kaggle.
- `configs/`: un archivo por experimento.
- `task_sets/`, `task_sets_v3/`: los ejemplos de cada tarea. v3 agrega lo necesario para
  contar aciertos y balancea los ejemplos de PubMedQA.
- `results/`: resultados de cada experimento.
- `notebooks/`: figuras de H1, H2 y H3.
