# 0-AiDea · Inferencia textual multilingüe

El proyecto recibe dos frases. A partir de la primera, tiene que decidir si la segunda se deduce de ella, la contradice o queda como una posibilidad. Por ejemplo, si la primera frase dice «El tren llegó a las ocho», «El tren llegó» se deduce de ella. Saber si llegó lleno requeriría más información. [Competición de Kaggle](https://www.kaggle.com/competitions/contradictory-my-dear-watson)

Traducimos las frases al inglés y usamos MPNet para convertir cada una en una lista de números. Dos modelos aprenden a clasificar el par a partir de esos números. Uno es una red neuronal (MLP) y el otro combina árboles de decisión (XGBoost). Para elegir la respuesta, promediamos la probabilidad que cada modelo asigna a cada una de las tres clases y elegimos la clase con la media más alta.

**¿Por qué combinar los modelos?** En la validación local, MLP acertó el 64,60 % de los pares y XGBoost el 63,77 %. Juntos acertaron el **65,42 %** y superaron a cada modelo por separado en las cinco rondas. El voto es la solución final del proyecto y permite defender el ajuste de los clasificadores que entrenamos. Algunas premisas de validación tenían una versión en otro idioma en el ajuste del mismo fold, con otra hipótesis. [Resultados históricos](docs/reports/INVESTIGACION_MPNET_TRADUCIDO.md#aportación-del-voto) · [Comprobación entre idiomas](docs/reports/auditoria_solapamiento_multinli.md)

## Índice

[Mapa del repositorio](#mapa-del-repositorio) · [Primer uso](#primer-uso) · [Cuadernos y resultados](#cuadernos-y-resultados) · [Bloque 1](#bloque-1)

## Mapa del repositorio

| Ruta | Qué encontrarás |
| --- | --- |
| [`project.ipynb`](project.ipynb) | Entrenamiento y validación del Bloque 1. Usa [`builder.py`](builder.py), [`trainer.py`](trainer.py) y [`evaluator.py`](evaluator.py). |
| [`src/`](src) | [Paquete Python](src/nli_project) para cargar datos, preprocesar, representar los pares, entrenar, evaluar y generar entregas. Incluye las [pruebas](src/tests). |
| [`experiments/`](experiments) | [Cuadernos](experiments/notebooks), [ejecutores](experiments/scripts) y [configuraciones](experiments/configs). Contiene los [resultados archivados](experiments/results) y los [CSV de entrega](experiments/submissions). |
| [`docs/`](docs) | [Guía del proyecto](docs/PROJECT_GUIDE.md), [instalación y reproducción](docs/reproducibility.md) e [informes experimentales](docs/reports). |

## Primer uso

Para ejecutar [`project.ipynb`](project.ipynb), instala el proyecto desde la raíz con `python -m pip install -e . ipykernel`. Selecciona ese entorno como kernel y ejecuta el cuaderno desde la raíz. El CSV traducido viene en `data/` y MPNet se descarga en el primer uso.

**Google Colab es el entorno verificado para evaluar el modelo.** El enunciado pide generar la submission competitiva mediante un notebook en Kaggle. Abre el [cuaderno MPNet](experiments/notebooks/mpnet_traducido.ipynb), prepara el repositorio y los tres CSV oficiales de Kaggle y ejecuta las celdas en orden. El cuaderno definitivo prepara embeddings de MPNet, reutiliza la caché compatible si está disponible, entrena MLP y XGBoost, evalúa el voto y genera un CSV para Kaggle. El flujo completo de evaluación se verificó en Colab con CPU. Las métricas históricas se conservan en el [informe de MPNet](docs/reports/INVESTIGACION_MPNET_TRADUCIDO.md#aportación-del-voto). [Preparación en Colab](docs/reproducibility.md#google-colab) · [Resultados de Colab](docs/reproducibility.md#ejecución-completa-en-google-colab)

El [cuaderno de trabajo](experiments/notebooks/workflow_javi_aitor.ipynb) explica el preprocesamiento, la vectorización y el entrenador genérico. También comparamos la ejecución en WSL2 y Windows. [Resultados de reproducibilidad](docs/PROJECT_GUIDE.md#reproducibilidad-de-mpnet)

## Bloque 1

Esta entrega documenta el aprendizaje supervisado. El Bloque 2 estudiará BERTopic después de las clases correspondientes. La [guía del proyecto](docs/PROJECT_GUIDE.md#checklist-del-bloque-1) resume lo que falta para la entrega en Kaggle.

## Cuadernos y resultados

| Para consultar | Cuaderno | Informe o resultados |
| --- | --- | --- |
| Solución MPNet · CSV de referencia | [Cuaderno MPNet](experiments/notebooks/mpnet_traducido.ipynb) | [Informe y métricas por modelo](docs/reports/INVESTIGACION_MPNET_TRADUCIDO.md) · [Predicciones OOF](artifacts/mpnet_translation_run42_completa/predictions.csv) · [CSV guardado](experiments/submissions/mpnet_vote_sentence-transformers__nli-mpnet-base-v2_completa.csv) |
| Reproducibilidad de MPNet | — | [Resultados en Windows y WSL2](docs/PROJECT_GUIDE.md#reproducibilidad-de-mpnet) |
| Jerarquías y cross-encoder zero-shot · alternativas experimentales | — | [Informe de la investigación](docs/reports/cross_encoder_nli_zero_shot.md) |
| Procedencia de los pares | [Auditoría de MultiNLI](experiments/notebooks/auditoria_solapamiento_multinli.ipynb) | [Cobertura, resultados por fold y límites](docs/reports/auditoria_solapamiento_multinli.md) |
| Preprocesamiento y traducción | [Cuaderno de trabajo](experiments/notebooks/workflow_javi_aitor.ipynb) · [Comparación histórica](experiments/notebooks/archive/comparacion_javi_aitor.ipynb) | [CatBoost, Naive Bayes y traducción](docs/reports/team_experiments.md) · [Variantes de preprocesado](docs/reports/parameter_variants.md) |
| Random Forest | [Cuaderno de entrenamiento](experiments/notebooks/random_forest_training.ipynb) | [Estudio de Random Forest](docs/reports/random_forest_research.md) · [Resultados archivados](experiments/results/random_forest) |
| MiniLM · referencia histórica | [Cuaderno MiniLM](experiments/notebooks/kaggle_minilm.ipynb) | [Validación agrupada](experiments/results/validation/minilm_grouped) · [Entrega archivada](experiments/submissions/minilm_tokenizer_corrected) |
