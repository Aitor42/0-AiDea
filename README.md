# 0-AiDea · Inferencia textual multilingüe y análisis de tópicos

Proyecto del curso Machine Learning 2026/2027 para la competición [Contradictory, My Dear Watson](https://www.kaggle.com/competitions/contradictory-my-dear-watson). Dado un par de textos —premisa e hipótesis—, el sistema predice si la hipótesis se deduce de la premisa (*entailment*), la contradice (*contradiction*) o no puede determinarse (*neutral*).

La práctica tiene dos bloques que se evalúan por separado, pero se entregan juntos:

1. **Bloque 1 · clasificación supervisada:** análisis exploratorio, técnicas NLP como características predictivas, comparación y validación de clasificadores, análisis de errores y submission de Kaggle.
2. **Bloque 2 · modelado de tópicos:** comparación de dos configuraciones de BERTopic, interpretación de los tópicos y una comparación controlada del clasificador del Bloque 1 con y sin features derivadas de tópicos.

El documento de referencia es [`Integrated_Midterm_NLI_2026_2027.pdf`](Integrated_Midterm_NLI_2026_2027.pdf). Los notebooks son el informe principal del trabajo: contienen el procedimiento, las decisiones, las métricas y las visualizaciones.

## Índice

- [0-AiDea · Inferencia textual multilingüe y análisis de tópicos](#0-aidea--inferencia-textual-multilingüe-y-análisis-de-tópicos)
  - [Índice](#índice)
  - [Equipo](#equipo)
  - [Recorrido de la práctica](#recorrido-de-la-práctica)
  - [Estructura del repositorio](#estructura-del-repositorio)
    - [Experimentos complementarios](#experimentos-complementarios)
  - [Datos y metodología](#datos-y-metodología)
    - [Datos](#datos)
    - [Bloque 1: representación, modelos y validación](#bloque-1-representación-modelos-y-validación)
    - [Bloque 2: BERTopic e integración predictiva](#bloque-2-bertopic-e-integración-predictiva)
  - [Resultados principales](#resultados-principales)
  - [Reproducir el trabajo y generar submissions](#reproducir-el-trabajo-y-generar-submissions)
    - [Notebooks de análisis](#notebooks-de-análisis)
    - [Configuración de referencia](#configuración-de-referencia)

## Equipo


Somos el equipo **0-AiDea**: Somos 0-AiDea.

- Alba Llorente 
- Akil Espadas
- Javier López
- Aitor Rufián
- Jose Félix Barba
- Darío López
  

[Repositorio en GitHub](https://github.com/Aitor42/0-AiDea).
## Recorrido de la práctica

| Bloque / propósito | Notebook | Contenido |
| --- | --- | --- |
| **Bloque 1 · análisis exploratorio** | [`eda.ipynb`](eda.ipynb) | Explora las clases, textos, idiomas y estructura del conjunto de datos para contextualizar las decisiones de modelado. |
| **Bloque 1 · clasificación supervisada** | [`project.ipynb`](project.ipynb) | Desarrolla y compara representaciones NLP y clasificadores, documenta el protocolo de validación, las métricas y el análisis de errores. |
| **Bloque 1 · submission de Kaggle** | [`project_kaggle.ipynb`](project_kaggle.ipynb) | Notebook autocontenido para entrenar con los datos oficiales y generar un `submission.csv` con el esquema y el orden requeridos. |
| **Bloque 2 · modelado de tópicos** | [`topics/topic_modeling.ipynb`](topics/topic_modeling.ipynb) | Ajusta y compara BERTopic con HDBSCAN y K-means, presenta tamaños, palabras y documentos representativos, visualizaciones y análisis por clase e idioma. |
| **Bloque 2 · integración en el clasificador** | [`topics/topic_classifier.ipynb`](topics/topic_classifier.ipynb) | Compara el clasificador del Bloque 1 con y sin features de tópicos sobre la misma partición y los mismos ejemplos. Incluye matrices de confusión, accuracy, macro-F1, curvas ROC/AUROC y errores por tópico. |
| **Bloque 2 · submission candidata de Kaggle** | [`topics/topic_kaggle.ipynb`](topics/topic_kaggle.ipynb) | Notebook para generar y evaluar una submission candidata que incorpora features de tópicos. |

## Estructura del repositorio

| Ruta | Función |
| --- | --- |
| [`src/nli_project/`](src/nli_project) | Paquete compartido de carga de datos, preprocesamiento, extracción de features, entrenamiento, evaluación y generación de submissions. |
| [`builder.py`](builder.py), [`trainer.py`](trainer.py), [`evaluator.py`](evaluator.py) | Clases y componentes usados directamente por los notebooks. Permanecen en la raíz porque moverlos a `src` causó problemas de resolución de imports al ejecutar en los distintos entornos de notebooks. |
| [`src/tests/`](src/tests) | Pruebas automatizadas del código compartido, incluidos clasificadores, particiones y features de tópicos. |
| [`data/`](data) | Datos de la competición y CSV traducidos o enriquecidos utilizados por los notebooks principales. |
| [`artifacts/`](artifacts) | Traducciones, manifiestos y resultados asociados a ejecuciones reproducibles. |
| [`experiments/`](experiments) | Experimentos complementarios e históricos: notebooks, scripts, configuraciones, resultados y submissions anteriores. No es el recorrido principal de entrega de los dos bloques. |
| [`docs/`](docs) | Documentación de apoyo, informes experimentales y detalles adicionales de reproducibilidad. |

### Experimentos complementarios

El directorio [`experiments/notebooks/`](experiments/notebooks) conserva estudios de preprocesamiento, modelos clásicos, MiniLM, MPNet y auditoría de datos. Los ejecutores están en [`experiments/scripts/`](experiments/scripts), las configuraciones en [`experiments/configs/`](experiments/configs), los resultados en [`experiments/results/`](experiments/results) y las entregas archivadas en [`experiments/submissions/`](experiments/submissions).

Estos materiales amplían o registran etapas anteriores del proyecto. Para seguir la práctica actual, se recomienda empezar por `eda.ipynb` y `project.ipynb`, y continuar con los tres notebooks de análisis de `topics/`.

## Datos y metodología

### Datos

El conjunto oficial contiene **12.120 pares etiquetados** en train y **5.195 pares sin etiqueta** en test, distribuidos en 15 idiomas. Las clases de train son entailment (4.176), neutral (3.880) y contradiction (4.064). La plantilla oficial determina el orden de las filas de la submission.

Los CSV principales están en [`data/`](data). Para los experimentos con MPNet se usan las versiones traducidas al inglés `train_gemma3_4b_completa.csv` y `test_gemma3_4b_completa.csv`. Los CSV enriquecidos del Bloque 2 añaden las features de tópicos sin modificar los CSV traducidos de origen.

### Bloque 1: representación, modelos y validación

El proyecto utiliza distintas técnicas NLP en los experimentos, incluyendo n-gramas/TF-IDF, características POS y señales de relación entre premisa e hipótesis. Estas características se convierten en entradas predictivas y se comparan con clasificadores clásicos.

La solución densa de referencia traduce los textos al inglés y usa `sentence-transformers/nli-mpnet-base-v2` como encoder congelado. Para cada par concatena los embeddings de la premisa y la hipótesis, su diferencia absoluta y su producto elemento a elemento: 4 × 768 = **3.072 características**. MLP y XGBoost se entrenan sobre esa representación, el voto suave promedia sus probabilidades por clase con el mismo peso.

En las validaciones agrupadas, las distintas filas asociadas a una misma premisa original se mantienen juntas cuando se construyen los folds. Se reportan accuracy, macro-F1, métricas por clase, matrices de confusión y, cuando corresponde, rendimiento por idioma y tiempos. Accuracy coincide con la métrica de la competición, macro-F1 promedia el F1 de las clases dándoles el mismo peso.

### Bloque 2: BERTopic e integración predictiva

El modelado utiliza las premisas como documentos, sin duplicarlas y sin emplear las etiquetas para formar los tópicos. Se comparan dos pipelines que mantienen el mismo encoder y la misma reducción UMAP y difieren en el algoritmo de clustering: HDBSCAN y K-means. Se interpretan las palabras y documentos representativos, los tamaños y outliers, y las relaciones de los tópicos con las clases, los idiomas y los errores de clasificación.

Para estudiar el valor predictivo de las features de tópicos, `topic_classifier.ipynb` compara el clasificador del Bloque 1 con y sin estas features en los mismos ejemplos de holdout. Los identificadores de tópico se tratan como categorías, no como magnitudes numéricas. El análisis incluye accuracy, macro-F1, matriz de confusión y métricas ROC/AUROC, además de examinar errores por tópico. El resultado puede ser neutro o negativo: lo importante es que la comparación sea controlada y la conclusión esté respaldada por los datos.

## Resultados principales

Las cifras siguientes resumen ejecuciones registradas en el repositorio. Los protocolos no son todos iguales, por lo que no deben compararse entre filas como si fueran un único experimento.

| Experimento | Protocolo | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| MPNet, voto MLP + XGBoost (referencia histórica) | OOF agrupado, 5 folds, semilla 42 | 65,42 % | 65,17 % |
| MPNet, ejecución reproducida en Colab | OOF agrupado, 5 folds, semilla 42 | 65,21 % | 64,87 % |
| MiniLM, voto MLP + XGBoost | Validación agrupada, 5 folds, 3 semillas | 62,14 % | 61,84 % |
| CatBoost clásico | Comparación agrupada, 5 folds, semilla 42 | 52,64 % | 52,50 % |
| Random Forest clásico | Validación, 5 folds, semilla 42 | 51,33 % | 51,23 % |

La ejecución de referencia de MPNet muestra el rendimiento fuera de muestra del voto en el protocolo archivado. Las diferencias entre sistemas operativos y regeneraciones se documentan, en particular, XGBoost puede producir predicciones distintas entre entornos, aunque la configuración y las matrices de entrada coincidan. Para los detalles, consultar [reproducibility.md](docs/reproducibility.md) y el [informe de MPNet](docs/reports/INVESTIGACION_MPNET_TRADUCIDO.md).

La comparación con y sin features de tópicos está documentada por separado en [`topics/topic_classifier.ipynb`](topics/topic_classifier.ipynb). Esta evaluación responde a la pregunta del Bloque 2 y no debe confundirse con la validación OOF de los clasificadores base ni con la puntuación de Kaggle.

## Reproducir el trabajo y generar submissions

### Notebooks de análisis

Para ejecutar los notebooks en local desde la raíz del repositorio:

```bash
python -m pip install -e . ipykernel
```

Selecciona el entorno instalado como kernel de Jupyter y ejecuta los notebooks desde la raíz. MPNet se descarga en el primer uso. Los procedimientos verificados en Colab, los requisitos del entorno, la preparación de datos y los tiempos registrados están en [`docs/reproducibility.md`](docs/reproducibility.md).


### Configuración de referencia

| Componente | Configuración |
| --- | --- |
| Encoder | `sentence-transformers/nli-mpnet-base-v2`, congelado, embeddings normalizados y deduplicados por frase. |
| Representación del par | Premisa, hipótesis, diferencia absoluta y producto elemento a elemento (3.072 características). |
| MLP | 256 unidades, `alpha=0,0003`, parada temprana y lotes de 256. |
| XGBoost | 500 estimadores, profundidad 3, tasa 0,05, `hist` en CPU. |
| Voto | Media con el mismo peso de las probabilidades de MLP y XGBoost, semilla 42. |


