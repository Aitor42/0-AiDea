# Guía del proyecto

[Mapa del repositorio](../README.md) · [Colab y reproducción](reproducibility.md)

## Índice

- [Equipo](#equipo)
- [Problema y datos](#problema-y-datos)
- [Cómo se relacionan los componentes](#cómo-se-relacionan-los-componentes)
- [Entrenamiento, validación y métricas](#entrenamiento-validación-y-métricas)
- [Experimentos y resultados](#experimentos-y-resultados)
- [Reproducibilidad de MPNet](#reproducibilidad-de-mpnet)
- [Checklist del Bloque 1](#checklist-del-bloque-1)
- [Configuración seleccionada para Kaggle](#configuración-seleccionada-para-kaggle)

## Equipo

Somos 0-AiDea.

- Alba
- Akil
- Javi
- Aitor
- Félix
- Darío

[Repositorio](https://github.com/Aitor42/0-AiDea) · [Cuadernos](../experiments/notebooks)

## Problema y datos

Dada una **premisa** y una **hipótesis**, clasificamos su relación como implicación (0, *entailment*), neutralidad (1) o contradicción (2).

Las clases no tienen un orden numérico. Con la premisa «Marta ha comprado dos entradas para el concierto», la hipótesis «Marta ha comprado entradas» es una implicación. «Marta irá con su hermana» es neutral, porque desconocemos con quién irá. «Marta no ha comprado ninguna entrada para el concierto» es una contradicción.

| Conjunto | Pares | Contenido |
| --- | ---: | --- |
| Train oficial | 12.120 | Pares etiquetados en 15 idiomas. |
| Test oficial | 5.195 | Pares para inferencia. La plantilla fija el orden de entrega. |

Los dos CSV contienen `id`, `premise`, `hypothesis`, `lang_abv` y `language`. El train añade `label`. [Datos oficiales de la competición](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)

El train tiene 4.176 ejemplos de implicación, 3.880 neutrales y 4.064 contradicciones. No encontramos valores ausentes ni filas o pares exactos duplicados. Contamos 3.911 repeticiones de premisas después de su primera aparición. La mediana fue de 16 palabras por premisa y 9 por hipótesis, contando por espacios. La longitud por espacios no se interpreta igual en las 15 lenguas. El [análisis exploratorio](../experiments/notebooks/archive/eda.ipynb) y el [resumen del split](../experiments/results/validation/historical_split/split_summary.json) documentan estas comprobaciones. El cargador valida las columnas y las etiquetas. El split histórico estratificado de desarrollo (9.696) y holdout (2.424), con semilla 42, sigue disponible con sus IDs y orden. Comparte 1.092 premisas distintas entre ambos grupos. Lo llamamos holdout histórico y lo mantenemos para repetir las comparaciones originales. [Carga y particiones](../src/nli_project/data/dataset.py) · [Resumen del split histórico](../experiments/results/validation/historical_split/split_summary.json)

## Cómo se relacionan los componentes

1. **Carga y preprocesado.** El cargador lee los CSV y puede anexar la traducción por ID. El preprocesador genera columnas nuevas y conserva los textos originales para revisar ejemplos y agrupar premisas.
2. **Representación.** El vectorizador y los bloques de POS y relación convierten las columnas procesadas en una matriz de características. `NLIDatasetBuilder` reúne preprocesado y vectorización para obtener los datos transformados directamente. [Constructor](../src/nli_project/data/builder.py)
3. **Ajuste y evaluación.** Los bancos clásicos usan `GenericNLITrainer` para ajustar un clon del estimador en cada fold. El pipeline aprende el vocabulario y el clasificador con las filas de ajuste. En MPNet el encoder permanece congelado y el entrenamiento por fold se aplica a MLP y XGBoost. [Entrenador genérico](../src/nli_project/training/trainer.py) · [Validación cruzada](../src/nli_project/training/training.py) · [Pipeline MPNet](../src/nli_project/pipeline.py)

En la solución final codificamos las traducciones al inglés con MPNet NLI congelado. MLP y XGBoost reciben la misma representación de 3.072 rasgos. El voto promedia sus probabilidades por clase con el mismo peso y el exportador comprueba los IDs contra la plantilla oficial. MiniLM sobre texto original se conserva como referencia histórica. [Cuaderno MPNet](../experiments/notebooks/mpnet_traducido.ipynb) · [Cuaderno MiniLM](../experiments/notebooks/kaggle_minilm.ipynb)

### Preprocesamiento y traducción

El preprocesador configura minúsculas, acentos y filtrado por idioma. Puedes elegir tokenización por espacios, NLTK o spaCy, aplicar stemming o lematización (WordNet o spaCy), filtrar stopwords con listas de scikit-learn, NLTK o propias, conservar negaciones y guardar las etiquetas POS junto a los tokens.

- **Receta histórica.** Conversión a minúsculas y conservación de acentos, con tokenización, lematización y POS de spaCy, y todas las stopwords. Aplicar el modelo inglés a otros idiomas limita la interpretación de esos rasgos.
- **Receta multilingüe neutral.** Conserva las filas de todos los idiomas y tokeniza por espacios sin reducción, filtrado de stopwords ni POS. [Recetas y catálogo de variantes](reports/parameter_variants.md)

El traductor envía lotes del mismo idioma a Ollama y recibe JSON asociado a los IDs. Añade `premise_translated` y `hypothesis_translated` y conserva el orden, los originales, idiomas y etiquetas. Copia los pares de origen inglés. Los experimentos emparejados cambian las columnas que recibe el preprocesador y siguen agrupando por la premisa original. Cambios de negación, cuantificador o entidad pueden alterar la clase del par. [Traductor](../src/nli_project/translation/ollama.py) · [Procedencia y regeneración](reproducibility.md#traducción) · [Comparaciones con traducción](reports/team_experiments.md#comparación-agrupada-con-y-sin-traducción)

### Representaciones y clasificadores

La representación clásica usa conteos, presencia, TF-IDF de palabras o caracteres y variantes de n-gramas. `pair_separate` mantiene bloques separados de premisa e hipótesis. `pair_diff` añade diferencias absolutas y solapamiento. Las características auxiliares resumen proporciones POS y señales de relación, entre ellas negaciones inglesas. Chi-cuadrado selecciona señales no negativas cuando la receta lo activa. El vectorizador también implementa SVD y embeddings. [Vectorizador](../src/nli_project/features/vectorizer.py) · [POS](../src/nli_project/features/pos_features.py) · [Relación](../src/nli_project/features/relation_features.py)

MiniLM representa cada frase con 384 componentes, pooling por media y normalización L2. La representación densa del voto concatena la premisa, la hipótesis, la diferencia absoluta y el producto por componentes. Resultan 1.536 rasgos por par. El estudio de Random Forest compara también embeddings multilingües E5, otras combinaciones de los vectores y el baseline léxico. Estas pruebas con embeddings no sustituyen el experimento clásico de n-gramas y POS. [Características MiniLM](../src/nli_project/features/minilm.py) · [Estudio de Random Forest](reports/random_forest_research.md)

La fábrica entrega estimadores sin ajustar. El banco clásico compara Multinomial, Complement y Bernoulli Naive Bayes, kNN, árbol de decisión, Random Forest, CatBoost, LightGBM, XGBoost y MLP. La comparación léxica controla la representación y el protocolo para estudiar el efecto del clasificador. Las pruebas densas evalúan también el voto como configuración propia. [Fábrica](../src/nli_project/models/classifiers.py) · [Configuraciones del catálogo clásico](../experiments/configs/experiment_defaults.py)

## Entrenamiento, validación y métricas

Para evaluar MPNet, dividimos los 9.696 ejemplos de desarrollo en cinco grupos que mantienen juntas las versiones de una misma premisa original. En cada ronda se entrena con cuatro grupos y se predice el quinto. Así obtenemos una predicción fuera de muestra para cada fila. La referencia histórica alcanzó 65,42 % de accuracy. La ejecución de Colab regeneró los embeddings y alcanzó 65,21 %.

| Protocolo | Uso |
| --- | --- |
| CV por fila | Comparaciones clásicas históricas. Distintas hipótesis de la misma premisa pueden quedar en ajuste y validación. |
| CV agrupada por premisa original | `StratifiedGroupKFold` mantiene juntas las filas de cada premisa e intenta conservar las proporciones de clase. MiniLM usó 5 folds por semilla (42, 7 y 2024), con cero premisas compartidas en las 15 particiones. Las comparaciones léxicas de traducción usaron 3 folds con semilla 42. |
| Holdout histórico | Evaluación sobre la partición reservada del split histórico, con el solapamiento descrito en [Problema y datos](#problema-y-datos). |

La normalización fila a fila se puede guardar antes de dividir. El pipeline se clona por fold y aprende vocabulario, IDF, selección y parámetros del modelo solo con el bloque de ajuste. Los experimentos de traducción comprueban los IDs y mantienen los grupos y etiquetas. En MiniLM se reutiliza el encoder congelado y se ajustan los clasificadores por fold. Los archivos OOF (*out of fold*) guardan las probabilidades en las filas reservadas de cada fold. [Protocolo MiniLM](../experiments/results/validation/minilm_grouped/protocol.json) · [Auditoría de splits](../experiments/results/validation/minilm_grouped/split_audit.csv)

- **Accuracy**. Proporción de aciertos.
- **Macro-F1**. Promedio del F1 de las clases con el mismo peso. El F1 combina precisión y exhaustividad.
- **Matriz de confusión**. Cruza clases reales y predichas.
- **Métricas por idioma**. Se calculan por lengua de origen y se interpretan junto al número de ejemplos. Se registran también tiempos y, según el protocolo, dispersión entre folds o semillas. [Implementación de métricas](../src/nli_project/evaluation/metrics.py)

## Experimentos y resultados

Los experimentos clásicos estudian rasgos léxicos y lingüísticos. Random Forest usa unigramas TF-IDF junto a proporciones POS y señales de relación como características predictivas. De los 19.107 rasgos iniciales, chi-cuadrado conservó 287 rasgos de texto, una proporción POS y 12 señales de relación. Este experimento aplica las técnicas de n-gramas y POS que solicita el enunciado.

Para el modelo final elegimos embeddings de MPNet y entrenamos MLP y XGBoost. Queda por confirmar con el profesor si el requisito de n-gramas y POS debe cumplirse también en la submission elegida o si basta con los experimentos clásicos.

| Experimento | Representación y clasificador | Evaluación | Resultado | Tiempo registrado |
| --- | --- | --- | --- | --- |
| Comparación clásica | pair_diff TF-IDF, POS y relación; CatBoost | 5 folds, semilla 42, desarrollo histórico | 52,64 % accuracy; 52,50 % macro-F1 | 8,56 s de ajuste medio por fold |
| Random Forest clásico | Unigramas TF-IDF, POS y relación; Random Forest | 5 folds, semilla 42 | 51,33 % accuracy; 51,23 % macro-F1 | 3,04 s de ajuste medio por fold |
| CatBoost, original y traducido | pair_diff TF-IDF, POS y relación; CatBoost | Comparación agrupada emparejada, 3 folds | 52,19 % → 54,82 % accuracy | 3,33 s de ajuste medio por fold traducido |
| MiniLM, texto original | Embeddings congelados, MLP y XGBoost con voto | Validación agrupada, 5 folds, 3 semillas | 62,14 % accuracy; 61,84 % macro-F1 | No registrado de forma comparable |
| MPNet, referencia histórica | Embeddings congelados, MLP y XGBoost con voto | OOF agrupado, 5 folds, semilla 42 | 65,42 % accuracy; 65,17 % macro-F1 | Sin duración total en el manifiesto |
| MPNet, Colab | Embeddings regenerados, MLP y XGBoost con voto | OOF agrupado, 5 folds, semilla 42 | 65,21 % accuracy; 64,87 % macro-F1 | Aproximadamente 2 h 40 min |

Las duraciones por fold proceden de sus propios registros y no equivalen al tiempo total. Los protocolos difieren y sus cifras no deben compararse directamente, salvo en la prueba emparejada de texto original y traducido. [Comparación de algoritmos](../experiments/results/classical_models/algorithm_comparison/algorithm_comparison.csv) · [Random Forest](reports/random_forest_research.md) · [Efecto de la traducción](reports/team_experiments.md#comparación-agrupada-con-y-sin-traducción) · [MPNet](reports/INVESTIGACION_MPNET_TRADUCIDO.md#aportación-del-voto) · [Reproducción en Colab](reproducibility.md#ejecución-completa-en-google-colab)

Agrupar por la premisa original deja algunos equivalentes ingleses en folds distintos. Detallamos este efecto y qué comprobamos sobre el entrenamiento previo de MPNet en el [análisis de solapamiento](reports/auditoria_solapamiento_multinli.md).

Accuracy mide la proporción total de ejemplos acertados y coincide con la métrica de Kaggle. Macro-F1 calcula el F1 de cada clase y les da el mismo peso. Ayuda a ver si el rendimiento cambia entre clases aunque la proporción total de aciertos cambie poco. La precisión indica qué fracción de las predicciones de una clase era correcta. Recall indica qué fracción de sus ejemplos reales encontró el modelo. [Métricas por clase, matrices y ejemplos de error](reports/INVESTIGACION_MPNET_TRADUCIDO.md)

## Checklist del Bloque 1

El Bloque 1 reúne el análisis de datos, los rasgos NLP, la evaluación supervisada y la entrega a Kaggle. El Bloque 2 se dedicará a BERTopic.

- Generar la entrega de MPNet desde un cuaderno de Kaggle y cronometrar la ejecución allí. La competición fija un máximo de dos horas por sesión. [Pasos para generar el CSV](reproducibility.md#generación-del-csv-en-kaggle) · [Reglas de Kaggle](https://www.kaggle.com/c/contradictory-my-dear-watson/overview/frequently-asked-questions)
- Guardar la versión del cuaderno, el CSV enviado, la fecha, la puntuación y, cuando estén disponibles, el equipo y el puesto. Confirmar el nombre y los usuarios del equipo de Kaggle para comunicarlos al profesor.

Subimos el trabajo completo al Campus Virtual antes de las 23:59 del 13 de diciembre de 2026, hora de Madrid. Las defensas son el 14 y 15 de diciembre.

## Reproducibilidad de MPNet

En Colab CPU regeneramos los embeddings y obtuvimos 65,21 % de accuracy OOF. También generamos las 5.195 predicciones de test. En WSL2 recuperamos las predicciones históricas usando los embeddings archivados. [Resultados de Colab](reproducibility.md#ejecución-completa-en-google-colab)

- Las dependencias quedaron fijadas en `requirements.txt`. En la auditoría anterior, la instalación limpia en Windows con Python 3.14.7 pasó `pip check` y los 170 tests. Las dos regeneraciones de los cinco folds coincidieron por ID con el archivo histórico. Dos codificaciones en CPU de 675 pares produjeron los mismos vectores.
- Dos entrenamientos OOF completos en Windows produjeron predicciones, probabilidades y matrices de confusión idénticas. Ambos dieron 65,22 % de accuracy. Con las traducciones y los embeddings archivados, un OOF completo en Linux (WSL2) recuperó por ID las 9.696 predicciones históricas de cada clasificador y del voto.
- Entre Windows y Linux cambiaron 850 predicciones de XGBoost y 440 del voto. Las probabilidades de MLP coincidieron. En el primer fold, el ajuste directo de XGBoost reprodujo la divergencia frente al archivo al igual que el entrenador genérico. La prueba localiza la diferencia en XGBoost entre los entornos comparados.

[Resultados y procedimiento](reproducibility.md#comprobación-experimental-del-28-de-noviembre-de-2026) · [Archivos de las ejecuciones](../experiments/results/validation/mpnet_reproducibility)

## Configuración seleccionada para Kaggle

| Componente | Configuración |
| --- | --- |
| Entrada y encoder | Texto traducido al inglés (`train/test_gemma3_4b_completa.csv`, hashes en el manifiesto). `sentence-transformers/nli-mpnet-base-v2`, embeddings L2 deduplicados por frase. |
| Representación | Concatenación de premisa, hipótesis, diferencia absoluta y producto por componentes (4 × 768 rasgos). |
| MLP | 256 unidades, `alpha=0,0003`, parada temprana y lotes de 256. |
| XGBoost | 500 estimadores, profundidad 3, tasa 0,05, `hist` en CPU. |
| Ajuste y voto | Todo el train traducido, semilla 42. Se elige la clase con mayor probabilidad media tras dar el mismo peso a ambos modelos. |

Elegimos MPNet + MLP + XGBoost porque podemos explicar cómo construimos los rasgos, ajustamos los clasificadores y combinamos las probabilidades. Guardamos un CSV de 5.195 predicciones con los IDs en el orden de la plantilla. El CSV del cross-encoder corresponde a un experimento aparte. [Cuaderno MPNet](../experiments/notebooks/mpnet_traducido.ipynb) · [Manifiesto del CSV guardado](../experiments/submissions/mpnet_vote_sentence-transformers__nli-mpnet-base-v2_completa.manifest.json) · [Informe experimental](reports/cross_encoder_nli_zero_shot.md#inferencia-experimental-en-el-test-de-kaggle)

Nuestra primera entrega usó MiniLM y corresponde a la versión 2 del cuaderno de Kaggle. Guardamos el CSV y su hash. [Entrega MiniLM](../experiments/submissions/minilm_tokenizer_corrected) · [Entrega histórica de CatBoost traducido](../experiments/submissions/catboost_translated) · [PR #14](https://github.com/Aitor42/0-AiDea/pull/14)

Los pasos y comandos están en la [guía de generación de entregas](reproducibility.md#generación-de-entregas).
