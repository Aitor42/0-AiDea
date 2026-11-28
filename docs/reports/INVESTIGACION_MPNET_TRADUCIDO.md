# MPNet para la clasificación NLI

## Qué queríamos comprobar

Comparamos distintas representaciones de frases con dos clasificadores supervisados, MLP y XGBoost. La solución actual traduce las frases a inglés, las codifica con MPNet y promedia las probabilidades de ambos clasificadores.

MPNet es un encoder Transformer que transforma cada frase en un vector numérico. El checkpoint usado, <code>nli-mpnet-base-v2</code>, ya había sido ajustado para tareas NLI. En nuestro proyecto mantenemos congelado el encoder y entrenamos MLP y XGBoost con las etiquetas de la competición. [Configuración y procedencia](../../experiments/results/validation/mpnet_colab/results.json)

## Cómo representamos cada par

El encoder produce un vector de 768 números para la premisa (<code>p</code>) y otro para la hipótesis (<code>h</code>). Concatenamos cuatro bloques:

1. <code>p</code>, que representa la premisa.
2. <code>h</code>, que representa la hipótesis.
3. <code>|p - h|</code>, que recoge diferencias entre las frases.
4. <code>p * h</code>, que recoge coincidencias entre componentes de los vectores.

El resultado tiene <code>4 × 768 = 3.072</code> características. Así ambos clasificadores reciben las dos frases y una comparación explícita entre sus representaciones. El encoder no se ajusta con nuestros datos de competición.

## Experimentos con representaciones

La primera comparación usa un holdout fijo, con 9.696 filas para ajustar y 2.424 para evaluar, y semilla 42. El clasificador es Random Forest. La segunda usa cinco folds agrupados por premisa, con semilla 42, y combina MLP y XGBoost mediante voto. En cada fold, el modelo se ajusta con cuatro partes y predice la restante.

Los protocolos responden preguntas distintas y se muestran en paneles separados. Los valores del holdout no se comparan directamente con los del voto agrupado.

![Comparación de encoders en el holdout y en validación agrupada](../figures/mpnet_comparacion_encoders.png)

| Protocolo | Representación y clasificador | Accuracy | Macro-F1 | Muestras de evaluación |
| --- | --- | ---: | ---: | ---: |
| Holdout 80/20 | TF-IDF de n-gramas, POS y relaciones; Random Forest | 52,06 % | 51,93 % | 2.424 |
| Holdout 80/20 | MiniLM multilingüe, texto original; Random Forest | 60,52 % | 60,62 % | 2.424 |
| Holdout 80/20 | E5-small multilingüe, texto original; Random Forest | 56,02 % | 55,89 % | 2.424 |
| Holdout 80/20 | <code>all-mpnet-base-v2</code>, traducción; Random Forest | 55,03 % | 55,04 % | 2.424 |
| Holdout 80/20 | <code>nli-mpnet-base-v2</code>, traducción; Random Forest | 64,44 % | 63,96 % | 2.424 |
| Cinco folds agrupados | MiniLM, texto original; voto MLP + XGBoost | 62,06 % | 61,69 % | 9.696 |
| Cinco folds agrupados | MiniLM, traducción; voto MLP + XGBoost | 61,73 % | 61,45 % | 9.696 |
| Cinco folds agrupados | <code>all-mpnet-base-v2</code>, traducción; voto MLP + XGBoost | 57,20 % | 57,03 % | 9.696 |
| Cinco folds agrupados | <code>nli-mpnet-base-v2</code>, traducción; voto MLP + XGBoost | 65,42 % | 65,17 % | 9.696 |

Los resultados de los encoders en el holdout usan el mismo conjunto reservado. Los resultados agrupados usan los mismos 9.696 IDs y folds para comparar MiniLM y MPNet. Aun así, cambian el encoder, el texto que recibe y algunos detalles del entorno de XGBoost. La comparación describe las recetas completas y no permite atribuir toda diferencia a una sola decisión. En el holdout, TF-IDF tardó 20,4 s y el ajuste de Random Forest con NLI-MPNet tardó 44,4 s. [Métricas del holdout](../../experiments/results/random_forest/tfidf/holdout_metrics.json) · [Holdout de MPNet base](../../experiments/results/random_forest/embeddings/rf_embeddings_results_sentence-transformers__all-mpnet-base-v2__translated.json) · [OOF de MPNet base](../../artifacts/mpnet_translation_run42/results.json) · [OOF de MiniLM](../../experiments/results/translation/minilm_seed42/results.json)

En el holdout de NLI-MPNet, concatenar solo premisa e hipótesis obtuvo 51,49 % de accuracy y 49,78 % de macro-F1. La representación completa de 3.072 rasgos llegó a 64,44 % y 63,96 %. Con <code>max_features=0,1</code>, Random Forest alcanzó 65,26 % y 65,14 % en ese mismo holdout. [Variantes del holdout](../../experiments/results/random_forest/embeddings/rf_embeddings_results_sentence-transformers__nli-mpnet-base-v2__translated_completa.json)

En Random Forest usamos n-gramas TF-IDF, POS y rasgos de relación. Para el voto final elegimos embeddings de MPNet. [Encaje con el enunciado](../PROJECT_GUIDE.md#experimentos-y-resultados)

## Resultado histórico del voto

El resultado histórico procede de predicciones fuera de muestra (OOF) para 9.696 pares. Cada par fue predicho por modelos que no lo usaron para entrenar. La partición agrupa las premisas originales en cinco folds, con semilla 42. Preparamos la versión en inglés de los 12.120 ejemplos de train y los 5.195 de test. Guardamos la configuración y los archivos de la ejecución. [Predicciones históricas](../../artifacts/mpnet_translation_run42_completa/predictions.csv) · [Registro histórico](../../artifacts/mpnet_translation_run42_completa/results.json)

Accuracy es la fracción total de respuestas correctas. Macro-F1 calcula el F1 de cada clase por separado y promedia las tres clases con el mismo peso. Permite ver si el resultado es más bajo en alguna clase, aunque esta tenga menos ejemplos.

| Clasificador | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| MLP | 64,60 % | 64,42 % |
| XGBoost | 63,77 % | 63,50 % |
| Voto a partes iguales | 65,42 % | 65,17 % |

La MLP es una red neuronal con una capa oculta que aprende combinaciones de características. XGBoost construye árboles sucesivos, donde cada árbol corrige parte de los errores anteriores; su profundidad, número de árboles y tasa de aprendizaje controlan el ajuste. En el voto promediamos la probabilidad que cada clasificador asigna a cada clase y elegimos la de mayor media. En el resultado histórico el voto mejora la accuracy de MLP en 0,81 puntos porcentuales.

![Matrices de confusión de MLP, XGBoost y el voto histórico, y del voto de Colab](../figures/mpnet_matrices_confusion.png)

Las filas muestran la clase real y las columnas la predicha. La neutralidad es la clase más difícil en ambas ejecuciones. Su F1 ronda el 55 %, frente a aproximadamente el 70 % en implicación y contradicción. Varias frases neutrales se clasifican como implicación o contradicción.

### Aportación del voto

La tabla recoge precisión, recall y F1 por clase para los dos clasificadores y su voto en las predicciones históricas, además del voto de Colab. El soporte indica cuántos ejemplos reales hay en cada clase.

| Ejecución | Clasificador | Clase | Precisión | Recall | F1 | Soporte |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Histórica | MLP | Implicación | 69,45 % | 70,10 % | 69,78 % | 3.341 |
| Histórica | MLP | Neutralidad | 54,61 % | 54,93 % | 54,77 % | 3.104 |
| Histórica | MLP | Contradicción | 69,24 % | 68,19 % | 68,71 % | 3.251 |
| Histórica | XGBoost | Implicación | 67,57 % | 70,61 % | 69,06 % | 3.341 |
| Histórica | XGBoost | Neutralidad | 52,82 % | 51,84 % | 52,33 % | 3.104 |
| Histórica | XGBoost | Contradicción | 70,12 % | 68,13 % | 69,11 % | 3.251 |
| Histórica | Voto | Implicación | 69,01 % | 72,19 % | 70,57 % | 3.341 |
| Histórica | Voto | Neutralidad | 55,55 % | 54,64 % | 55,09 % | 3.104 |
| Histórica | Voto | Contradicción | 71,00 % | 68,75 % | 69,85 % | 3.251 |
| Colab | Voto | Implicación | 68,22 % | 73,63 % | 70,82 % | 3.341 |
| Colab | Voto | Neutralidad | 55,54 % | 53,16 % | 54,32 % | 3.104 |
| Colab | Voto | Contradicción | 70,95 % | 68,07 % | 69,48 % | 3.251 |

![F1 por clase para los clasificadores históricos y el voto de Colab](../figures/mpnet_f1_por_clase.png)

### Resultados por idioma

Cada grupo incluye el número de ejemplos evaluados. El inglés reúne 5.516 filas. Los demás idiomas tienen entre 271 y 331 ejemplos, por lo que sus resultados son menos estables.

| Idioma | Ejemplos | Accuracy histórica | Accuracy Colab |
| --- | ---: | ---: | ---: |
| Árabe (ar) | 322 | 64,29 % | 63,98 % |
| Búlgaro (bg) | 271 | 62,73 % | 63,47 % |
| Alemán (de) | 284 | 67,61 % | 64,79 % |
| Griego (el) | 295 | 61,02 % | 61,36 % |
| Inglés (en) | 5.516 | 66,75 % | 66,39 % |
| Español (es) | 283 | 68,20 % | 66,78 % |
| Francés (fr) | 331 | 70,39 % | 69,49 % |
| Hindi (hi) | 288 | 60,42 % | 62,15 % |
| Ruso (ru) | 282 | 63,83 % | 63,83 % |
| Suajili (sw) | 313 | 63,26 % | 63,26 % |
| Tailandés (th) | 294 | 60,54 % | 62,24 % |
| Turco (tr) | 286 | 62,24 % | 60,84 % |
| Urdu (ur) | 311 | 56,27 % | 56,59 % |
| Vietnamita (vi) | 312 | 62,82 % | 62,82 % |
| Chino (zh) | 308 | 67,21 % | 69,16 % |

![Accuracy OOF histórica y de Colab por idioma, con el tamaño de cada grupo](../figures/mpnet_accuracy_por_idioma.png)

Estos valores describen este conjunto de validación. No permiten concluir que un idioma cause las diferencias entre ejecuciones.

## Ejemplos de errores históricos

Elegimos tres errores del voto histórico para comentar qué faltó en cada predicción.

| ID | Premisa | Hipótesis | Real | Predicha |
| --- | --- | --- | --- | --- |
| <code>e69e3ec8e6</code> | “It spoils the sport.” | “It ruins the fun.” | Implicación | Neutralidad |
| <code>b22bda1a6a</code> | “But the third try worked better.” | “The third try worked better because we had proper tools.” | Neutralidad | Implicación |
| <code>5052a99548</code> | “oh i enjoyed it i mean it was just more for my money” | “I didn't like it and it was too expensive.” | Contradicción | Neutralidad |

En el primer caso, dos frases expresan una idea muy parecida con palabras distintas, pero el modelo predice neutralidad. En el segundo, la hipótesis añade una causa que no aparece en la premisa y el modelo predice implicación. En el tercero, la diferencia entre “I enjoyed it” y “I didn't like it” no basta para que prediga contradicción. Son ejemplos concretos y no estiman la frecuencia de estos errores.

## Ejecución de Colab y entrega de Kaggle

En Colab regeneramos los embeddings a partir de las traducciones guardadas y usamos los mismos 9.696 IDs y folds. [Comparación completa de las dos ejecuciones](../reproducibility.md#ejecución-completa-en-google-colab)

| Ejecución | Accuracy | Macro-F1 | Dispositivo y embeddings |
| --- | ---: | ---: | --- |
| Histórica | 65,42 % | 65,17 % | XGBoost en CPU; embeddings MPNet archivados |
| Colab | 65,21 % | 64,87 % | CPU; embeddings regenerados |

La diferencia de 0,21 puntos de accuracy no identifica por sí sola una causa. Entre las ejecuciones cambian los embeddings y el entorno. La auditoría también encontró diferencias de XGBoost entre Windows y Linux; por eso conservamos los resultados de cada ejecución sin atribuir el cambio a un único factor.

En Colab también generamos un CSV con 5.195 predicciones en el orden de la plantilla. Para la competición generaremos el CSV en Kaggle. [Pasos para generar el CSV](../reproducibility.md#generación-del-csv-en-kaggle) · [Pendientes de entrega](../PROJECT_GUIDE.md#checklist-del-bloque-1)

## Traducciones y límites de evaluación

### Longitud de entrada y traducciones

Tradujimos train y test con Ollama y <code>gemma3:4b</code>. El hash de las traducciones de train coincide con el registrado en la ejecución de Colab. El registro nuevo fija la revisión de MPNet <code>c2f4dd9a1dc4337c28cfbd650433f761bb304c50</code>; la revisión exacta usada en la ejecución histórica no quedó anotada.

Al revisar la longitud de entrada con la revisión fijada, 101 premisas de train y 38 de test superaban el límite de 75 tokens. Ninguna hipótesis lo superaba. El recuento se hizo después del experimento. La revisión manual archivada incluye ejemplos en que se conservan negaciones y cuantificadores, y casos donde la traducción interpreta el contexto. Es una lectura dirigida, no una medición de la calidad de todas las traducciones. [Manifiestos de train y test](../../artifacts/translations)

La auditoría no encontró pares completos idénticos con las 392.702 filas de entrenamiento de MultiNLI examinadas. Sin embargo, 2.709 de los 9.695 ejemplos con texto original identificable compartían su premisa con el ajuste de su fold y tenían otra hipótesis. El voto acertó el 62,94 % de esos casos y el 66,39 % de los 6.986 sin coincidencia detectada. Los folds separan literalmente las premisas, pero una versión traducida puede compartir el contenido de otra premisa en el conjunto de ajuste. [Informe de la auditoría](auditoria_solapamiento_multinli.md)

El encoder NLI ya había recibido entrenamiento previo en tareas de inferencia. La comprobación contra MultiNLI no cubre todos los datos de su preentrenamiento.

El resumen de otros experimentos, representaciones, protocolos y tiempos disponibles está en la [guía del proyecto](../PROJECT_GUIDE.md#experimentos-y-resultados). Los artefactos vinculados arriba conservan las métricas detalladas de cada ejecución.

## Referencias

- [Cuaderno definitivo de MPNet](../../experiments/notebooks/mpnet_traducido.ipynb)
- [Predicciones y resultados históricos](../../artifacts/mpnet_translation_run42_completa)
- [Predicciones, probabilidades y CSV de Colab](../../experiments/results/validation/mpnet_colab)
- [Informe de la auditoría de validación](auditoria_solapamiento_multinli.md)
- [Métricas, entorno y matrices por ejecución](../reproducibility.md#ejecución-completa-en-google-colab)
- [Estudio de Random Forest y embeddings](random_forest_research.md)
- [Experimentos de preprocesamiento y clasificadores](team_experiments.md)
