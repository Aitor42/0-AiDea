# Solapamiento de MPNet con MultiNLI y separación de los folds

Comparamos nuestros pares con los **392.702 ejemplos de entrenamiento de MultiNLI 1.0**. Encontramos **cero coincidencias de pares completos**, tanto con las entradas inglesas de MPNet como con los originales ingleses que pudimos recuperar. Dentro de nuestra validación sí encontramos premisas compartidas. En **2.709 de las 9.695 filas OOF** con original inglés identificable, la premisa inglesa también aparecía en el bloque de ajuste del fold con otra hipótesis.

## Coincidencias con el entrenamiento previo

Sentence Transformers describe el entrenamiento de su familia NLI con AllNLI, que reúne SNLI y MultiNLI. XNLI proporciona ejemplos paralelos en 15 idiomas. Usamos el train de MultiNLI como referencia y buscamos la redacción inglesa de los pares traducidos en dev y test de XNLI. La alineación usa solo textos, idioma e identificadores. [Documentación de los modelos NLI](https://github.com/huggingface/sentence-transformers/blob/main/docs/pretrained-models/nli-models.md) · [Distribución oficial MultiNLI](https://cims.nyu.edu/~sbowman/multinli/) · [Documentación oficial XNLI](https://github.com/facebookresearch/XNLI)

| Textos comparados | Filas | Pares completos coincidentes | Filas con premisa o hipótesis coincidente en su misma posición |
| --- | ---: | ---: | ---: |
| Train traducido, entrada real de MPNet | 12.120 | 0 | 289 |
| Validación fuera de muestra, incluida en train | 9.696 | 0 | 235 |
| Test traducido, entrada real de MPNet | 5.195 | 0 | 101 |
| Train de origen inglés | 6.870 | 0 | 280 |
| Test de origen inglés | 2.945 | 0 | 91 |

Una frase aislada puede pertenecer a varios pares con relaciones distintas. Los ejemplos con coincidencias de frase incluyen su ID y el texto encontrado en MultiNLI. [Resultados para cada fold](../../experiments/results/pretraining_overlap/summary.csv) · [Frases coincidentes](../../experiments/results/pretraining_overlap/sentence_matches.csv)

Una retraducción puede cambiar la redacción lo suficiente como para ocultar una coincidencia. Por eso buscamos también cada par en su idioma original en XNLI dev/test. Aceptamos la correspondencia cuando el idioma, la premisa y la hipótesis nos llevaban a un único par inglés. En train se recuperaron 5.249 pares de esta forma y otros 6.870 ya estaban en inglés. Una fila admitía varias correspondencias y se excluyó de este segundo control. En test se recuperaron 2.250 pares, que junto con los 2.945 originales ingleses cubren los 5.195 ejemplos. **Ninguno de los 12.119 pares de train ni de los 5.195 de test así obtenidos coincidió con MultiNLI train.** [Cobertura de la alineación](../../experiments/results/pretraining_overlap/xnli_summary.csv)

## Qué mide la validación agrupada

Los folds históricos agrupan por la cadena de la premisa en su idioma original. Al comparar esas premisas en inglés, cero filas con par identificable repetían el par completo en el ajuste de su fold. Sin embargo, el **27,94 %** compartía la premisa con otra hipótesis. La cuenta se hace por fila de validación y excluye la fila ambigua del fold 5. [Desglose por fold](../../experiments/results/pretraining_overlap/canonical_fold_dependence.csv)

| Situación de la premisa inglesa en el bloque de ajuste | Filas OOF | Accuracy del voto archivado | Macro-F1 |
| --- | ---: | ---: | ---: |
| Aparece con otra hipótesis | 2.709 | 62,94 % | 63,05 % |
| Sin coincidencia entre las premisas identificadas | 6.986 | 66,39 % | 65,88 % |

El voto acertó más en el segundo grupo. Los dos grupos contienen ejemplos distintos y los comparamos con los modelos ya ajustados. Para estimar la generalización a premisas nuevas entre idiomas haría falta reagrupar antes del entrenamiento por la premisa inglesa de origen y evaluar MiniLM y MPNet en las mismas particiones. El 65,42 % sigue describiendo el protocolo histórico de una semilla. [Métricas de los subgrupos](../../experiments/results/pretraining_overlap/validation_by_premise.csv) · [Experimento MPNet](INVESTIGACION_MPNET_TRADUCIDO.md)

## Método y reproducción

La comparación aplica normalización Unicode NFKC, `casefold` y unificación de espacios. Conserva la puntuación y exige que premisa e hipótesis coincidan en el mismo orden. El resultado acota la exposición textual exacta al train de MultiNLI. Quedan fuera del alcance SNLI, otros corpus de entrenamiento y las paráfrasis que estos criterios no identifican.

El cuaderno muestra las tablas guardadas por defecto. Con `REHACER = True` lee los CSV del proyecto, comprueba el histórico OOF y descarga los dos ZIP oficiales si faltan en la caché local. Los hashes SHA-256 identifican los archivos contrastados. Las etiquetas públicas de XNLI y MultiNLI quedan fuera del cruce. Las métricas de los subgrupos proceden exclusivamente de las etiquetas y predicciones OOF locales. [Cuaderno de auditoría](../../experiments/notebooks/auditoria_solapamiento_multinli.ipynb) · [Implementación](../../experiments/scripts/audit_multinli_overlap.py) · [Procedencia y hashes](../../experiments/results/pretraining_overlap/metadata.json)
