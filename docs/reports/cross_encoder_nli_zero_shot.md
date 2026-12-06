# Cross-encoder NLI zero-shot frente al voto MPNet

## Pregunta y protocolo

Probamos `cross-encoder/nli-deberta-v3-small` a los 9.696 pares traducidos del conjunto de desarrollo histórico. El modelo recibe la premisa y la hipótesis juntas. Usamos el checkpoint publicado en CPU, con lotes de 32 y un máximo de 256 tokens. En este informe, *zero-shot* significa que se usó el modelo tal como estaba publicado. [Ficha del cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-small)

| Sistema | Evaluación | Accuracy | Macro-F1 | Recall de neutral |
| --- | --- | ---: | ---: | ---: |
| Voto MPNet histórico | OOF archivado, cinco folds | 65,42 % | 65,17 % | 54,6 % |
| Voto MPNet del estudio de jerarquías | OOF reportado en esa sesión | 65,70 % | 65,35 % | 53,5 % |
| Cross-encoder | Inferencia directa zero-shot sobre desarrollo | 83,58 % | 83,57 % | 83,4 % |

En OOF, cada predicción procede de un modelo ajustado con los demás folds. El cross-encoder aplica directamente un modelo ya entrenado a todas las filas. Usamos los mismos 9.696 ejemplos con ambos protocolos. El cross-encoder supera el baseline de esa sesión por 17,88 puntos de accuracy y 18,22 de macro-F1. Frente al OOF histórico, la diferencia es 18,16 y 18,40 puntos. [OOF histórico](../../artifacts/mpnet_translation_run42_completa/predictions.csv) · [Auditoría de reproducibilidad](../reproducibility.md#comprobación-experimental-del-28-de-noviembre-de-2026)

![Resultados reportados sobre los mismos ejemplos de desarrollo, con protocolos identificados](../figures/cross_development_protocols.png)

## Qué cambia al codificar el par

MPNet convierte la premisa (`u`) y la hipótesis (`v`) en vectores normalizados de 768 números cada uno. Los clasificadores reciben cuatro bloques: el vector de cada frase, su diferencia absoluta y su producto componente a componente. En total son 3.072 características.

```text
[u, v, |u − v|, u ⊙ v]
```

La diferencia y el producto ayudan a comparar los vectores sin perder el orden premisa–hipótesis. El cross-encoder lee ambas frases a la vez, de modo que cada palabra puede atender a las palabras de la otra frase. Su checkpoint entrega las clases en otro orden; el script las convierte al orden del proyecto. [Ficha de MPNet](https://huggingface.co/sentence-transformers/nli-mpnet-base-v2) · [Script de inferencia](../../experiments/scripts/run_cross_encoder_zero_shot.py)

Leer las dos frases a la vez puede ayudar a relacionar entidades, negaciones y cuantificadores. El F1 más alto en neutral es compatible con esa posibilidad, pero el experimento no identifica qué componente explica la diferencia. También cambian el modelo, su entrenamiento previo, la clasificación y el límite de entrada.

Con MPNet se puede reutilizar el vector de una frase que aparece en varios pares. El cross-encoder procesa cada par completo. El registro histórico anota unos 6,6 minutos para los embeddings de desarrollo y 183,3 segundos para inferir sobre los 5.195 pares de test. Son fases y conjuntos diferentes y no comparan la velocidad de los modelos. [Manifiesto de inferencia en test](../../experiments/submissions/cross_encoder_zero_shot/manifest.json)

## Alternativas jerárquicas de dos etapas

Probamos clasificadores de dos etapas. Primero separamos los pares neutrales y después distinguimos implicación y contradicción entre los pares que pasan a la segunda etapa. La primera métrica mide la separación inicial de neutral. Las cifras pertenecen a la sesión registrada en el informe original.

| Variante | AUC neutral frente al resto | Macro-F1 global |
| --- | ---: | ---: |
| Voto multiclase de la sesión | 0,755 | 65,35 % |
| Jerarquía con submuestreo balanceado | 0,735 | 63,04 % |
| Jerarquía con pesos de clase | 0,741 | 63,27 % |
| Primera etapa con 14 rasgos de negación y solapamiento | 0,732 | 61,86 % |
| Primera etapa con embeddings y rasgos (LightGBM) | 0,753 | 63,87 % |
| Cross-encoder directo | 0,926 | 83,57 % |

![Macro-F1 reportado para el voto y las alternativas jerárquicas](../figures/cross_hierarchical_macro_f1.png)

Las cuatro jerarquías quedaron por debajo del voto multiclase. La mejor obtuvo 63,87 % de macro-F1, frente a 65,35 % del voto de esa sesión. Si la primera etapa envía una fila a la rama equivocada, la segunda etapa no siempre puede corregir ese error.

Entre los pares no neutrales, la segunda etapa obtuvo 84,3 % de accuracy. Un control que le daba la clase correcta a la primera etapa alcanzó 89,3 % global, pero usa etiquetas reales de evaluación y no representa un sistema aplicable. El sistema híbrido con cross-encoder en la primera etapa obtuvo 78,4 %, por debajo de su inferencia directa.

## Resultados en desarrollo

| Clase | F1 del voto de la sesión | F1 del cross-encoder |
| --- | ---: | ---: |
| Implicación | 70,93 % | 83,93 % |
| Neutralidad | 54,95 % | 79,61 % |
| Contradicción | 70,16 % | 87,17 % |

Matriz reportada para el cross-encoder. Las filas son las clases reales.

| Real | Implicación | Neutralidad | Contradicción |
| --- | ---: | ---: | ---: |
| Implicación | 2.641 | 544 | 156 |
| Neutralidad | 202 | 2.590 | 312 |
| Contradicción | 109 | 269 | 2.873 |

La diagonal suma 8.104 aciertos. La matriz permite recalcular 83,58 % de accuracy, 83,57 % de macro-F1 y 83,4 % de recall en neutral. El informe registró un 33,3 % de desacuerdo con el voto de esa sesión. El cross-encoder acertó 2.353 filas que el voto falló y falló 619 que el voto acertó. La matriz visual permite ver que neutral también se confunde con las dos clases restantes.

![Matriz de confusión reportada del cross-encoder en desarrollo](../figures/cross_development_confusion.png)

La confianza media reportada fue 0,966, con 0,978 en los aciertos y 0,905 en los errores. Estas cifras describen la probabilidad asignada a la clase elegida, no una evaluación de calibración.

### Alcance de la evaluación

La ficha del cross-encoder indica entrenamiento en SNLI y MultiNLI y declara un 87,55 % de accuracy en MNLI *mismatched*. La auditoría del proyecto no encontró coincidencias de pares completos frente al *train* de MultiNLI bajo sus criterios de comparación. El control cubre coincidencias textuales en ese corpus. La exposición a paráfrasis, SNLI u otros datos queda fuera de su alcance. La auditoría también encontró premisas compartidas entre idiomas en la validación local del voto, con hipótesis distintas. [Ficha del cross-encoder](https://huggingface.co/cross-encoder/nli-deberta-v3-small) · [Auditoría de solapamiento](auditoria_solapamiento_multinli.md)

Hicimos inferencia directa sobre los textos traducidos de desarrollo. El script original de evaluación sobre desarrollo no está disponible en el repositorio. Recalculamos el 83,58 % a partir de la matriz y queda pendiente repetir la inferencia de forma independiente.

## Inferencia experimental en el test de Kaggle

En test generamos 5.195 predicciones en 183,3 segundos, con una confianza media de 0,9634. Guardamos el script, el CSV, las probabilidades y el manifiesto. Comprobamos los IDs, las clases y los hashes. [Ejecutor de test](../../experiments/scripts/run_cross_encoder_zero_shot.py) · [Artefactos experimentales](../../experiments/submissions/cross_encoder_zero_shot)

La tabla cruza las predicciones de los dos CSV archivados, alineados por ID. Las filas corresponden al CSV archivado del voto MPNet.

| Voto MPNet | Implicación (cross-encoder) | Neutralidad (cross-encoder) | Contradicción (cross-encoder) | Total |
| --- | ---: | ---: | ---: | ---: |
| Implicación | 1.345 | 580 | 203 | 2.128 |
| Neutralidad | 214 | 944 | 301 | 1.459 |
| Contradicción | 84 | 346 | 1.178 | 1.608 |
| **Total** | **1.643** | **1.870** | **1.682** | **5.195** |

Coinciden 3.467 predicciones (66,74 %). El archivo oficial de test no trae etiquetas y el estudio prescinde de etiquetas externas. El cruce de dos CSV de predicciones solo permite medir su acuerdo. [CSV archivado de MPNet](../../experiments/submissions/mpnet_vote_sentence-transformers__nli-mpnet-base-v2_completa.csv) · [CSV experimental del cross-encoder](../../experiments/submissions/cross_encoder_zero_shot/submission.csv)

## Decisión del proyecto

El cross-encoder se conserva como alternativa experimental. La solución definitiva usa MPNet congelado con MLP y XGBoost ajustados con los datos del proyecto. Elegimos este pipeline porque sus características y clasificadores se relacionan directamente con lo trabajado en la asignatura y son más sencillos de justificar en la defensa. [Guía del proyecto](../PROJECT_GUIDE.md#configuración-seleccionada-para-kaggle) · [Informe del voto MPNet](INVESTIGACION_MPNET_TRADUCIDO.md)
