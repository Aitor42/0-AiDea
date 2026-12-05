# Entorno y reproducción

[Mapa del repositorio](../README.md) · [Guía del proyecto](PROJECT_GUIDE.md)

## Google Colab

La entrega se ejecuta desde los cuadernos en Google Colab con un runtime CPU. Sube el ZIP autorizado del repositorio como `/content/proyecto.zip`. Cada cuaderno activo tiene sus propias celdas de preparación. Ejecútalas en su sesión de Colab para extraer el proyecto en `/content/0-AiDea` e instalar las dependencias. Añade los CSV indicados en el cuaderno si tu ZIP no los incluye.

La sesión verificada usó Python 3.13.18 en Linux con CPU. La celda de instalación aplica las versiones fijadas y retira `torchvision` y `torchaudio`, que vienen asociados al PyTorch preinstalado de Colab. Si se solicita reiniciar la sesión, continúa con la celda siguiente a la instalación. [Ejecución verificada](#ejecución-completa-en-google-colab)

## Preparación de los datos

Copia `train.csv`, `test.csv` y `sample_submission.csv` de Kaggle a `experiments/data/`. Los CSV traducidos que usa MPNet y sus manifiestos ya están en `artifacts/translations/`. [Datos de Kaggle](https://www.kaggle.com/competitions/contradictory-my-dear-watson/data)

## Ejecución de experimentos

| Cuaderno | Qué ejecuta |
| --- | --- |
| [MPNet](../experiments/notebooks/mpnet_traducido.ipynb) | Genera embeddings, ajusta y evalúa los dos clasificadores por fold y reajusta ambos con el train completo para generar la entrega. |
| [Cuaderno de trabajo](../experiments/notebooks/workflow_javi_aitor.ipynb) | Demuestra los componentes del equipo y presenta las comparaciones léxicas y de MiniLM. |
| [Comparación clásica](../experiments/scripts/run_algorithm_comparison.py) | Desde una celda, `run_comparison(output_dir, group_by_premise=True)` compara los clasificadores con los mismos folds. |
| [Random Forest](../experiments/notebooks/random_forest_training.ipynb) | Preprocesa, entrena y evalúa el modelo clásico. [Informe de Random Forest](reports/random_forest_research.md) |
| [Auditoría de MultiNLI](../experiments/notebooks/auditoria_solapamiento_multinli.ipynb) | Revisa los cruces archivados entre el corpus y las particiones. [Informe de solapamiento](reports/auditoria_solapamiento_multinli.md) |

Las investigaciones previas conservan sus funciones, configuraciones y resultados. Algunos cuadernos archivados usan checkpoints o paquetes de datos de la ejecución original. Las variantes históricas configuradas para CUDA requieren un runtime GPU. [Cuadernos históricos](../experiments/notebooks/archive)

## Reproducción de resultados

- **Preprocesado y traducción**. El informe recoge los protocolos históricos y la celda para repetir la comparación agrupada con los CSV archivados. [Reproducción de la comparación agrupada](reports/team_experiments.md#reproducción-de-la-comparación-agrupada) · [Materialización de variantes](reports/parameter_variants.md#materialización)
- **Random Forest**. Aquí explicamos cómo repetir la evaluación con TF-IDF y con embeddings. [TF-IDF](reports/random_forest_research.md#reproducción-de-tf-idf) · [Embeddings](reports/random_forest_research.md#reproducción-de-embeddings)
- **MiniLM**. Los manifiestos registran las particiones, configuraciones y resultados de la validación agrupada. [Protocolo, auditoría y métricas](../experiments/results/validation/minilm_grouped)

## Traducción

Para reproducir MPNet, el cuaderno lee los CSV completados de `artifacts/translations/`. Sus manifiestos identifican el origen mediante ruta relativa al proyecto y SHA-256. Una entrada externa se identifica por nombre y hash. Al cargar los CSV se comprueba el orden de los IDs, que las traducciones contengan texto y que las filas en inglés conserven el original. El informe recoge una revisión de negaciones y cuantificadores por ID. [Revisión de traducciones](reports/INVESTIGACION_MPNET_TRADUCIDO.md#longitud-de-entrada-y-traducciones)

El corpus archivado se generó con Ollama, `gemma3:4b` Q4_K_M, digest de modelo `68ceab7e468a31c988b44d5a4984a0e21f58c4f7158c6ce29c1804babac38df7`. La implementación actual usa lotes de seis por defecto y el servidor local `http://127.0.0.1:11434`. La temperatura queda a cargo de la configuración de Ollama. Los manifiestos conservan hashes SHA-256 de entrada y salida con los saltos originales CRLF. Usa los CSV archivados si quieres evaluar las mismas traducciones. [Configuración del traductor](../src/nli_project/translation/ollama.py) · [Manifiesto de train](../experiments/results/translation/corpus/train_gemma3_4b.csv.manifest.json) · [Manifiesto de test](../experiments/results/translation/corpus/test_gemma3_4b.csv.manifest.json)

La entrega y los experimentos que usan los CSV archivados pueden ejecutarse en Colab con esas traducciones. El cuaderno de trabajo muestra cómo funciona el traductor con un ejemplo. Para generar traducciones nuevas hace falta una instancia de Ollama con el modelo cargado. Esta celda guarda esas salidas por separado.

```python
from nli_project.data.paths import repository_root
from nli_project.translation.ollama import translate_file

root = repository_root()
for split in ("train", "test"):
    translate_file(
        root / "experiments/data" / f"{split}.csv",
        root / "experiments/.local/translations" / f"{split}_gemma3_4b.csv",
        model="gemma3:4b",
        batch_size=6,
    )
```

El traductor escribe el CSV al completar los lotes. Para comparar traducciones nuevas conserva el mismo conjunto y orden de IDs. [Comparación agrupada](reports/team_experiments.md#reproducción-de-la-comparación-agrupada)

## Generación de entregas

### MiniLM histórico

El [cuaderno de MiniLM](../experiments/notebooks/kaggle_minilm.ipynb) conserva el flujo de la primera entrega. Requiere los CSV oficiales y el checkpoint descomprimido en `experiments/.local/minilm-checkpoint/`. El propio cuaderno comprueba el esquema y el orden de la plantilla. [Checkpoint de referencia](https://www.kaggle.com/datasets/atsunorifujita/paraphrasemultilingualminilml12v2) · [CSV archivado](../experiments/submissions/minilm_tokenizer_corrected/submission.csv)

### Voto con encoder en inglés

El [cuaderno MPNet](../experiments/notebooks/mpnet_traducido.ipynb) muestra el 65,42 % histórico y calcula las métricas del entrenamiento nuevo. Las celdas de entrenamiento leen los CSV traducidos, verifican su procedencia y alinean los datos por ID. MPNet se carga en CPU con una revisión fija. El cuaderno genera los cinco folds de desarrollo, entrena MLP y XGBoost por fold y guarda las probabilidades y las métricas. Después vuelve a entrenar con el train completo y exporta el CSV en el orden de la plantilla oficial.

El cuaderno guarda `predictions.csv`, `probabilities.npz`, `results.json` y `submission.csv` en `experiments/.local/mpnet_colab/`. El registro OOF identifica traducciones, partición, versiones e hiperparámetros. El cuaderno guarda las dos matrices de cada conjunto en un archivo de `experiments/.local/mpnet_embeddings/`. El nombre se calcula a partir de la huella del CSV traducido y la configuración de MPNet. Si existe un archivo compatible, se lee. Si falta, se generan los vectores. Puedes [descargar la caché en un ZIP aparte y recuperarla en otra sesión](../experiments/notebooks/mpnet_traducido.ipynb).

En las pruebas de WSL2 usamos las matrices históricas de `artifacts/embeddings/` y guardamos sus hashes.

El reentrenamiento del flujo simplificado en WSL2 con Python 3.14.4 y los embeddings históricos coincidió por ID en las 9.696 predicciones de MLP, XGBoost y del voto, y recuperó los cinco folds archivados. Las tres matrices de probabilidades fueron idénticas a las de la auditoría Linux previa.

También se ejecutó el cuaderno en WSL2 con Python 3.13.18 y las dependencias ya instaladas. Con los embeddings históricos de train, el cuaderno recuperó los mismos resultados OOF, codificó el test con MPNet y generó las mismas 5.195 predicciones que la entrega archivada. Los dos CSV tienen el mismo SHA-256.

#### Comprobación experimental del 28 de noviembre de 2026

- **Instalación y tests.** La instalación editable en un entorno nuevo de Python 3.14.7 de 64 bits terminó correctamente en Windows 11. `pip check` no encontró conflictos. La suite completa terminó con 170 tests aprobados y siete avisos de convergencia en MLP de prueba con límite de iteraciones reducido.
- **Métricas archivadas.** El cuaderno ejecutado sobre las 9.696 predicciones recuperó 6.343 aciertos, un 65,4187 % de accuracy y un 65,1713 % de macro-F1. La matriz de confusión usa las clases 0, 1 y 2 en ese orden, con filas reales y columnas predichas. [Predicciones originales](../artifacts/mpnet_translation_run42_completa/predictions.csv)
- **Particiones.** Dos regeneraciones con semilla 42 coincidieron exactamente por ID en los conjuntos de entrenamiento y validación de cada fold. Sus 1.940, 1.941, 1.937, 1.938 y 1.940 filas de validación coincidieron con la asignación histórica. Cada fold mantuvo separadas las premisas originales.
- **Embeddings.** Dos cargas independientes de MPNet en CPU codificaron 675 pares elegidos por idioma, clase y fold. Cada columna produjo una matriz de 675 × 768 con diferencia máxima 0 entre repeticiones. Frente a la caché histórica, las diferencias máximas fueron `2,03e-7` para la premisa y `3,68e-7` para la hipótesis. Se comprobaron los manifiestos de traducción y los hashes de las dos matrices archivadas completas antes de entrenar.
- **Entrenamiento reducido.** Dos OOF de 667 filas seleccionadas por grupos completos de premisa dieron 59,0705 % de accuracy y 58,0624 % de macro-F1 para el voto. Coincidieron las matrices de confusión, las predicciones por ID y las probabilidades de las tres clases para MLP, XGBoost y el voto. Hubo 0 diferencias de clase y diferencia máxima 0 en las probabilidades.
- **Entrenamiento OOF completo.** Dos procesos de Windows 11 entrenaron sobre las 9.696 filas con la misma caché verificada, semilla 42, cinco folds e hiperparámetros archivados. Las predicciones por ID, las matrices de confusión y las probabilidades de cada clase coincidieron para los tres modelos. Hubo 0 de 9.696 predicciones diferentes (0 %) y el delta absoluto máximo de probabilidad fue 0 en cada clase de cada modelo.

| Modelo | Accuracy archivada | Accuracy Windows A y B | Macro-F1 archivado | Macro-F1 Windows A y B | IDs diferentes frente al archivo |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 64,6040 % | 64,6040 % | 64,4192 % | 64,4192 % | 0 (0 %) |
| XGBoost | 63,7686 % | 63,6654 % | 63,4978 % | 63,3710 % | 850 (8,77 %) |
| Voto | 65,4187 % | 65,2228 % | 65,1713 % | 64,9991 % | 440 (4,54 %) |

| Clase real | Voto archivado (0, 1, 2) | Voto Windows A y B (0, 1, 2) |
| --- | --- | --- |
| Implicación | 2412, 658, 271 | 2398, 682, 261 |
| Neutralidad | 766, 1696, 642 | 759, 1699, 646 |
| Contradicción | 317, 699, 2235 | 325, 699, 2227 |

En Windows, el voto perdió 19 aciertos (0,1960 puntos de accuracy). Las diferencias aparecieron en las etiquetas de XGBoost y se trasladaron al voto. El primer fold ajustado directamente con XGBoost 3.4.1 en Windows produjo las mismas probabilidades que el entrenador genérico. Rehacer el promedio con `float32` conservó las 9.696 etiquetas del voto de Windows.

Un OOF completo adicional en Linux (WSL2, Python 3.14.4, XGBoost 3.4.1 en CPU) recuperó las **9.696 etiquetas históricas por ID** de MLP, XGBoost y el voto. También recuperó las matrices y métricas archivadas del cuadro. Entre Linux y Windows, MLP mantuvo exactamente sus probabilidades. La diferencia máxima fue 0,252488 para XGBoost y 0,126244 para el voto. El control del primer fold comprobó que la matriz de entrada tenía el mismo SHA-256 en ambos entornos. La divergencia se localizó en el ajuste de XGBoost entre esos entornos. El sistema, la rueda binaria y el parche de Python variaron juntos en la comparación.

El 65,42 % se reprodujo por reentrenamiento con las traducciones y los embeddings archivados. La ejecución original conserva etiquetas y métricas, con información parcial sobre el entorno. Las probabilidades originales y la regeneración del corpus traducido quedan sin verificar.

Las comparaciones incluyen las matrices por modelo y las diferencias máximas por clase. Los manifiestos de cada ejecución están en el mismo directorio. [Particiones](../experiments/results/validation/mpnet_reproducibility/folds.json) · [Embeddings](../experiments/results/validation/mpnet_reproducibility/embeddings.json) · [OOF reducido](../experiments/results/validation/mpnet_reproducibility/small_comparison.json) · [OOF Windows](../experiments/results/validation/mpnet_reproducibility/full_comparison.json) · [OOF Linux](../experiments/results/validation/mpnet_reproducibility/linux_comparison.json)

#### Ejecución completa en Google Colab

Ejecutamos el cuaderno de principio a fin en Colab con CPU. Regeneramos los embeddings de train y test, evaluamos cinco folds, ajustamos los dos modelos con todo el train y exportamos el CSV. Los tiempos anotados fueron 27 min 51 s para los embeddings de train, 1 h 31 min 41 s para la validación cruzada y 40 min 37 s para la etapa final. En total, unas 2 h 40 min.

Los 9.696 IDs tienen los mismos folds, etiquetas reales e idiomas que el histórico. El hash de la partición registrado en Colab coincide con el del mismo CSV con saltos de línea CRLF. Se comprobó además que los folds regenerados localmente coinciden por ID con el ZIP.

| Modelo | Accuracy histórica | Accuracy Colab | Macro-F1 histórico | Macro-F1 Colab | IDs con predicción distinta |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 64,6040 % | 64,1708 % | 64,4192 % | 63,8536 % | 276 (2,85 %) |
| XGBoost | 63,7686 % | 63,9233 % | 63,4978 % | 63,6581 % | 437 (4,51 %) |
| Voto | 65,4187 % | 65,2125 % | 65,1713 % | 64,8750 % | 336 (3,47 %) |

Las matrices de confusión tienen clases reales en las filas y predichas en las columnas, en orden 0 (implicación), 1 (neutralidad) y 2 (contradicción).

| Modelo | Matriz histórica | Matriz Colab |
| --- | --- | --- |
| MLP | `[[2342, 702, 297], [711, 1705, 688], [319, 715, 2217]]` | `[[2419, 642, 280], [802, 1632, 670], [360, 720, 2171]]` |
| XGBoost | `[[2359, 706, 276], [827, 1609, 668], [305, 731, 2215]]` | `[[2360, 713, 268], [831, 1617, 656], [318, 712, 2221]]` |
| Voto | `[[2412, 658, 271], [766, 1696, 642], [317, 699, 2235]]` | `[[2460, 624, 257], [805, 1650, 649], [341, 697, 2213]]` |

Las tres matrices de probabilidades de Colab tienen 9.696 filas y tres clases. La clase de mayor probabilidad coincide con el CSV en todos los casos y el voto es exactamente el promedio de las dos matrices individuales. El histórico conserva las clases predichas, así que la comparación por ID se limita a esas clases. En test, el CSV de Colab respeta el orden de los 5.195 IDs de la plantilla oficial. Coincide con 5.126 predicciones de la entrega vigente y difiere en 69 (1,33 %). [Archivo de la ejecución de Colab](../experiments/results/validation/mpnet_colab)

La sesión usó Linux x86-64, Python 3.13.18 y PyTorch 2.15.0+cpu. Las ocho bibliotecas registradas coinciden con las versiones fijadas en `requirements.txt`, con la variante CPU de PyTorch. También coinciden la revisión de MPNet, el hash de las traducciones de train, la semilla y la configuración de ambos clasificadores. [Registro de la sesión](../experiments/results/validation/mpnet_colab/results.json)

La ejecución valida el flujo de entrega con embeddings recién generados. La coincidencia exacta con el histórico se observó en WSL2 utilizando los embeddings archivados. Entre ambas pruebas cambian tanto los embeddings como el entorno, y esta comparación deja abierta la causa de las diferencias.

### Generación del CSV en Kaggle

La sesión verificada en Colab sirve para evaluar el modelo. Para la competición, Kaggle exige guardar `submission.csv` como salida de un notebook de Kaggle y fija dos horas por sesión. La generación final requiere los CSV oficiales, las traducciones y manifiestos del repositorio y la revisión fijada de MPNet. [Reglas de código de la competición](https://www.kaggle.com/c/contradictory-my-dear-watson/overview/frequently-asked-questions)

Para preparar esa ejecución, copia el proyecto a un directorio escribible de Kaggle, instala sus dependencias y coloca los CSV en `experiments/data/`. Usa las mismas celdas de preparación de embeddings y ajuste final que en Colab. Puedes conservar una caché compatible y omitir la evaluación OOF, que ya se hace por separado. El CSV del ajuste final debe quedar en `/kaggle/working/submission.csv`.

```python
from pathlib import Path

from nli_project import config, pipeline

cache = config.EXPERIMENTS_LOCAL_DIR / "mpnet_embeddings"
train, train_features, _ = pipeline.prepare_split("train", cache_dir=cache)
test, test_features, _ = pipeline.prepare_split("test", cache_dir=cache)
pipeline.generate_submission(train, train_features, test, test_features, Path("/kaggle/working"))
```

Esa ejecución debe cronometrarse en Kaggle. Las fases equivalentes tardaron 1 h 08 min 28 s en Colab CPU, sin contar la validación cruzada ni la preparación de la sesión. [Pendientes de la entrega](PROJECT_GUIDE.md#checklist-del-bloque-1)

### CatBoost traducido

El [cuaderno histórico de CatBoost](../experiments/notebooks/archive/kaggle_submission_final.ipynb) requiere el paquete original de datos procesados y código de esa ejecución. Si lo conservas, ábrelo con el cuaderno desde `experiments/.local/kaggle_delivery/` o indica su ruta con `NLI_DELIVERY_DIR`. [Configuración archivada](../experiments/results/translation/kaggle_catboost/run_manifest.json) · [CSV de entrega](../experiments/submissions/catboost_translated/submission.csv)
