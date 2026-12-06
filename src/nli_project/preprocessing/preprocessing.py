"""Configuración y aplicación del preprocesado fila a fila."""

from __future__ import annotations

import pandas as pd

from nli_project.preprocessing.preprocesser import NLITextPreprocesser


# Configuración final del preprocesado: tokenización y lematización con spaCy,
# sin stopwords (se conservan las negaciones) y POS activado para
# ``POSRatioFeatures``. El tokenizador de spaCy separa puntuación y
# contracciones, lo que reduce el ruido del vocabulario.
PREPROCESSING_PARAMS = {
    "columns": ("premise", "hypothesis"),
    "language": None,
    "language_column": "lang_abv",
    "lowercase": True,
    "strip_accents": False,
    "tokenizer": "spacy",
    "stopword_method": "none",
    "keep_negations": True,
    "reduction": "spacy_lemma",
    "use_pos": True,
    "ngram_orders": (),
    "top_n": 20,
}

# El baseline histórico se conserva para reproducir los experimentos anteriores.
# Esta receta evita tokenizadores, reducciones, stopwords y POS ingleses.
MULTILINGUAL_PREPROCESSING_PARAMS = {
    **PREPROCESSING_PARAMS,
    "tokenizer": "whitespace",
    "reduction": "none",
    "use_pos": False,
}

ENGLISH_PREPROCESSING_PARAMS = {**PREPROCESSING_PARAMS, "language": "en"}

def preprocess_partition(
    df: pd.DataFrame, preprocessor_params: dict | None = None,
) -> pd.DataFrame:
    """Procesa cada fila sin ajustar vocabulario ni estadísticas del conjunto."""
    params = PREPROCESSING_PARAMS if preprocessor_params is None else preprocessor_params
    return NLITextPreprocesser(**params).preprocess_dataset(df)
