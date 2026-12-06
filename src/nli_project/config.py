"""Configuración centralizada del proyecto NLI.

Este módulo es la única fuente de verdad para rutas, modelos, hiperparámetros
y parámetros de ejecución. Los demás módulos de ``nli_project`` importan sus
valores por defecto de aquí, de modo que cambiar un experimento no obliga a
editar varios archivos.

Uso habitual::

    from nli_project import config

    config.EMBEDDING_MODEL            # encoder del pipeline denso
    config.translation_paths("train") # (origen parcial, salida completada)
    config.FINALIST_MODELS            # MLP + XGBoost del voto
"""

from __future__ import annotations

from pathlib import Path

# ── Rutas del repositorio ─────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
EXPERIMENTS_RESULTS_DIR = EXPERIMENTS_DIR / "results"
EXPERIMENTS_LOCAL_DIR = EXPERIMENTS_DIR / ".local"
DATA_DIR = EXPERIMENTS_DIR / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUBMISSION_CSV = DATA_DIR / "sample_submission.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TRANSLATIONS_DIR = ARTIFACTS_DIR / "translations"
SUBMISSIONS_DIR = EXPERIMENTS_DIR / "submissions"
TRANSLATION_CORPUS_DIR = EXPERIMENTS_RESULTS_DIR / "translation" / "corpus"
HISTORICAL_EMBEDDINGS_DIR = EXPERIMENTS_LOCAL_DIR / "embeddings"
DEVELOPMENT_SPLIT_DIR = EXPERIMENTS_RESULTS_DIR / "validation" / "historical_split"
MINILM_MANIFEST = EXPERIMENTS_RESULTS_DIR / "minilm" / "confirmation" / "run.json"

# ── Traducción (Ollama + gemma3:4b) ───────────────────────────────────────────
TRANSLATION_MODEL = "gemma3:4b"
TRANSLATION_HOST = "http://127.0.0.1:11434"
TRANSLATION_BATCH_SIZE = 6
TRANSLATION_NUM_CTX = 512
TRANSLATION_NUM_PREDICT = 256
TRANSLATION_REQUEST_TIMEOUT = 300
# Etiqueta del CSV completado: train_gemma3_4b_<tag>.csv
TRANSLATION_TAG = "completa"

TEXT_COLUMNS = ("premise", "hypothesis")
TRANSLATED_COLUMNS = ("premise_translated", "hypothesis_translated")

# ── Embeddings densos ─────────────────────────────────────────────────────────
# Encoder del voto definitivo. Se cambió desde
# ``sentence-transformers/all-mpnet-base-v2``: ``nli-mpnet-base-v2`` está
# afinado para inferencia textual y rinde mejor en esta receta.
EMBEDDING_MODEL = "sentence-transformers/nli-mpnet-base-v2"
EMBEDDING_MODEL_REVISION = "c2f4dd9a1dc4337c28cfbd650433f761bb304c50"
EMBEDDING_BATCH_SIZE = 64
EMBEDDING_NORMALIZE = True
EMBEDDING_THREADS = 8

# ── Validación y modelos finalistas ──────────────────────────────────────────
CV_N_SPLITS = 5
CV_SEED = 42
CV_GROUP_COLUMN = TEXT_COLUMNS[0]
TRAINER_SCORING = "f1_macro"

# Réplica de ``experiments/results/minilm/confirmation/run.json`` con XGBoost
# en CPU (la máquina de referencia no tiene CUDA).
FINALIST_MODELS = {
    "mlp_256_alpha0.0003": {
        "family": "mlp",
        "params": {
            "hidden_layer_sizes": (256,),
            "alpha": 0.0003,
            "batch_size": 256,
            "max_iter": 200,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 10,
        },
    },
    "xgb_d3_500": {
        "family": "xgboost",
        "params": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": "cpu",
            "n_jobs": 8,
        },
    },
}

# ── Pipeline clásico (TF-IDF + Random Forest) ────────────────────────────────
DEFAULT_VECTORIZER_COLUMNS = ("premise_processed", "hypothesis_processed")

# Representación final del pipeline léxico: TF-IDF de unigramas de premisa,
# hipótesis y su diferencia absoluta, más las señales de relación.
VECTORIZER_PARAMS = {
    "method": "pair_diff",
    "columns": DEFAULT_VECTORIZER_COLUMNS,
    "min_df": 5,
    "word_ngram_range": (1, 1),
    "use_pos": False,
}

SELECT_K_FEATURES = 300

RANDOM_FOREST_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 50,
    "min_samples_leaf": 5,
    "min_samples_split": 5,
    "max_features": "sqrt",
    "criterion": "gini",
}

# ── Wrapper de dataset (NLIDatasetBuilder) ───────────────────────────────────
# Configuración del wrapper que preprocesa y vectoriza el corpus. La receta
# densa equivalente al pipeline de entrega usa el método ``embeddings`` sobre
# las columnas traducidas y devuelve [p, h, |p - h|, p * h]. El pipeline
# de entrega codifica el texto traducido directamente y mantiene su propia caché.
PREPROCESSOR_PARAMS = {
    "columns": TRANSLATED_COLUMNS,
    # lang_abv conserva el idioma original, incluso en las filas ya traducidas.
    "language": None,
    "language_column": "lang_abv",
    "lowercase": False,
    "strip_accents": False,
    "tokenizer": "whitespace",
    "stopword_method": "none",
    "keep_negations": True,
    "custom_stopwords": None,
    "reduction": "none",
    "ngram_orders": (2, 3),
    "top_n": 20,
    "use_pos": False,
}

BUILDER_VECTORIZER_PARAMS = {
    "method": "embeddings",
    "embedding_model": EMBEDDING_MODEL,
    "embedding_batch_size": EMBEDDING_BATCH_SIZE,
    "normalize_embeddings": EMBEDDING_NORMALIZE,
    "random_state": CV_SEED,
    "use_pos": False,
}

BUILDER_CONFIG = {
    "preprocessor": PREPROCESSOR_PARAMS,
    "vectorizer": BUILDER_VECTORIZER_PARAMS,
}

CLASSICAL_BUILDER_CONFIG = {
    "preprocessor": {**PREPROCESSOR_PARAMS, "columns": TEXT_COLUMNS, "lowercase": True},
    "vectorizer": {**VECTORIZER_PARAMS, "random_state": CV_SEED},
}

# ── Nombres de salida ────────────────────────────────────────────────────────
CORPUS_SPLITS = {"train": TRAIN_CSV, "test": TEST_CSV}

# ── Rutas derivadas ──────────────────────────────────────────────────────────
def translation_paths(split: str, tag: str = TRANSLATION_TAG) -> tuple[Path, Path]:
    """Devuelve ``(origen parcial, salida completada)`` para ``train`` o ``test``.

    El origen es el corpus archivado con ``gemma3:4b``; la salida es el CSV
    completado al 100 % de inglés que consume el pipeline.
    """
    if split not in CORPUS_SPLITS:
        raise ValueError(f"Partición no válida: {split!r}. Usa train o test.")
    source = TRANSLATION_CORPUS_DIR / f"{split}_gemma3_4b.csv"
    output = TRANSLATIONS_DIR / f"{split}_gemma3_4b_{tag}.csv"
    return source, output
