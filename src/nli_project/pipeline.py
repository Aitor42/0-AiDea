"""Entrenamiento y entrega del voto MPNet desde el cuaderno."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from nli_project import config
from nli_project.features.english_embeddings import encode_column
from nli_project.features.minilm import full_features
from nli_project.models.classifiers import build_classifier
from nli_project.submission.csv_output import write_submission
from nli_project.training.trainer import GenericNLITrainer
from nli_project.translation.ollama import load_translations


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"id": str}, keep_default_na=False)


def _load_encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(config.EMBEDDING_THREADS)
    return SentenceTransformer(
        config.EMBEDDING_MODEL,
        revision=config.EMBEDDING_MODEL_REVISION,
        device="cpu",
    )


def prepare_split(
    split: str,
    *,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Prepara train o test y devuelve filas, rasgos del par y procedencia.

    La caché es opcional. Si se indica un directorio, se guarda un archivo
    con las dos matrices de embeddings. Solo se reutiliza para la misma
    traducción y configuración del encoder.
    """
    _, translation_path = config.translation_paths(split)
    translation_sha256 = sha256_file(translation_path)
    manifest_path = translation_path.with_suffix(".csv.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if translation_sha256 != manifest["output_sha256"]:
        raise ValueError(f"La traducción no coincide con su manifiesto: {translation_path}")

    source = read_csv(config.CORPUS_SPLITS[split])
    frame = load_translations(source, translation_path)
    provenance = {
        "translation_sha256": translation_sha256,
        "encoder": config.EMBEDDING_MODEL,
        "encoder_revision": config.EMBEDDING_MODEL_REVISION,
        "device": "cpu",
        "normalize_embeddings": config.EMBEDDING_NORMALIZE,
        "batch_size": config.EMBEDDING_BATCH_SIZE,
        "threads": config.EMBEDDING_THREADS,
    }

    # La huella de la traducción incluye el contenido y el orden de las filas.
    cache_path = None
    if cache_dir is not None:
        cache_key = json.dumps(provenance, sort_keys=True).encode("utf-8")
        fingerprint = hashlib.sha256(cache_key).hexdigest()
        cache_path = cache_dir / f"{split}-{fingerprint}.npz"

    premise_column, hypothesis_column = config.TRANSLATED_COLUMNS
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            premise = cached["premise"]
            hypothesis = cached["hypothesis"]
    else:
        encoder = _load_encoder()
        premise = encode_column(encoder, frame[premise_column])
        hypothesis = encode_column(encoder, frame[hypothesis_column])

        if cache_path is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, premise=premise, hypothesis=hypothesis)

    if len(premise) != len(frame) or len(hypothesis) != len(frame):
        raise ValueError("Los embeddings deben corresponder a todas las filas.")

    return frame, full_features(premise, hypothesis), provenance


def development_folds(development: pd.DataFrame) -> list:
    """Estratifica las clases agrupando por la premisa original."""
    splitter = StratifiedGroupKFold(
        config.CV_N_SPLITS,
        shuffle=True,
        random_state=config.CV_SEED,
    )
    labels = development["label"]
    groups = development[config.CV_GROUP_COLUMN]
    return list(splitter.split(development, labels, groups))


def _fit_predict(
    model_name: str,
    features: np.ndarray,
    labels: np.ndarray,
    validation: np.ndarray,
) -> np.ndarray:
    """Ajusta un clasificador y devuelve probabilidades en el orden 0, 1, 2."""
    spec = config.FINALIST_MODELS[model_name]
    estimator = build_classifier(
        spec["family"],
        random_state=config.CV_SEED,
        **spec["params"],
    )
    trainer = GenericNLITrainer(
        scoring=config.TRAINER_SCORING,
        random_state=config.CV_SEED,
        verbose=False,
    )

    fitted = trainer.fit_estimator(estimator, {}, (features, labels))
    np.testing.assert_array_equal(fitted.classes_, [0, 1, 2])
    return fitted.predict_proba(validation)


def train_oof(
    train: pd.DataFrame,
    train_features: np.ndarray,
    provenance: dict,
    output_dir: Path,
) -> pd.DataFrame:
    """Evalúa MLP, XGBoost y su voto en los cinco folds de desarrollo.

    Recibe las filas y rasgos del train oficial, junto con la procedencia de
    los embeddings. Guarda predicciones, probabilidades y métricas en
    `output_dir` y devuelve una predicción fuera de muestra por ID y modelo.
    """
    split_path = config.DEVELOPMENT_SPLIT_DIR / "train.csv"
    development = read_csv(split_path)
    if not development["id"].is_unique:
        raise ValueError("IDs duplicados en el conjunto de desarrollo.")
    # Los rasgos siguen el orden de train; la evaluación sigue el de desarrollo.
    positions = pd.Index(train["id"]).get_indexer(development["id"])
    if (positions < 0).any():
        raise ValueError("Faltan IDs de desarrollo en el train traducido.")

    features = train_features[positions]
    labels = development["label"].to_numpy(dtype=int)
    aligned_columns = ["id", "label", "premise", "lang_abv"]
    pd.testing.assert_frame_equal(
        train.iloc[positions][aligned_columns].reset_index(drop=True),
        development[aligned_columns].reset_index(drop=True),
    )
    predictions = development[["id", "label", "lang_abv"]].copy()
    folds = development_folds(development)
    fold_ids = np.empty(len(labels), dtype=int)
    probabilities = {
        model_name: np.empty((len(labels), 3), dtype=np.float64)
        for model_name in config.FINALIST_MODELS
    }

    with threadpool_limits(limits=config.EMBEDDING_THREADS):
        for fold, (fit_rows, validation_rows) in enumerate(folds, start=1):
            print(f"Fold {fold}/{len(folds)}", flush=True)
            fold_ids[validation_rows] = fold

            # Cada fila recibe probabilidades de un modelo que no la vio al ajustar.
            for model_name, values in probabilities.items():
                values[validation_rows] = _fit_predict(
                    model_name,
                    features[fit_rows],
                    labels[fit_rows],
                    features[validation_rows],
                )

    vote = np.mean(list(probabilities.values()), axis=0)

    predictions["fold"] = fold_ids
    predictions["translated_english_encoder"] = vote.argmax(axis=1)
    for model_name, values in probabilities.items():
        predictions[f"{model_name}_pred"] = values.argmax(axis=1)

    guesses = predictions["translated_english_encoder"]
    english = predictions["lang_abv"].eq("en")
    scores = {
        "accuracy": accuracy_score(labels, guesses),
        "macro_f1": f1_score(labels, guesses, average="macro"),
        "accuracy_en": accuracy_score(labels[english], guesses[english]),
        "accuracy_non_en": accuracy_score(labels[~english], guesses[~english]),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    np.savez_compressed(
        output_dir / "probabilities.npz",
        ensemble_probabilities=vote,
        **{f"{name}_probabilities": values for name, values in probabilities.items()},
    )
    results = {
        "encoder": config.EMBEDDING_MODEL,
        "embeddings": provenance,
        "development_split_sha256": sha256_file(split_path),
        "seed": config.CV_SEED,
        "folds": len(folds),
        "group_column": config.CV_GROUP_COLUMN,
        "models": config.FINALIST_MODELS,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "libraries": {
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "xgboost",
                    "torch",
                    "sentence-transformers",
                    "transformers",
                )
            },
        },
        "scores": scores,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )
    return predictions


def write_vote_submission(
    sample_path: Path,
    ids,
    predictions,
    output_path: Path,
) -> pd.DataFrame:
    """Comprueba el orden oficial de test antes de escribir el CSV."""
    sample = read_csv(sample_path)
    if sample.columns.tolist() != ["id", "prediction"]:
        raise ValueError("La plantilla debe tener las columnas id,prediction.")
    ids = list(ids)
    if not sample["id"].is_unique or sample["id"].tolist() != ids:
        raise ValueError("Los IDs de test no coinciden con el orden de la plantilla.")
    return write_submission(ids, predictions, output_path)


def generate_submission(
    train: pd.DataFrame,
    train_features: np.ndarray,
    test: pd.DataFrame,
    test_features: np.ndarray,
    output_dir: Path,
) -> Path:
    """Ajusta ambos clasificadores con todo el train oficial y predice test.

    Las matrices deben seguir el orden de sus tablas. Escribe y devuelve
    la ruta de submission.csv tras comprobar los IDs contra la plantilla.
    """
    labels = train["label"].to_numpy(dtype=int)
    with threadpool_limits(limits=config.EMBEDDING_THREADS):
        probabilities = []
        for model_name in config.FINALIST_MODELS:
            print(f"Ajuste final: {model_name}", flush=True)
            model_probabilities = _fit_predict(
                model_name,
                train_features,
                labels,
                test_features,
            )
            probabilities.append(model_probabilities)

    predictions = np.mean(probabilities, axis=0, dtype=np.float64).argmax(axis=1)
    path = output_dir / "submission.csv"
    write_vote_submission(config.SAMPLE_SUBMISSION_CSV, test["id"], predictions, path)
    return path
