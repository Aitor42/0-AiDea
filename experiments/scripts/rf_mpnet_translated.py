"""Control de Random Forest con embeddings de texto original y traducido."""

from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from nli_project import config
from nli_project.features.english_embeddings import encode_column
from nli_project.translation.ollama import load_translations

RANDOM_FOREST_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 50,
    "min_samples_leaf": 5,
    "min_samples_split": 5,
    "max_features": "sqrt",
    "criterion": "gini",
}
RESULTS_PATH_PREFIX = "rf_embeddings_results"


def make_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Replica ``training.make_split`` (holdout 20 %, estratificado, seed 42).

    Devuelve además las posiciones de cada partición dentro de ``df`` antes
    de reindexar, necesarias para indexar las matrices cacheadas.
    """
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )
    train_idx = train_df.index.to_numpy()
    val_idx = val_df.index.to_numpy()
    return (
        train_df.copy().reset_index(drop=True),
        val_df.copy().reset_index(drop=True),
        train_idx,
        val_idx,
    )


def _rf(**overrides):
    params = dict(RANDOM_FOREST_PARAMS, n_jobs=-1, random_state=42)
    params.update(overrides)
    return RandomForestClassifier(**params)


def _metrics(name, model, xtr, xva, ytr, yva, english, seconds):
    print(f"  ejecutando {name} …", flush=True)
    start = time.perf_counter()
    model.fit(xtr, ytr)
    fit_seconds = time.perf_counter() - start
    predictions = model.predict(xva)
    row = {
        "name": name,
        "n_features": int(xtr.shape[1]),
        "accuracy": float(accuracy_score(yva, predictions)),
        "f1_macro": float(f1_score(yva, predictions, average="macro")),
        "accuracy_english": float(accuracy_score(yva[english], predictions[english])),
        "accuracy_non_english": float(
            accuracy_score(yva[~english], predictions[~english])
        ),
        "n_english": int(english.sum()),
        "n_non_english": int((~english).sum()),
        "fit_seconds": float(round(fit_seconds, 1)),
        "feature_seconds": float(round(seconds, 1)),
    }
    print(
        f"{name:36s} dims={row['n_features']:5d} "
        f"acc={row['accuracy']:.4f} f1={row['f1_macro']:.4f} "
        f"en={row['accuracy_english']:.4f} "
        f"no-en={row['accuracy_non_english']:.4f} ({fit_seconds:.0f}s)",
        flush=True,
    )
    return row


def run_arm(name: str, column_pair: tuple[str, str], vectors, train_idx, val_idx,
            ytr, yva, english, encode_seconds) -> list[dict]:
    """Ejecuta las variantes de pares para un brazo de columnas de texto."""
    print(f"\nbrazo {name}: columnas {column_pair[0]} / {column_pair[1]}", flush=True)
    ep_tr, eh_tr = vectors[column_pair[0]][train_idx], vectors[column_pair[1]][train_idx]
    ep_va, eh_va = vectors[column_pair[0]][val_idx], vectors[column_pair[1]][val_idx]

    def pair(ep, eh):
        return np.hstack([ep, eh])

    def full(ep, eh):
        return np.hstack([ep, eh, np.abs(ep - eh), ep * eh])

    def diff_product(ep, eh):
        return np.hstack([np.abs(ep - eh), ep * eh])

    def pair_cosine(ep, eh):
        return np.hstack([ep, eh, (ep * eh).sum(axis=1, keepdims=True)])

    variants = {
        "emb concat [p,h]": (pair(ep_tr, eh_tr), pair(ep_va, eh_va)),
        "emb full [p,h,|d|,p*h]": (full(ep_tr, eh_tr), full(ep_va, eh_va)),
        "emb diff+product": (
            diff_product(ep_tr, eh_tr),
            diff_product(ep_va, eh_va),
        ),
        "emb concat + cosine": (
            pair_cosine(ep_tr, eh_tr),
            pair_cosine(ep_va, eh_va),
        ),
    }
    rows = [
        _metrics(name_variant, _rf(), xtr, xva, ytr, yva, english, encode_seconds)
        for name_variant, (xtr, xva) in variants.items()
    ]

    pca = PCA(n_components=200, random_state=42).fit(pair(ep_tr, eh_tr))
    rows.append(
        _metrics(
            "emb concat + PCA200",
            _rf(),
            pca.transform(pair(ep_tr, eh_tr)),
            pca.transform(pair(ep_va, eh_va)),
            ytr,
            yva,
            english,
            encode_seconds,
        )
    )
    rows.append(
        _metrics(
            "emb full + RF max_features=0.1",
            _rf(max_features=0.1),
            full(ep_tr, eh_tr),
            full(ep_va, eh_va),
            ytr,
            yva,
            english,
            encode_seconds,
        )
    )
    return rows


def run(output_dir: Path, model_name: str = config.EMBEDDING_MODEL, tag: str = "") -> None:
    """Ejecuta los dos brazos del holdout con las traducciones seleccionadas."""
    import torch
    from sentence_transformers import SentenceTransformer

    suffix = f"_{tag}" if tag else ""
    slug = model_name.replace("/", "__")
    translation_path = (
        config.TRANSLATIONS_DIR / f"train_gemma3_4b_{tag}.csv"
        if tag else config.TRANSLATION_CORPUS_DIR / "train_gemma3_4b.csv"
    )
    translation_sha256 = hashlib.sha256(translation_path.read_bytes()).hexdigest()

    official = pd.read_csv(config.TRAIN_CSV, dtype={"id": str}, keep_default_na=False)
    dataframe = load_translations(official, translation_path)
    train_df, val_df, train_idx, val_idx = make_split(dataframe)
    ytr, yva = train_df["label"].to_numpy(), val_df["label"].to_numpy()
    english = val_df["lang_abv"].to_numpy() == "en"

    start = time.perf_counter()
    torch.set_num_threads(config.EMBEDDING_THREADS)
    encoder = SentenceTransformer(model_name, device="cpu")
    vectors = {
        column: encode_column(encoder, dataframe[column])
        for column in (*config.TEXT_COLUMNS, *config.TRANSLATED_COLUMNS)
    }
    encode_seconds = time.perf_counter() - start

    results = {
        "model": model_name,
        "protocol": "rf_embeddings.py (holdout 20 %, seed 42) sobre texto traducido",
        "translations": "experiments/results/translation/corpus/train_gemma3_4b.csv"
        + (f" (completada: train_gemma3_4b_{tag}.csv)" if tag else ""),
        "translation_tag": tag or None,
        "translation_sha256": translation_sha256,
        "baseline_reference": {
            "name": "baseline tfidf_pair_diff",
            "source": "experiments/results/random_forest/embeddings/rf_embeddings_results_sentence-transformers__paraphrase-multilingual-MiniLM-L12-v2.json",
            "accuracy": 0.5206270627062707,
            "f1_macro": 0.5192917377451053,
        },
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "embedding_dim": int(vectors["premise"].shape[1]),
    }
    for arm, columns in (
        ("translated", ("premise_translated", "hypothesis_translated")),
        ("original", ("premise", "hypothesis")),
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / f"{RESULTS_PATH_PREFIX}_{slug}__{arm}{suffix}.json"
        arm_results = run_arm(arm, columns, vectors, train_idx, val_idx,
                              ytr, yva, english, encode_seconds)
        results["rows"] = arm_results
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nresultados de {arm}: {results_path}\n", flush=True)
