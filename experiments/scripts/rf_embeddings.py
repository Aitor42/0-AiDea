"""Comparación de TF-IDF y embeddings multilingües con el mismo Random Forest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion

from nli_project.config import HISTORICAL_EMBEDDINGS_DIR
from nli_project.data.dataset import load_train_data, make_split
from nli_project.preprocessing.preprocessing import PREPROCESSING_PARAMS, preprocess_partition
from nli_project.training.training import RANDOM_FOREST_PARAMS, SELECT_K_FEATURES, VECTORIZER_PARAMS
from nli_project.features.pos_features import POSRatioFeatures
from nli_project.features.relation_features import RelationFeatures
from nli_project.features.vectorizer import NLITextVectorizer

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = HISTORICAL_EMBEDDINGS_DIR
RESULTS_PATH_PREFIX = "rf_embeddings_results"
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Configuración del banco RF.
SELECT_K = SELECT_K_FEATURES


def _rf(**overrides):
    params = dict(RANDOM_FOREST_PARAMS, n_jobs=-1, random_state=42)
    params.update(overrides)
    return RandomForestClassifier(**params)


def _metrics(name, model, Xtr, Xva, ytr, yva, english, seconds):
    start = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_seconds = time.perf_counter() - start
    predictions = model.predict(Xva)
    row = {
        "name": name,
        "n_features": int(Xtr.shape[1]),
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


def _load_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    start = time.perf_counter()
    model = SentenceTransformer(model_name)
    print(f"modelo cargado en {time.perf_counter() - start:.1f}s: {model_name}")
    return model


def encode(model, texts, cache_path: Path, prefix: str = "") -> np.ndarray:
    """Codifica textos (normalizados en L2) con caché en disco."""
    if cache_path.exists():
        return np.load(cache_path)
    start = time.perf_counter()
    embeddings = model.encode(
        [prefix + str(text) for text in texts],
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(cache_path, embeddings)
    print(
        f"  {cache_path.name}: {embeddings.shape} en "
        f"{time.perf_counter() - start:.1f}s",
        flush=True,
    )
    return embeddings


def run(model_name=DEFAULT_MODEL, checkpoint: Path | None = None, prefix: str = "",
        cache_only: bool = False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = model_name.replace("/", "__")
    if prefix:
        slug += "__prefix_" + prefix.strip().replace(" ", "_")

    df = load_train_data(ROOT / "experiments/data/train.csv")
    train_df, val_df = make_split(df)
    if cache_only:
        model = _load_model(str(checkpoint) if checkpoint else model_name)
        for split, frame in (("train", train_df), ("val", val_df)):
            for column, suffix in (("premise", "p"), ("hypothesis", "h")):
                encode(model, frame[column], CACHE_DIR / f"{slug}_{split}_{suffix}.npy", prefix)
        return None
    ytr, yva = train_df["label"].to_numpy(), val_df["label"].to_numpy()
    english = val_df["lang_abv"].to_numpy() == "en"

    results = {
        "model": model_name,
        "prefix": prefix,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "rows": [],
    }

    # 1. Referencia: TF-IDF pair_diff + POS + relación + chi2 + RF.
    start = time.perf_counter()
    train_proc = preprocess_partition(train_df, PREPROCESSING_PARAMS)
    val_proc = preprocess_partition(val_df, PREPROCESSING_PARAMS)
    features = FeatureUnion(
        [
            ("text", NLITextVectorizer(**VECTORIZER_PARAMS, random_state=42)),
            ("pos_ratios", POSRatioFeatures(columns=VECTORIZER_PARAMS["columns"])),
            ("relation", RelationFeatures(columns=VECTORIZER_PARAMS["columns"])),
        ]
    )
    features.fit(train_proc)
    Xtr_base = features.transform(train_proc)
    Xva_base = features.transform(val_proc)
    baseline_selector = SelectKBest(chi2, k=SELECT_K).fit(Xtr_base, ytr)
    baseline_row = _metrics(
        "baseline tfidf_pair_diff",
        _rf(),
        baseline_selector.transform(Xtr_base),
        baseline_selector.transform(Xva_base),
        ytr,
        yva,
        english,
        time.perf_counter() - start,
    )
    baseline_row["selection"] = "chi2"
    results["rows"].append(baseline_row)

    # 2. Embeddings de texto crudo (sin lematizar).
    model_start = time.perf_counter()
    model = _load_model(str(checkpoint) if checkpoint else model_name)
    ep_tr = encode(model, train_df["premise"], CACHE_DIR / f"{slug}_train_p.npy", prefix)
    eh_tr = encode(model, train_df["hypothesis"], CACHE_DIR / f"{slug}_train_h.npy", prefix)
    ep_va = encode(model, val_df["premise"], CACHE_DIR / f"{slug}_val_p.npy", prefix)
    eh_va = encode(model, val_df["hypothesis"], CACHE_DIR / f"{slug}_val_h.npy", prefix)
    encode_seconds = time.perf_counter() - model_start
    results["encode_seconds"] = float(round(encode_seconds, 1))
    results["embedding_dim"] = int(ep_tr.shape[1])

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

    for name, (xtr, xva) in variants.items():
        results["rows"].append(
            _metrics(name, _rf(), xtr, xva, ytr, yva, english, encode_seconds)
        )

    # 3. Reducción de dimensión antes del bosque.
    pca = PCA(n_components=200, random_state=42).fit(pair(ep_tr, eh_tr))
    results["rows"].append(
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

    # 4. Diagnóstico: ¿el bosque se queda corto con max_features="sqrt"?
    results["rows"].append(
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

    # 5. Híbrido: TF-IDF + POS + relación + embeddings, selección f_classif
    #    (chi2 no admite valores negativos). 400 features para no dar al bloque
    #    denso más peso del que tendría en el modelo final.
    Xtr_hybrid = sparse.hstack(
        [Xtr_base, sparse.csr_matrix(pair(ep_tr, eh_tr))], format="csr"
    )
    Xva_hybrid = sparse.hstack(
        [Xva_base, sparse.csr_matrix(pair(ep_va, eh_va))], format="csr"
    )
    hybrid = SelectKBest(f_classif, k=400).fit(Xtr_hybrid, ytr)
    results["rows"].append(
        _metrics(
            "hibrido tfidf+emb f_classif400",
            _rf(),
            hybrid.transform(Xtr_hybrid),
            hybrid.transform(Xva_hybrid),
            ytr,
            yva,
            english,
            encode_seconds,
        )
    )

    output = ROOT / "experiments/.local/random_forest/embeddings"
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / f"{RESULTS_PATH_PREFIX}_{slug}.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nresultados: {results_path}")
