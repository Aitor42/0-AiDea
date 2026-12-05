"""Test de integración: preprocesador real + pipeline + evaluación."""

from __future__ import annotations

import pandas as pd
import pytest

from nli_project.training.training import (
    build_pipeline,
    cross_validate,
)
from nli_project.evaluation.metrics import evaluate_holdout
from nli_project.data.dataset import make_split
from nli_project.preprocessing.preprocessing import preprocess_partition


@pytest.mark.slow
@pytest.mark.e2e
def test_real_preprocessor_and_training_pipeline_end_to_end(
    synthetic_pairs, preprocessor_params, tmp_path
):
    processed = preprocess_partition(
        synthetic_pairs, preprocessor_params
    )

    assert {"premise_processed", "hypothesis_processed", "label"} <= set(
        processed.columns
    )
    assert processed["label"].notna().all()
    assert (processed["lang_abv"] == "en").all()
    assert processed["premise_processed"].map(lambda value: len(value) > 0).all()

    train_df, val_df = make_split(processed, val_size=0.25, seed=42)
    pipeline = build_pipeline(
        {"method": "tfidf", "min_df": 1, "max_features": 5_000},
        classifier_params={"n_estimators": 50, "min_samples_leaf": 1},
        use_pos_features=False,
        select_k=50,
    )

    cv = cross_validate(train_df, pipeline, n_splits=3, seed=42)
    assert cv["summary"]["accuracy_mean"] > 0.4
    assert cv["confusion_matrix"].sum() == len(train_df)

    holdout = evaluate_holdout(pipeline, train_df, val_df)
    assert holdout["accuracy"] > 0.4
    assert holdout["n_val"] == len(val_df)
    assert holdout["confusion_matrix"].sum() == len(val_df)
    assert isinstance(holdout["per_language"], pd.DataFrame)
