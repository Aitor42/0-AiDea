from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import f1_score

from nli_project.data.dataset import LABEL_IDS
from nli_project.training.trainer import (
    GenericNLITrainer,
    _compute_step_metrics,
    dataframe_cv_folds,
)


def test_generic_trainer_evaluates_dataframe_pipeline_and_refits_winner():
    frame = pd.DataFrame({"value": np.arange(30), "label": [0, 1] * 15})
    folds = dataframe_cv_folds(frame, n_splits=3, seed=7)
    pipeline = Pipeline([
        ("identity", FunctionTransformer(validate=False)),
        ("classifier", DummyClassifier()),
    ])

    result = GenericNLITrainer(
        scoring="accuracy", random_state=7, verbose=False
    ).fit(
        pipeline,
        [{"classifier__strategy": "most_frequent"},
         {"classifier__strategy": "prior"}],
        (frame, frame["label"]),
        folds,
    )

    assert result["best_params"] == {"classifier__strategy": "most_frequent"}
    assert result["best_model"].classes_.tolist() == [0, 1]
    assert result["cv_results"].iloc[0]["mean_val_accuracy"] == pytest.approx(0.5)
    fold_metrics = result["cv_results"].iloc[0]["fold_metrics"]
    assert [fold["fold"] for fold in fold_metrics] == [1, 2, 3]
    assert all(fold["n_train"] + fold["n_test"] == len(frame) for fold in fold_metrics)
    assert all(fold["fit_seconds"] >= 0 for fold in fold_metrics)

    fitted = GenericNLITrainer(random_state=19, verbose=False).fit_estimator(
        DummyClassifier(), {"strategy": "most_frequent"},
        (frame[["value"]], frame["label"]),
    )
    assert fitted.random_state == 19
    assert fitted.classes_.tolist() == [0, 1]


def test_dataframe_cv_folds_keep_premises_separated():
    frame = pd.DataFrame({
        "premise": [f"p{i}" for i in range(12) for _ in range(2)],
        "label": [0, 1] * 12,
    })
    folds = dataframe_cv_folds(
        frame, n_splits=3, seed=11, group_by_premise=True
    )

    for (train, _), (validation, _) in folds:
        assert set(train["premise"]).isdisjoint(validation["premise"])


def test_generic_trainer_rejects_empty_folds():
    frame = pd.DataFrame({"value": [1, 2], "label": [0, 1]})
    with pytest.raises(ValueError, match="cv_folds"):
        GenericNLITrainer(verbose=False).fit(
            DummyClassifier(), {}, (frame[["value"]], frame["label"]), []
        )


def test_empty_grid_evaluates_base_model_and_fit_uses_fit_estimator(monkeypatch):
    frame = pd.DataFrame({"value": np.arange(18), "label": [0, 1, 2] * 6})
    folds = dataframe_cv_folds(frame, n_splits=3, seed=4)
    trainer = GenericNLITrainer(scoring="accuracy", verbose=False)
    original_fit_estimator = trainer.fit_estimator
    fit_calls = []

    def record_fit(*args, **kwargs):
        fit_calls.append(1)
        return original_fit_estimator(*args, **kwargs)

    monkeypatch.setattr(trainer, "fit_estimator", record_fit)
    result = trainer.fit(
        DummyClassifier(strategy="most_frequent"),
        {},
        (frame[["value"]], frame["label"]),
        [((train["value"].to_frame(), y_train),
          (validation["value"].to_frame(), y_val))
         for (train, y_train), (validation, y_val) in folds],
    )

    assert len(result["cv_results"]) == 1
    assert result["best_params"] == {}
    assert len(fit_calls) == len(folds) + 1


def test_generic_macro_f1_uses_all_official_labels():
    model = DummyClassifier(strategy="most_frequent").fit([[0], [1]], [0, 1])
    targets = np.array([0, 1])
    predictions = model.predict([[0], [1]])

    metrics = _compute_step_metrics(
        model, [[0], [1]], targets, predictions=predictions
    )

    assert metrics["f1_macro"] == pytest.approx(
        f1_score(
            targets,
            predictions,
            labels=LABEL_IDS,
            average="macro",
            zero_division=0,
        )
    )
