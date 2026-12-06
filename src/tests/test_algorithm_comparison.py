"""Contratos del script de comparación de algoritmos (sin entrenar)."""

from __future__ import annotations

import pytest
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from experiments.scripts.run_algorithm_comparison import (
    CLASSIFIER_SPECS,
    DEFAULT_CLASSIFIERS,
    comparison_pipelines,
    comparison_rows,
    select_tuned,
    select_winner,
    tuning_rows,
    tuning_grid,
)


def test_default_catalog_covers_old_algorithms_and_boosting():
    assert list(DEFAULT_CLASSIFIERS) == list(CLASSIFIER_SPECS)
    assert {
        "naive_bayes",
        "complement_nb",
        "bernoulli_nb",
        "decision_tree",
        "random_forest",
        "knn",
        "mlp",
        "xgboost",
        "catboost",
        "lightgbm",
    } == set(DEFAULT_CLASSIFIERS)


def test_comparison_pipelines_share_representation_and_use_each_estimator():
    pipelines = comparison_pipelines(
        {"method": "count"}, classifiers=["random_forest", "knn"], select_k=10
    )

    assert list(pipelines) == ["random_forest", "knn"]
    assert pipelines["random_forest"].named_steps["classifier"].n_estimators == 1000
    assert pipelines["knn"].named_steps["classifier"].n_neighbors == 50


def test_comparison_pipelines_reject_unknown_names():
    with pytest.raises(ValueError, match="Clasificador no válido"):
        comparison_pipelines({"method": "count"}, classifiers=["not-real"])


def test_comparison_rows_uses_generic_trainer_and_grouped_folds():
    frame = pd.DataFrame({
        "premise": [f"p{i}" for i in range(12) for _ in range(2)],
        "value": range(24),
        "label": [0, 1] * 12,
    })
    pipeline = Pipeline([
        ("features", FunctionTransformer(validate=False)),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])

    rows = comparison_rows(
        frame,
        {"random_forest": pipeline},
        n_splits=3,
        seed=23,
        group_by_premise=True,
    )

    assert rows[0]["n_splits"] == 3
    assert rows[0]["seed"] == 23
    assert rows[0]["accuracy_mean"] == pytest.approx(0.5)


def test_tuning_rows_evaluates_exact_parameter_configurations(monkeypatch):
    frame = pd.DataFrame({
        "premise": [f"p{i}" for i in range(18)],
        "value": range(18),
        "label": [0, 1, 2] * 6,
    })

    def build_dummy_pipeline(*args, **kwargs):
        from sklearn.dummy import DummyClassifier

        return Pipeline([
            ("features", FunctionTransformer(validate=False)),
            ("classifier", DummyClassifier()),
        ])

    monkeypatch.setattr(
        "experiments.scripts.run_algorithm_comparison.build_pipeline",
        build_dummy_pipeline,
    )
    rows = tuning_rows(
        frame,
        "dummy",
        {"method": "count"},
        grid=[
            {"strategy": "most_frequent"},
            {"strategy": "prior"},
        ],
        n_splits=3,
        seed=5,
        select_k=None,
    )

    assert len(rows) == 2
    assert {row["classifier_params"] for row in rows} == {
        '{"strategy": "most_frequent"}',
        '{"strategy": "prior"}',
    }
    assert all(row["n_splits"] == 3 for row in rows)
    assert all(0 <= row["accuracy_mean"] <= 1 for row in rows)


def test_select_winner_breaks_ties_by_f1_then_name():
    rows = [
        {"classifier": "b", "accuracy_mean": 0.5, "macro_f1_mean": 0.4},
        {"classifier": "a", "accuracy_mean": 0.5, "macro_f1_mean": 0.4},
        {"classifier": "c", "accuracy_mean": 0.5, "macro_f1_mean": 0.45},
    ]

    assert select_winner(rows)["classifier"] == "c"


def test_select_winner_requires_rows():
    with pytest.raises(ValueError):
        select_winner([])


def test_tuning_grid_starts_with_the_baseline_spec():
    grid = tuning_grid("random_forest")

    assert grid[0] == CLASSIFIER_SPECS["random_forest"]
    assert len({repr(sorted(config.items())) for config in grid}) == len(grid)


def test_tuning_grid_for_alias_reuses_naive_bayes_spec():
    assert tuning_grid("multinomial_nb")[0] == CLASSIFIER_SPECS["naive_bayes"]


def test_select_tuned_prefers_higher_accuracy():
    rows = [
        {"classifier_params": '{"a": 1}', "accuracy_mean": 0.4, "macro_f1_mean": 0.4},
        {"classifier_params": '{"a": 2}', "accuracy_mean": 0.6, "macro_f1_mean": 0.5},
    ]

    assert select_tuned(rows)["classifier_params"] == '{"a": 2}'
