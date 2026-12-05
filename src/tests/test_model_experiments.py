from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from experiments.scripts import model_experiments


def test_run_writes_and_reads_cross_validation_results(tmp_path, monkeypatch):
    train = pd.DataFrame({
        "value": np.arange(30),
        "label": [0, 1, 2] * 10,
    })
    pipeline = Pipeline([
        ("features", FunctionTransformer(validate=False)),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])
    output_path = tmp_path / "naive_bayes.jsonl"
    monkeypatch.setattr(model_experiments, "preprocess_partition", lambda frame, *a, **k: frame)
    monkeypatch.setattr(model_experiments, "build_pipeline", lambda *a, **k: pipeline)
    monkeypatch.setattr(model_experiments, "results_path", lambda _model: output_path)
    monkeypatch.setattr(
        model_experiments,
        "history_path",
        lambda _model: tmp_path / "missing-history.jsonl",
    )

    result = model_experiments.run(
        "smoke", "naive_bayes", train,
        {"n_splits": 3, "seed": 13},
    )
    stored = model_experiments.load_results("naive_bayes")

    assert output_path.is_file()
    assert len(stored) == 1
    assert stored.iloc[0]["name"] == "smoke"
    assert len(stored.iloc[0]["fold_accuracy"]) == 3
    assert len(stored.iloc[0]["fold_macro_f1"]) == 3
    assert result["macro_f1_mean"] == stored.iloc[0]["macro_f1_mean"]
