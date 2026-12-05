"""Comprueba la caché, la evaluación y la entrega con datos pequeños."""

import json

import numpy as np
import pandas as pd

from nli_project import config, pipeline


def test_prepare_evaluate_and_export_with_small_real_classifiers(tmp_path, monkeypatch):
    train_ids = [f"tr-{index}" for index in range(60)]
    test_ids = [f"te-{index}" for index in range(9)]
    train_labels = np.tile([0, 1, 2], 20)
    train = pd.DataFrame({
        "id": train_ids,
        "premise": [f"premise-{index // 3}" for index in range(60)],
        "hypothesis": [f"hypothesis-{index}" for index in range(60)],
        "lang_abv": ["en", "es"] * 30,
        "label": train_labels,
        "premise_translated": [f"train premise {index}" for index in range(60)],
        "hypothesis_translated": [f"train hypothesis {index}" for index in range(60)],
    })
    test = pd.DataFrame({
        "id": test_ids,
        "premise": [f"test premise-{index // 3}" for index in range(9)],
        "hypothesis": [f"test hypothesis-{index}" for index in range(9)],
        "lang_abv": ["en"] * 9,
        "premise_translated": [f"translated premise {index}" for index in range(9)],
        "hypothesis_translated": [f"translated hypothesis {index}" for index in range(9)],
    })

    monkeypatch.setattr(config, "DEVELOPMENT_SPLIT_DIR", tmp_path / "split")
    config.DEVELOPMENT_SPLIT_DIR.mkdir()
    train[["id", "premise", "hypothesis", "lang_abv", "label"]].to_csv(
        config.DEVELOPMENT_SPLIT_DIR / "train.csv", index=False, lineterminator="\n"
    )

    monkeypatch.setattr(config, "TRANSLATIONS_DIR", tmp_path / "translations")
    monkeypatch.setattr(config, "TRANSLATION_CORPUS_DIR", tmp_path / "corpus")
    split_paths = {}
    for split, frame in (("train", train), ("test", test)):
        source, translated = config.translation_paths(split)
        source.parent.mkdir(exist_ok=True)
        translated.parent.mkdir(exist_ok=True)
        split_paths[split] = tmp_path / f"{split}.csv"
        frame.drop(columns=list(config.TRANSLATED_COLUMNS)).to_csv(split_paths[split], index=False)
        for column in config.TEXT_COLUMNS:
            frame.loc[frame.lang_abv.eq("en"), f"{column}_translated"] = frame[column]
        frame.to_csv(source, index=False)
        frame.to_csv(translated, index=False)
        manifest = {"source_sha256": pipeline.sha256_file(source),
                    "output_sha256": pipeline.sha256_file(translated), "rows": len(frame)}
        translated.with_suffix(".csv.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(config, "CORPUS_SPLITS", split_paths)

    encoding_calls = []

    class SmallEncoder:
        def encode(self, texts, **kwargs):
            encoding_calls.append(kwargs["normalize_embeddings"])
            return np.array([[len(text) / 20, sum(text.encode()) % 10 / 10] for text in texts])

    monkeypatch.setattr(pipeline, "_load_encoder", SmallEncoder)
    cache_dir = tmp_path / "embeddings"
    output_dir = tmp_path / "run"
    sample_path = tmp_path / "sample_submission.csv"
    pd.DataFrame({"id": test_ids, "prediction": [0] * 9}).to_csv(
        sample_path, index=False, lineterminator="\n"
    )
    monkeypatch.setattr(config, "SAMPLE_SUBMISSION_CSV", sample_path)
    monkeypatch.setattr(config, "FINALIST_MODELS", {
        "mlp_small": {"family": "mlp", "params": {"hidden_layer_sizes": (4,), "max_iter": 5, "early_stopping": False}},
        "xgb_small": {"family": "xgboost", "params": {"n_estimators": 2, "max_depth": 2, "n_jobs": 1}},
    })

    train, features, provenance = pipeline.prepare_split("train", cache_dir=cache_dir)
    reloaded_train, reloaded_features, reloaded_provenance = pipeline.prepare_split(
        "train", cache_dir=cache_dir,
    )
    assert encoding_calls == [True, True]
    pd.testing.assert_frame_equal(reloaded_train, train)
    np.testing.assert_array_equal(reloaded_features, features)
    assert reloaded_provenance == provenance

    with monkeypatch.context() as changed:
        changed.setattr(config, "EMBEDDING_NORMALIZE", False)
        pipeline.prepare_split("train", cache_dir=cache_dir)
    assert encoding_calls == [True, True, False, False]

    predictions = pipeline.train_oof(train, features, provenance, output_dir)
    assert predictions["id"].tolist() == train_ids
    assert set(predictions["fold"]) == {1, 2, 3, 4, 5}
    assert predictions["translated_english_encoder"].isin([0, 1, 2]).all()
    run = json.loads((output_dir / "results.json").read_bytes())
    assert run["embeddings"]["device"] == "cpu"
    assert run["environment"]["libraries"]["scikit-learn"]
    with np.load(output_dir / "probabilities.npz") as probabilities:
        vote = np.mean([
            probabilities["mlp_small_probabilities"], probabilities["xgb_small_probabilities"],
        ], axis=0)
        np.testing.assert_array_equal(probabilities["ensemble_probabilities"], vote)
        np.testing.assert_array_equal(vote.argmax(axis=1), predictions["translated_english_encoder"])

    test, test_features, _ = pipeline.prepare_split("test", cache_dir=cache_dir)
    _, saved_test_features, _ = pipeline.prepare_split("test", cache_dir=cache_dir)
    assert encoding_calls == [True, True, False, False, True, True]
    np.testing.assert_array_equal(saved_test_features, test_features)
    assert len(list(cache_dir.glob("*.npz"))) == 3
    submitted = pipeline.generate_submission(train, features, test, test_features, output_dir)
    assert submitted == output_dir / "submission.csv"
    assert pipeline.read_csv(submitted)["id"].tolist() == test_ids
