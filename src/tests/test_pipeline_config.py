"""Contratos de la configuración central y del pipeline de entrega."""

from __future__ import annotations

import json

import pandas as pd

from nli_project import config, pipeline


def test_project_paths_exist():
    assert config.PROJECT_ROOT.is_dir()
    assert config.TRAIN_CSV.is_file()
    assert config.TEST_CSV.is_file()
    assert config.SAMPLE_SUBMISSION_CSV.is_file()


def test_translation_paths_match_published_layout():
    source, output = config.translation_paths("train")
    assert source == config.TRANSLATION_CORPUS_DIR / "train_gemma3_4b.csv"
    assert output == config.TRANSLATIONS_DIR / "train_gemma3_4b_completa.csv"

    source, output = config.translation_paths("test", tag="otra")
    assert source.name == "test_gemma3_4b.csv"
    assert output.name == "test_gemma3_4b_otra.csv"


def test_finalists_are_mlp_and_xgboost_on_cpu():
    configs = {name: spec["params"] for name, spec in config.FINALIST_MODELS.items()}
    assert list(configs) == ["mlp_256_alpha0.0003", "xgb_d3_500"]
    assert config.FINALIST_MODELS["mlp_256_alpha0.0003"]["family"] == "mlp"
    assert config.FINALIST_MODELS["xgb_d3_500"]["family"] == "xgboost"
    assert configs["xgb_d3_500"]["device"] == "cpu"
    assert configs["mlp_256_alpha0.0003"]["hidden_layer_sizes"] == (256,)


def test_finalist_configs_match_the_minilm_manifest():
    """La configuración central no debe divergir del manifiesto de referencia."""
    manifest = json.loads(config.MINILM_MANIFEST.read_text(encoding="utf-8"))
    for tag, spec in config.FINALIST_MODELS.items():
        reference = manifest["configs"][tag]
        for key, value in spec["params"].items():
            if key == "device":
                continue  # el manifiesto guarda CUDA; aquí se fuerza CPU
            if isinstance(value, tuple):
                value = list(value)  # JSON serializa las tuplas como listas
            assert reference[key] == value, f"{tag}.{key} diverge del manifiesto"


def test_development_folds_match_the_archived_ids():
    development = pipeline.read_csv(config.DEVELOPMENT_SPLIT_DIR / "train.csv")
    reference = pipeline.read_csv(
        config.ARTIFACTS_DIR / "mpnet_translation_run42_completa" / "predictions.csv"
    ).set_index("id")

    for fold, (fit, validation) in enumerate(pipeline.development_folds(development), start=1):
        fit_rows = development.iloc[fit]
        validation_rows = development.iloc[validation]
        assert set(fit_rows["premise"]).isdisjoint(validation_rows["premise"])
        expected = reference.loc[reference["fold"] == fold, "label"]
        pd.testing.assert_series_equal(
            validation_rows.set_index("id")["label"].sort_index(), expected.sort_index(),
        )


def test_translated_builder_keeps_rows_in_all_original_languages():
    import pandas as pd

    from nli_project.data.builder import NLIDatasetBuilder

    data = pd.DataFrame({
        "lang_abv": ["en", "es", "fr"],
        "premise_translated": ["a dog", "a cat", "an animal"],
        "hypothesis_translated": ["an animal", "a dog", "a cat"],
    })
    builder = NLIDatasetBuilder.from_config({"vectorizer": {"method": "count", "min_df": 1}})
    assert builder.build_dataset(data).shape[0] == len(data)
