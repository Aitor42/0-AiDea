import json

import pandas as pd
import pytest

from experiments.scripts.compare_ollama import compare
from nli_project.translation.ollama import (
    OllamaTranslator,
    load_translations,
    translate_dataframe,
    translate_file,
)


class RecordingTranslator:
    def __init__(self):
        self.calls = []

    def translate_batch(self, rows, source_language):
        self.calls.append((source_language, [row["id"] for row in rows]))
        return {
            row["id"]: {
                "premise": f"EN: {row['premise']}",
                "hypothesis": f"EN: {row['hypothesis']}",
            }
            for row in rows
        }


@pytest.fixture
def corpus():
    return pd.DataFrame(
        [
            {"id": "en-1", "premise": "An English sentence", "hypothesis": "English", "lang_abv": "en", "label": 1},
            {"id": "es-1", "premise": "Una frase", "hypothesis": "Español", "lang_abv": "es", "label": 0},
            {"id": "es-2", "premise": "Otra frase", "hypothesis": "También español", "lang_abv": "es", "label": 2},
            {"id": "fr-1", "premise": "Une phrase", "hypothesis": "Français", "lang_abv": "fr", "label": 1},
        ]
    )


def test_translation_preserves_rows_labels_and_source_text(corpus):
    translator = RecordingTranslator()
    translated = translate_dataframe(corpus, translator, batch_size=2)

    pd.testing.assert_frame_equal(translated[corpus.columns], corpus)
    assert translated.id.tolist() == corpus.id.tolist()
    assert translated.loc[0, "premise_translated"] == "An English sentence"
    assert translated.loc[1, "premise_translated"] == "EN: Una frase"
    assert translator.calls == [
        ("Spanish", ["es-1", "es-2"]), ("French", ["fr-1"]),
    ]


def test_translation_file_and_alignment_checks(corpus, tmp_path):
    source = tmp_path / "source.csv"
    destination = tmp_path / "translated.csv"
    corpus.to_csv(source, index=False)

    translate_file(source, destination, translator=RecordingTranslator())
    result = load_translations(corpus, destination)
    pd.testing.assert_frame_equal(result[corpus.columns], corpus)

    changed = result.copy()
    changed.loc[0, "premise"] = "Different source"
    changed.to_csv(destination, index=False)
    with pytest.raises(AssertionError, match="Original rows"):
        load_translations(corpus, destination)


def test_translations_must_preserve_english_text(corpus, tmp_path):
    destination = tmp_path / "translated.csv"
    translated = translate_dataframe(corpus, RecordingTranslator())
    translated.loc[0, "premise_translated"] = "Changed English"
    translated.to_csv(destination, index=False)

    with pytest.raises(AssertionError):
        load_translations(corpus, destination)


def test_ollama_translator_builds_chat_request(monkeypatch):
    translator = OllamaTranslator("fake", host="http://localhost:11434/")
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            return json.dumps({
                "message": {"content": json.dumps({"translations": [
                    {"id": "0", "premise": "A sentence", "hypothesis": "A claim"}
                ]})}
            }).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        return Response()

    monkeypatch.setattr("nli_project.translation.ollama.urlopen", fake_urlopen)
    result = translator.translate_batch(
        [{"id": "row-1", "premise": "Una frase", "hypothesis": "Una afirmación"}],
        "Spanish",
    )

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "fake"
    assert result == {"row-1": {"premise": "A sentence", "hypothesis": "A claim"}}


def test_comparator_requires_opt_in_for_missing_translations(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "experiments.scripts.compare_ollama.translate_file",
        lambda *args, **kwargs: pytest.fail("Ollama must be requested explicitly."),
    )
    with pytest.raises(FileNotFoundError, match="generate=True"):
        compare("gemma3:4b", 6, translations=tmp_path / "missing.csv")


def test_comparator_writes_new_runs_with_equal_conditions(tmp_path, synthetic_pairs_small, monkeypatch):
    from experiments.scripts.run_experiment_matrix import DEFAULT_CLASSIFIERS

    frame = synthetic_pairs_small.drop(columns=["premise_processed", "hypothesis_processed"])
    (tmp_path / "experiments/data").mkdir(parents=True)
    (tmp_path / "experiments/results/validation/historical_split").mkdir(parents=True)
    historical = tmp_path / "experiments/results/translation/catboost_holdout"
    historical.mkdir(parents=True)
    frame.to_csv(tmp_path / "experiments/data/train.csv", index=False)
    frame.iloc[:54].to_csv(tmp_path / "experiments/results/validation/historical_split/train.csv", index=False)
    frame.iloc[54:].to_csv(tmp_path / "experiments/results/validation/historical_split/val.csv", index=False)
    translation = tmp_path / "translations.csv"
    translate_dataframe(frame, RecordingTranslator()).to_csv(translation, index=False)

    monkeypatch.setattr("experiments.scripts.compare_ollama.__file__", str(tmp_path / "experiments/scripts/compare_ollama.py"))
    monkeypatch.setattr("nli_project.training.training.SELECT_K_FEATURES", None)
    monkeypatch.setitem(DEFAULT_CLASSIFIERS, "catboost", {"iterations": 2, "thread_count": 1})
    first = compare("gemma3:4b", 6, translations=translation)
    second = compare("gemma3:4b", 6, translations=translation)

    assert first != second
    assert first.parent == second.parent == tmp_path / "experiments/.local/ollama_comparisons"
    assert historical.is_dir()
    metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
    assert not metrics["use_pos_features"] and not metrics["use_relation_features"]
    assert {name: arm["n_val"] for name, arm in metrics["arms"].items()} == {
        "original": 18, "translated": 18,
    }
    predictions = pd.read_csv(first / "predictions.csv", dtype={"id": str})
    assert predictions.id.tolist() == frame.id.iloc[54:].tolist()
