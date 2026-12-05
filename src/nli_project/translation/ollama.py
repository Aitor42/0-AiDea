"""Ollama client and helpers for the project's English translations."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from nli_project import config

DEFAULT_MODEL = config.TRANSLATION_MODEL
DEFAULT_BATCH_SIZE = config.TRANSLATION_BATCH_SIZE
TEXT_COLUMNS = config.TEXT_COLUMNS
TRANSLATED_COLUMNS = config.TRANSLATED_COLUMNS

LANGUAGES = {
    "ar": "Arabic", "bg": "Bulgarian", "de": "German", "el": "Greek",
    "es": "Spanish", "fr": "French", "hi": "Hindi", "ru": "Russian",
    "sw": "Swahili", "th": "Thai", "tr": "Turkish", "ur": "Urdu",
    "vi": "Vietnamese", "zh": "Chinese",
}

TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "premise": {"type": "string"},
                    "hypothesis": {"type": "string"},
                },
                "required": ["id", "premise", "hypothesis"],
            },
        }
    },
    "required": ["translations"],
}


class OllamaTranslator:
    """Small client for Ollama's ``/api/chat`` endpoint."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = config.TRANSLATION_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def translate_batch(self, rows: list[dict], source_language: str) -> dict[str, dict[str, str]]:
        numbered_rows = [dict(row, id=str(index)) for index, row in enumerate(rows)]
        prompt = {
            "source_language": source_language,
            "rows": numbered_rows,
        }
        payload = {
            "model": self.model,
            "stream": False,
            "format": TRANSLATION_SCHEMA,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Translate each premise and hypothesis faithfully into English. "
                        "Preserve meaning, negation, named entities, and NLI-relevant details. "
                        "Return one translation for every supplied id without commentary."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
        }
        request = Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=config.TRANSLATION_REQUEST_TIMEOUT) as response:
            content = json.loads(response.read().decode("utf-8"))["message"]["content"]
        items = json.loads(content)["translations"]

        translations = {}
        for item in items:
            index = int(item["id"])
            row = rows[index]
            translations[row["id"]] = {
                column: item[column].strip() for column in TEXT_COLUMNS
            }
        return translations


def translate_dataframe(
    dataframe: pd.DataFrame,
    translator: OllamaTranslator,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pd.DataFrame:
    """Translate non-English pairs, keeping the source rows and columns intact."""
    output = dataframe.copy()
    translations = {}
    non_english = dataframe[dataframe["lang_abv"] != "en"]

    for code, group in non_english.groupby("lang_abv", sort=False):
        rows = group[["id", *TEXT_COLUMNS]].astype({"id": str}).to_dict("records")
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            translations.update(translator.translate_batch(batch, LANGUAGES[code]))

    for source, translated in zip(TEXT_COLUMNS, TRANSLATED_COLUMNS):
        output[translated] = [
            translations[str(identifier)][source] if language != "en" else text
            for identifier, language, text in zip(
                dataframe["id"], dataframe["lang_abv"], dataframe[source]
            )
        ]
    return output


def translate_file(
    input_csv: str | Path,
    output_csv: str | Path,
    *,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    translator: OllamaTranslator | None = None,
) -> Path:
    """Translate a CSV and save the result as another CSV."""
    output_path = Path(output_csv)
    dataframe = pd.read_csv(input_csv, dtype={"id": str}, keep_default_na=False)
    translator = translator or OllamaTranslator(model)
    result = translate_dataframe(dataframe, translator, batch_size=batch_size)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path


def load_translations(source: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Load translations after checking row alignment and English source rows."""
    translated = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    if not translated["id"].is_unique:
        raise ValueError(f"{path}: duplicate IDs.")
    pd.testing.assert_frame_equal(
        source.reset_index(drop=True),
        translated.loc[:, source.columns].reset_index(drop=True),
        obj=f"Original rows in {path}",
    )
    if translated[list(TRANSLATED_COLUMNS)].apply(
        lambda column: column.str.strip().eq("")
    ).any().any():
        raise ValueError(f"{path}: translated texts cannot be empty.")

    english = source["lang_abv"].eq("en").to_numpy()
    expected = source.loc[english, list(TEXT_COLUMNS)].reset_index(drop=True)
    actual = translated.loc[english, list(TRANSLATED_COLUMNS)].copy()
    actual.columns = TEXT_COLUMNS
    pd.testing.assert_frame_equal(expected, actual.reset_index(drop=True))
    return translated
