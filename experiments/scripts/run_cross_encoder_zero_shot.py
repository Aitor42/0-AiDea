"""Predicción de test con un cross-encoder NLI zero-shot.

Aplica ``cross-encoder/nli-deberta-v3-small`` (SNLI + MultiNLI) directamente a
los pares (premisa, hipótesis) traducidos con ``gemma3:4b`` y escribe la
submission de Kaggle con el esquema oficial.

No se entrena nada: el modelo se usa en inferencia. El reparto de etiquetas del
checkpoint es ``{0: contradiction, 1: entailment, 2: neutral}`` y aquí se
reordena a ``{0: entailment, 1: neutral, 2: contradiction}`` para que coincida
con ``nli_project.data.dataset.LABEL_NAMES``.

Salidas (bajo ``experiments/submissions/cross_encoder_zero_shot/``):
    submission.csv      esquema ``id,prediction``
    probabilities.npz   probabilidades por clase, alineadas con el orden de test
    manifest.json       modelo, revisión, hashes y distribución de etiquetas
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nli_project import config
from nli_project.data.dataset import LABEL_NAMES
from nli_project.submission.csv_output import write_submission

MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
OUTPUT_DIR = config.SUBMISSIONS_DIR / "cross_encoder_zero_shot"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _label_order(id2label: dict) -> list[int]:
    """Devuelve los índices del checkpoint en el orden LABEL_NAMES."""
    order = []
    for name in (LABEL_NAMES[i] for i in sorted(LABEL_NAMES)):
        matches = [
            int(index)
            for index, label in id2label.items()
            if str(label).strip().lower() == name
        ]
        if not matches:
            raise ValueError(f"Etiqueta {name!r} ausente en el checkpoint: {id2label}")
        order.append(matches[0])
    return order


def _load_translated(split: str) -> pd.DataFrame:
    """Lee el CSV de traducción completado.

    El corpus original de la competición (``experiments/data/*.csv``) no se
    distribuye con el repositorio. Este modelo solo necesita ``id`` y las dos
    columnas traducidas, que el CSV completado ya contiene, así que se lee
    directamente y se valida su esquema.
    """
    _, output = config.translation_paths(split, config.TRANSLATION_TAG)
    if not output.exists():
        raise FileNotFoundError(
            f"Falta el corpus traducido {output}. Genera la traducción con "
            "nli_project.translation.ollama antes de predecir."
        )
    frame = pd.read_csv(output, dtype={"id": str}, keep_default_na=False)
    expected = {"id", *config.TRANSLATED_COLUMNS}
    missing = expected - set(frame.columns)
    if missing:
        raise ValueError(f"Columnas ausentes en {output}: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"IDs duplicados en {output}")
    return frame


def predict(split: str = "test", batch_size: int = 32) -> None:
    from sentence_transformers import CrossEncoder

    translated = _load_translated(split)
    pairs = list(
        zip(
            translated[config.TRANSLATED_COLUMNS[0]].astype(str),
            translated[config.TRANSLATED_COLUMNS[1]].astype(str),
        )
    )
    print(f"{split}: {len(pairs)} pares", flush=True)

    encoder = CrossEncoder(MODEL_NAME, max_length=256, device="cpu")
    id2label = {int(k): v for k, v in encoder.model.config.id2label.items()}
    order = _label_order(id2label)
    print(f"id2label={id2label} | orden usado={order}", flush=True)

    start = time.perf_counter()
    raw = encoder.predict(
        pairs, batch_size=batch_size, apply_softmax=True, show_progress_bar=True
    ).astype(np.float32)
    elapsed = time.perf_counter() - start
    print(f"inferencia en {elapsed:.1f}s ({elapsed / len(pairs):.4f}s/par)", flush=True)

    probabilities = raw[:, order]
    predictions = probabilities.argmax(axis=1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "submission.csv"
    frame = write_submission(translated["id"].tolist(), predictions, csv_path)

    np.savez_compressed(
        OUTPUT_DIR / "probabilities.npz",
        ids=translated["id"].to_numpy(),
        probabilities=probabilities,
        labels=np.array([LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]),
    )

    _, translation_csv = config.translation_paths(split, config.TRANSLATION_TAG)
    counts = frame["prediction"].value_counts().sort_index()
    manifest = {
        "model": MODEL_NAME,
        "max_length": 256,
        "device": "cpu",
        "split": split,
        "rows": int(len(frame)),
        "batch_size": batch_size,
        "inference_seconds": round(elapsed, 1),
        "seconds_per_pair": round(elapsed / len(pairs), 4),
        "checkpoint_id2label": {str(k): v for k, v in id2label.items()},
        "label_order": [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)],
        "translation_csv": str(translation_csv),
        "translation_sha256": sha256_file(translation_csv),
        "submission_sha256": sha256_file(csv_path),
        "prediction_distribution": {
            LABEL_NAMES[int(k)]: int(v) for k, v in counts.items()
        },
        "mean_confidence": float(probabilities.max(axis=1).mean()),
    }
    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    print(f"Escrito {csv_path}", flush=True)
