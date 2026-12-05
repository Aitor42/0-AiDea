"""Codificación de textos para MPNet y el estudio de encoders en inglés."""

import numpy as np
import pandas as pd

from nli_project import config


def encode_column(encoder, texts: pd.Series) -> np.ndarray:
    """Codifica los textos distintos y reconstruye el orden de las filas."""
    positions, unique = pd.factorize(texts)
    vectors = encoder.encode(
        unique.tolist(),
        batch_size=config.EMBEDDING_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=config.EMBEDDING_NORMALIZE,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype=np.float32)[positions]
