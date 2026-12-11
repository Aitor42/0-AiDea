"""Opción ``topic_features`` de NLITextVectorizer (Bloque 2).

Comprueba que por defecto la salida no cambia y que, activada, añade detrás de los
embeddings las features de tópicos con lo aprendido solo en ``fit``. El codificador se
sustituye por uno falso para no descargar MPNet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nli_project.features import vectorizer as vectorizer_module
from nli_project.features.vectorizer import NLITextVectorizer, TOPIC_FEATURE_SETS

COLUMNS = ("premise_processed", "hypothesis_processed")


class FakeEncoder:
    """Vectores deterministas de 3 dimensiones a partir del texto."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        vectors = np.array([[len(t), t.count("a") + 1, t.count("e") + 1] for t in texts], dtype=np.float32)
        if kwargs.get("normalize_embeddings"):
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


@pytest.fixture(autouse=True)
def fake_encoder(monkeypatch):
    monkeypatch.setattr(vectorizer_module, "SentenceTransformer", FakeEncoder)


def pairs(topics_prem, topics_hip, distances, sin_topico):
    n = len(topics_prem)
    return pd.DataFrame({
        "premise_processed": [f"a premise number {i}" for i in range(n)],
        "hypothesis_processed": [f"the hypothesis {'e' * i}" for i in range(n)],
        "topic_prem_hdbscan": topics_prem,
        "topic_hip_hdbscan": topics_hip,
        "distancia_topicos_hdbscan": distances,
        "sin_topico_hdbscan": sin_topico,
        "topic_prem_kmeans": [t + 1 for t in topics_prem],
        "topic_hip_kmeans": [t + 1 for t in topics_hip],
        "distancia_topicos_kmeans": [0.0, 0.2, 0.4, 0.6][:n],
        "distancia_semantica": [0.1, 0.3, 0.5, 0.7][:n],
    })


def expected_embeddings(df):
    enc = FakeEncoder()
    ep = enc.encode(list(df.premise_processed), normalize_embeddings=True)
    eh = enc.encode(list(df.hypothesis_processed), normalize_embeddings=True)
    return np.hstack([ep, eh, np.abs(ep - eh), ep * eh]).astype(np.float32)


TRAIN = pairs([0, 1, -1, 1], [0, 2, 1, -1], [0.0, 0.4, np.nan, np.nan], [0, 0, 1, 1])


def test_por_defecto_la_salida_es_la_de_siempre():
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings")
    out = vec.fit_transform(TRAIN)
    np.testing.assert_array_equal(out, expected_embeddings(TRAIN))
    assert out.dtype == np.float32
    assert not hasattr(vec, "topic_feature_names_")
    # Sin la opción no hace falta ninguna columna de tópicos.
    solo_texto = TRAIN[list(COLUMNS)]
    np.testing.assert_array_equal(vec.transform(solo_texto), expected_embeddings(solo_texto))


def test_hdbscan_one_hot_y_mediana_aprendidos_en_fit():
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings", topic_features=("hdbscan",))
    out = vec.fit_transform(TRAIN)
    base = expected_embeddings(TRAIN)
    np.testing.assert_array_equal(out[:, :base.shape[1]], base)

    categorias = [-1, 0, 1, 2]   # unión de los tópicos de premisa e hipótesis vistos en fit
    assert vec.topic_feature_names_ == (
        [f"topic_prem_hdbscan={k}" for k in categorias] + [f"topic_hip_hdbscan={k}" for k in categorias]
        + ["distancia_topicos_hdbscan", "sin_topico_hdbscan"])
    extra = out[:, base.shape[1]:]
    assert extra.shape == (4, 10)
    np.testing.assert_array_equal(extra[1, :4], [0, 0, 1, 0])     # premisa en T1
    np.testing.assert_array_equal(extra[1, 4:8], [0, 0, 0, 1])    # hipótesis en T2
    np.testing.assert_array_equal(extra[2, :4], [1, 0, 0, 0])     # premisa outlier (-1)
    # Distancia vacía -> mediana de las definidas en fit (0,0 y 0,4 -> 0,2), nunca 0 a ciegas.
    np.testing.assert_allclose(extra[:, 8], [0.0, 0.4, 0.2, 0.2])
    np.testing.assert_array_equal(extra[:, 9], [0, 0, 1, 1])


def test_transform_usa_solo_lo_aprendido_en_fit():
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings", topic_features="hdbscan").fit(TRAIN)
    nuevo = pairs([7], [0], [np.nan], [1])   # tópico 7 no visto en fit
    extra = vec.transform(nuevo)[:, -10:]
    np.testing.assert_array_equal(extra[0, :4], [0, 0, 0, 0])     # categoría nueva: todo ceros
    np.testing.assert_allclose(extra[0, 8], 0.2)                   # mediana de fit, no de transform


def test_celdas_vacias_como_texto_se_leen_como_vacias():
    # Así llega la columna si el CSV se lee con keep_default_na=False y sin na_values.
    df = TRAIN.assign(distancia_topicos_hdbscan=["0.0", "0.4", "", ""])
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings", topic_features=("hdbscan",))
    np.testing.assert_allclose(vec.fit_transform(df)[:, -2], [0.0, 0.4, 0.2, 0.2])


def test_varios_conjuntos_en_orden():
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings", topic_features=("kmeans", "semantica"))
    out = vec.fit_transform(TRAIN)
    categorias = [0, 1, 2, 3]
    assert vec.topic_feature_names_ == (
        [f"topic_prem_kmeans={k}" for k in categorias] + [f"topic_hip_kmeans={k}" for k in categorias]
        + ["distancia_topicos_kmeans", "distancia_semantica"])
    np.testing.assert_allclose(out[:, -1], TRAIN.distancia_semantica)
    np.testing.assert_allclose(out[:, -2], TRAIN.distancia_topicos_kmeans)
    assert not np.isnan(out).any()


@pytest.mark.parametrize("kwargs, mensaje", [
    ({"method": "tfidf", "topic_features": ("kmeans",)}, "solo se puede usar"),
    ({"method": "embeddings", "topic_features": ("lda",)}, "no válido"),
    ({"method": "embeddings", "topic_features": ()}, "no válido"),
])
def test_opciones_no_validas(kwargs, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        NLITextVectorizer(columns=COLUMNS, **kwargs).fit(TRAIN)


def test_faltan_columnas_de_topicos():
    vec = NLITextVectorizer(columns=COLUMNS, method="embeddings", topic_features=("hdbscan",))
    with pytest.raises(ValueError, match="Faltan columnas de tópicos"):
        vec.fit(TRAIN.drop(columns="sin_topico_hdbscan"))


def test_los_conjuntos_no_incluyen_mismo_topico():
    columnas = {c for s in TOPIC_FEATURE_SETS.values() for kind in s.values() for c in kind}
    assert not any(c.startswith("mismo_topico") for c in columnas)


def test_funciona_a_traves_del_builder_del_bloque_1():
    """El preprocesado conserva las columnas de tópicos y llegan al vectorizador."""
    from nli_project.data.builder import NLIDatasetBuilder

    df = TRAIN.drop(columns=list(COLUMNS)).assign(
        premise_translated=TRAIN.premise_processed, hypothesis_translated=TRAIN.hypothesis_processed,
        lang_abv="en")
    params = {"columns": ("premise_translated", "hypothesis_translated"), "language": "en",
              "language_column": "lang_abv", "tokenizer": "whitespace", "stopword_method": "none",
              "reduction": "none", "use_pos": False}
    sin = NLIDatasetBuilder(params, {"method": "embeddings"}).build_dataset(df, mode="train")
    con_builder = NLIDatasetBuilder(params, {"method": "embeddings", "topic_features": ("hdbscan", "semantica")})
    con = con_builder.build_dataset(df, mode="train")
    assert con.shape == (4, sin.shape[1] + 11)
    np.testing.assert_array_equal(con[:, :sin.shape[1]], sin)
    np.testing.assert_array_equal(con_builder.build_dataset(df, mode="val"), con)
