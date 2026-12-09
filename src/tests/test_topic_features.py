"""Contrato de los CSV enriquecidos del Bloque 2 (topics/topic_modeling.ipynb).

Los usa la integración de las features de tópicos con el clasificador del Bloque 1,
así que se comprueba que conservan las filas originales y que las features son coherentes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SPLITS = ("train", "test")
ALGORITMOS = ("hdbscan", "kmeans")


def leer_traducido(split: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{split}_gemma3_4b_completa.csv", dtype={"id": str}, keep_default_na=False)


def leer_enriquecido(split: str) -> pd.DataFrame:
    # Igual que el Bloque 1 (keep_default_na=False), pero con la distancia de HDBSCAN como número con NaN.
    return pd.read_csv(
        DATA / f"{split}_gemma3_4b_completa_enriched.csv",
        dtype={"id": str},
        keep_default_na=False,
        na_values={"distancia_topicos_hdbscan": [""]},
    )


@pytest.fixture(scope="module")
def csvs() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    faltan = [s for s in SPLITS if not (DATA / f"{s}_gemma3_4b_completa_enriched.csv").is_file()]
    if faltan:
        pytest.skip(f"Faltan los CSV enriquecidos de {faltan}: ejecuta topics/topic_modeling.ipynb")
    return {s: (leer_traducido(s), leer_enriquecido(s)) for s in SPLITS}


def features(original: pd.DataFrame, enriquecido: pd.DataFrame) -> list[str]:
    return [c for c in enriquecido.columns if c not in original.columns and c != "particion"]


@pytest.mark.parametrize("split", SPLITS)
def test_conserva_ids_etiquetas_textos_y_orden(csvs, split):
    original, enriquecido = csvs[split]
    pd.testing.assert_frame_equal(enriquecido[original.columns], original)


def test_train_y_test_tienen_las_mismas_features(csvs):
    (orig_tr, enr_tr), (orig_te, enr_te) = csvs["train"], csvs["test"]
    assert features(orig_tr, enr_tr) == features(orig_te, enr_te)
    cols = features(orig_tr, enr_tr)
    assert (enr_tr[cols].dtypes == enr_te[cols].dtypes).all()
    assert "particion" in enr_tr.columns and "particion" not in enr_te.columns


def test_particion_es_la_del_bloque_1(csvs):
    # Mismo código que project.ipynb: 80/20 estratificado por etiqueta, semilla 42.
    original, enriquecido = csvs["train"]
    desarrollo_idx, holdout_idx = train_test_split(
        np.arange(len(original)), test_size=0.2, stratify=original["label"], random_state=42
    )
    esperado = np.full(len(original), "holdout", dtype=object)
    esperado[desarrollo_idx] = "desarrollo"
    assert enriquecido["particion"].tolist() == esperado.tolist()


@pytest.mark.parametrize("algoritmo", ALGORITMOS)
def test_topicos_de_test_existen_en_train(csvs, algoritmo):
    # Las categorías del one-hot se aprenden en train: test no puede traer tópicos nuevos.
    _, enr_tr = csvs["train"]
    _, enr_te = csvs["test"]
    vistos = set(enr_tr[f"topic_prem_{algoritmo}"]) | set(enr_tr[f"topic_hip_{algoritmo}"])
    assert set(enr_te[f"topic_prem_{algoritmo}"]) | set(enr_te[f"topic_hip_{algoritmo}"]) <= vistos


@pytest.mark.parametrize("split", SPLITS)
def test_hdbscan_distingue_outliers_de_topicos_distintos(csvs, split):
    _, d = csvs[split]
    sin_topico = d["topic_prem_hdbscan"].eq(-1) | d["topic_hip_hdbscan"].eq(-1)
    assert d["sin_topico_hdbscan"].eq(sin_topico.astype(int)).all()
    # La distancia solo falta cuando no hay tópico, y nunca se rellena con 0.
    assert d["distancia_topicos_hdbscan"].isna().equals(sin_topico)
    # "Mismo tópico" exige que ninguno sea outlier, y entonces la distancia es 0.
    mismo = d["mismo_topico_hdbscan"].eq(1)
    assert not (mismo & sin_topico).any()
    assert d.loc[mismo, "distancia_topicos_hdbscan"].eq(0).all()
    # Con los dos tópicos definidos y distintos, la distancia es positiva.
    distintos = ~sin_topico & ~mismo
    assert d.loc[distintos, "distancia_topicos_hdbscan"].gt(0).all()


@pytest.mark.parametrize("split", SPLITS)
def test_kmeans_sin_outliers_ni_vacios(csvs, split):
    _, d = csvs[split]
    cols = ["topic_prem_kmeans", "topic_hip_kmeans", "mismo_topico_kmeans", "distancia_topicos_kmeans"]
    assert d[cols].notna().all().all()
    assert not d["topic_prem_kmeans"].eq(-1).any() and not d["topic_hip_kmeans"].eq(-1).any()
    mismo = d["mismo_topico_kmeans"].eq(1)
    assert mismo.eq(d["topic_prem_kmeans"].eq(d["topic_hip_kmeans"])).all()
    assert d.loc[mismo, "distancia_topicos_kmeans"].eq(0).all()


@pytest.mark.parametrize("split", SPLITS)
def test_distancias_en_rango_y_sin_otros_vacios(csvs, split):
    original, d = csvs[split]
    cols = features(original, d)
    assert d[cols].columns[d[cols].isna().any()].tolist() == ["distancia_topicos_hdbscan"]
    for col in ["distancia_topicos_hdbscan", "distancia_topicos_kmeans", "distancia_semantica"]:
        assert d[col].dropna().between(-1e-6, 2).all(), col
