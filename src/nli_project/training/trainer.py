"""Entrena clasificadores NLI con un grid y particiones ya vectorizadas.

El código que llama al trainer prepara los datos. Este módulo compara las
configuraciones del estimador sobre los mismos folds y reajusta la ganadora.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.validation import check_consistent_length
from nli_project.data.dataset import LABEL_IDS


# X es la matriz devuelta por el builder e y contiene las etiquetas en el mismo orden.
# La matriz puede ser densa o dispersa, según el estimador que la reciba.
Dataset = tuple[Any, Any]
METRICS = ("accuracy", "f1_macro", "f1_weighted", "log_loss")


def dataframe_cv_folds(
    frame: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 42,
    group_by_premise: bool = False,
) -> list[tuple[Dataset, Dataset]]:
    """Prepara folds estratificados para ajustar el pipeline dentro de cada fold."""
    labels = frame["label"]
    if group_by_premise:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed
        )
        splits = splitter.split(frame, labels, groups=frame["premise"])
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(frame, labels)
    return [
        ((frame.iloc[train_idx], labels.iloc[train_idx]),
         (frame.iloc[val_idx], labels.iloc[val_idx]))
        for train_idx, val_idx in splits
    ]


def _compute_step_metrics(model, X, y_true, predictions=None) -> dict[str, float]:
    """Mide el rendimiento de un modelo ajustado sobre un dataset.

    F1 macro da el mismo peso a cada clase. F1 ponderado usa su número de
    muestras. Log loss queda en NaN cuando faltan probabilidades o el modelo
    carece de la información de clases necesaria para calcularla.
    """
    y_pred = model.predict(X) if predictions is None else predictions
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABEL_IDS,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "log_loss": np.nan,
    }
    if hasattr(model, "predict_proba"):
        classes = np.asarray(model.classes_)
        # El fold puede contener una sola clase observada. Las clases del modelo
        # permiten calcular la pérdida si conoce todas las etiquetas del fold.
        if len(classes) >= 2 and np.isin(y_true, classes).all():
            # Scikit-learn espera las columnas de probabilidad ordenadas por clase.
            order = np.argsort(classes)
            probabilities = model.predict_proba(X)[:, order]
            metrics["log_loss"] = float(
                log_loss(y_true, probabilities, labels=classes[order])
            )
    return metrics


class GenericNLITrainer:
    """Compara configuraciones del mismo estimador sobre folds preparados."""

    def __init__(
        self,
        scoring: str = "f1_macro",
        random_state: int | None = 42,
        verbose: bool = True,
    ):
        """Configura la métrica de selección, la semilla y los mensajes de progreso.

        La semilla se aplica al estimador cuando expone un ``random_state`` sin
        asignar. Quien prepara las particiones fija la semilla del reparto.
        """
        self.scoring = scoring
        self.random_state = random_state
        self.verbose = verbose

    def _new_model(self, base_model, params):
        """Crea un estimador independiente para un fold o para el reajuste final."""
        # El grid puede incluir estimadores, por ejemplo, un paso de un Pipeline.
        # Se clonan junto con el modelo base para evitar compartir estado entre ajustes.
        model = clone(base_model).set_params(**clone(params, safe=False))
        # get_params(deep=True) expone también los parámetros de pasos anidados.
        seeds = {
            name: self.random_state
            for name, value in model.get_params(deep=True).items()
            if name.rsplit("__", 1)[-1] == "random_state" and value is None
        }
        return model.set_params(**seeds)

    def fit_estimator(
        self,
        base_model: Any,
        params: dict[str, Any] | None,
        dataset: Dataset,
    ) -> Any:
        """Clona, configura y ajusta un estimador con los datos indicados."""
        check_consistent_length(*dataset)
        model = self._new_model(base_model, params or {})
        model.fit(*dataset)
        return model

    def fit(
        self,
        base_model: Any,
        param_grid: dict[str, list] | list[dict[str, Any]] | None,
        train_dataset: Dataset,
        cv_folds: Iterable[tuple[Dataset, Dataset]],
        *,
        refit: bool = True,
    ) -> dict[str, Any]:
        """Evalúa un grid de scikit-learn y reajusta el ganador con todo el train.

        Cada dataset es un par ``(X, y)`` con la matriz de ``build_dataset`` y
        sus etiquetas en el mismo orden. Cada elemento de ``cv_folds`` contiene
        ``(train_fold, validation_fold)``. Para un único split se pasa una lista
        con un par. Para el reajuste final, ``train_dataset`` contiene el conjunto
        de entrenamiento completo, vectorizado con su propio builder ajustado.

        Quien llama prepara los splits, ajusta el builder en el train de cada
        fold y construye la validación con ese mismo builder. Las matrices se
        pasan directamente al estimador. Un grid vacío evalúa ``base_model``.
        También se acepta una lista de diccionarios para evaluar combinaciones
        completas sin formar un producto cartesiano.

        ``random_state`` completa las semillas sin asignar del estimador y sus
        pasos. Se conservan las semillas explícitas del modelo y del grid.
        Para elegir por ``log_loss`` se requieren probabilidades y etiquetas
        conocidas por el modelo en todos los folds.

        Con ``refit=False`` se omite el ajuste final. En ese caso
        ``best_model`` y ``train_metrics`` son ``None``.

        Devuelve el modelo reajustado en ``best_model``, los hiperparámetros del
        grid en ``best_params`` y la media de validación ganadora en ``best_cv_score``.
        ``cv_results`` contiene una fila por combinación y ``train_metrics``
        mide el rendimiento del modelo final sobre ``train_dataset``.
        """
        if self.scoring not in METRICS:
            raise ValueError(f"La métrica {self.scoring!r} debe ser una de {METRICS}.")

        # Materializar el iterable permite pasar un generador y usar los mismos
        # folds para todas las combinaciones del grid.
        folds = tuple(cv_folds)
        if not folds:
            raise ValueError("cv_folds debe incluir al menos un par de train y validación.")

        # Comprobar que cada matriz y su vector de etiquetas tienen las mismas filas.
        check_consistent_length(*train_dataset)
        for train_fold, validation_fold in folds:
            check_consistent_length(*train_fold)
            check_consistent_length(*validation_fold)

        # ParameterGrid combina los valores de cada hiperparámetro. Con {} hay
        # una sola configuración, la que trae el estimador base.
        if isinstance(param_grid, list):
            grid = [dict(params) for params in param_grid] or [{}]
        else:
            grid = list(ParameterGrid(param_grid or {}))
        minimize_score = self.scoring == "log_loss"
        results_rows = []

        for idx, params in enumerate(grid, start=1):
            start = time.perf_counter()
            fold_train_scores = []
            fold_val_scores = []
            fold_rows = []

            for (X_train, y_train), (X_val, y_val) in folds:
                # El modelo aprende del train del fold. Medir también en ese
                # train permite comparar el rendimiento con el de validación.
                fit_started = time.perf_counter()
                model = self.fit_estimator(
                    base_model, params, (X_train, y_train)
                )
                fit_seconds = time.perf_counter() - fit_started
                train_metrics = _compute_step_metrics(model, X_train, y_train)
                predict_started = time.perf_counter()
                val_predictions = model.predict(X_val)
                predict_seconds = time.perf_counter() - predict_started
                val_metrics = _compute_step_metrics(
                    model, X_val, y_val, predictions=val_predictions
                )
                fold_train_scores.append(train_metrics)
                fold_val_scores.append(val_metrics)
                fold_rows.append({
                    "fold": len(fold_rows) + 1,
                    "n_train": len(y_train),
                    "n_test": len(y_val),
                    **val_metrics,
                    "fit_seconds": fit_seconds,
                    "predict_seconds": predict_seconds,
                })

            # El tiempo de cada configuración incluye sus ajustes y métricas.
            # Las medias dan el mismo peso a cada fold.
            elapsed = time.perf_counter() - start
            mean_val_metrics = {
                f"mean_val_{metric}": float(
                    np.mean([scores[metric] for scores in fold_val_scores])
                )
                for metric in METRICS
            }
            mean_val_metrics.update({
                f"std_val_{metric}": float(
                    np.std([scores[metric] for scores in fold_val_scores])
                )
                for metric in METRICS
            })
            mean_val_score = mean_val_metrics[f"mean_val_{self.scoring}"]
            mean_train_score = float(
                np.mean([metrics[self.scoring] for metrics in fold_train_scores])
            )
            # Para una pérdida se invierte el signo, de modo que un valor
            # positivo indique mejor rendimiento en train en ambos casos.
            gap = mean_train_score - mean_val_score
            results_rows.append({
                "params": params,
                f"mean_train_{self.scoring}": mean_train_score,
                **mean_val_metrics,
                "overfit_gap": -gap if minimize_score else gap,
                "fit_time_sec": round(elapsed, 3),
                "fit_seconds_mean": float(
                    np.mean([fold["fit_seconds"] for fold in fold_rows])
                ),
                "predict_seconds_mean": float(
                    np.mean([fold["predict_seconds"] for fold in fold_rows])
                ),
                "fold_metrics": fold_rows,
            })

            if self.verbose:
                std_val_score = mean_val_metrics[f"std_val_{self.scoring}"]
                print(
                    f"[{idx}/{len(grid)}] {params} -> "
                    f"Val {self.scoring}={mean_val_score:.4f} (±{std_val_score:.4f}) | "
                    f"Train {self.scoring}={mean_train_score:.4f} | {elapsed:.2f}s"
                )

        # Se maximiza accuracy o F1 y se minimiza log loss. En caso de empate,
        # el orden estable conserva la primera combinación del grid.
        score_column = f"mean_val_{self.scoring}"
        cv_results = pd.DataFrame(results_rows).sort_values(
            by=score_column, ascending=minimize_score, kind="stable", ignore_index=True
        )
        best_row = cv_results.iloc[0]
        best_score = float(best_row[score_column])
        # Por ejemplo, al seleccionar por log loss con modelos sin probabilidades.
        if not np.isfinite(best_score):
            raise ValueError(f"Ninguna configuración produjo una media válida de {self.scoring}.")

        # Entrenar un nuevo clon con todo el conjunto de desarrollo una vez
        # escogidos los hiperparámetros en validación cruzada.
        best_params = best_row["params"]
        best_model = (
            self.fit_estimator(base_model, best_params, train_dataset)
            if refit
            else None
        )

        return {
            "best_model": best_model,
            "best_params": best_params,
            "best_cv_score": best_score,
            "cv_results": cv_results,
            "train_metrics": (
                _compute_step_metrics(best_model, *train_dataset)
                if best_model is not None
                else None
            ),
        }
