"""Task 5: one way of measuring every model, so that they can be compared.

evaluate() fits a model on the training set and measures, on the validation
set: accuracy, F1 macro, fit and prediction times, and the size of the saved
model. Each result is appended to results/task5/task5_covertype.csv, with
split="validation". The test set is kept for a single final evaluation
(final_test.py), which passes the test set and split="test".
"""

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common import git_commit, log_result

RESULTS_CSV = "results/task5/task5_covertype.csv"


def model_size_mb(model: Any) -> float:
    """Size of the model once saved (pickled), in MB."""
    return len(pickle.dumps(model)) / 1e6


def evaluate(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    seed: int = 0,
    tag: str | None = None,
    config: dict | None = None,
    log: bool = True,
    split: str = "validation",
) -> dict:
    """Fit `model` on the training set, score it on the validation set
    (or on the set named by `split`, given as X_val, y_val).

    Returns the scores, the times, the size and the validation predictions
    (for confusion matrices). With `log`, appends two rows to RESULTS_CSV
    (accuracy and F1 macro), with the settings in `config`.
    """
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = np.asarray(model.predict(X_val))
    predict_seconds = time.perf_counter() - start

    result = {
        "name": name,
        "accuracy": accuracy_score(y_val, predictions),
        "f1_macro": f1_score(y_val, predictions, average="macro"),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "size_mb": model_size_mb(model),
        "predictions": predictions,
    }

    if log:
        details = {
            "tag": tag,
            "git_commit": git_commit(),
            "model": name,
            "n_train": len(y_train),
            "n_features": X_train.shape[1],
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "size_mb": result["size_mb"],
            **(config or {}),
        }
        for metric in ("accuracy", "f1_macro"):
            log_result(
                RESULTS_CSV,
                task="task5_covertype",
                seed=seed,
                split=split,
                metric=metric,
                score=result[metric],
                duration_seconds=fit_seconds,
                config=details,
            )
    return result
