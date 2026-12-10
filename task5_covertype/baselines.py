"""Task 5: reference models, the scores every other model must beat.

    uv run python -m task5_covertype.baselines

1. majority class (always "Lodgepole Pine"): the floor;
2. logistic regression, changing one thing at a time:
   raw features -> scaled -> aspect as (sin, cos) -> balanced class weights.

Every model is fitted on the training set and scored on the validation set
(task5_covertype/evaluate.py). Writes the confusion matrices to
results/task5/task5_baselines_confusion.png.
"""

import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from common import set_style
from task5_covertype.analysis import CLASS_NAMES, save
from task5_covertype.evaluate import evaluate
from task5_covertype.learning_dataset import encode_aspect, load_splits, scale_features

TAG = "baselines"
MAX_ITER = 500  # same budget for every logistic regression


def logistic(class_weight: str | None = None) -> LogisticRegression:
    return LogisticRegression(max_iter=MAX_ITER, class_weight=class_weight)


def run_logistic(name, model, X_train, y_train, X_val, y_val, config) -> dict:
    """Fit a logistic regression, recording whether it converged in MAX_ITER."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = evaluate(name, model, X_train, y_train, X_val, y_val, tag=TAG,
                          config={**config, "max_iter": MAX_ITER})
    result["converged"] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    result["n_iter"] = int(model.n_iter_[0])
    return result


def plot_confusions(y_val: pd.Series, results: list[dict]) -> None:
    """Confusion matrices (% of each true class), side by side."""
    fig, axes = plt.subplots(1, len(results), figsize=(8 * len(results), 6.5))
    for ax, result in zip(axes, results, strict=True):
        matrix = confusion_matrix(y_val, result["predictions"], normalize="true") * 100
        sns.heatmap(matrix, annot=True, fmt=".0f", cmap="Blues", vmin=0, vmax=100, ax=ax,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    cbar_kws={"label": "% des parcelles de la vraie espèce"})
        ax.set_xlabel("espèce prédite")
        ax.set_ylabel("vraie espèce")
        ax.set_title(f"{result['name']}\naccuracy {result['accuracy']:.3f}, "
                     f"F1 macro {result['f1_macro']:.3f} (validation)")
        ax.tick_params(axis="x", rotation=40)
        ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    save(fig, "baselines_confusion")


def main() -> None:
    set_style()
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_train_s, X_val_s = scale_features(X_train, X_val)
    X_train_a, X_val_a = scale_features(encode_aspect(X_train), encode_aspect(X_val))

    results = [
        evaluate("classe majoritaire", DummyClassifier(strategy="most_frequent"),
                 X_train, y_train, X_val, y_val, tag=TAG, config={"variant": "dummy"}),
        run_logistic("régression logistique, features brutes", logistic(),
                     X_train, y_train, X_val, y_val, {"variant": "raw"}),
        run_logistic("régression logistique, mise à l'échelle", logistic(),
                     X_train_s, y_train, X_val_s, y_val, {"variant": "scaled"}),
        run_logistic("+ orientation en sin/cos", logistic(),
                     X_train_a, y_train, X_val_a, y_val, {"variant": "scaled_aspect"}),
        run_logistic("+ poids équilibrés des classes", logistic("balanced"),
                     X_train_a, y_train, X_val_a, y_val, {"variant": "scaled_aspect_balanced"}),
    ]

    table = pd.DataFrame(results).drop(columns="predictions").set_index("name")
    pd.set_option("display.width", 200)
    print(table.round(4).to_string())
    per_class = pd.DataFrame(
        {r["name"]: pd.Series(confusion_matrix(y_val, r["predictions"], normalize="true").diagonal(),
                              index=CLASS_NAMES) for r in results[-2:]})
    print("\nrecall par classe (validation):")
    print(per_class.round(3).to_string())
    plot_confusions(y_val, results[-2:])


if __name__ == "__main__":
    main()
