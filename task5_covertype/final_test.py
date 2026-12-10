"""Task 5: final evaluation on the test set, run once.

    uv run python -m task5_covertype.final_test

Every setting was chosen on the validation set (tree depth, number of trees,
boosting rounds, MLP epochs, the choice of LightGBM). The 7 final models are
trained on the training set with these settings frozen (seed 0) and scored
once on the test set, never seen before: an honest estimate of the score on
new plots. Nothing is changed afterwards, or the test set would become a
second validation set.

The script refuses to run if test results are already in the CSV.
Writes results/task5/task5_test_confusion.png (LightGBM, the chosen model).
"""

import sys

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.tree import DecisionTreeClassifier

from common import set_style
from task5_covertype.analysis import CLASS_NAMES, save
from task5_covertype.baselines import MAX_ITER
from task5_covertype.compare import BOOSTING_ROUNDS, TREE_DEPTH
from task5_covertype.ensemble import BOOSTING_PARAMS, FOREST_TREES
from task5_covertype.evaluate import RESULTS_CSV, evaluate
from task5_covertype.learning_dataset import encode_aspect, load_splits, scale_features
from task5_covertype.neural_net import TorchMLP

TAG = "final_test"
CHOSEN = f"LightGBM, {BOOSTING_ROUNDS} tours"  # chosen on validation, section 7


def test_already_used() -> bool:
    rows = pd.read_csv(RESULTS_CSV)
    return bool((rows["split"] == "test").any())


def plot_confusion(y_test: pd.Series, result: dict) -> None:
    matrix = confusion_matrix(y_test, result["predictions"], normalize="true") * 100
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(matrix, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={"label": "% des parcelles de la vraie espèce"})
    ax.set_xlabel("espèce prédite")
    ax.set_ylabel("vraie espèce")
    ax.set_title(f"{result['name']} sur le test : accuracy {result['accuracy']:.3f}, "
                 f"F1 macro {result['f1_macro']:.3f}")
    ax.tick_params(axis="x", rotation=40)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    save(fig, "test_confusion")


def main() -> None:
    if test_already_used():
        sys.exit(f"Test results are already in {RESULTS_CSV}: the test set is used once.")
    set_style()
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    # scaling fitted on the training set only, as before
    X_train_s, X_val_s, X_test_s = scale_features(X_train, X_val, X_test)
    X_train_a, X_val_a, X_test_a = scale_features(
        encode_aspect(X_train), encode_aspect(X_val), encode_aspect(X_test))

    # name: (model, train, validation, test) -- the settings found in sections 3 to 6
    models = {
        "classe majoritaire": (DummyClassifier(strategy="most_frequent"),
                               X_train, X_val, X_test),
        "régression logistique, mise à l'échelle": (LogisticRegression(max_iter=MAX_ITER),
                                                    X_train_s, X_val_s, X_test_s),
        "arbre, profondeur 3": (DecisionTreeClassifier(max_depth=3, random_state=0),
                                X_train, X_val, X_test),
        f"arbre, profondeur {TREE_DEPTH}": (
            DecisionTreeClassifier(max_depth=TREE_DEPTH, random_state=0),
            X_train, X_val, X_test),
        f"random forest, {FOREST_TREES} arbres": (
            RandomForestClassifier(n_estimators=FOREST_TREES, n_jobs=-1, random_state=0),
            X_train, X_val, X_test),
        CHOSEN: (lgb.LGBMClassifier(n_estimators=BOOSTING_ROUNDS, **BOOSTING_PARAMS),
                 X_train, X_val, X_test),
        # the validation set is still used for early stopping, never the test set
        "MLP, mise à l'échelle + sin/cos": (TorchMLP(X_val_a, y_val, seed=0),
                                            X_train_a, X_val_a, X_test_a),
    }

    rows, chosen_result = [], None
    for name, (model, Xt, Xv, Xs) in models.items():
        config = model.info if isinstance(model, TorchMLP) else {}
        result = evaluate(name, model, Xt, y_train, Xs, y_test, tag=TAG, config=config,
                          split="test")
        # the same fitted model on validation, to measure the gap
        val_predictions = model.predict(Xv)
        rows.append({
            "model": name,
            "val_accuracy": accuracy_score(y_val, val_predictions),
            "test_accuracy": result["accuracy"],
            "val_f1": f1_score(y_val, val_predictions, average="macro"),
            "test_f1": result["f1_macro"],
        })
        print(rows[-1])
        if name == CHOSEN:
            chosen_result = result

    table = pd.DataFrame(rows).set_index("model")
    table["gap_accuracy"] = table["test_accuracy"] - table["val_accuracy"]
    table["gap_f1"] = table["test_f1"] - table["val_f1"]
    pd.set_option("display.width", 200)
    print("\n", table.round(4).to_string())

    recalls = confusion_matrix(y_test, chosen_result["predictions"],
                               normalize="true").diagonal()
    print(f"\n{CHOSEN}, recall per class on test:", ", ".join(
        f"{n} {r:.3f}" for n, r in zip(CLASS_NAMES, recalls, strict=True)))
    plot_confusion(y_test, chosen_result)


if __name__ == "__main__":
    main()
