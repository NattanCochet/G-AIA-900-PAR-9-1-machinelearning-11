"""Task 5: ensemble methods, many trees instead of one.

    uv run python -m task5_covertype.ensemble

1. random forest: deep trees trained in parallel on random draws of the data,
   which vote; accuracy as a function of the number of trees;
2. gradient boosting (LightGBM, default settings except min_child_weight):
   small trees trained one after the other, each one correcting the errors of
   the previous ones; early stopping on the validation set chooses the number
   of trees;
3. both final models scored with evaluate.py, like every other model.

No scaling: like a single tree, both methods compare features to thresholds.
"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

from common import set_style
from task5_covertype.analysis import CLASS_NAMES, save
from task5_covertype.evaluate import evaluate
from task5_covertype.learning_dataset import load_splits

TAG = "ensemble"
FOREST_SIZES = [1, 5, 10, 25, 50, 100]
FOREST_TREES = 100  # final forest: the curve is flat beyond this
MAX_BOOSTING_ROUNDS = 3000
EARLY_STOPPING = 50  # rounds without progress on validation before stopping
# With the default (1e-3), training diverges after ~120 rounds: once a class is
# almost certain, its hessian p(1 - p) is near 0, and a leaf value -gradient /
# hessian explodes. Requiring a hessian sum of at least 1 per leaf prevents it.
MIN_CHILD_WEIGHT = 1.0
BOOSTING_PARAMS = {"min_child_weight": MIN_CHILD_WEIGHT, "random_state": 0,
                   "n_jobs": -1, "verbose": -1}
# validation accuracy of the previous models, for the figure
REFERENCES = {"régression logistique": 0.727, "arbre seul (profondeur 40)": 0.936}


def forest_sweep(X_train, y_train, X_val, y_val) -> pd.Series:
    """Validation accuracy as trees are added (warm_start keeps the trees
    already trained, so the 100-tree forest is trained only once)."""
    forest = RandomForestClassifier(warm_start=True, n_jobs=-1, random_state=0)
    scores = {}
    for n_trees in FOREST_SIZES:
        forest.set_params(n_estimators=n_trees).fit(X_train, y_train)
        scores[n_trees] = accuracy_score(y_val, forest.predict(X_val))
        print(f"forest, {n_trees} trees: validation accuracy {scores[n_trees]:.4f}")
    return pd.Series(scores)


def boosting_curve(X_train, y_train, X_val, y_val) -> tuple[pd.Series, int]:
    """Validation accuracy after each boosting round, and the best round."""
    booster = lgb.LGBMClassifier(n_estimators=MAX_BOOSTING_ROUNDS, metric="multi_error",
                                 **BOOSTING_PARAMS)
    booster.fit(X_train, y_train, eval_X=(X_val,), eval_y=(y_val,),
                callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)])
    error = pd.Series(booster.evals_result_["valid_0"]["multi_error"])
    accuracy = 1 - error
    accuracy.index += 1  # round numbers start at 1
    return accuracy, int(accuracy.idxmax())


def plot_curves(forest: pd.Series, boosting: pd.Series, best_round: int) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    left.plot(forest.index, forest.to_numpy(), marker="o", color="C2")
    left.set_xscale("log")
    left.set_xticks(forest.index, [str(n) for n in forest.index])
    left.set_xlabel("nombre d'arbres de la forêt (échelle log)")
    left.set_ylabel("accuracy sur la validation")
    left.set_title("Random forest : arbres profonds en parallèle, qui votent")

    right.plot(boosting.index, boosting.to_numpy(), color="C4")
    right.axvline(best_round, color="grey", linestyle="--",
                  label=f"meilleur nombre de tours ({best_round})")
    right.set_xlabel("nombre de tours de boosting (un petit arbre par espèce et par tour)")
    right.set_title("LightGBM : petits arbres l'un après l'autre")

    for ax in (left, right):
        for (name, score), style in zip(REFERENCES.items(), (":", "-."), strict=True):
            ax.axhline(score, color="black", linestyle=style, linewidth=1, label=name)
    right.legend(loc="lower right")
    left.set_ylim(0.70, 1.0)
    save(fig, "ensemble_curves")


def report(result: dict, importances: pd.Series, y_val: pd.Series) -> None:
    print(f"\n{result['name']}: accuracy {result['accuracy']:.4f}, "
          f"F1 macro {result['f1_macro']:.4f}, fit {result['fit_seconds']:.1f} s, "
          f"predict {result['predict_seconds']:.2f} s, {result['size_mb']:.1f} MB")
    recalls = recall_score(y_val, result["predictions"], average=None)
    print("recall per class:", ", ".join(
        f"{name} {r:.2f}" for name, r in zip(CLASS_NAMES, recalls, strict=True)))
    print("top features:")
    print((importances / importances.sum()).sort_values(ascending=False).head(6)
          .round(3).to_string())


def main() -> None:
    set_style()
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]

    forest_scores = forest_sweep(X_train, y_train, X_val, y_val)
    boosting_scores, best_round = boosting_curve(X_train, y_train, X_val, y_val)
    print(f"LightGBM: best round {best_round}, "
          f"validation accuracy {boosting_scores[best_round]:.4f}")
    plot_curves(forest_scores, boosting_scores, best_round)

    forest = RandomForestClassifier(n_estimators=FOREST_TREES, n_jobs=-1, random_state=0)
    forest_result = evaluate(f"random forest, {FOREST_TREES} arbres", forest,
                             X_train, y_train, X_val, y_val,
                             tag=TAG, config={"n_estimators": FOREST_TREES})
    report(forest_result, pd.Series(forest.feature_importances_, index=X_train.columns), y_val)

    booster = lgb.LGBMClassifier(n_estimators=best_round, importance_type="gain",
                                 **BOOSTING_PARAMS)
    booster_result = evaluate(f"LightGBM, {best_round} tours", booster,
                              X_train, y_train, X_val, y_val,
                              tag=TAG, config={"n_estimators": best_round,
                                               "early_stopping": EARLY_STOPPING,
                                               "min_child_weight": MIN_CHILD_WEIGHT})
    report(booster_result, pd.Series(booster.feature_importances_, index=X_train.columns),
           y_val)


if __name__ == "__main__":
    main()
