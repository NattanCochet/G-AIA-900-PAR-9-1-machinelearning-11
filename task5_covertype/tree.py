"""Task 5: decision tree (CART), readable when small, overfitting when deep.

    uv run python -m task5_covertype.tree

1. a 3-level tree, drawn like the course example (pre-pruning with max_depth);
2. accuracy on the training and validation sets as a function of max_depth,
   to find the depth where the tree starts to overfit;
3. the best depth (chosen on validation), scored with evaluate.py.

No scaling: a tree compares each feature to a threshold, the unit does not matter.
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import set_style
from task5_covertype.analysis import CLASS_NAMES, save
from task5_covertype.evaluate import evaluate
from task5_covertype.learning_dataset import load_splits

TAG = "tree"
DEPTHS = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40]


def plot_small_tree(tree: DecisionTreeClassifier, columns: list[str], accuracy: float) -> None:
    """Draw the tree like the course example; class shares instead of counts,
    so that the leaves stay readable."""
    fig, ax = plt.subplots(figsize=(30, 10))
    plot_tree(tree, feature_names=columns, class_names=CLASS_NAMES, filled=True,
              rounded=True, proportion=True, precision=2, fontsize=9, ax=ax)
    ax.set_title(f"Arbre de décision limité à 3 niveaux : accuracy {accuracy:.3f} sur la "
                 "validation (value = part de chaque espèce dans le nœud)")
    save(fig, "tree_depth3")


def main() -> None:
    set_style()
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]

    # 1. readable tree
    small = DecisionTreeClassifier(max_depth=3, random_state=0)
    small_result = evaluate("arbre, profondeur 3", small, X_train, y_train, X_val, y_val,
                            tag=TAG, config={"max_depth": 3})
    plot_small_tree(small, list(X_train.columns), small_result["accuracy"])

    # 2. depth sweep
    rows = []
    for depth in DEPTHS:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
        rows.append({
            "max_depth": depth,
            "train": accuracy_score(y_train, tree.predict(X_train)),
            "validation": accuracy_score(y_val, tree.predict(X_val)),
            "leaves": tree.get_n_leaves(),
        })
        print(rows[-1])
    sweep = pd.DataFrame(rows).set_index("max_depth")
    best_depth = int(sweep["validation"].idxmax())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sweep.index, sweep["train"], marker="o", label="entraînement")
    ax.plot(sweep.index, sweep["validation"], marker="o", label="validation")
    ax.axvline(best_depth, color="grey", linestyle="--",
               label=f"meilleure profondeur sur la validation ({best_depth})")
    ax.set_xlabel("profondeur maximale de l'arbre (max_depth)")
    ax.set_ylabel("accuracy")
    ax.set_title("Arbre de décision : l'écart entre entraînement et validation = overfitting")
    ax.legend()
    save(fig, "tree_depth_sweep")

    # 3. best depth, measured like every other model
    best = DecisionTreeClassifier(max_depth=best_depth, random_state=0)
    result = evaluate(f"arbre, profondeur {best_depth}", best, X_train, y_train, X_val, y_val,
                      tag=TAG, config={"max_depth": best_depth})
    importances = pd.Series(best.feature_importances_, index=X_train.columns)

    pd.set_option("display.width", 200)
    print("\n", sweep.round(4).to_string())
    for r in (small_result, result):
        print(f"\n{r['name']}: accuracy {r['accuracy']:.4f}, F1 macro {r['f1_macro']:.4f}, "
              f"fit {r['fit_seconds']:.1f} s, predict {r['predict_seconds']:.2f} s, "
              f"{r['size_mb']:.2f} MB")
    print(f"leaves of the best tree: {best.get_n_leaves()}")
    print("\ntop features of the best tree:")
    print(importances.sort_values(ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
