"""Task 5: comparison of all the models, on the validation set.

    uv run python -m task5_covertype.compare            # 5 seeds, then table and figure
    uv run python -m task5_covertype.compare --no-train # table and figure from the CSV only

1. robustness: the 4 models that involve randomness (tree, random forest,
   LightGBM, MLP) are trained again with 5 seeds, on the same split; their
   scores become a mean and a standard deviation;
2. a table of the 7 models: scores, times, size and interpretability, read
   from results/task5/task5_covertype.csv;
3. two figures: accuracy against size and training time, and the spread of
   the seeds.

The test set stays unused: it is opened once, for the final evaluation.
"""

import argparse
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from common import set_style
from task5_covertype.analysis import save
from task5_covertype.ensemble import BOOSTING_PARAMS, FOREST_TREES
from task5_covertype.evaluate import RESULTS_CSV, evaluate
from task5_covertype.learning_dataset import encode_aspect, load_splits, scale_features
from task5_covertype.neural_net import TorchMLP

TAG = "seeds"
SEEDS = [0, 1, 2, 3, 4]
TREE_DEPTH = 40  # chosen on validation in tree.py
BOOSTING_ROUNDS = 1912  # chosen by early stopping in ensemble.py

# (name in the CSV, short label for the figure, interpretability, why)
MODELS = [
    ("classe majoritaire", "classe majoritaire", "sans objet",
     "prédit toujours la même espèce"),
    ("régression logistique, mise à l'échelle", "régression logistique", "forte",
     "un poids par feature et par espèce"),
    ("arbre, profondeur 3", "arbre (3 niveaux)", "forte",
     "8 règles lisibles sur une slide"),
    (f"arbre, profondeur {TREE_DEPTH}", "arbre (profondeur 40)", "moyenne",
     "chaque décision se suit, mais 22 218 feuilles"),
    (f"random forest, {FOREST_TREES} arbres", "random forest", "moyenne",
     "importances des features seulement"),
    (f"LightGBM, {BOOSTING_ROUNDS} tours", "LightGBM", "moyenne",
     "importances des features seulement"),
    ("MLP, mise à l'échelle + sin/cos", "MLP (GPU)", "faible",
     "82 000 poids sans signification directe"),
]


def run_seeds() -> None:
    splits = load_splits()
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_train_scaled, X_val_scaled = scale_features(encode_aspect(X_train),
                                                  encode_aspect(X_val))

    def build(name: str, seed: int):
        """The model and the data it is trained on (scaled or not)."""
        if name.startswith("arbre"):
            return DecisionTreeClassifier(max_depth=TREE_DEPTH, random_state=seed), False
        if name.startswith("random forest"):
            return RandomForestClassifier(n_estimators=FOREST_TREES, n_jobs=-1,
                                          random_state=seed), False
        if name.startswith("LightGBM"):
            return lgb.LGBMClassifier(n_estimators=BOOSTING_ROUNDS,
                                      **{**BOOSTING_PARAMS, "random_state": seed}), False
        return TorchMLP(X_val_scaled, y_val, seed=seed), True

    seeded = [name for name, *_ in MODELS[3:]]
    for name in seeded:
        for seed in SEEDS:
            model, scaled = build(name, seed)
            Xt, Xv = (X_train_scaled, X_val_scaled) if scaled else (X_train, X_val)
            config = model.info if isinstance(model, TorchMLP) else {}
            result = evaluate(name, model, Xt, y_train, Xv, y_val, seed=seed, tag=TAG,
                              config=config)
            print(f"{name}, seed {seed}: accuracy {result['accuracy']:.4f}, "
                  f"F1 macro {result['f1_macro']:.4f}, fit {result['fit_seconds']:.1f} s")
            del model  # a 100-tree forest takes about 1 GB of memory


def load_results() -> pd.DataFrame:
    """One row per model and seed: scores, times and size, validation only.
    Models trained with several seeds are read from the "seeds" runs, the
    others from their single run."""
    rows = pd.read_csv(RESULTS_CSV)
    rows = rows[rows["split"] == "validation"]
    config = rows["config"].map(json.loads).apply(pd.Series)
    rows = pd.concat([rows.drop(columns="config"), config], axis=1)
    has_seeds = set(rows.loc[rows["tag"] == TAG, "model"])
    keep = (rows["tag"] == TAG) | ~rows["model"].isin(has_seeds)
    wide = rows[keep].pivot_table(
        index=["model", "seed"], columns="metric", values="score").reset_index()
    details = (rows[keep].groupby(["model", "seed"])
               [["fit_seconds", "predict_seconds", "size_mb"]].first().reset_index())
    return wide.merge(details, on=["model", "seed"])


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    stats = results.groupby("model").agg(
        runs=("seed", "count"),
        accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        f1_macro=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
        fit_seconds=("fit_seconds", "mean"), predict_seconds=("predict_seconds", "mean"),
        size_mb=("size_mb", "mean"))
    info = pd.DataFrame(MODELS, columns=["model", "label", "interpretability", "why"])
    return info.merge(stats, left_on="model", right_index=True, how="left")


def print_table(summary: pd.DataFrame) -> None:
    def pm(mean: float, std: float) -> str:
        text = f"{mean:.3f}".replace(".", ",")
        return text if pd.isna(std) else f"{text} ± {std:.4f}".replace(".", ",")

    print("\n| Modèle | Runs | Accuracy | F1 macro | Entraînement | Prédiction | Taille "
          "| Interprétabilité |")
    print("|---|---|---|---|---|---|---|---|")
    for r in summary.itertuples():
        print(f"| {r.label} | {r.runs} | {pm(r.accuracy, r.accuracy_std)} "
              f"| {pm(r.f1_macro, r.f1_std)} | {r.fit_seconds:.1f} s "
              f"| {r.predict_seconds:.2f} s | {r.size_mb:.3g} Mo "
              f"| {r.interpretability} ({r.why}) |")


def plot_tradeoffs(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, column, xlabel in (
        (axes[0], "size_mb", "taille du modèle sauvegardé (Mo, échelle log)"),
        (axes[1], "fit_seconds", "temps d'entraînement (s, échelle log)"),
    ):
        for k, r in enumerate(summary.itertuples()):
            ax.plot(getattr(r, column), r.accuracy, "o", color=f"C{k}", markersize=8)
            # the MLP sits on the right edge of the time panel: label on its left
            left = column == "fit_seconds" and r.label.startswith("MLP")
            ax.annotate(r.label, (getattr(r, column), r.accuracy),
                        textcoords="offset points", xytext=(-7, -14) if left else (7, -4),
                        ha="right" if left else "left", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("accuracy sur la validation (moyenne sur les seeds)")
    axes[0].set_title("Score selon la taille")
    axes[1].set_title("Score selon le temps d'entraînement (MLP sur GPU, autres sur CPU)")
    save(fig, "comparison_tradeoffs")


def plot_seeds(results: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Robustness: the accuracy of each seed, for the models trained 5 times."""
    seeded = summary[summary["runs"] > 1]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for x, r in enumerate(seeded.itertuples()):
        scores = results.loc[results["model"] == r.model, "accuracy"]
        color = f"C{summary.index.get_loc(r.Index)}"
        ax.scatter([x] * len(scores), scores, color=color, s=40, alpha=0.8)
        ax.hlines(r.accuracy, x - 0.25, x + 0.25, color=color)
        ax.annotate(f"écart-type {r.accuracy_std:.4f}".replace(".", ","),
                    (x, scores.min()), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=9)
    ax.set_xticks(range(len(seeded)), seeded["label"])
    ax.set_xlim(-0.5, len(seeded) - 0.5)
    ax.set_ylim(0.915, 0.97)
    ax.set_ylabel("accuracy sur la validation")
    ax.set_title(f"Robustesse : {len(SEEDS)} seeds par modèle (point = une seed, "
                 "trait = moyenne)")
    save(fig, "comparison_seeds")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-train", action="store_true",
                        help="only rebuild the table and the figure from the CSV")
    if not parser.parse_args().no_train:
        run_seeds()
    set_style()
    results = load_results()
    summary = summarise(results)
    print_table(summary)
    plot_tradeoffs(summary)
    plot_seeds(results, summary)


if __name__ == "__main__":
    main()
