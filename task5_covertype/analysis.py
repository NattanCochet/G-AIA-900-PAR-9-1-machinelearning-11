"""Task 5: exploratory analysis of the Covertype training set.

    uv run python -m task5_covertype.analysis

Only the training set is analysed: validation and test stay unseen, so that
nothing seen here can bias the choice of models. Writes 6 figures to
results/task5/task5_*.png and prints the statistics quoted in the report
(task5_covertype/Results/result_task_5.md).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import set_style
from task5_covertype.learning_dataset import BINARY_PREFIXES, load_splits

FIGURES_DIR = Path("results/task5")
CLASS_NAMES = [
    "Épicéa/sapin", "Pin tordu", "Pin ponderosa", "Peuplier/saule",
    "Tremble", "Douglas", "Krummholz",
]
CLASS_COLORS = [f"C{k}" for k in range(len(CLASS_NAMES))]  # same colour per class in every figure
# unit of each numerical column, for the axis labels
UNITS = {
    "Elevation": "m",
    "Aspect": "degrés, 0 = nord",
    "Slope": "degrés",
    "Horizontal_Distance_To_Hydrology": "m",
    "Vertical_Distance_To_Hydrology": "m",
    "Horizontal_Distance_To_Roadways": "m",
    "Hillshade_9am": "indice 0 à 255",
    "Hillshade_Noon": "indice 0 à 255",
    "Hillshade_3pm": "indice 0 à 255",
    "Horizontal_Distance_To_Fire_Points": "m",
}
SCATTER_SAMPLE = 20_000  # points drawn in the scatter plot, for legibility


def label(column: str) -> str:
    return f"{column} ({UNITS[column]})"


def save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"task5_{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"figure written to {path}")


def plot_classes(y: pd.Series) -> None:
    """1. Class balance."""
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(CLASS_NAMES, counts.to_numpy(), color=CLASS_COLORS)
    for i, n in enumerate(counts):
        ax.text(i, n, f"{n:,}\n({n / len(y):.1%})".replace(",", " "),
                ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("espèce dominante (classe)")
    ax.set_ylabel("nombre de parcelles (jeu d'entraînement)")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_title("Répartition des classes : très déséquilibrée")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "class_balance")


def plot_distributions(X: pd.DataFrame, numerical: list[str]) -> None:
    """2. Distribution of each numerical feature (scales, odd values)."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5))
    for ax, column in zip(axes.flat, numerical, strict=True):
        ax.hist(X[column], bins=60, color="tab:blue")
        ax.set_xlabel(label(column), fontsize=8)
        ax.set_ylabel("nombre de parcelles", fontsize=8)
    fig.suptitle("Distribution des 10 features numériques (jeu d'entraînement)")
    fig.tight_layout()
    save(fig, "feature_distributions")


def plot_by_class(X: pd.DataFrame, y: pd.Series, numerical: list[str]) -> None:
    """3. Each numerical feature split by class."""
    data = X[numerical].assign(espèce=y.map(dict(enumerate(CLASS_NAMES))))
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, column in zip(axes.flat, numerical, strict=True):
        sns.boxplot(data=data, x="espèce", y=column, order=CLASS_NAMES, ax=ax,
                    hue="espèce", hue_order=CLASS_NAMES, palette=CLASS_COLORS,
                    fliersize=0.5, legend=False)
        ax.set_xlabel("espèce")
        ax.set_ylabel(label(column), fontsize=8)
        ax.tick_params(axis="x", rotation=60, labelsize=7)
    fig.suptitle("Features numériques par espèce (boîtes : quartiles, moustaches : 1,5 × écart interquartile)")
    fig.tight_layout()
    save(fig, "features_by_class")


def plot_correlations(X: pd.DataFrame, numerical: list[str]) -> pd.DataFrame:
    """4. Pearson correlations between the numerical features."""
    corr = X[numerical].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                annot_kws={"size": 7}, ax=ax,
                cbar_kws={"label": "corrélation de Pearson (sans unité)"})
    ax.set_xlabel("feature")
    ax.set_ylabel("feature")
    ax.set_title("Corrélations entre features numériques")
    save(fig, "correlations")
    return corr


def plot_binary_by_class(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """5. Wilderness areas and soil types against the class."""
    area = X.filter(like="Wilderness_Area").to_numpy().argmax(axis=1)
    soil = X.filter(like="Soil_Type").to_numpy().argmax(axis=1)
    by_area = pd.crosstab(area, y, normalize="index") * 100
    soil_share = pd.Series(soil).value_counts(normalize=True).reindex(range(40), fill_value=0) * 100
    by_soil = pd.crosstab(soil, y, normalize="index").reindex(range(40)) * 100

    fig, (ax_area, ax_soil) = plt.subplots(
        1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1, 1.4]})
    sns.heatmap(by_area, annot=True, fmt=".0f", cmap="Greens", ax=ax_area,
                xticklabels=CLASS_NAMES, cbar_kws={"label": "% des parcelles de la zone"})
    ax_area.set_xlabel("espèce")
    ax_area.set_ylabel("zone naturelle (Wilderness_Area)")
    ax_area.set_title("Espèces dans chaque zone (% de la ligne)")
    soil_labels = [f"{i} ({soil_share[i]:.2f} %)" for i in range(40)]
    sns.heatmap(by_soil, cmap="Greens", ax=ax_soil, xticklabels=CLASS_NAMES,
                yticklabels=soil_labels, cbar_kws={"label": "% des parcelles du sol"})
    ax_soil.set_xlabel("espèce")
    ax_soil.set_ylabel("type de sol (part des parcelles)")
    ax_soil.set_title("Espèces sur chaque type de sol (% de la ligne)")
    ax_soil.tick_params(axis="y", labelsize=7)
    for ax in (ax_area, ax_soil):
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    save(fig, "areas_and_soils")
    return by_area, soil_share


def plot_scatter(X: pd.DataFrame, y: pd.Series) -> None:
    """6. Two features, coloured by class: the classes are not linearly separable."""
    sample = X.sample(SCATTER_SAMPLE, random_state=0)
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, name in enumerate(CLASS_NAMES):
        part = sample[y.loc[sample.index] == k]
        ax.scatter(part["Horizontal_Distance_To_Roadways"], part["Elevation"],
                   s=3, alpha=0.5, color=CLASS_COLORS[k], label=name)
    ax.set_xlabel(label("Horizontal_Distance_To_Roadways"))
    ax.set_ylabel(label("Elevation"))
    sample_size = f"{SCATTER_SAMPLE:,}".replace(",", " ")
    ax.set_title(f"Altitude et distance à la route, par espèce ({sample_size} parcelles tirées au hasard)")
    ax.legend(markerscale=4, fontsize=8)
    save(fig, "elevation_vs_roads")


def outliers(X: pd.DataFrame, numerical: list[str]) -> pd.DataFrame:
    """Values beyond 1.5 interquartile ranges, per feature (Tukey's rule)."""
    q1, q3 = X[numerical].quantile(0.25), X[numerical].quantile(0.75)
    iqr = q3 - q1
    beyond = (X[numerical] < q1 - 1.5 * iqr) | (X[numerical] > q3 + 1.5 * iqr)
    return pd.DataFrame({"outliers": beyond.sum(), "share_%": beyond.mean() * 100})


def main() -> None:
    set_style()
    X, y = load_splits()["train"]
    numerical = [c for c in X.columns if not c.startswith(BINARY_PREFIXES)]
    pd.set_option("display.width", 200)

    print(f"training set: {X.shape[0]} rows, {X.shape[1]} features, "
          f"{X.isna().sum().sum()} missing values")
    print("\nclasses (%):", (y.value_counts(normalize=True).sort_index() * 100).round(2).to_dict())
    print("\nnumerical features:")
    print(X[numerical].describe().T.round(1).to_string())
    print("\noutliers (1.5 IQR rule):")
    print(outliers(X, numerical).round(2).to_string())
    print("\nodd values:")
    print(f"  Vertical_Distance_To_Hydrology < 0: {(X['Vertical_Distance_To_Hydrology'] < 0).mean():.1%}")
    for column in ("Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"):
        print(f"  {column} == 0: {(X[column] == 0).sum()} rows")
    print("\nmedian elevation by class (m):",
          X["Elevation"].groupby(y).median().rename(dict(enumerate(CLASS_NAMES))).to_dict())

    plot_classes(y)
    plot_distributions(X, numerical)
    plot_by_class(X, y, numerical)
    corr = plot_correlations(X, numerical)
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    print("\nstrongest correlations:")
    print(pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(8).round(2).to_string())
    by_area, soil_share = plot_binary_by_class(X, y)
    print("\nspecies by wilderness area (% of the area):")
    print(by_area.round(1).set_axis(CLASS_NAMES, axis=1).to_string())
    print(f"\nsoil types under 0.1 % of the parcels: {list(soil_share[soil_share < 0.1].index)}")
    plot_scatter(X, y)


if __name__ == "__main__":
    main()
