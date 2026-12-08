"""Task 5: loading the Covertype dataset (UCI) and splitting it.

    uv run python -m task5_covertype.learning_dataset   # prints the split check

The data is cached in task5_covertype/data/. The split is fixed (stratified,
seed 0), so every model is trained and compared on exactly the same rows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / "data"  # same place whatever the current directory
SPLIT_SEED = 0  # fixed for reproducibility, never tuned
BINARY_PREFIXES = ("Wilderness_Area", "Soil_Type")


def load_covertype() -> tuple[pd.DataFrame, pd.Series]:
    """Features X (581 012 rows x 54 columns) and target y (cover type, 0 to 6).

    Downloaded once (about 11 MB), then read from the cache. The 44 binary
    columns (wilderness areas, soil types) are stored as int8 to save memory.
    """
    data = fetch_covtype(data_home=DATA_DIR, as_frame=True)
    X = data.data
    binary = [c for c in X.columns if c.startswith(BINARY_PREFIXES)]
    X[binary] = X[binary].astype("int8")
    y = (data.target - 1).rename("cover_type")  # 1..7 -> 0..6
    return X, y


def load_splits() -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Train / validation / test split (70 / 15 / 15 %), stratified on the class.

    Returns {"train": (X, y), "val": (X, y), "test": (X, y)}.
    Train is for fitting, validation for choosing models and hyperparameters,
    test for a single final evaluation.
    """
    X, y = load_covertype()
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SPLIT_SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=SPLIT_SEED
    )
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


def encode_aspect(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the aspect (degrees, 0 to 360) by its sine and cosine.

    The aspect is circular: 0 and 360 degrees are both north, but sit at the
    two ends of the scale, which misleads a linear model or a neural network.
    (sin, cos) puts them at the same point. Trees do not need it.
    """
    radians = np.deg2rad(X["Aspect"])
    X = X.drop(columns="Aspect")
    X.insert(1, "Aspect_sin", np.sin(radians))
    X.insert(2, "Aspect_cos", np.cos(radians))
    return X


def scale_features(
    X_train: pd.DataFrame, *others: pd.DataFrame
) -> tuple[pd.DataFrame, ...]:
    """Standardise the 10 numerical columns (mean 0, std 1), for the models
    that need it (logistic regression, neural network); trees do not.

    The mean and std are computed on X_train only, then applied to the other
    sets, so that nothing from validation or test leaks into training. The
    44 binary columns are left as 0/1: standardising a rare soil type would
    turn its 1s into very large values.
    """
    numerical = [c for c in X_train.columns if not c.startswith(BINARY_PREFIXES)]
    scaler = StandardScaler().fit(X_train[numerical])
    scaled = []
    for X in (X_train, *others):
        X = X.copy()
        X[numerical] = scaler.transform(X[numerical])
        scaled.append(X)
    return tuple(scaled)


def main() -> None:
    """Check the split: sizes and class proportions of each set."""
    splits = load_splits()
    proportions = pd.DataFrame(
        {name: y.value_counts(normalize=True).sort_index() for name, (_, y) in splits.items()}
    )
    for name, (_, y) in splits.items():
        print(f"{name}: {len(y)} rows")
    print("\nclass proportions (%):")
    print((proportions * 100).round(3).to_string())


if __name__ == "__main__":
    main()
