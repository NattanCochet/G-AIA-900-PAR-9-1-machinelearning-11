"""Task 5: loading the Covertype dataset (UCI), cached in task5_covertype/data/."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_covtype

DATA_DIR = Path(__file__).parent / "data"  # same place whatever the current directory


def load_covertype() -> tuple[pd.DataFrame, pd.Series]:
    """Features X (581 012 rows x 54 columns) and target y (cover type, 0 to 6).

    Downloaded once (about 11 MB), then read from the cache. The 44 binary
    columns (wilderness areas, soil types) are stored as int8 to save memory.
    """
    data = fetch_covtype(data_home=DATA_DIR, as_frame=True)
    X = data.data
    binary = [c for c in X.columns if c.startswith(("Wilderness_Area", "Soil_Type"))]
    X[binary] = X[binary].astype("int8")
    y = (data.target - 1).rename("cover_type")  # 1..7 -> 0..6
    return X, y