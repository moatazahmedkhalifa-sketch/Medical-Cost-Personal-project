"""Single source of truth for data cleaning and preprocessing.

Used by training (src/evaluate.py), the Streamlit app (main.py) and
prediction (src/predict.py), so they can never drift apart.
Mirrors Medical_Cost_Advanced_Preprocessing.ipynb exactly.
"""
import hashlib

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["age", "bmi", "children"]
CATEGORICAL_COLUMNS = ["sex", "smoker", "region"]
FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
TARGET_COLUMN = "charges"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and drop exact duplicate rows (same as the notebook)."""
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]).difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    return df.drop_duplicates().reset_index(drop=True)


def split_features_target(df: pd.DataFrame):
    """Return X (feature columns only) and y (charges)."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()


def make_train_test_split(df: pd.DataFrame):
    """80/20 split, random_state=42 — identical to the notebook."""
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    """Fresh, unfitted preprocessor identical to the notebook's."""
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    return ColumnTransformer(
        transformers=[
            ("numerical", num_pipeline, NUMERIC_COLUMNS),
            ("categorical", cat_pipeline, CATEGORICAL_COLUMNS),
        ],
        sparse_threshold=0,  # always return a dense array for every model
    )


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Short hash of the cleaned data; detects a model trained on different data."""
    hashed = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.md5(hashed).hexdigest()