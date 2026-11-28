"""Data loading and basic dataset validation for the medical-cost project."""

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "age", "sex", "bmi", "children", "smoker", "region", "charges"
}


def load_data(data_path: str | Path, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load insurance.csv, validate its expected columns, and optionally drop exact duplicates.

    The EDA and preprocessing notebooks both inspect and remove exact duplicate rows.
    No statistical outliers are removed here.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    df = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if drop_duplicates:
        df = df.drop_duplicates().copy()

    return df
