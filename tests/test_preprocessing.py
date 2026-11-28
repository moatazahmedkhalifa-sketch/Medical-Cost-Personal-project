import numpy as np
import pandas as pd

from src.preprocessing import build_preprocessor, split_features_target, split_data


def sample_frame():
    return pd.DataFrame(
        {
            "age": [19, 35, np.nan, 52, 44, 28],
            "sex": ["female", "male", "female", None, "male", "female"],
            "bmi": [27.9, 30.2, 25.1, np.nan, 33.0, 22.5],
            "children": [0, 1, 2, 3, 1, 0],
            "smoker": ["yes", "no", "no", "yes", None, "no"],
            "region": ["southwest", "southeast", "northwest", "northeast", "southwest", "northwest"],
            "charges": [16884.0, 2395.0, 21984.0, 38711.0, 8410.0, 1837.0],
        }
    )


def test_split_features_target_returns_expected_columns():
    X, y = split_features_target(sample_frame())
    assert list(X.columns) == ["age", "bmi", "children", "sex", "smoker", "region"]
    assert y.name == "charges"
    assert len(X) == len(y)


def test_preprocessor_handles_missing_and_unseen_categories():
    df = sample_frame()
    X, _ = split_features_target(df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X.iloc[:5])

    # A category not observed during fit should be ignored safely.
    new_row = X.iloc[[5]].copy()
    new_row.loc[:, "region"] = "new-region"
    transformed_new = preprocessor.transform(new_row)

    assert transformed.shape[0] == 5
    assert transformed_new.shape[0] == 1
    assert transformed.shape[1] == transformed_new.shape[1]
    assert np.isfinite(transformed.toarray() if hasattr(transformed, "toarray") else transformed).all()


def test_split_data_preserves_aligned_rows():
    X, y = split_features_target(sample_frame())
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.33)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
