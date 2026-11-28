import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_preprocessor, FEATURE_COLUMNS
from src.predict import predict_charges


def test_predict_charges_accepts_single_record():
    X_train = pd.DataFrame(
        [
            [20, 22.0, 0, "female", "no", "southwest"],
            [30, 25.0, 1, "male", "no", "southeast"],
            [40, 30.0, 2, "female", "yes", "northwest"],
            [50, 35.0, 3, "male", "yes", "northeast"],
            [60, 28.0, 0, "female", "no", "southwest"],
            [45, 32.0, 1, "male", "no", "northwest"],
        ],
        columns=FEATURE_COLUMNS,
    )
    y_train = pd.Series([2000, 4000, 15000, 25000, 7000, 6000])
    fitted_pipeline = Pipeline(
        steps=[("preprocessor", build_preprocessor()), ("model", LinearRegression())]
    ).fit(X_train, y_train)

    record = {
        "age": 33,
        "sex": "female",
        "bmi": 27.5,
        "children": 1,
        "smoker": "no",
        "region": "southwest",
    }
    prediction = predict_charges(record, model=fitted_pipeline)

    assert len(prediction) == 1
    assert np.isfinite(prediction[0])
