"""Model definitions, training and evaluation (only the 5 current models)."""
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.preprocessing import RANDOM_STATE, build_preprocessor


def get_models(n_jobs: int = -1) -> dict:
    """The only models used anywhere in the project (same hyper-parameters as the notebook)."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=10, min_samples_split=5, min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=n_jobs,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
            random_state=RANDOM_STATE, n_jobs=n_jobs,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            importance_type="gain", random_state=RANDOM_STATE,
            n_jobs=n_jobs, verbose=-1,
        ),
    }


MODEL_NAMES = tuple(get_models().keys())


def build_pipeline(model) -> Pipeline:
    """preprocessor + model in ONE object: what is trained is what predicts."""
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])


def evaluate_model(y_train, train_pred, y_test, test_pred) -> dict:
    mse = mean_squared_error(y_test, test_pred)
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    return {
        "Train R2": train_r2,
        "Test R2": test_r2,
        "MAE": mean_absolute_error(y_test, test_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2 Gap": train_r2 - test_r2,
    }


def train_and_evaluate_models(X_train, X_test, y_train, y_test, cv=5, n_jobs=-1):
    """Train every model as a full pipeline.

    Returns (results_df sorted by CV RMSE, {name: fitted_pipeline}, {name: test_predictions}).
    Cross-validation runs on the training split only, and the preprocessor is
    re-fitted inside every fold, so there is no leakage.
    """
    rows, fitted, predictions = [], {}, {}

    for name, model in get_models(n_jobs).items():
        pipeline = build_pipeline(model)

        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error",
        )

        start = time.time()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.time() - start

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        fitted[name] = pipeline
        predictions[name] = test_pred
        rows.append({
            "Model": name,
            "CV RMSE Mean": float(-cv_scores.mean()),
            "CV RMSE Std": float(cv_scores.std()),
            **evaluate_model(y_train, train_pred, y_test, test_pred),
            "Fit Seconds": round(fit_seconds, 2),
        })

    results = (pd.DataFrame(rows)
               .sort_values("CV RMSE Mean")
               .reset_index(drop=True))
    return results, fitted, predictions