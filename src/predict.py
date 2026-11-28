"""Saving, loading (with validation) and predicting with the saved pipeline."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_medical_cost_model.pkl"

ALLOWED_ESTIMATORS = {
    "LinearRegression", "DecisionTreeRegressor", "RandomForestRegressor",
    "XGBRegressor", "LGBMRegressor",
}


def metadata_path(path=MODEL_PATH) -> Path:
    return Path(path).with_suffix(".json")


def validate_model(model) -> Pipeline:
    """Reject anything that is not a fitted pipeline built from the current code."""
    if not isinstance(model, Pipeline):
        raise ValueError(
            "The saved file is not a full Pipeline (probably the old bare model from the notebook). "
            "Delete it and retrain from 'Train & Compare Models'."
        )
    if "preprocessor" not in model.named_steps or "model" not in model.named_steps:
        raise ValueError("The saved pipeline has an unexpected structure. Please retrain.")
    estimator = type(model.named_steps["model"]).__name__
    if estimator not in ALLOWED_ESTIMATORS:
        raise ValueError(f"The saved model ({estimator}) is not one of the current models. Please retrain.")
    check_is_fitted(model)
    return model


def save_model(pipeline, model_name, results, fingerprint, path=MODEL_PATH) -> None:
    """Save the pipeline + a small JSON file with its name, results and data fingerprint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(validate_model(pipeline), path)
    meta = {
        "model_name": model_name,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_fingerprint": fingerprint,
        "results": json.loads(results.to_json(orient="records")),
    }
    metadata_path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model(path=MODEL_PATH) -> Pipeline:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return validate_model(joblib.load(path))


def load_metadata(path=MODEL_PATH):
    meta_file = metadata_path(path)
    if not meta_file.exists():
        return None
    try:
        return json.loads(meta_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def predict_charges(data, model=None):
    """Predict from a dict, a list of dicts, or a DataFrame of the 6 raw features.

    Raw values go straight into the saved pipeline, which applies the same
    preprocessing used in training.
    """
    if model is None:
        model = load_model()
    frame = pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data)
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing input features: {', '.join(missing)}")
    return model.predict(frame[FEATURE_COLUMNS])