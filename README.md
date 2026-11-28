# Medical Cost Prediction — Python source package

This package refactors the reusable parts of the project's three notebooks:

- **Advanced EDA:** defines the dataset columns and documents the duplicate-handling decision. EDA charts remain in the notebook.
- **Advanced Preprocessing:** median imputation + standard scaling for numeric columns; most-frequent imputation + one-hot encoding (`drop="first"`, `handle_unknown="ignore"`) for categorical columns; 80/20 split with `random_state=42`.
- **Professional Modeling:** multiple regression estimators, 5-fold cross-validation using RMSE, MAE/RMSE/R² evaluation, train/test gap diagnosis, and selection by the lowest mean CV RMSE. XGBoost is optional.

## Project structure

```text
Medical Cost Personal project/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── predict.py
│   └── preprocessing.py
├── tests/
│   ├── test_prediction.py
│   └── test_preprocessing.py
├── data/
│   └── insurance.csv
└── models/
    └── best_medical_cost_model.pkl  # created after model selection
```

## Install

```bash
pip install numpy pandas scikit-learn joblib pytest
# Optional model:
pip install xgboost
```

## Example workflow

Run commands from the project root (the directory containing `src/`):

```python
from src.data_loader import load_data
from src.preprocessing import split_features_target, split_data
from src.evaluate import train_and_evaluate_models, save_best_model

# Load the CSV. Exact duplicate rows are removed, matching the notebooks.
df = load_data("data/insurance.csv")
X, y = split_features_target(df)
X_train, X_test, y_train, y_test = split_data(X, y)

results, trained_models, predictions = train_and_evaluate_models(
    X_train, X_test, y_train, y_test
)
print(results)

best_name, saved_path = save_best_model(results, trained_models)
print(f"Selected model: {best_name}; saved to: {saved_path}")
```

The saved artifact is a **complete sklearn Pipeline** containing both preprocessing and the selected estimator. For prediction, pass raw feature values; do not scale or encode them manually:

```python
from src.predict import predict_charges

new_customer = {
    "age": 35,
    "sex": "female",
    "bmi": 27.5,
    "children": 1,
    "smoker": "no",
    "region": "southeast",
}
print(predict_charges(new_customer))
```

## Run tests

```bash
pytest -q
```

**Important:** `evaluate.py` builds a fresh preprocessor inside every model pipeline. This keeps preprocessing fitted only on the training fold during cross-validation and prevents leakage. The EDA-only engineered segments (age groups, BMI categories, family size) are not automatically included as model features, consistent with the notebooks' caution that they are exploratory features rather than confirmed model inputs.


## Diagnose setup/import errors

Run this from the project root:

```bash
python check_project.py
```

It checks the project folder, required source/test files, installed dependencies,
and whether the `src` modules can be imported. Then run:

```bash
python -m pytest tests -v
```

Do not run `src/__init__.py` directly. It only marks `src` as a Python package.


## Streamlit application

Place `insurance.csv` at `data/insurance.csv` (or upload it in the app sidebar), then install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run main.py
```

The app has four pages: Project Overview, Explore Data (EDA), Train & Compare Models, and Predict Charges. Train & Compare runs the existing `src.evaluate` workflow and saves the selected complete preprocessing/model pipeline to `models/best_medical_cost_model.pkl`. Prediction accepts raw feature values and uses that saved pipeline.
