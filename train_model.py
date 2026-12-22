"""
StudyIQ - Model training script.

Steps:
1. Load and inspect the dataset
2. Clean the data (missing values, invalid scores)
3. Split into train/test sets (80:20)
4. Preprocess features (impute + one-hot encode categoricals)
5. Train a Random Forest Regressor
6. Evaluate (MAE, MSE, RMSE, R2) and save model + metrics

Run:  python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "StudentPerformanceFactors.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
METRICS_PATH = BASE_DIR / "results" / "model_metrics.json"

TARGET = "Exam_Score"
RANDOM_STATE = 42


def main():
    # ---- 1. Load and inspect the dataset ----
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    missing_before = df.isna().sum()
    missing_before = missing_before[missing_before > 0].to_dict()
    print("Missing values:", missing_before)

    # ---- 2. Data cleaning ----
    df = df.drop_duplicates()
    # Exam scores must be within 0-100; the raw data has a value of 101
    invalid_scores = int((df[TARGET] > 100).sum())
    df[TARGET] = df[TARGET].clip(upper=100)
    print(f"Exam scores above 100 capped at 100: {invalid_scores}")

    # ---- 3. Features / target and 80:20 split ----
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # ---- 4. Preprocessing ----
    # Numeric: fill missing with median. Categorical: fill missing with most
    # frequent value, then one-hot encode.
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols),
    ])

    # ---- 5. Model training ----
    model = Pipeline([
        ("preprocess", preprocessor),
        ("rf", RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    model.fit(X_train, y_train)

    # ---- 6. Evaluation on the unseen test set ----
    pred = model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_test, pred)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "total_samples": int(len(df)),
        "n_features": int(X.shape[1]),
        "missing_values_before_cleaning": missing_before,
        "scores_capped_at_100": invalid_scores,
        "algorithm": "RandomForestRegressor",
        "random_state": RANDOM_STATE,
    }

    # Feature importances (mapped back to the original column names)
    names = model.named_steps["preprocess"].get_feature_names_out()
    importances = model.named_steps["rf"].feature_importances_
    grouped = {}
    for name, imp in zip(names, importances):
        # e.g. "num__Hours_Studied" or "cat__onehot__School_Type_Public"
        col = name.split("__", 1)[1]
        col = col.replace("onehot__", "")
        original = next((c for c in X.columns if col == c or col.startswith(c + "_")), col)
        grouped[original] = grouped.get(original, 0.0) + float(imp)
    metrics["feature_importance"] = dict(
        sorted(grouped.items(), key=lambda kv: kv[1], reverse=True))

    # ---- 7. Save model and metrics ----
    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\n--- Model Evaluation (test set) ---")
    for k in ("MAE", "MSE", "RMSE", "R2"):
        print(f"{k}: {metrics[k]:.4f}")
    print(f"Model saved to   : {MODEL_PATH}")
    print(f"Metrics saved to : {METRICS_PATH}")


if __name__ == "__main__":
    main()
