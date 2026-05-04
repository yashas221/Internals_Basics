"""Task 2: Hyperparameter Tuning"""
import pandas as pd
import numpy as np
import json
import os
import mlflow
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, make_scorer
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step2_s2.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
X = df.drop("fare_amount", axis=1)
y = df["fare_amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Parameter grid
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 7, 15],
    "min_samples_split": [2, 4]
}

# Total possible combinations = 3*3*2 = 18
# RandomizedSearchCV with n_iter = 18 covers all (or set lower for true random)
scorer = make_scorer(mean_absolute_error, greater_is_better=False)

rf = RandomForestRegressor(random_state=42)
search = RandomizedSearchCV(
    rf,
    param_distributions=param_grid,
    n_iter=18,
    cv=5,
    scoring=scorer,
    random_state=42,
    return_train_score=True
)

# Set experiment
mlflow.set_experiment("urbanride-fare-amount")

# Parent run
with mlflow.start_run(run_name="tuning-urbanride") as parent_run:
    mlflow.set_tag("team", "ml_engineering")

    search.fit(X_train, y_train)

    # Log each trial as nested run
    results_cv = search.cv_results_
    for i in range(len(results_cv["params"])):
        with mlflow.start_run(run_name=f"trial-{i+1}", nested=True):
            params = results_cv["params"][i]
            for k, v in params.items():
                mlflow.log_param(k, v)
            # scoring is neg MAE, so negate
            cv_mae = -results_cv["mean_test_score"][i]
            mlflow.log_metric("cv_mae", cv_mae)

    # Best model
    best_model = search.best_estimator_
    best_params = search.best_params_
    best_cv_mae = -search.best_score_

    # Evaluate on test set
    preds = best_model.predict(X_test)
    test_mae = mean_absolute_error(y_test, preds)

    mlflow.log_params(best_params)
    mlflow.log_metric("best_cv_mae", best_cv_mae)
    mlflow.log_metric("test_mae", test_mae)
    mlflow.sklearn.log_model(best_model, "best_tuned_model")

# Save best tuned model
joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))

# Save results
result = {
    "search_type": "random",
    "n_folds": 5,
    "total_trials": len(results_cv["params"]),
    "best_params": best_params,
    "best_mae": round(test_mae, 4),
    "best_cv_mae": round(best_cv_mae, 4),
    "parent_run_name": "tuning-urbanride"
}

with open(RESULTS_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"Best params: {best_params}")
print(f"Best CV MAE: {best_cv_mae:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Total trials: {len(results_cv['params'])}")
print(f"Results saved to {RESULTS_PATH}")
