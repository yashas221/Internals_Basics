"""Task 1: Experiment Tracking & Model Comparison"""
import pandas as pd
import numpy as np
import json
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step1_s1.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
X = df.drop("fare_amount", axis=1)
y = df["fare_amount"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set experiment
mlflow.set_experiment("urbanride-fare-amount")

models_info = []

# --- Train Lasso ---
with mlflow.start_run(run_name="Lasso"):
    mlflow.set_tag("team", "ml_engineering")
    lasso = Lasso(alpha=1.0, random_state=42)
    lasso.fit(X_train, y_train)
    preds = lasso.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mlflow.log_param("alpha", 1.0)
    mlflow.log_param("random_state", 42)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.sklearn.log_model(lasso, "model")
    models_info.append({"name": "Lasso", "mae": round(mae, 4), "rmse": round(rmse, 4)})
    print(f"Lasso -> MAE: {mae:.4f}, RMSE: {rmse:.4f}")

# --- Train RandomForest ---
with mlflow.start_run(run_name="RandomForest"):
    mlflow.set_tag("team", "ml_engineering")
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    mae_rf = mean_absolute_error(y_test, preds)
    rmse_rf = np.sqrt(mean_squared_error(y_test, preds))
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("random_state", 42)
    mlflow.log_metric("mae", mae_rf)
    mlflow.log_metric("rmse", rmse_rf)
    mlflow.sklearn.log_model(rf, "model")
    models_info.append({"name": "RandomForest", "mae": round(mae_rf, 4), "rmse": round(rmse_rf, 4)})
    print(f"RandomForest -> MAE: {mae_rf:.4f}, RMSE: {rmse_rf:.4f}")

# Select best by MAE
best = min(models_info, key=lambda x: x["mae"])

# Save best model
if best["name"] == "Lasso":
    joblib.dump(lasso, os.path.join(MODELS_DIR, "best_model.pkl"))
else:
    joblib.dump(rf, os.path.join(MODELS_DIR, "best_model.pkl"))

# Save results JSON
result = {
    "experiment_name": "urbanride-fare-amount",
    "models": models_info,
    "best_model": best["name"],
    "best_metric_name": "mae",
    "best_metric_value": best["mae"]
}

with open(RESULTS_PATH, "w") as f:
    json.dump(result, f, indent=2)

print(f"\nBest model: {best['name']} with MAE: {best['mae']}")
print(f"Results saved to {RESULTS_PATH}")
