"""Task 3: FastAPI Serving"""
import os
import json
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "step3_s4.json")

# Load model
model = joblib.load(MODEL_PATH)

app = FastAPI(title="UrbanRide Fare Prediction API")


class FareInput(BaseModel):
    trip_km: float = Field(..., ge=1, le=60)
    passenger_count: int = Field(..., ge=1, le=6)
    is_surge: int = Field(..., ge=0, le=1)
    traffic_index: int = Field(..., ge=1, le=5)


class PredictionResponse(BaseModel):
    prediction: float


@app.get("/status")
def status():
    return {"alive": True, "service": "UrbanRide fare_amount API"}


@app.post("/predict")
def predict(data: FareInput):
    features = np.array([[data.trip_km, data.passenger_count, data.is_surge, data.traffic_index]])
    pred = model.predict(features)[0]
    return {"prediction": round(float(pred), 2)}


# --- Generate results JSON when run directly ---
if __name__ == "__main__":
    import requests
    import subprocess
    import time
    import sys

    # Start the server in background
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"],
        cwd=BASE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    time.sleep(5)  # Wait for server to start

    try:
        # Test /status
        health_resp = requests.get("http://localhost:8080/status")
        health_json = health_resp.json()
        print(f"Health: {health_json}")

        # Test /predict
        test_input = {"trip_km": 13.6, "passenger_count": 2, "is_surge": 0, "traffic_index": 2}
        pred_resp = requests.post("http://localhost:8080/predict", json=test_input)
        pred_json = pred_resp.json()
        print(f"Prediction: {pred_json}")

        # Save results
        result = {
            "health_endpoint": "/status",
            "predict_endpoint": "/predict",
            "port": 8080,
            "health_response": health_json,
            "test_input": test_input,
            "prediction": pred_json["prediction"]
        }

        with open(RESULTS_PATH, "w") as f:
            json.dump(result, f, indent=2)

        print(f"Results saved to {RESULTS_PATH}")

    finally:
        proc.terminate()
        proc.wait()
