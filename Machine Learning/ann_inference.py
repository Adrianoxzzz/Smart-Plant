
from pathlib import Path

import numpy as np
import joblib
from tensorflow import keras


# --------------------------------------------------
# MODEL PATHS
# --------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent / "models"

MODEL_PATH = MODEL_DIR / "irrigation_ann.keras"
SCALER_PATH = MODEL_DIR / "irrigation_ann_scaler.pkl"


# --------------------------------------------------
# LOAD TRAINED MODEL AND SCALER
# --------------------------------------------------

model = keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# --------------------------------------------------
# IRRIGATION PREDICTION
# --------------------------------------------------

def predict_irrigation(sensor_data):

    # Features must follow the exact training order
    features = np.array([[
        sensor_data["temperature"],
        sensor_data["air_humidity"],
        sensor_data["soil_moisture"],
        sensor_data["light_intensity"]
    ]])

    # Apply the same preprocessing used during training
    features_scaled = scaler.transform(features)

    # ANN prediction
    probability = float(
        model.predict(features_scaled, verbose=0)[0][0]
    )

    # Classification threshold
    pump_prediction = int(probability >= 0.50)

    return {
    "ann_irrigation_probability": probability,
    "ann_irrigation_probability_pct": probability * 100,
    "ann_pump_prediction": pump_prediction
    }


# --------------------------------------------------
# STANDALONE TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_data = {
        "temperature": 24.0,
        "air_humidity": 58.0,
        "soil_moisture": 42.0,
        "light_intensity": 900.0
    }

    result = predict_irrigation(test_data)

    print("\nANN IRRIGATION PREDICTION")
    print("-------------------------")
    print(
        f"Irrigation probability: "
        f"{result['ann_irrigation_probability_pct']:.2f}%"
    )
    print(f"Pump prediction: {result['ann_pump_prediction']}")
