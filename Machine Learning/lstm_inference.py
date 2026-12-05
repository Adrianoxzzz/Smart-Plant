
from pathlib import Path
from collections import deque
from datetime import datetime, timedelta
import pickle

import numpy as np
from tensorflow import keras


# ==========================================
# PATHS
# ==========================================

MODEL_DIR = Path(__file__).resolve().parent / "models"

MODEL_PATH = MODEL_DIR / "lstm_soil_moisture_30min.keras"
SCALER_PATH = MODEL_DIR / "lstm_soil_moisture_scaler.pkl"
CONFIG_PATH = MODEL_DIR / "lstm_soil_moisture_config.pkl"


# ==========================================
# LOAD MODEL AND CONFIGURATION
# ==========================================

print("Loading LSTM model...")

model = keras.models.load_model(MODEL_PATH)

with open(SCALER_PATH, "rb") as file:
    scaler = pickle.load(file)

with open(CONFIG_PATH, "rb") as file:
    config = pickle.load(file)

FEATURES = config["features"]
TARGET = config["target"]

WINDOW_SIZE = config["window_size"]
SAMPLING_MINUTES = config["sampling_minutes"]

SAMPLING_INTERVAL = timedelta(minutes=SAMPLING_MINUTES)

# Maximum acceptable delay when collecting a measurement
TOLERANCE = timedelta(minutes=2)


# ==========================================
# HISTORICAL DATA
# ==========================================

history = deque(maxlen=WINDOW_SIZE)

next_measurement_time = None


print("LSTM model loaded successfully.")
print(f"Target: {TARGET}")
print(f"Input features: {FEATURES}")
print(f"Historical observations required: {WINDOW_SIZE}")
print(f"Sampling interval: {SAMPLING_MINUTES} minutes")


# ==========================================
# ADD SENSOR MEASUREMENT
# ==========================================

def add_measurement(sensor_data, timestamp=None):

    global next_measurement_time

    if timestamp is None:
        timestamp = datetime.now()

    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)

    # Map simulator measurements to model features
    sensor_mapping = {
        "Temperature_C": sensor_data["temperature"],
        "Humidity_pct": sensor_data["air_humidity"],
        "Soil_Moisture_pct": sensor_data["soil_moisture"],
        "Light_Intensity": sensor_data["light_intensity"],
        "Pump_Status": sensor_data["pump_status"]
    }

    measurement = [
        sensor_mapping[feature]
        for feature in FEATURES
    ]

    measurement = np.asarray(measurement, dtype=float)

    if not np.all(np.isfinite(measurement)):
        print("LSTM: Invalid measurement. Ignoring observation.")
        return False

    # First historical measurement
    if next_measurement_time is None:

        history.clear()
        history.append(measurement)

        next_measurement_time = timestamp + SAMPLING_INTERVAL

        print(
            f"LSTM: First observation recorded "
            f"({len(history)}/{WINDOW_SIZE})."
        )

        return True

    # Not time to collect another observation yet
    if timestamp < next_measurement_time:
        return False

    # Check whether the measurement is within the allowed tolerance
    if timestamp <= next_measurement_time + TOLERANCE:

        history.append(measurement)

        # Advance the scheduled sampling time
        next_measurement_time += SAMPLING_INTERVAL

        print(
            f"LSTM: Observation recorded "
            f"({len(history)}/{WINDOW_SIZE})."
        )

        return True

    # The sampling interval was missed
    print(
        "LSTM: Sampling interval exceeded. "
        "Resetting historical window."
    )

    history.clear()
    history.append(measurement)

    next_measurement_time = timestamp + SAMPLING_INTERVAL

    print(
        f"LSTM: New first observation "
        f"({len(history)}/{WINDOW_SIZE})."
    )

    return True


# ==========================================
# SOIL MOISTURE PREDICTION
# ==========================================

def predict_soil_moisture():

    if len(history) < WINDOW_SIZE:
        return None

    data = np.array(history, dtype=float)

    # Normalize input data
    data_scaled = scaler.transform(data)

    # Reshape for LSTM input
    data_scaled = data_scaled.reshape(
        1,
        WINDOW_SIZE,
        len(FEATURES)
    )

    prediction = model.predict(data_scaled, verbose=0)

    return float(prediction[0][0])


# ==========================================
# HISTORY STATUS
# ==========================================

def get_history_status():

    return {
        "lstm_history_count": len(history),
        "lstm_history_required": WINDOW_SIZE,
        "lstm_ready": int(len(history) >= WINDOW_SIZE)
    }


# ==========================================
# STANDALONE TEST
# ==========================================

if __name__ == "__main__":

    print("\nLSTM INFERENCE STATUS")
    print("-------------------------")

    status = get_history_status()

    for key, value in status.items():
        print(f"{key}: {value}")

    print("\nWaiting for historical measurements.")
