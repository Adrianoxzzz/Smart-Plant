"""
lstm_inference.py

Multi-horizon soil moisture inference (model v2).

- Keeps the last WINDOW_SIZE measurements (one every SAMPLING_MINUTES).
- The LSTM predicts the CHANGE in soil moisture for the next 6 hours;
  this module adds it back to the current moisture.
- The time to the irrigation thresholds is estimated by a linear
  regression on the end of the forecast (it can extrapolate beyond the
  6 h forecast, up to MAX_TTT_MINUTES).

Expected files in ./models (produced by 08_LSTM_Soil_Moisture_Forecast_v2.py):
    lstm_soil_moisture_multihorizon_v2.keras
    lstm_soil_moisture_scaler_v2.pkl
    lstm_soil_moisture_config_v2.pkl
"""

from collections import deque
from datetime import datetime
from pathlib import Path
import pickle

import numpy as np

try:
    from tensorflow.keras.models import load_model
except ImportError:
    load_model = None


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "lstm_soil_moisture_multihorizon_v2.keras"
SCALER_PATH = MODELS_DIR / "lstm_soil_moisture_scaler_v2.pkl"
CONFIG_PATH = MODELS_DIR / "lstm_soil_moisture_config_v2.pkl"

# Feature order used in training. The last two are engineered.
EXPECTED_FEATURES = [
    "Temperature_C",
    "Humidity_pct",
    "Soil_Moisture_pct",
    "Light_Intensity",
    "Pump_Status",
    "Moisture_Diff",
    "Steps_Since_Pump_Change",
]
MOISTURE_IDX = EXPECTED_FEATURES.index("Soil_Moisture_pct")
PUMP_IDX = EXPECTED_FEATURES.index("Pump_Status")
DIFF_IDX = EXPECTED_FEATURES.index("Moisture_Diff")
STEPS_IDX = EXPECTED_FEATURES.index("Steps_Since_Pump_Change")

# Must match PUMP_CHANGE_CAP in the training script.
PUMP_CHANGE_CAP = 24

# Defaults, overwritten by the training configuration when it loads.
FEATURES = list(EXPECTED_FEATURES)
WINDOW_SIZE = 12
FORECAST_STEPS = 12
SAMPLING_MINUTES = 30
EXTRAP_POINTS = 4
MAX_TTT_MINUTES = 720

# Thresholds used for the time-to-threshold estimate. They should be the
# thresholds of the real irrigation controller: call set_thresholds().
LOWER_THRESHOLD = 35.0
UPPER_THRESHOLD = 60.0

DELTA_STD = None   # per-horizon scale of the predicted change

history = deque(maxlen=WINDOW_SIZE)
last_measurement_time = None

model = None
scaler = None
config = {}

model_error = None


# ---------------------------------------------------------
# LOAD MODEL, SCALER AND CONFIGURATION
# ---------------------------------------------------------

def load_artifacts():
    global model, scaler, config, history
    global FEATURES, WINDOW_SIZE, FORECAST_STEPS, SAMPLING_MINUTES
    global LOWER_THRESHOLD, UPPER_THRESHOLD
    global EXTRAP_POINTS, MAX_TTT_MINUTES, DELTA_STD
    global model_error

    try:
        if load_model is None:
            raise ImportError(
                "TensorFlow is not installed in this Python environment."
            )

        for path, name in [(MODEL_PATH, "Model"),
                           (SCALER_PATH, "Scaler"),
                           (CONFIG_PATH, "Config")]:
            if not path.exists():
                raise FileNotFoundError(f"{name} not found: {path}")

        loaded_model = load_model(MODEL_PATH)

        with open(SCALER_PATH, "rb") as file:
            loaded_scaler = pickle.load(file)

        with open(CONFIG_PATH, "rb") as file:
            loaded_config = pickle.load(file)

        if list(loaded_config.get("features", [])) != EXPECTED_FEATURES:
            raise ValueError(
                "The model was trained with different features:\n"
                f"  model:    {loaded_config.get('features')}\n"
                f"  expected: {EXPECTED_FEATURES}"
            )

        if "delta_std" not in loaded_config:
            raise ValueError(
                "'delta_std' is missing in the config file. "
                "Use a model trained with 08_LSTM_Soil_Moisture_Forecast_v2.py."
            )

        model = loaded_model
        scaler = loaded_scaler
        config = loaded_config

        FEATURES = list(config["features"])
        WINDOW_SIZE = int(config.get("window_size", WINDOW_SIZE))
        FORECAST_STEPS = int(config.get("forecast_steps", FORECAST_STEPS))
        SAMPLING_MINUTES = int(config.get("sampling_minutes", SAMPLING_MINUTES))
        EXTRAP_POINTS = int(config.get("extrap_points", EXTRAP_POINTS))
        MAX_TTT_MINUTES = int(config.get("max_ttt_minutes", MAX_TTT_MINUTES))
        LOWER_THRESHOLD = float(config.get("lower_threshold", LOWER_THRESHOLD))
        UPPER_THRESHOLD = float(config.get("upper_threshold", UPPER_THRESHOLD))
        DELTA_STD = np.asarray(config["delta_std"], dtype=np.float32)

        # The window size may differ from the default deque length.
        history = deque(history, maxlen=WINDOW_SIZE)

        model_error = None

        print("LSTM model (v2) loaded successfully.")
        print(f"Input window: {WINDOW_SIZE} measurements")
        print(f"Forecast horizon: {FORECAST_STEPS} steps")
        print(f"Sampling interval: {SAMPLING_MINUTES} minutes")

    except Exception as error:
        model = None
        scaler = None
        model_error = str(error)
        print(f"LSTM loading error: {model_error}")


load_artifacts()


def set_thresholds(lower, upper):
    """Use the thresholds of the real irrigation controller."""
    global LOWER_THRESHOLD, UPPER_THRESHOLD

    if lower >= upper:
        raise ValueError("The lower threshold must be below the upper threshold.")

    LOWER_THRESHOLD = float(lower)
    UPPER_THRESHOLD = float(upper)


def reset_history():
    global last_measurement_time
    history.clear()
    last_measurement_time = None


# ---------------------------------------------------------
# CONVERT SENSOR DATA TO MODEL FEATURES
# ---------------------------------------------------------

def convert_measurement(sensor_data):
    """Telemetry keys -> the 5 base features used in training."""

    return [
        float(sensor_data["temperature"]),
        float(sensor_data["air_humidity"]),
        float(sensor_data["soil_moisture"]),
        float(sensor_data["light_intensity"]),
        float(sensor_data["pump_status"]),
    ]


# ---------------------------------------------------------
# ADD MEASUREMENT TO HISTORY
# ---------------------------------------------------------

def add_measurement(sensor_data, timestamp=None):
    """
    Stores one measurement every SAMPLING_MINUTES.

    Besides the 5 sensor values, two engineered features are computed
    exactly as in training (inside one continuous segment):
      - Moisture_Diff: change since the previous stored measurement
      - Steps_Since_Pump_Change: measurements since the pump last changed
        state (capped at PUMP_CHANGE_CAP)

    Returns True when the measurement was stored.
    """

    global last_measurement_time

    if timestamp is None:
        timestamp = datetime.now()

    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)

    if last_measurement_time is not None:
        elapsed = (timestamp - last_measurement_time).total_seconds() / 60

        if elapsed < SAMPLING_MINUTES:
            return False

        # A gap breaks the continuous segment: start a new history so
        # no artificial consecutive samples are created.
        if elapsed > SAMPLING_MINUTES * 1.5:
            history.clear()

    try:
        base = convert_measurement(sensor_data)
    except (KeyError, TypeError, ValueError) as error:
        print(f"Invalid measurement for LSTM: {error}")
        return False

    if not np.all(np.isfinite(base)):
        print("Invalid measurement for LSTM: non-finite value.")
        history.clear()
        return False

    if len(history) > 0:
        previous = history[-1]
        moisture_diff = base[MOISTURE_IDX] - previous[MOISTURE_IDX]

        pump_changed = (
            int(round(base[PUMP_IDX])) != int(round(previous[PUMP_IDX]))
        )
        steps = 0.0 if pump_changed else min(
            previous[STEPS_IDX] + 1.0, float(PUMP_CHANGE_CAP)
        )
    else:
        # First row of a segment (same convention as in training).
        moisture_diff = 0.0
        steps = float(PUMP_CHANGE_CAP)

    history.append(base + [moisture_diff, steps])
    last_measurement_time = timestamp

    return True


# ---------------------------------------------------------
# TIME-TO-THRESHOLD (regression on the forecast)
# ---------------------------------------------------------

def time_to_threshold(trajectory, threshold, direction):
    """
    Minutes until the trajectory (values at t = 0, 30, 60, ... min)
    reaches the threshold.

    direction = -1: moisture must fall to <= threshold (pump OFF).
    direction = +1: moisture must rise to >= threshold (pump ON).

    1) Crossing inside the 6 h forecast -> linear interpolation.
    2) Otherwise a straight line is fitted on the last EXTRAP_POINTS
       forecast points and extrapolated, up to MAX_TTT_MINUTES.

    Returns (minutes or None, extrapolated).
    """

    traj = np.asarray(trajectory, dtype=float)

    hit = traj <= threshold if direction < 0 else traj >= threshold

    if hit[0]:
        return 0.0, False

    hits = np.flatnonzero(hit)

    if hits.size > 0:
        k = int(hits[0])
        v0, v1 = traj[k - 1], traj[k]
        fraction = (threshold - v0) / (v1 - v0)
        return float((k - 1 + fraction) * SAMPLING_MINUTES), False

    t = np.arange(len(traj)) * SAMPLING_MINUTES
    n = min(EXTRAP_POINTS, len(traj))
    slope, intercept = np.polyfit(t[-n:], traj[-n:], 1)

    # The line must move towards the threshold.
    if direction * slope <= 1e-9:
        return None, False

    t_cross = max((threshold - intercept) / slope, float(t[-1]))

    if t_cross <= MAX_TTT_MINUTES:
        return float(t_cross), True

    return None, False


def forecast_trend_per_hour(trajectory):
    """Slope (percentage points per hour) at the end of the forecast."""

    traj = np.asarray(trajectory, dtype=float)
    t = np.arange(len(traj)) * SAMPLING_MINUTES
    n = min(EXTRAP_POINTS, len(traj))
    slope, _ = np.polyfit(t[-n:], traj[-n:], 1)

    return float(slope * 60.0)


# ---------------------------------------------------------
# SOIL MOISTURE PREDICTION
# ---------------------------------------------------------

def predict_soil_moisture(sensor_data=None):
    """
    Returns a dictionary with the 12 forecast values, the trend and the
    estimated time to the relevant irrigation threshold.

    Times are in minutes; -1 means no crossing is predicted within
    MAX_TTT_MINUTES.
    """

    if model is None or scaler is None:
        return {
            "lstm_ready": 0,
            "lstm_error": model_error or "Model unavailable",
        }

    if len(history) < WINDOW_SIZE:
        return {
            "lstm_ready": 0,
            "lstm_history_count": len(history),
            "lstm_history_required": WINDOW_SIZE,
        }

    try:
        input_data = np.array(history, dtype=np.float32)

        # Shape: (1, WINDOW_SIZE, number_of_features)
        scaled_input = scaler.transform(input_data).reshape(
            1, WINDOW_SIZE, len(FEATURES)
        )

        scaled_delta = np.asarray(
            model.predict(scaled_input, verbose=0)
        ).reshape(-1)

        if len(scaled_delta) != FORECAST_STEPS:
            raise ValueError(
                f"Expected {FORECAST_STEPS} predictions, "
                f"received {len(scaled_delta)}."
            )

        current_moisture = float(history[-1][MOISTURE_IDX])
        pump_status = int(round(history[-1][PUMP_IDX]))

        # The network predicts the scaled CHANGE in moisture.
        prediction = np.clip(
            current_moisture + scaled_delta * DELTA_STD, 0.0, 100.0
        )

        trajectory = np.concatenate([[current_moisture], prediction])

        result = {"lstm_ready": 1}

        for index, value in enumerate(prediction):
            minutes = (index + 1) * SAMPLING_MINUTES
            result[f"predicted_soil_moisture_{minutes}m"] = round(float(value), 2)

        result["predicted_change_6h"] = round(
            float(prediction[-1] - current_moisture), 2
        )
        result["moisture_trend_pp_per_hour"] = round(
            forecast_trend_per_hour(trajectory), 3
        )

        # Pump OFF -> watch the lower threshold; pump ON -> the upper one.
        if pump_status == 0:
            minutes_to_threshold, extrapolated = time_to_threshold(
                trajectory, LOWER_THRESHOLD, -1
            )
        else:
            minutes_to_threshold, extrapolated = time_to_threshold(
                trajectory, UPPER_THRESHOLD, +1
            )

        value = (
            round(float(minutes_to_threshold), 1)
            if minutes_to_threshold is not None
            else -1.0
        )

        result["time_to_lower_threshold_min"] = value if pump_status == 0 else -1.0
        result["time_to_upper_threshold_min"] = value if pump_status == 1 else -1.0
        result["time_to_next_pump_change_min"] = value
        result["threshold_crossing_extrapolated"] = int(extrapolated)

        result["lstm_lower_threshold"] = LOWER_THRESHOLD
        result["lstm_upper_threshold"] = UPPER_THRESHOLD
        result["lstm_current_soil_moisture"] = current_moisture
        result["lstm_pump_status"] = pump_status

        return result

    except Exception as error:
        print(f"LSTM inference error: {error}")
        return {
            "lstm_ready": 0,
            "lstm_error": str(error),
        }


# ---------------------------------------------------------
# HISTORY STATUS
# ---------------------------------------------------------

def get_history_status():
    return {
        "lstm_history_count": len(history),
        "lstm_history_required": WINDOW_SIZE,
        "lstm_ready": int(
            model is not None
            and scaler is not None
            and len(history) >= WINDOW_SIZE
        ),
    }