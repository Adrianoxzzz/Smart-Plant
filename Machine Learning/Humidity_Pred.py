# ============================================================
# 08_LSTM_Soil_Moisture_Forecast.py
#
# LSTM model to forecast soil moisture 30 minutes ahead.
#
# Dataset:
# Edge_IoT_Predictive_Irrigation_Dataset.xlsx
#
# Input:
# Previous 12 measurements (6 hours)
#
# Target:
# Soil_Moisture_pct at t + 30 minutes
#
# Sampling interval:
# 30 minutes
# ============================================================

from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "Edge_IoT_Predictive_Irrigation_Dataset.xlsx"
)

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

PLOTS_DIR = RESULTS_DIR / "lstm_soil_moisture_plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# One measurement every 30 minutes.
SAMPLING_MINUTES = 30

# 12 measurements = 6 hours of historical information.
WINDOW_SIZE = 12

# Forecast horizon: one measurement into the future.
FORECAST_STEPS = 1

EPOCHS = 150
BATCH_SIZE = 16

LEARNING_RATE = 0.001

# Features available at prediction time.
FEATURES = [
    "Temperature_C",
    "Humidity_pct",
    "Soil_Moisture_pct",
    "Light_Intensity",
    "Pump_Status"
]

TARGET = "Soil_Moisture_pct"

tf.keras.utils.set_random_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_excel(DATA_PATH)

required_columns = [
    "Timestamp",
    "Temperature_C",
    "Humidity_pct",
    "Soil_Moisture_pct",
    "Light_Intensity",
    "Pump_Status"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

for col in FEATURES:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(subset=["Timestamp"])
df = df.sort_values("Timestamp")
df = df.drop_duplicates(subset=["Timestamp"])
df = df.reset_index(drop=True)

print("Dataset shape:", df.shape)

print(
    "Time range:",
    df["Timestamp"].min(),
    "to",
    df["Timestamp"].max()
)


# ============================================================
# 3. VERIFY SAMPLING INTERVAL
# ============================================================

time_differences = (
    df["Timestamp"]
    .diff()
    .dt.total_seconds()
    .div(60)
)

print("\nSampling interval distribution:")
print(time_differences.value_counts(dropna=True).head(10))

valid_intervals = time_differences.dropna()

if len(valid_intervals) > 0:

    correct_sampling = np.mean(
        valid_intervals == SAMPLING_MINUTES
    )

    print(
        f"Measurements separated by 30 minutes: "
        f"{correct_sampling * 100:.2f}%"
    )


# ============================================================
# 4. CHRONOLOGICAL SPLIT
# ============================================================

# Split the original timeline before constructing sequences.
#
# Training:   70%
# Validation: 15%
# Test:       15%
#
# Validation and test sequences may use historical
# observations from the preceding partition. This is valid:
# those measurements would already be available when
# making a real forecast.

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

print("\nChronological split:")
print("Training:", 0, "to", train_end - 1)
print("Validation:", train_end, "to", val_end - 1)
print("Test:", val_end, "to", n - 1)


# ============================================================
# 5. IDENTIFY CONTINUOUS SEGMENTS
# ============================================================

# Sequences must not cross:
# - Missing measurements
# - Invalid measurements
# - Timestamp gaps
#
# A segment is continuous only if measurements are exactly
# 30 minutes apart.

valid_rows = df[FEATURES].notna().all(axis=1)

valid_rows &= df["Pump_Status"].isin([0, 1])

valid_rows &= df[TARGET].between(0, 100)

segment_ids = []

current_segment = -1
previous_valid = False
previous_timestamp = None

for i in range(len(df)):

    if not valid_rows.iloc[i]:

        segment_ids.append(-1)

        previous_valid = False
        previous_timestamp = None

        continue

    timestamp = df.loc[i, "Timestamp"]

    continuous = (
        previous_valid
        and previous_timestamp is not None
        and (
            timestamp - previous_timestamp
        ).total_seconds() == SAMPLING_MINUTES * 60
    )

    if not continuous:
        current_segment += 1

    segment_ids.append(current_segment)

    previous_valid = True
    previous_timestamp = timestamp

df["Segment_ID"] = segment_ids

print(
    "\nContinuous segments:",
    len(set(segment_ids) - {-1})
)


# ============================================================
# 6. BUILD SLIDING WINDOWS
# ============================================================

X_all = []
y_all = []

timestamps = []
target_indices = []

for segment_id in sorted(set(segment_ids)):

    if segment_id == -1:
        continue

    segment = df[
        df["Segment_ID"] == segment_id
    ].copy()

    segment_indices = segment.index.to_numpy()

    if len(segment) <= WINDOW_SIZE:
        continue

    feature_values = segment[FEATURES].to_numpy(
        dtype=np.float32
    )

    target_values = segment[TARGET].to_numpy(
        dtype=np.float32
    )

    # Each input sequence contains 12 observations.
    # The target is the next observation.
    for i in range(
        WINDOW_SIZE - 1,
        len(segment) - FORECAST_STEPS
    ):

        input_sequence = feature_values[
            i - WINDOW_SIZE + 1:i + 1
        ]

        target_position = i + FORECAST_STEPS

        target_value = target_values[target_position]

        global_target_index = int(
            segment_indices[target_position]
        )

        X_all.append(input_sequence)
        y_all.append(target_value)

        timestamps.append(
            segment.iloc[target_position]["Timestamp"]
        )

        target_indices.append(global_target_index)


if len(X_all) == 0:
    raise ValueError(
        "No valid sequences generated. "
        "Check the dataset and sampling intervals."
    )

X_all = np.asarray(X_all, dtype=np.float32)

y_all = np.asarray(y_all, dtype=np.float32)

timestamps = np.asarray(timestamps)

target_indices = np.asarray(
    target_indices,
    dtype=int
)

print("\nGenerated sequences:", len(X_all))
print("Sequence shape:", X_all.shape)


# ============================================================
# 7. ASSIGN SEQUENCES TO PARTITIONS
# ============================================================

# The partition is determined by the target timestamp/index.
# No target from validation or test enters the training set.

train_mask = target_indices < train_end

val_mask = (
    (target_indices >= train_end)
    & (target_indices < val_end)
)

test_mask = target_indices >= val_end

X_train = X_all[train_mask]
y_train = y_all[train_mask]

X_val = X_all[val_mask]
y_val = y_all[val_mask]

X_test = X_all[test_mask]
y_test = y_all[test_mask]

ts_train = timestamps[train_mask]
ts_val = timestamps[val_mask]
ts_test = timestamps[test_mask]

print("\nSequence partition sizes:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

if min(len(X_train), len(X_val), len(X_test)) == 0:
    raise ValueError(
        "One partition has no valid sequences. "
        "Check missing data and segment lengths."
    )


# ============================================================
# 8. SCALE INPUT FEATURES
# ============================================================

# Fit scaler exclusively on raw training observations.
# This avoids information leakage from validation/test.

scaler = StandardScaler()

training_raw_features = df.loc[
    :train_end - 1,
    FEATURES
]

training_raw_features = training_raw_features.dropna()

scaler.fit(
    training_raw_features.to_numpy(dtype=np.float32)
)


def scale_sequences(X):

    original_shape = X.shape

    scaled = scaler.transform(
        X.reshape(-1, original_shape[-1])
    )

    return scaled.reshape(original_shape)


X_train_scaled = scale_sequences(X_train)
X_val_scaled = scale_sequences(X_val)
X_test_scaled = scale_sequences(X_test)

# Output is kept in original percentage units.
# We do not scale the target.


# ============================================================
# 9. BUILD LSTM MODEL
# ============================================================

print("\nBuilding LSTM model...")

model = Sequential([
    Input(
        shape=(
            WINDOW_SIZE,
            len(FEATURES)
        )
    ),

    LSTM(
        64,
        activation="tanh",
        recurrent_activation="sigmoid"
    ),

    Dropout(0.20),

    Dense(
        16,
        activation="relu"
    ),

    Dense(
        1,
        activation="linear"
    )
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="mean_squared_error",

    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )
    ]
)

model.summary()


# ============================================================
# 10. TRAINING
# ============================================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=0.00001
    )
]

print("\nStarting training...")

history = model.fit(
    X_train_scaled,
    y_train,

    validation_data=(
        X_val_scaled,
        y_val
    ),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    shuffle=False,

    callbacks=callbacks,
    verbose=1
)


# ============================================================
# 11. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    X_test_scaled,
    verbose=0
).flatten()

# Keep raw predictions for evaluation.
# Clipping is not applied before calculating metrics.


# ============================================================
# 12. BASELINE COMPARISON
# ============================================================

# Baseline:
# Predict that the next soil moisture measurement will be
# equal to the latest soil moisture measurement.

last_moisture_index = FEATURES.index(
    "Soil_Moisture_pct"
)

baseline_predictions = X_test[
    :, -1, last_moisture_index
]


# ============================================================
# 13. EVALUATION
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        )
    }


lstm_metrics = calculate_metrics(
    y_test,
    predictions
)

baseline_metrics = calculate_metrics(
    y_test,
    baseline_predictions
)

print("\n===================================")
print("TEST RESULTS")
print("===================================")

print("\nLSTM:")
for metric, value in lstm_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nPersistence baseline:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")

improvement_mae = (
    (baseline_metrics["MAE"] - lstm_metrics["MAE"])
    / baseline_metrics["MAE"]
) * 100

print(
    f"\nMAE improvement over baseline: "
    f"{improvement_mae:.2f}%"
)

metrics_output = {
    "forecast_horizon_minutes": SAMPLING_MINUTES,
    "historical_window_minutes": (
        WINDOW_SIZE * SAMPLING_MINUTES
    ),
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "test_samples": int(len(X_test)),
    "LSTM": lstm_metrics,
    "Persistence_Baseline": baseline_metrics,
    "MAE_improvement_percent": float(improvement_mae)
}

with open(
    RESULTS_DIR / "lstm_soil_moisture_metrics.json",
    "w"
) as f:

    json.dump(
        metrics_output,
        f,
        indent=4
    )


# ============================================================
# 14. SAVE MODEL AND SCALER
# ============================================================

model.save(
    MODEL_DIR / "lstm_soil_moisture_30min.keras"
)

with open(
    MODEL_DIR / "lstm_soil_moisture_scaler.pkl",
    "wb"
) as f:

    pickle.dump(scaler, f)

with open(
    MODEL_DIR / "lstm_soil_moisture_config.pkl",
    "wb"
) as f:

    pickle.dump({
        "features": FEATURES,
        "target": TARGET,
        "window_size": WINDOW_SIZE,
        "forecast_steps": FORECAST_STEPS,
        "sampling_minutes": SAMPLING_MINUTES
    }, f)

with open(
    RESULTS_DIR / "lstm_soil_moisture_history.pkl",
    "wb"
) as f:

    pickle.dump(
        history.history,
        f
    )


# ============================================================
# 15. SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({
    "Timestamp": ts_test,

    "Current_Soil_Moisture": baseline_predictions,

    "Actual_Soil_Moisture_30min": y_test,

    "Predicted_Soil_Moisture_30min": predictions,

    "Persistence_Baseline": baseline_predictions,

    "Prediction_Error": predictions - y_test
})

prediction_df.to_csv(
    RESULTS_DIR / "lstm_soil_moisture_predictions.csv",
    index=False
)


# ============================================================
# 16. PLOTTING FUNCTIONS
# ============================================================

def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", filename)


# ------------------------------------------------------------
# Plot 1: Training history
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

axes[0].plot(
    history.history["loss"],
    label="Training"
)

axes[0].plot(
    history.history["val_loss"],
    label="Validation"
)

axes[0].set_title("MSE Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    history.history["mae"],
    label="Training"
)

axes[1].plot(
    history.history["val_mae"],
    label="Validation"
)

axes[1].set_title("Mean Absolute Error")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("MAE")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle("LSTM Training History")

save_plot("01_training_history.png")


# ------------------------------------------------------------
# Plot 2: Actual vs predicted
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 8))

ax.scatter(
    y_test,
    predictions,
    alpha=0.7,
    s=25
)

minimum = min(
    np.min(y_test),
    np.min(predictions)
)

maximum = max(
    np.max(y_test),
    np.max(predictions)
)

ax.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Ideal prediction"
)

ax.set_title("Actual vs Predicted Soil Moisture")
ax.set_xlabel("Actual soil moisture (%)")
ax.set_ylabel("Predicted soil moisture (%)")

ax.legend()
ax.grid(alpha=0.3)

save_plot("02_actual_vs_predicted.png")


# ------------------------------------------------------------
# Plot 3: Test time series
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    ts_test,
    y_test,
    marker="o",
    markersize=3,
    label="Actual soil moisture"
)

ax.plot(
    ts_test,
    predictions,
    marker="x",
    markersize=3,
    label="LSTM prediction"
)

ax.plot(
    ts_test,
    baseline_predictions,
    linestyle=":",
    label="Persistence baseline"
)

ax.set_title(
    "Soil Moisture Forecast - Test Dataset"
)

ax.set_xlabel("Timestamp")
ax.set_ylabel("Soil moisture (%)")

ax.legend()
ax.grid(alpha=0.3)

plt.xticks(rotation=30)

save_plot("03_test_time_series.png")


# ------------------------------------------------------------
# Plot 4: Prediction error distribution
# ------------------------------------------------------------

errors = predictions - y_test

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    errors,
    bins=20,
    edgecolor="black"
)

ax.axvline(
    0,
    linestyle="--",
    label="Zero error"
)

ax.axvline(
    np.mean(errors),
    linestyle=":",
    label=f"Mean error: {np.mean(errors):.2f}"
)

ax.set_title("Prediction Error Distribution")
ax.set_xlabel("Prediction error (percentage points)")
ax.set_ylabel("Frequency")

ax.legend()
ax.grid(alpha=0.3)

save_plot("04_error_distribution.png")


# ------------------------------------------------------------
# Plot 5: Model vs baseline metrics
# ------------------------------------------------------------

comparison = pd.DataFrame({
    "LSTM": lstm_metrics,
    "Persistence baseline": baseline_metrics
})

fig, axes = plt.subplots(
    1,
    3,
    figsize=(13, 5)
)

for i, metric in enumerate(["MAE", "RMSE", "R2"]):

    comparison.loc[metric].plot(
        kind="bar",
        ax=axes[i]
    )

    axes[i].set_title(metric)
    axes[i].set_ylabel("Score")
    axes[i].tick_params(
        axis="x",
        rotation=20
    )
    axes[i].grid(axis="y", alpha=0.3)

fig.suptitle("LSTM vs Persistence Baseline")

save_plot("05_baseline_comparison.png")


# ------------------------------------------------------------
# Plot 6: Prediction error over time
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    ts_test,
    errors,
    marker="o",
    markersize=3
)

ax.axhline(
    0,
    linestyle="--"
)

ax.set_title("Prediction Error Over Time")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Error (percentage points)")

ax.grid(alpha=0.3)

plt.xticks(rotation=30)

save_plot("06_error_over_time.png")


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("LSTM SOIL MOISTURE FORECAST COMPLETED")
print("==========================================")

print("\nForecast horizon:", SAMPLING_MINUTES, "minutes")

print(
    "Historical window:",
    WINDOW_SIZE * SAMPLING_MINUTES,
    "minutes"
)

print("\nLSTM metrics:")
print(lstm_metrics)

print("\nBaseline metrics:")
print(baseline_metrics)

print("\nModel saved in:")
print(MODEL_DIR)

print("\nResults saved in:")
print(RESULTS_DIR)

print("\nPlots saved in:")
print(PLOTS_DIR)

print(
    "\nNumber of plots:",
    len(list(PLOTS_DIR.glob("*.png")))
)
