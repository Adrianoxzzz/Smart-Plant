# ============================================================
# 08_LSTM_Soil_Moisture_Forecast_v2.py
#
# Multi-horizon soil moisture forecasting + time to threshold.
#
# Step 1: LSTM forecasts the CHANGE in soil moisture
#         (+30 min ... +6 h) relative to the current value.
# Step 2: a linear regression is fitted on the last points of the
#         forecast trajectory and extrapolated to find when the
#         lower (pump ON) or upper (pump OFF) threshold is crossed.
#
# Baselines: persistence, Ridge regression, slope extrapolation.
#
# Dataset: datasets/Edge_IoT_Predictive_Irrigation_Dataset.xlsx
# Sampling interval: 30 minutes
# ============================================================

from pathlib import Path
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, f1_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "datasets" / "Edge_IoT_Predictive_Irrigation_Dataset.xlsx"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "lstm_soil_moisture_plots_v2"
for d in (MODEL_DIR, RESULTS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLING_MINUTES = 30

WINDOW_SIZE = 12          # 12 x 30 min = 6 h of history
FORECAST_STEPS = 12       # 12 x 30 min = 6 h forecast
HORIZON_MINUTES = FORECAST_STEPS * SAMPLING_MINUTES

# Time-to-threshold: the regression may extrapolate beyond the
# forecast horizon, up to this limit.
MAX_TTT_MINUTES = 720
MAX_TTT_STEPS = MAX_TTT_MINUTES // SAMPLING_MINUTES
EXTRAP_POINTS = 4         # last N forecast points used by the regression

EPOCHS = 200
BATCH_SIZE = 32
LEARNING_RATE = 0.001
LSTM_UNITS = 32
RIDGE_ALPHA = 10.0

# Thresholds for the time-to-threshold task.
#   "manual": use LOWER_THRESHOLD / UPPER_THRESHOLD below as they are
#             (use this when the real pump hysteresis is known, e.g. the
#             firmware of your own sensor system).
#   "auto":   define the thresholds from the moisture distribution of the
#             whole record, so they fall inside the range that the dataset
#             actually covers. Only moisture values and future moisture are
#             used (no model output), so this defines the task and is not
#             tuned on model performance.
THRESHOLD_MODE = "auto"
LOWER_THRESHOLD = 35.0    # pump OFF -> moisture falls to this -> pump turns ON
UPPER_THRESHOLD = 60.0    # pump ON  -> moisture rises to this -> pump turns OFF

# Auto mode settings.
CANDIDATE_PERCENTILES = [1, 2, 3] + list(range(5, 61, 5))   # candidates for the lower threshold
TARGET_CROSS_RATE = 0.40   # share of pump-OFF windows that should cross it within 12 h
MIN_ELIGIBLE_WINDOWS = 20  # per split (train / validation / test)
MIN_CROSSINGS_PER_SPLIT = 5
UPPER_PERCENTILE = 90      # upper threshold = this percentile of the moisture record

BASE_FEATURES = [
    "Temperature_C",
    "Humidity_pct",
    "Soil_Moisture_pct",
    "Light_Intensity",
    "Pump_Status",
]
# Engineered features (computed inside each continuous segment).
ENGINEERED = ["Moisture_Diff", "Steps_Since_Pump_Change"]
MODEL_FEATURES = BASE_FEATURES + ENGINEERED
PUMP_CHANGE_CAP = 24      # cap for steps since last pump change (12 h)

TARGET = "Soil_Moisture_pct"
MOIST_IDX = MODEL_FEATURES.index(TARGET)
PUMP_IDX = MODEL_FEATURES.index("Pump_Status")

tf.keras.utils.set_random_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def threshold_for_pump(pump):
    """Pump OFF -> watch the lower threshold; pump ON -> the upper one."""
    if int(pump) == 0:
        return LOWER_THRESHOLD, -1
    return UPPER_THRESHOLD, +1


def time_to_threshold(trajectory, threshold, direction, extrapolate):
    """
    Minutes until `trajectory` (values at t = 0, 30, 60, ... min) crosses
    `threshold`. direction = -1: value must fall to <= threshold;
    direction = +1: value must rise to >= threshold.

    1) Crossing inside the trajectory -> linear interpolation.
    2) No crossing and extrapolate=True -> straight line fitted on the
       last EXTRAP_POINTS points and solved for the threshold.
    Returns np.nan if no crossing is found (or it is later than
    MAX_TTT_MINUTES).
    """
    traj = np.asarray(trajectory, dtype=float)
    hit = traj <= threshold if direction < 0 else traj >= threshold

    if hit[0]:
        return 0.0

    hits = np.flatnonzero(hit)
    if hits.size > 0:
        k = int(hits[0])
        v0, v1 = traj[k - 1], traj[k]
        fraction = (threshold - v0) / (v1 - v0)
        return float((k - 1 + fraction) * SAMPLING_MINUTES)

    if not extrapolate:
        return np.nan

    t = np.arange(len(traj)) * SAMPLING_MINUTES
    n = min(EXTRAP_POINTS, len(traj))
    slope, intercept = np.polyfit(t[-n:], traj[-n:], 1)

    # The line must move towards the threshold.
    if direction * slope <= 1e-9:
        return np.nan

    t_cross = max((threshold - intercept) / slope, float(t[-1]))
    return float(t_cross) if t_cross <= MAX_TTT_MINUTES else np.nan


def slope_baseline_ttt(observed, threshold, direction):
    """Baseline: line fitted on the last observed moisture values only."""
    current = observed[-1]
    if (direction < 0 and current <= threshold) or (
        direction > 0 and current >= threshold
    ):
        return 0.0

    n = min(EXTRAP_POINTS, len(observed))
    t = (np.arange(n) - (n - 1)) * SAMPLING_MINUTES
    slope, intercept = np.polyfit(t, observed[-n:], 1)

    if direction * slope <= 1e-9:
        return np.nan

    t_cross = max((threshold - intercept) / slope, 0.0)
    return float(t_cross) if t_cross <= MAX_TTT_MINUTES else np.nan


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def clean_for_json(obj):
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_excel(DATA_PATH)

missing_columns = [c for c in ["Timestamp", *BASE_FEATURES] if c not in df.columns]
if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
for col in BASE_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Timestamp"])
df = df.sort_values("Timestamp").drop_duplicates(subset=["Timestamp"])
df = df.reset_index(drop=True)

print("Dataset shape:", df.shape)
print("Time range:", df["Timestamp"].min(), "to", df["Timestamp"].max())

intervals = df["Timestamp"].diff().dt.total_seconds().div(60).dropna()
print("\nSampling interval distribution (minutes):")
print(intervals.value_counts().head(10))
print(f"Measurements separated by {SAMPLING_MINUTES} min: "
      f"{np.mean(intervals == SAMPLING_MINUTES) * 100:.2f}%")


# ============================================================
# 4. CHRONOLOGICAL SPLIT (row indices)
# ============================================================

n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

print("\nChronological split:")
print("Training:  ", 0, "to", train_end - 1)
print("Validation:", train_end, "to", val_end - 1)
print("Test:      ", val_end, "to", n - 1)


# ============================================================
# 5. CONTINUOUS SEGMENTS
# ============================================================

# A window cannot cross missing/invalid rows or timestamp gaps.
valid = df[BASE_FEATURES].notna().all(axis=1)
valid &= df["Pump_Status"].isin([0, 1])
valid &= df[TARGET].between(0, 100)

gap_minutes = df["Timestamp"].diff().dt.total_seconds().div(60)
continuous = valid & valid.shift(1, fill_value=False) & (gap_minutes == SAMPLING_MINUTES)
starts_segment = valid & ~continuous

df["Segment_ID"] = np.where(valid, starts_segment.cumsum() - 1, -1)
print("\nContinuous segments:", df.loc[df["Segment_ID"] >= 0, "Segment_ID"].nunique())


# ============================================================
# 6. ENGINEERED FEATURES (inside each segment)
# ============================================================

df["Moisture_Diff"] = 0.0
df["Steps_Since_Pump_Change"] = float(PUMP_CHANGE_CAP)

for segment_id, idx in df[df["Segment_ID"] >= 0].groupby("Segment_ID").groups.items():
    moisture = df.loc[idx, TARGET].to_numpy(dtype=float)
    pump = df.loc[idx, "Pump_Status"].to_numpy(dtype=int)

    steps = np.empty(len(pump))
    steps[0] = PUMP_CHANGE_CAP
    for k in range(1, len(pump)):
        steps[k] = 0 if pump[k] != pump[k - 1] else min(steps[k - 1] + 1, PUMP_CHANGE_CAP)

    df.loc[idx, "Moisture_Diff"] = np.r_[0.0, np.diff(moisture)]
    df.loc[idx, "Steps_Since_Pump_Change"] = steps


# ============================================================
# 7. SLIDING WINDOWS
# ============================================================

X_all, y_all = [], []
origin_ts, tgt_start, tgt_end = [], [], []
cur_moist, cur_pump, future_all = [], [], []

for segment_id in sorted(df.loc[df["Segment_ID"] >= 0, "Segment_ID"].unique()):
    seg = df[df["Segment_ID"] == segment_id]

    if len(seg) < WINDOW_SIZE + FORECAST_STEPS:
        continue

    idx = seg.index.to_numpy()
    feats = seg[MODEL_FEATURES].to_numpy(dtype=np.float32)
    moist = seg[TARGET].to_numpy(dtype=np.float32)
    ts = seg["Timestamp"].to_numpy()

    for i in range(WINDOW_SIZE - 1, len(seg) - FORECAST_STEPS):
        pump = int(feats[i, PUMP_IDX])

        X_all.append(feats[i - WINDOW_SIZE + 1:i + 1])
        y_all.append(moist[i + 1:i + 1 + FORECAST_STEPS])

        origin_ts.append(ts[i])
        tgt_start.append(idx[i + 1])
        tgt_end.append(idx[i + FORECAST_STEPS])
        cur_moist.append(moist[i])
        cur_pump.append(pump)

        # Real future moisture up to MAX_TTT_MINUTES ahead, inside the same
        # continuous segment (NaN-padded). The real time to threshold is
        # computed from it once the thresholds are known.
        future = np.full(1 + MAX_TTT_STEPS, np.nan, dtype=np.float32)
        chunk = moist[i:i + 1 + MAX_TTT_STEPS]
        future[:len(chunk)] = chunk
        future_all.append(future)

if not X_all:
    raise ValueError("No valid sequences generated. Check data length and sampling.")

X_all = np.asarray(X_all, dtype=np.float32)
y_all = np.asarray(y_all, dtype=np.float32)
origin_ts = np.asarray(origin_ts)
tgt_start = np.asarray(tgt_start, dtype=int)
tgt_end = np.asarray(tgt_end, dtype=int)
cur_moist = np.asarray(cur_moist, dtype=np.float32)
cur_pump = np.asarray(cur_pump, dtype=int)
future_all = np.asarray(future_all, dtype=np.float32)

print("\nGenerated sequences:", len(X_all))
print("Input shape:", X_all.shape, "| Output shape:", y_all.shape)


# ============================================================
# 8. PARTITIONS (a whole target sequence belongs to one split)
# ============================================================

train_mask = tgt_end < train_end
val_mask = (tgt_start >= train_end) & (tgt_end < val_end)
test_mask = tgt_start >= val_end

X_train, X_val, X_test = X_all[train_mask], X_all[val_mask], X_all[test_mask]
y_train, y_val, y_test = y_all[train_mask], y_all[val_mask], y_all[test_mask]
cur_train, cur_val, cur_test = cur_moist[train_mask], cur_moist[val_mask], cur_moist[test_mask]
pump_test = cur_pump[test_mask]
ts_test = origin_ts[test_mask]
future_test = future_all[test_mask]

print("\nSequence partition sizes:")
print("Training:", len(X_train), "| Validation:", len(X_val), "| Test:", len(X_test))

if min(len(X_train), len(X_val), len(X_test)) == 0:
    raise ValueError("One partition has no valid sequences.")


# ============================================================
# 8b. THRESHOLDS
# ============================================================

split_masks = {"train": train_mask, "validation": val_mask, "test": test_mask}
all_moisture = df.loc[df["Segment_ID"] >= 0, TARGET].to_numpy()


def crossing_stats(sel_mask, thr):
    """Pump-OFF windows above `thr` and how many fall to it within MAX_TTT_MINUTES."""
    sel = sel_mask & (cur_pump == 0) & (cur_moist > thr)
    eligible = int(sel.sum())
    if eligible == 0:
        return 0, 0
    return eligible, int(np.sum(np.nanmin(future_all[sel], axis=1) <= thr))


print("\n=======================================================")
print(f"THRESHOLDS (mode: {THRESHOLD_MODE})")
print("=======================================================")

if THRESHOLD_MODE == "auto":
    print(f"Moisture record: min {all_moisture.min():.1f} | "
          f"median {np.median(all_moisture):.1f} | max {all_moisture.max():.1f}")
    print(f"{'Pct':>4} | {'Thr':>6} | {'Eligible (tr/va/te)':>22} | "
          f"{'Crossings (tr/va/te)':>22} | {'Pooled rate':>11} | OK")

    best = None          # candidate valid in every split
    best_test_only = None  # fallback: valid in the test split only
    for pct in CANDIDATE_PERCENTILES:
        thr_candidate = float(np.percentile(all_moisture, pct))
        stats = {k: crossing_stats(m, thr_candidate) for k, m in split_masks.items()}
        eligible_total = sum(v[0] for v in stats.values())
        crossings_total = sum(v[1] for v in stats.values())
        rate = crossings_total / eligible_total if eligible_total else float("nan")
        ok = all(v[0] >= MIN_ELIGIBLE_WINDOWS and v[1] >= MIN_CROSSINGS_PER_SPLIT
                 for v in stats.values())
        print(f"{pct:>4} | {thr_candidate:6.1f} | "
              f"{stats['train'][0]:>6}/{stats['validation'][0]:>6}/{stats['test'][0]:>6} | "
              f"{stats['train'][1]:>6}/{stats['validation'][1]:>6}/{stats['test'][1]:>6} | "
              f"{rate:11.3f} | {'yes' if ok else 'no'}")
        gap = abs(rate - TARGET_CROSS_RATE) if np.isfinite(rate) else float("inf")
        if ok and (best is None or gap < best[0]):
            best = (gap, pct, thr_candidate)
        test_ok = (stats["test"][0] >= MIN_ELIGIBLE_WINDOWS
                   and stats["test"][1] >= MIN_CROSSINGS_PER_SPLIT)
        if test_ok and (best_test_only is None or gap < best_test_only[0]):
            best_test_only = (gap, pct, thr_candidate)

    if best is None and best_test_only is not None:
        best = best_test_only
        print("\nNo candidate works in every split (the moisture range changes between "
              "train, validation and test). Using the best candidate that has enough "
              "crossings in the TEST split, which is where the evaluation happens.")

    if best is None:
        print("\nNo candidate has enough windows and crossings; keeping the manual "
              "thresholds. The time-to-threshold task may not be evaluable with this "
              "dataset and split.")
    else:
        LOWER_THRESHOLD = round(best[2], 1)
        UPPER_THRESHOLD = round(float(np.percentile(all_moisture, UPPER_PERCENTILE)), 1)
        print(f"\nSelected lower threshold: {LOWER_THRESHOLD} % (P{best[1]} of the moisture record)")
        print(f"Selected upper threshold: {UPPER_THRESHOLD} % (P{UPPER_PERCENTILE} of the moisture record)")

if UPPER_THRESHOLD <= LOWER_THRESHOLD:
    raise ValueError("UPPER_THRESHOLD must be greater than LOWER_THRESHOLD.")

print(f"\nUsing lower = {LOWER_THRESHOLD} % and upper = {UPPER_THRESHOLD} %")
for split_name, split_mask in split_masks.items():
    eligible, crossings = crossing_stats(split_mask, LOWER_THRESHOLD)
    print(f"  {split_name:>10}: {eligible} pump-OFF windows above the lower threshold, "
          f"{crossings} cross it within {MAX_TTT_MINUTES} min")

# Real time to threshold for the test windows (no extrapolation).
actual_ttt_test = np.array([
    time_to_threshold(future_test[i], *threshold_for_pump(pump_test[i]), extrapolate=False)
    for i in range(len(future_test))
])


# ============================================================
# 9. SCALING AND DELTA TARGETS
# ============================================================

# Inputs: scaler fitted on training rows only.
scaler = StandardScaler()
train_rows = df.loc[:train_end - 1]
train_rows = train_rows[train_rows["Segment_ID"] >= 0]
scaler.fit(train_rows[MODEL_FEATURES].to_numpy(dtype=np.float32))


def scale_sequences(X):
    shape = X.shape
    return scaler.transform(X.reshape(-1, shape[-1])).reshape(shape)


X_train_s = scale_sequences(X_train)
X_val_s = scale_sequences(X_val)
X_test_s = scale_sequences(X_test)

# Targets: change relative to the current moisture, scaled per horizon.
# The network starts close to "persistence" and only has to learn the
# change, instead of reconstructing the absolute level from scaled inputs.
y_train_delta = y_train - cur_train[:, None]
y_val_delta = y_val - cur_val[:, None]

delta_std = np.maximum(y_train_delta.std(axis=0), 1e-3).astype(np.float32)

y_train_s = y_train_delta / delta_std
y_val_s = y_val_delta / delta_std


def to_moisture(scaled_delta, current):
    """Scaled delta prediction -> absolute moisture (%)."""
    return np.clip(current[:, None] + scaled_delta * delta_std, 0.0, 100.0)


# ============================================================
# 10. LSTM MODEL
# ============================================================

print("\nBuilding multi-horizon LSTM...")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(WINDOW_SIZE, len(MODEL_FEATURES))),
    tf.keras.layers.LSTM(LSTM_UNITS),
    tf.keras.layers.Dropout(0.20),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(FORECAST_STEPS, activation="linear"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="mean_squared_error",
    metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
)
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=25, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5
    ),
]

print("\nStarting training...")
history = model.fit(
    X_train_s, y_train_s,
    validation_data=(X_val_s, y_val_s),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,            # windows are independent samples
    callbacks=callbacks,
    verbose=1,
)


# ============================================================
# 11. PREDICTIONS AND BASELINES
# ============================================================

print("\nGenerating predictions...")

pred_lstm = to_moisture(model.predict(X_test_s, verbose=0), cur_test)

# Persistence: future moisture = current moisture.
pred_persist = np.repeat(cur_test[:, None], FORECAST_STEPS, axis=1)

# Ridge regression on the flattened window, same delta targets.
ridge = Ridge(alpha=RIDGE_ALPHA)
ridge.fit(X_train_s.reshape(len(X_train_s), -1), y_train_s)
pred_ridge = to_moisture(ridge.predict(X_test_s.reshape(len(X_test_s), -1)), cur_test)

print("\nFORECAST DIAGNOSTIC")
print("Average actual variation over 6 h:   ", float(np.mean(np.ptp(y_test, axis=1))))
print("Average LSTM predicted variation:    ", float(np.mean(np.ptp(pred_lstm, axis=1))))
print("Mean |pred(+30 min) - pred(+6 h)|:   ",
      float(np.mean(np.abs(pred_lstm[:, 0] - pred_lstm[:, -1]))))


# ============================================================
# 12. FORECAST METRICS BY HORIZON
# ============================================================

methods = {
    "LSTM": pred_lstm,
    "Ridge": pred_ridge,
    "Persistence": pred_persist,
}

horizon_metrics = {
    name: [calculate_metrics(y_test[:, s], pred[:, s]) for s in range(FORECAST_STEPS)]
    for name, pred in methods.items()
}

print("\n=======================================================")
print("MULTI-HORIZON TEST RESULTS (MAE / R2)")
print("=======================================================")
print(f"{'Horizon':>10} | {'LSTM':>16} | {'Ridge':>16} | {'Persistence':>16}")
for s in range(FORECAST_STEPS):
    row = [f"{horizon_metrics[m][s]['MAE']:6.3f} / {horizon_metrics[m][s]['R2']:6.3f}"
           for m in ("LSTM", "Ridge", "Persistence")]
    print(f"{'+' + str((s + 1) * SAMPLING_MINUTES) + ' min':>10} | "
          f"{row[0]:>16} | {row[1]:>16} | {row[2]:>16}")


# ============================================================
# 13. TIME TO THRESHOLD (regression on the forecast)
# ============================================================

thr_test = np.where(pump_test == 0, LOWER_THRESHOLD, UPPER_THRESHOLD)
dir_test = np.where(pump_test == 0, -1, 1)

# Samples already beyond the threshold are trivial (time = 0): excluded.
trivial = ((dir_test < 0) & (cur_test <= thr_test)) | ((dir_test > 0) & (cur_test >= thr_test))


def forecast_ttt(pred):
    return np.array([
        time_to_threshold(np.r_[cur_test[i], pred[i]], thr_test[i], dir_test[i], True)
        for i in range(len(cur_test))
    ])


ttt = {
    "LSTM + regression": forecast_ttt(pred_lstm),
    "Ridge + regression": forecast_ttt(pred_ridge),
    "Slope baseline": np.array([
        slope_baseline_ttt(X_test[i, :, MOIST_IDX], thr_test[i], dir_test[i])
        for i in range(len(X_test))
    ]),
}


def evaluate_ttt(actual, predicted):
    keep = ~trivial
    actual = np.where(keep, actual, np.nan)
    predicted = np.where(keep, predicted, np.nan)

    if keep.sum() == 0:
        return {"evaluated_samples": 0, "note": "all test samples already beyond the threshold"}

    has_actual = np.isfinite(actual)
    both = has_actual & np.isfinite(predicted)
    err = predicted[both] - actual[both]

    a_h = has_actual & (actual <= HORIZON_MINUTES)
    p_h = np.isfinite(predicted) & (predicted <= HORIZON_MINUTES)

    return {
        "evaluated_samples": int(keep.sum()),
        "samples_with_actual_crossing": int(has_actual.sum()),
        "crossings_also_predicted": int(both.sum()),
        "missed_crossings": int(has_actual.sum() - both.sum()),
        "MAE_minutes": float(np.mean(np.abs(err))) if err.size else None,
        "RMSE_minutes": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
        "bias_minutes": float(np.mean(err)) if err.size else None,
        "crossing_within_6h_precision": float(precision_score(a_h[keep], p_h[keep], zero_division=0)),
        "crossing_within_6h_recall": float(recall_score(a_h[keep], p_h[keep], zero_division=0)),
        "crossing_within_6h_f1": float(f1_score(a_h[keep], p_h[keep], zero_division=0)),
    }


ttt_metrics = {name: evaluate_ttt(actual_ttt_test, pred) for name, pred in ttt.items()}

print("\n=======================================================")
print("TIME-TO-THRESHOLD RESULTS")
print("=======================================================")
print(f"Lower threshold: {LOWER_THRESHOLD}% | Upper threshold: {UPPER_THRESHOLD}%")
print(f"Max extrapolation: {MAX_TTT_MINUTES} min | regression on last {EXTRAP_POINTS} points")
for name, m in ttt_metrics.items():
    print(f"\n{name}")
    for key, value in m.items():
        print(f"  {key}: {value if not isinstance(value, float) else round(value, 3)}")


# --- Diagnostic: why can the time-to-threshold plots be empty? ---
print("\n=======================================================")
print("THRESHOLD DIAGNOSTIC")
print("=======================================================")
print(f"Test samples: {len(cur_test)} | already beyond threshold (excluded): {int(trivial.sum())}")
print(f"Actual crossings found within {MAX_TTT_MINUTES} min: "
      f"{int(np.sum(np.isfinite(actual_ttt_test) & ~trivial))}")
print(f"LSTM crossings predicted: {int(np.sum(np.isfinite(ttt['LSTM + regression']) & ~trivial))}")
for state, label in [(0, "OFF"), (1, "ON")]:
    sel = pump_test == state
    if sel.any():
        q = np.percentile(cur_test[sel], [0, 50, 100])
        print(f"Pump {label}: n={int(sel.sum())}, moisture min/median/max = "
              f"{q[0]:.1f} / {q[1]:.1f} / {q[2]:.1f}")

seg_rows = df[df["Segment_ID"] >= 0]
same_segment = seg_rows["Segment_ID"] == seg_rows["Segment_ID"].shift()
pump_change = seg_rows["Pump_Status"].diff()
turn_on = seg_rows.loc[same_segment & (pump_change == 1), TARGET]
turn_off = seg_rows.loc[same_segment & (pump_change == -1), TARGET]
print("Moisture when the pump actually turned ON  (reference, "
      f"lower threshold = {LOWER_THRESHOLD}): n={len(turn_on)}, median="
      f"{turn_on.median() if len(turn_on) else float('nan'):.1f}")
print("Moisture when the pump actually turned OFF (reference, "
      f"upper threshold = {UPPER_THRESHOLD}): n={len(turn_off)}, median="
      f"{turn_off.median() if len(turn_off) else float('nan'):.1f}")


# ============================================================
# 14. SAVE METRICS, MODEL AND PREDICTIONS
# ============================================================

metrics_output = {
    "historical_window_minutes": WINDOW_SIZE * SAMPLING_MINUTES,
    "forecast_horizon_minutes": HORIZON_MINUTES,
    "threshold_mode": THRESHOLD_MODE,
    "lower_threshold": LOWER_THRESHOLD,
    "upper_threshold": UPPER_THRESHOLD,
    "features": MODEL_FEATURES,
    "training_samples": int(len(X_train)),
    "validation_samples": int(len(X_val)),
    "test_samples": int(len(X_test)),
    "forecast_by_horizon": horizon_metrics,
    "time_to_threshold": ttt_metrics,
}

with open(RESULTS_DIR / "lstm_soil_moisture_metrics_v2.json", "w", encoding="utf-8") as f:
    json.dump(clean_for_json(metrics_output), f, indent=4)

model.save(MODEL_DIR / "lstm_soil_moisture_multihorizon_v2.keras")

with open(MODEL_DIR / "lstm_soil_moisture_scaler_v2.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open(MODEL_DIR / "lstm_soil_moisture_config_v2.pkl", "wb") as f:
    pickle.dump({
        "features": MODEL_FEATURES,
        "target": TARGET,
        "window_size": WINDOW_SIZE,
        "forecast_steps": FORECAST_STEPS,
        "sampling_minutes": SAMPLING_MINUTES,
        "lower_threshold": LOWER_THRESHOLD,
        "upper_threshold": UPPER_THRESHOLD,
        "delta_std": delta_std,
        "extrap_points": EXTRAP_POINTS,
        "max_ttt_minutes": MAX_TTT_MINUTES,
    }, f)

with open(RESULTS_DIR / "lstm_soil_moisture_history_v2.pkl", "wb") as f:
    pickle.dump(history.history, f)

prediction_data = {
    "Timestamp": ts_test,
    "Current_Soil_Moisture": cur_test,
    "Current_Pump_Status": pump_test,
}
for s in range(FORECAST_STEPS):
    minutes = (s + 1) * SAMPLING_MINUTES
    prediction_data[f"Actual_{minutes}min"] = y_test[:, s]
    prediction_data[f"LSTM_{minutes}min"] = pred_lstm[:, s]
    prediction_data[f"Ridge_{minutes}min"] = pred_ridge[:, s]
    prediction_data[f"Persistence_{minutes}min"] = pred_persist[:, s]

prediction_data["Threshold_Type"] = np.where(pump_test == 0, "Lower", "Upper")
prediction_data["Actual_Time_To_Threshold_min"] = actual_ttt_test
for name, values in ttt.items():
    prediction_data[f"Pred_TTT_{name.replace(' ', '_').replace('+', 'and')}_min"] = values

pd.DataFrame(prediction_data).to_csv(
    RESULTS_DIR / "lstm_multihorizon_predictions_v2.csv", index=False
)


# ============================================================
# 15. PLOTS
# ============================================================

def empty_note(ax, message="No samples with both an actual and a predicted crossing"):
    ax.text(0.5, 0.5, message, ha="center", va="center",
            transform=ax.transAxes, fontsize=10, color="gray", wrap=True)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", filename)


horizon_labels = [f"+{(i + 1) * SAMPLING_MINUTES} min" for i in range(FORECAST_STEPS)]
colors = {"LSTM": "#DD8452", "Ridge": "#55A868", "Persistence": "#4C72B0"}

# 1. Training history
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, key, title in [(axes[0], "loss", "MSE loss (scaled delta)"),
                       (axes[1], "mae", "MAE (scaled delta)")]:
    ax.plot(history.history[key], label="Training")
    ax.plot(history.history[f"val_{key}"], label="Validation")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)
fig.suptitle("Multi-Horizon LSTM Training History")
save_plot("01_training_history.png")

# 2-3. MAE and RMSE by horizon
for number, key in [(2, "MAE"), (3, "RMSE")]:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in ("LSTM", "Ridge", "Persistence"):
        ax.plot(horizon_labels, [r[key] for r in horizon_metrics[name]],
                marker="o", label=name, color=colors[name])
    ax.set_title(f"{key} vs Forecast Horizon")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel(f"{key} (percentage points)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.xticks(rotation=35)
    save_plot(f"0{number}_{key.lower()}_by_horizon.png")

# 4. Actual vs predicted at selected horizons (LSTM)
selected_steps = [0, 1, 3, 5, 11]
fig, axes = plt.subplots(2, 3, figsize=(14, 9))
axes = axes.flatten()
for ax, step in zip(axes, selected_steps):
    ax.scatter(y_test[:, step], pred_lstm[:, step], alpha=0.5, s=18)
    lo = min(y_test[:, step].min(), pred_lstm[:, step].min())
    hi = max(y_test[:, step].max(), pred_lstm[:, step].max())
    ax.plot([lo, hi], [lo, hi], "--", label="Ideal")
    ax.set_title(f"LSTM actual vs predicted: {horizon_labels[step]}")
    ax.set_xlabel("Actual moisture (%)")
    ax.set_ylabel("Predicted moisture (%)")
    ax.legend()
    ax.grid(alpha=0.3)
axes[-1].axis("off")
save_plot("04_actual_vs_predicted_horizons.png")

# 5. Forecast trajectories with the regression line and crossing times
pred_ttt_lstm = ttt["LSTM + regression"]
informative = np.flatnonzero(
    ~trivial & np.isfinite(actual_ttt_test) & (actual_ttt_test <= HORIZON_MINUTES)
)
pool = informative if len(informative) >= 3 else np.arange(len(X_test))
chosen = np.unique(np.linspace(0, len(pool) - 1, min(3, len(pool)), dtype=int))
chosen = pool[chosen]

fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 4.2 * len(chosen)), squeeze=False)
t_axis = np.arange(FORECAST_STEPS + 1) * SAMPLING_MINUTES

for ax, i in zip(axes[:, 0], chosen):
    actual_curve = np.r_[cur_test[i], y_test[i]]
    pred_curve = np.r_[cur_test[i], pred_lstm[i]]
    thr = thr_test[i]

    ax.plot(t_axis, actual_curve, "o-", label="Actual")
    ax.plot(t_axis, pred_curve, "x--", label="LSTM forecast")

    n_fit = min(EXTRAP_POINTS, len(pred_curve))
    slope, intercept = np.polyfit(t_axis[-n_fit:], pred_curve[-n_fit:], 1)
    t_end = pred_ttt_lstm[i] + 30 if np.isfinite(pred_ttt_lstm[i]) else HORIZON_MINUTES
    t_line = np.linspace(t_axis[-n_fit], max(t_end, HORIZON_MINUTES), 50)
    ax.plot(t_line, intercept + slope * t_line, ":", color="gray", label="Regression on forecast")

    ax.axhline(thr, color="red", linestyle=":", label=f"Threshold ({thr:.0f}%)")
    if np.isfinite(pred_ttt_lstm[i]):
        ax.axvline(pred_ttt_lstm[i], color="#DD8452", alpha=0.7,
                   label=f"Predicted crossing: {pred_ttt_lstm[i]:.0f} min")
    if np.isfinite(actual_ttt_test[i]):
        ax.axvline(actual_ttt_test[i], color="green", alpha=0.7,
                   label=f"Actual crossing: {actual_ttt_test[i]:.0f} min")

    ax.set_title(f"Pump status: {int(pump_test[i])} | {str(ts_test[i])[:16]}")
    ax.set_xlabel("Minutes into the future")
    ax.set_ylabel("Soil moisture (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
fig.suptitle("Forecast trajectories and threshold crossing")
save_plot("05_forecast_trajectories.png")

# 6. Error distributions
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, step in zip(axes, [0, 3, 11]):
    ax.hist(pred_lstm[:, step] - y_test[:, step], bins=20, edgecolor="black")
    ax.axvline(0, linestyle="--")
    ax.set_title(f"LSTM error: {horizon_labels[step]}")
    ax.set_xlabel("Error (percentage points)")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)
save_plot("06_error_distributions.png")

# 7. Test timeline at +30 min and +3 h
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
for ax, step in zip(axes, [0, 5]):
    ax.plot(ts_test, y_test[:, step], label="Actual", color="black", lw=1)
    ax.plot(ts_test, pred_lstm[:, step], label="LSTM", color=colors["LSTM"], lw=1)
    ax.plot(ts_test, pred_persist[:, step], label="Persistence",
            color=colors["Persistence"], lw=1, ls="--")
    ax.set_title(f"Forecast {horizon_labels[step]} ahead (indexed by forecast origin)")
    ax.set_ylabel("Soil moisture (%)")
    ax.legend()
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Forecast origin timestamp")
plt.xticks(rotation=30)
save_plot("07_test_time_series.png")

# 8. Time-to-threshold: actual vs predicted
fig, axes = plt.subplots(1, len(ttt), figsize=(6 * len(ttt), 5.5), squeeze=False)
for ax, (name, values) in zip(axes[0], ttt.items()):
    ok = ~trivial & np.isfinite(actual_ttt_test) & np.isfinite(values)
    if ok.any():
        ax.scatter(actual_ttt_test[ok], values[ok], alpha=0.6, s=20)
    else:
        empty_note(ax)
    ax.plot([0, MAX_TTT_MINUTES], [0, MAX_TTT_MINUTES], "--", label="Ideal")
    ax.set_title(f"{name} (n={int(ok.sum())})")
    ax.set_xlabel("Actual time (min)")
    ax.set_ylabel("Predicted time (min)")
    ax.legend()
    ax.grid(alpha=0.3)
save_plot("08_time_to_threshold_scatter.png")

# 9. Time-to-threshold error distributions
fig, ax = plt.subplots(figsize=(9, 5))
any_errors = False
for name, values in ttt.items():
    ok = ~trivial & np.isfinite(actual_ttt_test) & np.isfinite(values)
    if ok.any():
        any_errors = True
        ax.hist(values[ok] - actual_ttt_test[ok], bins=25, alpha=0.5, label=name)
if not any_errors:
    empty_note(ax)
ax.axvline(0, linestyle="--", color="black")
ax.set_title("Time-to-threshold error (predicted - actual)")
ax.set_xlabel("Error (minutes)")
ax.set_ylabel("Frequency")
ax.legend()
ax.grid(alpha=0.3)
save_plot("09_time_to_threshold_errors.png")

# 10. Predicted time to threshold by pump state
fig, ax = plt.subplots(figsize=(10, 5))
for state, label in [(0, "Pump OFF: time to lower threshold"),
                     (1, "Pump ON: time to upper threshold")]:
    values = pred_ttt_lstm[(pump_test == state) & ~trivial & np.isfinite(pred_ttt_lstm)]
    if values.size:
        ax.hist(values, bins=15, alpha=0.7, label=label)
if not ax.has_data():
    empty_note(ax, "The LSTM + regression never predicted a threshold crossing")
ax.set_title("LSTM + regression: predicted time to threshold by pump state")
ax.set_xlabel("Estimated time (minutes)")
ax.set_ylabel("Frequency")
ax.legend()
ax.grid(alpha=0.3)
save_plot("10_threshold_time_by_pump_state.png")


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("MULTI-HORIZON LSTM COMPLETED")
print("==========================================")
print("Model:  ", MODEL_DIR / "lstm_soil_moisture_multihorizon_v2.keras")
print("Results:", RESULTS_DIR)
print("Plots:  ", PLOTS_DIR, f"({len(list(PLOTS_DIR.glob('*.png')))} files)")