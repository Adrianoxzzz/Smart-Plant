"""
01_Irrigation_ANN.py
Train a binary ANN to predict Pump_Status from the Edge IoT dataset.

Expected input:
    datasets/Edge_IoT_Predictive_Irrigation_Dataset.xlsx

Outputs:
    models/irrigation_ann.keras
    models/irrigation_ann_scaler.pkl
    results/ann_history.pkl
    results/ann_test_predictions.csv
    results/ann_metrics.json
    results/ann_classification_report.txt
    Irrigation_plots/*.png
"""

from pathlib import Path
import pickle
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no GUI needed, plots are only saved to disk
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "datasets" / "Edge_IoT_Predictive_Irrigation_Dataset.xlsx"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "Irrigation_plots"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "irrigation_ann.keras"
SCALER_PATH = MODEL_DIR / "irrigation_ann_scaler.pkl"

FEATURES = [
    "Temperature_C",
    "Humidity_pct",
    "Soil_Moisture_pct",
    "Light_Intensity",
]
TARGET = "Pump_Status"
RANDOM_SEED = 42
EPOCHS = 150
BATCH_SIZE = 16
THRESHOLD = 0.50

C_OFF = "#4C72B0"   # pump off / class 0
C_ON = "#DD8452"    # pump on / class 1

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------
def save_fig(fig, name):
    fig.tight_layout()
    path = PLOTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.name}")


def plot_class_distribution(train_df, val_df, test_df):
    splits = {"Train": train_df, "Validation": val_df, "Test": test_df}
    off = [(d[TARGET] == 0).sum() for d in splits.values()]
    on = [(d[TARGET] == 1).sum() for d in splits.values()]
    x = np.arange(len(splits))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7, 4.5))
    b0 = ax.bar(x - w / 2, off, w, label="Pump OFF (0)", color=C_OFF)
    b1 = ax.bar(x + w / 2, on, w, label="Pump ON (1)", color=C_ON)
    ax.bar_label(b0, padding=2)
    ax.bar_label(b1, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(splits.keys())
    ax.set_ylabel("Observations")
    ax.set_title("Class distribution per chronological split")
    ax.legend()
    save_fig(fig, "01_class_distribution.png")


def plot_feature_distributions(df):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, feat in zip(axes.ravel(), FEATURES):
        lo, hi = df[feat].min(), df[feat].max()
        bins = np.linspace(lo, hi, 31)
        ax.hist(df.loc[df[TARGET] == 0, feat], bins=bins, alpha=0.65,
                label="Pump OFF", color=C_OFF)
        ax.hist(df.loc[df[TARGET] == 1, feat], bins=bins, alpha=0.65,
                label="Pump ON", color=C_ON)
        ax.set_title(feat)
        ax.set_xlabel(feat)
        ax.set_ylabel("Count")
        ax.legend()
    fig.suptitle("Feature distributions by Pump_Status", fontsize=13)
    save_fig(fig, "02_feature_distributions.png")


def plot_feature_boxplots(df):
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(12, 4.5))
    for ax, feat in zip(axes, FEATURES):
        data = [df.loc[df[TARGET] == 0, feat], df.loc[df[TARGET] == 1, feat]]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=["OFF", "ON"])
        for patch, color in zip(bp["boxes"], [C_OFF, C_ON]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(feat, fontsize=10)
    fig.suptitle("Feature spread by Pump_Status", fontsize=13)
    save_fig(fig, "03_feature_boxplots.png")


def plot_correlation(df):
    cols = FEATURES + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation matrix")
    save_fig(fig, "04_correlation_matrix.png")


def plot_sensor_timeline(df):
    x = df["Timestamp"] if "Timestamp" in df.columns else df.index
    fig, axes = plt.subplots(len(FEATURES) + 1, 1, figsize=(12, 10), sharex=True)
    for ax, feat in zip(axes[:-1], FEATURES):
        ax.plot(x, df[feat], lw=0.8, color="#333333")
        ax.set_ylabel(feat, fontsize=8)
    axes[-1].step(x, df[TARGET], where="post", color=C_ON, lw=1)
    axes[-1].set_ylabel("Pump_Status", fontsize=8)
    axes[-1].set_yticks([0, 1])
    axes[-1].set_xlabel("Timestamp" if "Timestamp" in df.columns else "Sample index")
    fig.suptitle("Sensor readings and pump status over time", fontsize=13)
    save_fig(fig, "05_sensor_timeline.png")


def plot_training_history(h):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(h["loss"], label="Train")
    axes[0].plot(h["val_loss"], label="Validation")
    axes[0].set_title("Loss (binary cross-entropy)")

    axes[1].plot(h["accuracy"], label="Train")
    axes[1].plot(h["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")

    for key, style, name in [("precision", "-", "Precision"),
                             ("recall", "--", "Recall")]:
        if key in h:
            axes[2].plot(h[key], style, color=C_OFF, label=f"Train {name}")
            axes[2].plot(h[f"val_{key}"], style, color=C_ON, label=f"Val {name}")
    axes[2].set_title("Precision / Recall")

    best_epoch = int(np.argmin(h["val_loss"]))
    for ax in axes:
        ax.axvline(best_epoch, color="gray", ls=":", lw=1, label=f"Best epoch ({best_epoch + 1})")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    save_fig(fig, "06_training_history.png")


def plot_confusion_matrix(cm):
    cm = np.asarray(cm)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    labels = ["OFF (0)", "ON (1)"]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    for ax, data, title, fmt in [(axes[0], cm, "Confusion matrix (counts)", "d"),
                                 (axes[1], norm, "Confusion matrix (row-normalised)", ".2f")]:
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
        thr = data.max() / 2 if data.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        fontsize=14, color="white" if data[i, j] > thr else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_fig(fig, "07_confusion_matrix.png")


def plot_roc_pr(y_true, probs):
    if len(np.unique(y_true)) < 2:
        print("  skipped ROC/PR curves (test set has only one class)")
        return
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, probs)
    ap = average_precision_score(y_true, probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].plot(fpr, tpr, color=C_ON, lw=2, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (test set)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, color=C_OFF, lw=2, label=f"AP = {ap:.3f}")
    axes[1].axhline(y_true.mean(), color="k", ls="--", lw=1, label="Baseline (prevalence)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall curve (test set)")
    axes[1].legend(loc="lower left")
    save_fig(fig, "08_roc_pr_curves.png")


def plot_probability_hist(y_true, probs):
    bins = np.linspace(0, 1, 26)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(probs[y_true == 0], bins=bins, alpha=0.65, color=C_OFF, label="Actual OFF")
    ax.hist(probs[y_true == 1], bins=bins, alpha=0.65, color=C_ON, label="Actual ON")
    ax.axvline(THRESHOLD, color="k", ls="--", label=f"Threshold = {THRESHOLD}")
    ax.set_xlabel("Predicted probability of pump ON")
    ax.set_ylabel("Count")
    ax.set_title("Predicted probability distribution (test set)")
    ax.legend()
    save_fig(fig, "09_probability_distribution.png")


def plot_test_timeline(test_df, y_true, probs, preds):
    x = test_df["Timestamp"].to_numpy() if "Timestamp" in test_df.columns else np.arange(len(test_df))
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(x, probs, color="#333333", lw=1, label="Predicted probability")
    axes[0].axhline(THRESHOLD, color="k", ls="--", lw=1, label="Threshold")
    axes[0].fill_between(x, 0, 1, where=(y_true == 1), color=C_ON, alpha=0.2,
                         step="post", label="Actual pump ON")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Probability")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].step(x, y_true + 0.05, where="post", color=C_OFF, label="Actual")
    axes[1].step(x, preds - 0.05, where="post", color=C_ON, label="Predicted")
    axes[1].set_yticks([0, 1])
    axes[1].set_ylabel("Pump status")
    axes[1].set_xlabel("Timestamp" if "Timestamp" in test_df.columns else "Test sample")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Test-set predictions over time", fontsize=13)
    save_fig(fig, "10_test_predictions_timeline.png")


def plot_metrics_bar(metrics):
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    vals = [metrics[k] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(keys, vals, color="#55A868")
    ax.bar_label(bars, fmt="%.3f", padding=2)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Test metrics (threshold = {metrics['threshold']})")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_fig(fig, "11_test_metrics.png")


def chronological_split(data):
    """Split rows in timestamp/order sequence: 70% train, 15% validation, 15% test."""
    n = len(data)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    if train_end < 1 or val_end <= train_end or val_end >= n:
        raise ValueError("Not enough valid observations for a 70/15/15 split.")
    return (
        data.iloc[:train_end].copy(),
        data.iloc[train_end:val_end].copy(),
        data.iloc[val_end:].copy(),
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}\n\n"
            "Place the Excel file inside the 'datasets' folder."
        )

    print("Loading ANN dataset...")
    df = pd.read_excel(DATA_PATH)

    missing_columns = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in Excel file: {missing_columns}")

    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.sort_values("Timestamp")

    # Keep only rows with valid sensor values and a binary target.
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=FEATURES + [TARGET]).copy()
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)
    df = df.reset_index(drop=True)

    if len(df) < 30:
        raise ValueError("Too few valid rows to train and evaluate the ANN.")

    print(f"Usable observations: {len(df)}")
    print("Class distribution:")
    print(df[TARGET].value_counts().sort_index())

    train_df, val_df, test_df = chronological_split(df)

    # --- Exploratory plots (before training) ---
    print("\nSaving exploratory plots...")
    plot_class_distribution(train_df, val_df, test_df)
    plot_feature_distributions(df)
    plot_feature_boxplots(df)
    plot_correlation(df)
    plot_sensor_timeline(df)

    X_train = train_df[FEATURES].to_numpy(dtype=float)
    X_val = val_df[FEATURES].to_numpy(dtype=float)
    X_test = test_df[FEATURES].to_numpy(dtype=float)
    y_train = train_df[TARGET].to_numpy(dtype=int)
    y_val = val_df[TARGET].to_numpy(dtype=int)
    y_test = test_df[TARGET].to_numpy(dtype=int)

    classes = np.unique(y_train)
    if len(classes) < 2:
        raise ValueError(
            "The chronological training partition contains only one class. "
            "The ANN cannot learn both states. Check the chronological "
            "distribution of Pump_Status before proceeding."
        )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, weights)}
    print("Class weights:", class_weights)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(len(FEATURES),)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        )
    ]

    print("\nTraining ANN...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
        shuffle=False,
    )

    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities >= THRESHOLD).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "threshold": THRESHOLD,
        "test_observations": int(len(y_test)),
        "test_positive_labels": int(y_test.sum()),
        "test_predicted_positive": int(predictions.sum()),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }

    model.save(MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(RESULTS_DIR / "ann_history.pkl", "wb") as f:
        pickle.dump(history.history, f)

    result_df = pd.DataFrame({
        "Timestamp": (
            test_df["Timestamp"].astype(str).to_numpy()
            if "Timestamp" in test_df.columns
            else test_df.index.to_numpy()
        ),
        "Actual": y_test,
        "Predicted": predictions,
        "Probability": probabilities,
    })
    result_df.to_csv(RESULTS_DIR / "ann_test_predictions.csv", index=False)

    with open(RESULTS_DIR / "ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    with open(RESULTS_DIR / "ann_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, predictions, zero_division=0))

    # --- Model evaluation plots ---
    print("\nSaving model evaluation plots...")
    plot_training_history(history.history)
    plot_confusion_matrix(metrics["confusion_matrix"])
    plot_roc_pr(y_test, probabilities)
    plot_probability_hist(y_test, probabilities)
    plot_test_timeline(test_df, y_test, probabilities, predictions)
    plot_metrics_bar(metrics)

    print("\nANN test results")
    print(json.dumps(metrics, indent=4))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()