"""Offline CAL01 holdout and probability-map visualizations."""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
)


TARGET_NAMES = (
    "burning_now", "affected_now", "new_affected_3", "new_affected_6")


def classify_risk(probability):
    """Categorize continuous probability using visualization-only thresholds."""
    probability = np.asarray(probability, dtype=float)
    if np.any(~np.isfinite(probability)) or np.any(probability < 0) or np.any(probability > 1):
        raise ValueError("risk probabilities must be finite and in [0,1]")
    categories = np.zeros(probability.shape, dtype=np.int8)
    categories[(probability >= 0.30) & (probability < 0.60)] = 1
    categories[probability >= 0.60] = 2
    return categories


def risk_class_map(probability):
    return classify_risk(probability)


def _cell_grid(truth, cutoff, column):
    subset = truth[
        (truth["cutoff_step"] == cutoff)
        & truth["cell_id"].astype(str).str.match(r"^C\d{4}$")
    ].copy()
    if subset.empty:
        raise ValueError(f"no truth rows for checkpoint {cutoff}")
    if subset["cell_id"].duplicated().any():
        raise ValueError("duplicate truth cell_id")
    subset = subset.drop_duplicates("cell_id")
    grid = np.full(GRID_SHAPE if "GRID_SHAPE" in globals() else (64, 64),
                    np.nan, dtype=float)
    for _, row in subset.iterrows():
        number = int(str(row["cell_id"])[1:])
        r, c = divmod(number, 64)
        grid[r, c] = float(row[column])
    if np.isnan(grid).any():
        raise ValueError("truth grid is missing cells")
    return grid


def plot_cal01_spatial_comparison(truth, predictions, output_dir):
    """Plot actual/predicted CAL01 holdout maps on identical row-major grids."""
    os.makedirs(output_dir, exist_ok=True)
    truth = truth.copy()
    truth["cutoff_step"] = pd.to_numeric(truth["cutoff_step"], errors="raise")
    pairs = (
        ("burning_now", "active_burning", "burning"),
        ("affected_now", "cumulative_affected", "cumulative affected"),
        ("new_affected_3", "new_spread_30", "new spread 30-minute"),
        ("new_affected_6", "new_spread_60", "new spread 60-minute"),
    )
    for cutoff in (54, 66):
        if cutoff not in predictions:
            raise ValueError(f"missing predictions for checkpoint {cutoff}")
        fig, axes = plt.subplots(4, 2, figsize=(12, 18))
        for row, (truth_column, prediction_key, label) in enumerate(pairs):
            actual = _cell_grid(truth, cutoff, truth_column)
            predicted = np.asarray(predictions[cutoff][prediction_key], dtype=float)
            if predicted.shape != (64, 64):
                raise ValueError("prediction grid shape must be (64,64)")
            if np.any(~np.isfinite(predicted)) or np.any(predicted < 0) or np.any(predicted > 1):
                raise ValueError("prediction probability is invalid")

            actual_image = axes[row, 0].imshow(actual, vmin=0, vmax=1,
                                               cmap="Reds", interpolation="nearest")
            axes[row, 0].set_title(f"Actual {label}")
            axes[row, 0].set_xlabel("column")
            axes[row, 0].set_ylabel("row")
            fig.colorbar(actual_image, ax=axes[row, 0], fraction=0.046)

            predicted_image = axes[row, 1].imshow(predicted, vmin=0, vmax=1,
                                                  cmap="turbo", interpolation="nearest")
            axes[row, 1].set_title(f"Predicted {label}")
            axes[row, 1].set_xlabel("column")
            axes[row, 1].set_ylabel("row")
            fig.colorbar(predicted_image, ax=axes[row, 1], fraction=0.046)

        fig.suptitle(f"CAL01 actual versus predicted — checkpoint {cutoff}")
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(os.path.join(output_dir,
                                 f"CAL01_{cutoff}_spatial_comparison.png"), dpi=200)
        plt.close(fig)


def plot_risk_categories(probability, output_dir, title="Probability risk classes"):
    os.makedirs(output_dir, exist_ok=True)
    categories = classify_risk(probability)
    colors = ["#2ca25f", "#feb24c", "#de2d26"]
    cmap = matplotlib.colors.ListedColormap(colors)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(categories, cmap=cmap, vmin=0, vmax=2,
                      interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(0, 64, 8))
    ax.set_yticks(np.arange(0, 64, 8))
    patches = [
        matplotlib.patches.Patch(color=colors[0],
                                 label="Low: p < 0.30"),
        matplotlib.patches.Patch(color=colors[1],
                                 label="Medium: 0.30 <= p < 0.60"),
        matplotlib.patches.Patch(color=colors[2],
                                 label="High: p >= 0.60"),
    ]
    ax.legend(handles=patches, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "risk_categories.png"), dpi=200)
    plt.close(fig)
    return categories


def spatial_probability_postprocess(raw_probability, method="none",
                                    neighborhood_threshold=0.5):
    """Optional spatial post-processing that preserves the raw map.

    ``none`` returns a copy.  ``neighbor_majority`` only reduces isolated
    8-neighbour hotspots to the 8-neighbour mean where a 3x3 majority is below
    the threshold.  This is diagnostic/opt-in and must be validated.
    """
    raw = np.asarray(raw_probability, dtype=float)
    if raw.shape != (64, 64):
        raise ValueError("probability must have shape (64,64)")
    if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
        raise ValueError("probability must be finite and in [0,1]")
    if method == "none":
        return raw.copy()
    if method != "neighbor_majority":
        raise ValueError("method must be 'none' or 'neighbor_majority'")
    padded = np.pad(raw, 1, mode="edge")
    neighborhood_mean = np.zeros((64, 64))
    neighborhood_high = np.zeros((64, 64))
    for dr in range(3):
        for dc in range(3):
            neighborhood_mean += padded[dr:dr+64, dc:dc+64]
            neighborhood_high += (padded[dr:dr+64, dc:dc+64]
                                  >= neighborhood_threshold)
    neighborhood_mean /= 9
    neighborhood_high /= 9
    processed = raw.copy()
    isolated = (raw >= neighborhood_threshold) & (neighborhood_high < (5 / 9))
    processed[isolated] = neighborhood_mean[isolated]
    return np.clip(processed, 0, 1)


def plot_cal01_analysis(trained, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    test = trained["test_frame"]
    probabilities = trained["predictions"]
    thresholds = trained["threshold_selection"]

    for target in TARGET_NAMES:
        y = test[target].to_numpy(int)
        probability = probabilities.get(target)
        if probability is None:
            continue
        threshold = thresholds[target]["selected_threshold"]
        predicted = (probability >= threshold).astype(int)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        cm = confusion_matrix(y, predicted, labels=[0, 1])
        axes[0, 0].imshow(cm, cmap="Blues")
        axes[0, 0].set_title(f"{target}: confusion matrix")
        axes[0, 0].set_xticks([0, 1], ["0", "1"])
        axes[0, 0].set_yticks([0, 1], ["0", "1"])
        for i in range(2):
            for j in range(2):
                axes[0, 0].text(j, i, cm[i, j], ha="center", va="center")

        fpr, tpr, _ = roc_curve(y, probability)
        axes[0, 1].plot(fpr, tpr, label=f"AUC={auc(fpr,tpr):.3f}")
        axes[0, 1].plot([0, 1], [0, 1], "--", color="gray")
        axes[0, 1].set_title(f"{target}: ROC")
        axes[0, 1].legend()

        precision, recall, _ = precision_recall_curve(y, probability)
        axes[1, 0].plot(recall, precision)
        axes[1, 0].set_title(f"{target}: precision-recall")
        axes[1, 0].set_xlabel("Recall")
        axes[1, 0].set_ylabel("Precision")

        axes[1, 1].hist(probability[y == 0], bins=30, alpha=0.65,
                        label="negative", density=True)
        axes[1, 1].hist(probability[y == 1], bins=30, alpha=0.65,
                        label="positive", density=True)
        axes[1, 1].axvline(threshold, color="red", linestyle="--",
                           label=f"threshold={threshold:.3g}")
        axes[1, 1].set_title(f"{target}: probability distribution")
        axes[1, 1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{target}_analysis.png"), dpi=150)
        plt.close(fig)

    targets = [t for t in TARGET_NAMES if t in trained["metrics"]]
    metrics = trained["metrics"]
    precision = [metrics[t]["precision"] for t in targets]
    recall = [metrics[t]["recall"] for t in targets]
    f1 = [metrics[t]["f1"] for t in targets]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(targets))
    width = 0.25
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")
    ax.set_xticks(x, targets, rotation=20)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("CAL01 final holdout: selected-threshold metrics")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "target_metric_comparison.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    fp = [confusion_matrix(test[t].to_numpy(int),
                           (probabilities[t] >= thresholds[t]["selected_threshold"]).astype(int))[0, 1]
          if t in probabilities else 0 for t in targets]
    fn = [confusion_matrix(test[t].to_numpy(int),
                           (probabilities[t] >= thresholds[t]["selected_threshold"]).astype(int))[1, 0]
          if t in probabilities else 0 for t in targets]
    ax.bar(x - 0.18, fp, 0.36, label="False positives")
    ax.bar(x + 0.18, fn, 0.36, label="False negatives")
    ax.set_xticks(x, targets, rotation=20)
    ax.set_title("CAL01 final holdout: error counts")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "error_comparison.png"), dpi=150)
    plt.close(fig)


def plot_probability_maps(maps, output_dir, scenario, cutoff):
    os.makedirs(output_dir, exist_ok=True)
    names = (
        ("active_burning", "Predicted burning probability"),
        ("cumulative_affected", "Affected probability"),
        ("new_spread_30", "30-minute new spread probability"),
        ("new_spread_60", "60-minute new spread probability"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 12))
    for ax, (key, title) in zip(axes.ravel(), names):
        image = ax.imshow(maps[key], vmin=0, vmax=1, cmap="turbo")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_xticks(np.arange(0, 64, 8))
        ax.set_yticks(np.arange(0, 64, 8))
        fig.colorbar(image, ax=ax, fraction=0.046, label="Probability")
    fig.suptitle(f"{scenario} — checkpoint {cutoff}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(output_dir, f"{scenario}_{cutoff}_probability_maps.png"),
                dpi=200)
    plt.close(fig)
