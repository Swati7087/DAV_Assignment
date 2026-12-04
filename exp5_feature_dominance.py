"""
EXPERIMENT 5: What scaling does to distances (the mechanism behind KNN and SVM results)
=======================================================================================
Two simple measurements, no model training needed.

(a) Feature dominance.
    The average squared Euclidean distance between two random points is
        E||x - x'||^2 = 2 * sum_j Var(x_j)
    so a feature with a huge variance dominates every distance. We measure the
    "effective number of features" = (sum_j v_j)^2 / sum_j v_j^2 with v_j = Var(x_j).
    It equals the number of features if all contribute equally and 1 if one feature
    dominates.

(b) Inlier compression.
    With 5% outliers in the data, how much does each scaler squeeze the NORMAL points?
    For each feature: (IQR of the normal points after a scaler fitted on dirty data) /
                      (IQR of the same points after a scaler fitted on clean data).
    1.0 = no squeezing; 0.2 = normal points are squeezed into a 5x smaller range.

Outputs
-------
results/exp5_dominance.csv
figures/exp5_effective_features.png    effective number of features per scaler
figures/exp5_inlier_compression.png    compression ratio per scaler and dataset

Run:  python exp5_feature_dominance.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import RESULTS_DIR, SEED
from common.datasets import add_outliers, load_all_datasets
from common.plotting import SCALER_COLORS, save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler


def effective_number_of_features(variances):
    v = np.asarray(variances)
    return v.sum() ** 2 / np.sum(v ** 2)


def iqr(A):
    return np.percentile(A, 75, axis=0) - np.percentile(A, 25, axis=0)


def main():
    print("=== Experiment 5: feature dominance and inlier compression ===")
    datasets = load_all_datasets()
    rows = []
    for dataset_name, (X, y, feature_names) in datasets.items():
        X_dirty, is_outlier = add_outliers(X, 0.05, np.random.default_rng(SEED))
        normal = ~is_outlier
        for scaler_name in SCALER_NAMES:
            X_clean_scaled = make_scaler(scaler_name).fit_transform(X)
            X_dirty_scaled = make_scaler(scaler_name).fit_transform(X_dirty)

            variances = X_clean_scaled.var(axis=0)
            share = variances / variances.sum()
            compression = iqr(X_dirty_scaled[normal]) / iqr(X_clean_scaled[normal])
            rows.append({
                "dataset": dataset_name, "scaler": scaler_name, "n_features": X.shape[1],
                "effective_features_clean": effective_number_of_features(variances),
                "effective_features_5pct_outliers": effective_number_of_features(X_dirty_scaled[normal].var(axis=0)),
                "largest_feature": feature_names[int(np.argmax(share))],
                "largest_feature_share": share.max(),
                "inlier_compression_median": np.median(compression),
            })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp5_dominance.csv", index=False)
    print(df.round(3).to_string(index=False))

    # Figure (a): effective number of features, clean vs 5% outliers.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, dataset_name in zip(axes, datasets):
        d = df[df["dataset"] == dataset_name].set_index("scaler").loc[SCALER_NAMES]
        x = np.arange(len(SCALER_NAMES))
        colors = [SCALER_COLORS[s] for s in SCALER_NAMES]
        ax.bar(x - 0.2, d["effective_features_clean"], 0.38, color=colors, label="clean data")
        ax.bar(x + 0.2, d["effective_features_5pct_outliers"], 0.38, color=colors, alpha=0.45,
               hatch="///", edgecolor="white", label="5% outliers")
        ax.axhline(d["n_features"].iloc[0], color="#191919", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([SCALER_LABELS[s] for s in SCALER_NAMES], rotation=25, ha="right")
        ax.set_title("%s (%d features, dotted line)" % (dataset_name.replace("_", " "), d["n_features"].iloc[0]))
    axes[0].set_ylabel("Effective number of features\nin Euclidean distance")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, "exp5_effective_features.png")

    # Figure (b): inlier compression ratio per scaler (1 = normal points not squeezed).
    fig, ax = plt.subplots(figsize=(8, 3.2))
    scalers = SCALER_NAMES[1:]                     # "none" is 1.0 by definition
    x = np.arange(len(datasets))
    for i, s in enumerate(scalers):
        values = [df[(df["dataset"] == d) & (df["scaler"] == s)]["inlier_compression_median"].iloc[0]
                  for d in datasets]
        bars = ax.bar(x + (i - 1.5) * 0.2, values, 0.18, color=SCALER_COLORS[s], label=SCALER_LABELS[s])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.axhline(1.0, color="#191919", linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", " ") for d in datasets])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Inlier compression ratio\n(median over features)")
    ax.set_title("How much 5% outliers squeeze the normal points after scaling", pad=26)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.tight_layout()
    save_figure(fig, "exp5_inlier_compression.png")

if __name__ == "__main__":
    main()
