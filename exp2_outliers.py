"""
EXPERIMENT 2: Outliers in the training data
===========================================
Question: when part of the training data contains gross outliers, which scaler
protects which kind of model best?

What it does
------------
For each outlier rate (0%, 1%, 5%, 10%, 20%):
    1. turn that fraction of the TRAINING rows into outliers (see common/datasets.py)
    2. fit the scaler on the contaminated training data and train the model on it
    3. test on the CLEAN test fold
The test fold is kept clean so we measure how much the outliers damaged what the
scaler and the model learned.

Outputs
-------
results/exp2_raw.csv, results/exp2_summary.csv
results/exp2_friedman_10pct.csv    Friedman test at 10% outliers
results/exp2_wilcoxon_10pct.csv    robust scaling vs the others at 10% outliers
results/exp2_drop.csv              change in macro-F1 compared with clean training data
figures/exp2_outlier_curves.png             macro-F1 vs outlier rate (mean of 3 datasets)
figures/exp2_outlier_curves_by_dataset.png  same, one row per dataset

Run:  python exp2_outliers.py   (add --quick for a fast test run)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import OUTLIER_RATES, RESULTS_DIR, SEED
from common.datasets import add_outliers, load_all_datasets
from common.evaluation import friedman_test, get_folds, score, summary_table, train_model, wilcoxon_pairs
from common.models import MODEL_FAMILY, MODEL_NAMES, make_model
from common.plotting import SCALER_COLORS, SCALER_MARKERS, save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler


def run_experiment():
    rows = []
    for dataset_number, (dataset_name, (X, y, _)) in enumerate(load_all_datasets().items()):
        print("Dataset:", dataset_name)
        for fold, train_rows, test_rows in get_folds(X, y):
            X_train, X_test = X[train_rows], X[test_rows]
            y_train, y_test = y[train_rows], y[test_rows]

            for rate in OUTLIER_RATES:
                # A separate, reproducible random generator for each (dataset, fold, rate).
                rng = np.random.default_rng([SEED, dataset_number, fold, int(rate * 100)])
                X_train_dirty, _ = add_outliers(X_train, rate, rng)

                for scaler_name in SCALER_NAMES:
                    scaler = make_scaler(scaler_name)
                    scaler.fit(X_train_dirty)                 # statistics include the outliers
                    X_train_scaled = scaler.transform(X_train_dirty)
                    X_test_scaled = scaler.transform(X_test)

                    for model_name in MODEL_NAMES:
                        model = make_model(model_name, seed=fold)
                        train_model(model, X_train_scaled, y_train)
                        accuracy, f1 = score(model, X_test_scaled, y_test)
                        rows.append({
                            "dataset": dataset_name, "fold": fold, "outlier_rate": rate,
                            "scaler": scaler_name, "model": model_name, "family": MODEL_FAMILY[model_name],
                            "accuracy": accuracy, "f1_macro": f1,
                            "n_train": len(y_train), "n_test": len(y_test),
                        })
    return pd.DataFrame(rows)


def draw_curves(ax, data, model_name):
    for scaler_name in SCALER_NAMES:
        d = data[(data["model"] == model_name) & (data["scaler"] == scaler_name)].sort_values("outlier_rate")
        ax.plot(d["outlier_rate"] * 100, d["mean"], color=SCALER_COLORS[scaler_name],
                marker=SCALER_MARKERS[scaler_name], markersize=5, label=SCALER_LABELS[scaler_name])
    ax.set_xticks([r * 100 for r in OUTLIER_RATES])


def plot_curves(summary):
    # Average the three datasets so each panel shows the general pattern.
    mean_over_datasets = summary.groupby(["model", "scaler", "outlier_rate"], as_index=False)["mean"].mean()
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for ax, model_name in zip(axes.flat, MODEL_NAMES):
        draw_curves(ax, mean_over_datasets, model_name)
        ax.set_title("%s  (%s)" % (model_name, MODEL_FAMILY[model_name]))
    for ax in axes[1]:
        ax.set_xlabel("Training rows that are outliers (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1 on clean test data")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "exp2_outlier_curves.png")

    datasets = list(summary["dataset"].unique())
    fig, axes = plt.subplots(len(datasets), 6, figsize=(17, 3 * len(datasets)), sharex=True)
    for r, dataset in enumerate(datasets):
        for c, model_name in enumerate(MODEL_NAMES):
            draw_curves(axes[r, c], summary[summary["dataset"] == dataset], model_name)
            axes[r, c].set_title("%s | %s" % (dataset, model_name), fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("Outliers (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "exp2_outlier_curves_by_dataset.png")


def main():
    print("=== Experiment 2: outliers ===")
    df = run_experiment()
    df.to_csv(RESULTS_DIR / "exp2_raw.csv", index=False)

    summary = summary_table(df, ["dataset", "model", "scaler", "outlier_rate"])
    summary.to_csv(RESULTS_DIR / "exp2_summary.csv", index=False)

    at_10 = df[df["outlier_rate"] == 0.10]
    friedman_test(at_10).to_csv(RESULTS_DIR / "exp2_friedman_10pct.csv", index=False)
    pairs = [("robust", "minmax"), ("robust", "zscore"), ("robust", "decimal"), ("zscore", "minmax")]
    wilcoxon_pairs(at_10, pairs).to_csv(RESULTS_DIR / "exp2_wilcoxon_10pct.csv", index=False)

    # How much macro-F1 is lost compared with clean training data (mean over datasets).
    avg = summary.groupby(["model", "scaler", "outlier_rate"])["mean"].mean().unstack("outlier_rate")
    drop = pd.DataFrame({"clean_f1": avg[0.0],
                         "change_at_5pct": avg[0.05] - avg[0.0],
                         "change_at_10pct": avg[0.10] - avg[0.0],
                         "change_at_20pct": avg[0.20] - avg[0.0]}).round(4)
    drop.to_csv(RESULTS_DIR / "exp2_drop.csv")

    plot_curves(summary)
    print("\nChange in macro-F1 at 10% outliers (mean over datasets):")
    print(drop["change_at_10pct"].unstack("scaler")[SCALER_NAMES].round(3))


if __name__ == "__main__":
    main()
