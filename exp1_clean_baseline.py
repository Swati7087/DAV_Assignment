"""
EXPERIMENT 1: Clean baseline
============================
Question: on ordinary (clean) data, how much does the choice of scaler change the
performance of distance-based, gradient-based and tree-based models?

What it does
------------
For every dataset, every cross-validation fold, every scaler and every model:
    1. fit the scaler on the training fold only
    2. scale the training and test folds with it
    3. train the model, then measure accuracy and macro-F1 on the test fold

Outputs
-------
results/exp1_raw.csv          one row per (dataset, fold, scaler, model)
results/exp1_summary.csv      mean macro-F1 with a 95% confidence interval
results/exp1_friedman.csv     Friedman test: do the scalers differ, per model?
results/exp1_wilcoxon.csv     paired tests between specific scalers
results/exp1_cost.csv         training time per model and scaler (computational cost)
figures/exp1_heatmap.png      macro-F1 heatmap (models x scalers) for each dataset

Run:  python exp1_clean_baseline.py   (add --quick for a fast test run)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import RESULTS_DIR
from common.datasets import load_all_datasets
from common.evaluation import friedman_test, get_folds, score, summary_table, train_model, wilcoxon_pairs
from common.models import MODEL_FAMILY, MODEL_NAMES, make_model
from common.plotting import save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler


def run_experiment():
    rows = []
    for dataset_name, (X, y, feature_names) in load_all_datasets().items():
        print("Dataset:", dataset_name)
        for fold, train_rows, test_rows in get_folds(X, y):
            X_train, X_test = X[train_rows], X[test_rows]
            y_train, y_test = y[train_rows], y[test_rows]

            for scaler_name in SCALER_NAMES:
                # Fit the scaler on the TRAINING data only, then apply it to both sets.
                start = time.perf_counter()
                scaler = make_scaler(scaler_name)
                scaler.fit(X_train)
                X_train_scaled = scaler.transform(X_train)
                scaler_time = time.perf_counter() - start
                X_test_scaled = scaler.transform(X_test)

                for model_name in MODEL_NAMES:
                    model = make_model(model_name, seed=fold)
                    fit_time = train_model(model, X_train_scaled, y_train)
                    accuracy, f1 = score(model, X_test_scaled, y_test)
                    rows.append({
                        "dataset": dataset_name, "fold": fold,
                        "scaler": scaler_name, "model": model_name, "family": MODEL_FAMILY[model_name],
                        "accuracy": accuracy, "f1_macro": f1,
                        "fit_time": fit_time, "scaler_time": scaler_time,
                        "n_train": len(y_train), "n_test": len(y_test),
                    })
    return pd.DataFrame(rows)


def plot_heatmap(summary):
    datasets = list(summary["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.0 * len(datasets) + 1, 3.6))
    for ax, dataset in zip(axes, datasets):
        table = summary[summary["dataset"] == dataset].pivot(index="model", columns="scaler", values="mean")
        table = table.loc[MODEL_NAMES, SCALER_NAMES]
        image = ax.imshow(table.values, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.values[i, j]
                ax.text(j, i, "%.3f" % value, ha="center", va="center", fontsize=7.5,
                        color="white" if value > 0.8 else "#191919")
        ax.set_xticks(range(len(SCALER_NAMES)))
        ax.set_xticklabels([SCALER_LABELS[s] for s in SCALER_NAMES], rotation=30, ha="right")
        ax.set_yticks(range(len(MODEL_NAMES)))
        # Model names only on the first panel, so they do not overlap the neighbouring panel.
        ax.set_yticklabels(MODEL_NAMES if dataset == datasets[0] else [])
        ax.set_title(dataset.replace("_", " ").title())
        ax.grid(False)
    fig.colorbar(image, ax=axes, shrink=0.8, label="Mean macro-F1 (cross-validated)")
    save_figure(fig, "exp1_heatmap.png")


def main():
    print("=== Experiment 1: clean baseline ===")
    df = run_experiment()
    df.to_csv(RESULTS_DIR / "exp1_raw.csv", index=False)

    summary = summary_table(df, ["dataset", "model", "scaler"])
    summary.to_csv(RESULTS_DIR / "exp1_summary.csv", index=False)

    friedman = friedman_test(df)
    friedman.to_csv(RESULTS_DIR / "exp1_friedman.csv", index=False)

    pairs = [("minmax", "none"), ("zscore", "none"), ("robust", "none"), ("decimal", "none"),
             ("zscore", "minmax"), ("robust", "minmax"), ("zscore", "robust"),
             ("zscore", "decimal"), ("minmax", "decimal"), ("robust", "decimal")]
    wilcoxon_pairs(df, pairs).to_csv(RESULTS_DIR / "exp1_wilcoxon.csv", index=False)

    # Computational cost: average training time (milliseconds) of each model under each scaler.
    cost = df.groupby(["model", "scaler"])[["fit_time", "scaler_time"]].mean().mul(1000).round(2)
    cost.to_csv(RESULTS_DIR / "exp1_cost.csv")

    plot_heatmap(summary)

    print("\nMean macro-F1 averaged over the three datasets:")
    print(summary.pivot_table(index="model", columns="scaler", values="mean")[SCALER_NAMES].round(3))
    print("\nFriedman test per model:")
    print(friedman[["model", "chi2", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
