"""
EXPERIMENT 3: Distribution shift between training and test data
================================================================
Question: if the test data no longer looks like the training data, does the
choice of scaler make models more or less fragile?

Three kinds of shift are applied to the TEST fold only (training stays clean):
    location : half of the features move by +delta training standard deviations
               (e.g. a sensor offset)                      delta in 0, 0.25, 0.5, 1, 2
    gain     : half of the features are multiplied by g
               (e.g. a unit or calibration change)         g in 1, 1.1, 1.25, 1.5, 2
    prior    : the class proportions change (only 25% of the minority-class rows kept),
               but each class still looks the same.

Two ways of scaling the shifted test data are compared:
    "train"      : the normal, correct way - re-use the scaler fitted on training data.
    "test-refit" : fit a NEW scaler on the (unlabelled) shifted test batch. This is a
                   simple form of test-time adaptation. It uses no test labels, but it
                   does assume the whole test batch is available at once.

Outputs
-------
results/exp3_raw.csv, results/exp3_summary.csv
results/exp3_friedman_shift.csv   Friedman test at location delta = 1 and gain = 1.5
results/exp3_refit_gain.csv       macro-F1 change from test-refit scaling
figures/exp3_shift_curves.png     macro-F1 vs shift severity (train-fitted scalers)
figures/exp3_refit.png            train-fitted vs test-refit scaling

Run:  python exp3_distribution_shift.py   (add --quick for a fast test run)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import GAIN_SHIFTS, LOCATION_SHIFTS, PRIOR_SHIFT_KEEP, RESULTS_DIR, SEED
from common.datasets import gain_shift, load_all_datasets, location_shift, prior_shift
from common.evaluation import friedman_test, get_folds, score, summary_table, train_model
from common.models import MODEL_FAMILY, MODEL_NAMES, make_model
from common.plotting import SCALER_COLORS, SCALER_MARKERS, save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler


def make_shifted_test_sets(X_train, X_test, y_test, rng):
    """Return a list of (shift_type, severity, X_test_shifted, y_test_shifted)."""
    n_features = X_train.shape[1]
    # The same random half of the features is shifted for every scaler and model.
    columns = rng.choice(n_features, size=n_features // 2, replace=False)
    train_std = X_train.std(axis=0)

    test_sets = []
    for delta in LOCATION_SHIFTS:
        test_sets.append(("location", delta, location_shift(X_test, delta, train_std, columns), y_test))
    for g in GAIN_SHIFTS:
        test_sets.append(("gain", g, gain_shift(X_test, g, columns), y_test))
    X_prior, y_prior = prior_shift(X_test, y_test, PRIOR_SHIFT_KEEP, rng)
    test_sets.append(("prior", PRIOR_SHIFT_KEEP, X_prior, y_prior))
    return test_sets


def run_experiment():
    rows = []
    for dataset_number, (dataset_name, (X, y, _)) in enumerate(load_all_datasets().items()):
        print("Dataset:", dataset_name)
        for fold, train_rows, test_rows in get_folds(X, y):
            X_train, X_test = X[train_rows], X[test_rows]
            y_train, y_test = y[train_rows], y[test_rows]
            rng = np.random.default_rng([SEED, dataset_number, fold])
            test_sets = make_shifted_test_sets(X_train, X_test, y_test, rng)

            for scaler_name in SCALER_NAMES:
                scaler = make_scaler(scaler_name)
                scaler.fit(X_train)
                X_train_scaled = scaler.transform(X_train)

                for model_name in MODEL_NAMES:
                    model = make_model(model_name, seed=fold)
                    train_model(model, X_train_scaled, y_train)   # trained once, tested many times

                    for shift_type, severity, X_shifted, y_shifted in test_sets:
                        # (a) correct practice: use the scaler learned from training data
                        accuracy, f1 = score(model, scaler.transform(X_shifted), y_shifted)
                        rows.append({
                            "dataset": dataset_name, "fold": fold, "shift": shift_type,
                            "severity": severity, "scaler": scaler_name, "scaler_fit": "train",
                            "model": model_name, "family": MODEL_FAMILY[model_name],
                            "accuracy": accuracy, "f1_macro": f1,
                            "n_train": len(y_train), "n_test": len(y_shifted),
                        })
                        # (b) test-time adaptation: refit the scaler on the shifted test batch
                        if scaler_name != "none":
                            test_scaler = make_scaler(scaler_name)
                            test_scaler.fit(X_shifted)
                            accuracy, f1 = score(model, test_scaler.transform(X_shifted), y_shifted)
                            rows.append({
                                "dataset": dataset_name, "fold": fold, "shift": shift_type,
                                "severity": severity, "scaler": scaler_name, "scaler_fit": "test-refit",
                                "model": model_name, "family": MODEL_FAMILY[model_name],
                                "accuracy": accuracy, "f1_macro": f1,
                                "n_train": len(y_train), "n_test": len(y_shifted),
                            })
    return pd.DataFrame(rows)


def plot_shift_curves(summary):
    """4 x 3 grid: rows 1-2 = location shift, rows 3-4 = gain shift, one panel per model."""
    train_fit = summary[summary["scaler_fit"] == "train"]
    avg = train_fit.groupby(["shift", "severity", "model", "scaler"], as_index=False)["mean"].mean()
    fig, axes = plt.subplots(4, 3, figsize=(11, 12))
    for block, (shift_type, xlabel) in enumerate([("location", "Offset (training SDs)"),
                                                  ("gain", "Gain factor")]):
        for k, model_name in enumerate(MODEL_NAMES):
            ax = axes[2 * block + k // 3, k % 3]
            for scaler_name in SCALER_NAMES:
                d = avg[(avg["shift"] == shift_type) & (avg["model"] == model_name)
                        & (avg["scaler"] == scaler_name)].sort_values("severity")
                ax.plot(d["severity"], d["mean"], color=SCALER_COLORS[scaler_name],
                        marker=SCALER_MARKERS[scaler_name], markersize=5, label=SCALER_LABELS[scaler_name])
            ax.set_title("%s - %s shift" % (model_name, shift_type))
            ax.set_xlabel(xlabel)
            ax.set_ylim(0.25, 1.0)
            if k % 3 == 0:
                ax.set_ylabel("Macro-F1 (mean of 3 datasets)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "exp3_shift_curves.png")


def plot_refit(summary):
    """Bar chart: macro-F1 at location delta = 1 with train-fitted vs test-refit scalers."""
    d = summary[(summary["shift"] == "location") & (summary["severity"] == 1.0) & (summary["scaler"] != "none")]
    avg = d.groupby(["model", "scaler", "scaler_fit"])["mean"].mean().unstack("scaler_fit")
    scalers = [s for s in SCALER_NAMES if s != "none"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, arm, title in [(axes[0], "train", "Scaler fitted on training data"),
                           (axes[1], "test-refit", "Scaler refitted on shifted test batch")]:
        width = 0.2
        x = np.arange(len(MODEL_NAMES))
        for i, s in enumerate(scalers):
            values = [avg.loc[(m, s), arm] for m in MODEL_NAMES]
            ax.bar(x + (i - 1.5) * width, values, width * 0.9, color=SCALER_COLORS[s], label=SCALER_LABELS[s])
        ax.set_xticks(x)
        ax.set_xticklabels(MODEL_NAMES, rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("Macro-F1, location shift of 1 SD")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "exp3_refit.png")


def main():
    print("=== Experiment 3: distribution shift ===")
    df = run_experiment()
    df.to_csv(RESULTS_DIR / "exp3_raw.csv", index=False)

    summary = summary_table(df, ["dataset", "model", "scaler", "scaler_fit", "shift", "severity"])
    summary.to_csv(RESULTS_DIR / "exp3_summary.csv", index=False)

    # Friedman tests for the train-fitted scalers at two medium shifts.
    tests = []
    for shift_type, severity in [("location", 1.0), ("gain", 1.5)]:
        sub = df[(df["shift"] == shift_type) & (df["severity"] == severity) & (df["scaler_fit"] == "train")]
        result = friedman_test(sub)
        result.insert(0, "shift", "%s=%s" % (shift_type, severity))
        tests.append(result)
    pd.concat(tests).to_csv(RESULTS_DIR / "exp3_friedman_shift.csv", index=False)

    # Effect of test-time refitting, for every shift setting (mean over datasets).
    s = summary[summary["scaler"] != "none"]
    avg = s.groupby(["shift", "severity", "model", "scaler", "scaler_fit"])["mean"].mean().unstack("scaler_fit")
    avg["refit_minus_train"] = avg["test-refit"] - avg["train"]
    avg.round(4).to_csv(RESULTS_DIR / "exp3_refit_gain.csv")

    plot_shift_curves(summary)
    plot_refit(summary)

    print("\nMacro-F1 with train-fitted scalers, location shift of 1 SD (mean over datasets):")
    d = summary[(summary["shift"] == "location") & (summary["severity"] == 1.0) & (summary["scaler_fit"] == "train")]
    print(d.pivot_table(index="model", columns="scaler", values="mean")[SCALER_NAMES].round(3))


if __name__ == "__main__":
    main()
