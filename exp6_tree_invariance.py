"""
EXPERIMENT 6: Are tree-based models really unaffected by scaling?
=================================================================
Claim (proved in the report): every scaler here is a monotone increasing map of each
feature, x -> (x - c) / s with s > 0. A decision tree only asks questions of the form
"is x_j <= t?", and the ordering of values is unchanged, so the same splits are
found and the predictions should be IDENTICAL with or without scaling.

What it does
------------
For each fold, train every model on unscaled data and on data scaled by each scaler,
and count how often the predictions agree with the unscaled model's predictions.
This is done on clean data and with 10% training outliers.
If the claim is true, trees should agree 100%; the other models need not.

Outputs
-------
results/exp6_agreement.csv          agreement per dataset, model, scaler and condition
results/exp6_agreement_summary.csv  mean agreement and number of folds with ANY disagreement
figures/exp6_agreement.png          bar chart

Run:  python exp6_tree_invariance.py   (add --quick for a fast test run)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import RESULTS_DIR, SEED
from common.datasets import add_outliers, load_all_datasets
from common.evaluation import get_folds
from common.models import MODEL_FAMILY, MODEL_NAMES, make_model
from common.plotting import SCALER_COLORS, save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler


def main():
    print("=== Experiment 6: tree invariance check ===")
    rows = []
    for dataset_number, (dataset_name, (X, y, _)) in enumerate(load_all_datasets().items()):
        print("Dataset:", dataset_name)
        for fold, train_rows, test_rows in get_folds(X, y):
            X_test = X[test_rows]
            y_train = y[train_rows]
            for condition in ["clean", "10% outliers"]:
                X_train = X[train_rows]
                if condition == "10% outliers":
                    rng = np.random.default_rng([SEED, dataset_number, fold, 10])
                    X_train, _ = add_outliers(X_train, 0.10, rng)

                for model_name in MODEL_NAMES:
                    predictions = {}
                    for scaler_name in SCALER_NAMES:
                        scaler = make_scaler(scaler_name)
                        scaler.fit(X_train)
                        model = make_model(model_name, seed=fold)
                        model.fit(scaler.transform(X_train), y_train)
                        predictions[scaler_name] = model.predict(scaler.transform(X_test))
                    for scaler_name in SCALER_NAMES[1:]:
                        rows.append({
                            "dataset": dataset_name, "fold": fold, "condition": condition,
                            "model": model_name, "family": MODEL_FAMILY[model_name], "scaler": scaler_name,
                            "agreement": np.mean(predictions[scaler_name] == predictions["none"]),
                        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp6_agreement.csv", index=False)

    summary = df.groupby(["condition", "model", "scaler"]).agg(
        mean_agreement=("agreement", "mean"),
        folds_with_any_difference=("agreement", lambda a: int((a < 1).sum())),
        n_folds=("agreement", "size"),
    ).reset_index()
    summary.to_csv(RESULTS_DIR / "exp6_agreement_summary.csv", index=False)
    print(summary.pivot_table(index=["condition", "model"], columns="scaler",
                              values="mean_agreement").round(4))

    clean = summary[summary["condition"] == "clean"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(MODEL_NAMES))
    scalers = SCALER_NAMES[1:]
    for i, s in enumerate(scalers):
        values = [clean[(clean["model"] == m) & (clean["scaler"] == s)]["mean_agreement"].iloc[0] * 100
                  for m in MODEL_NAMES]
        ax.bar(x + (i - 1.5) * 0.2, values, 0.18, color=SCALER_COLORS[s], label=SCALER_LABELS[s])
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_NAMES)
    ax.set_ylim(50, 101)
    ax.set_ylabel("Test predictions identical to\nunscaled model (%)")
    ax.set_title("Prediction agreement with the unscaled model (clean data)", pad=28)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08), fontsize=8)
    fig.tight_layout()
    save_figure(fig, "exp6_agreement.png")


if __name__ == "__main__":
    main()
