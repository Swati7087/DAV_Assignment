"""
EXPERIMENT 4: Why scaling matters for gradient descent
======================================================
Question: how does each scaler change the speed at which plain gradient descent
trains a logistic-regression model, and does theory predict it?

Theory (short version)
----------------------
We minimise   F(w) = mean log-loss + (lambda/2) * ||w||^2.
Gradient descent with step size 1/L (L = largest curvature of F) shrinks the error
roughly by a factor (1 - mu/L) per step, where mu is the smallest curvature.
So the number of steps grows with the condition number kappa = L / mu.
For logistic regression  L = lambda_max(X^T X / n) / 4 + lambda, and lambda_max depends
directly on the size of the feature values - which is exactly what scaling changes.

What it does
------------
For two binary datasets (breast cancer, synthetic), with and without 5% outliers, and
for every scaler:
    1. scale all rows with the scaler
    2. find the exact optimum F* with Newton's method (Newton is not affected by scaling)
    3. run gradient descent with step 1/L and count the steps until
       (F(w) - F*) / (F(w0) - F*) < 1e-6, up to 20,000 steps

Outputs
-------
results/exp4_convergence.csv   condition numbers, step size and steps needed
figures/exp4_convergence.png   error vs iteration for every scaler

Run:  python exp4_gradient_descent.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.config import RESULTS_DIR, SEED
from common.datasets import add_outliers, load_all_datasets
from common.plotting import SCALER_COLORS, save_figure
from common.scalers import SCALER_LABELS, SCALER_NAMES, make_scaler

LAMBDA = 1e-3          # L2 regularisation strength (the intercept is not penalised)
MAX_STEPS = 20000
TOLERANCE = 1e-6


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def objective(w, X, y):
    z = X @ w
    log_loss = np.mean(np.logaddexp(0, z) - y * z)     # stable form of the logistic loss
    return log_loss + 0.5 * LAMBDA * np.sum(w[1:] ** 2)


def gradient(w, X, y):
    g = X.T @ (sigmoid(X @ w) - y) / len(y)
    g[1:] += LAMBDA * w[1:]
    return g


def newton_optimum(X, y):
    """Find the minimum value F* with Newton's method plus a simple backtracking line search."""
    w = np.zeros(X.shape[1])
    penalty = np.full(X.shape[1], LAMBDA)
    penalty[0] = 0.0
    for _ in range(200):
        p = sigmoid(X @ w)
        hessian = (X * (p * (1 - p))[:, None]).T @ X / len(y) + np.diag(penalty)
        g = gradient(w, X, y)
        step = np.linalg.lstsq(hessian, g, rcond=None)[0]
        t = 1.0
        while objective(w - t * step, X, y) > objective(w, X, y) - 1e-4 * t * (g @ step) and t > 1e-12:
            t = t / 2
        w_new = w - t * step
        if objective(w, X, y) - objective(w_new, X, y) < 1e-16:
            break
        w = w_new
    return objective(w, X, y)


def run_gradient_descent(X, y):
    """Returns (relative error curve, number of steps to tolerance or None, info dict)."""
    n = len(y)
    eigenvalues = np.linalg.eigvalsh(X.T @ X / n)
    L = eigenvalues[-1] / 4 + LAMBDA               # Lipschitz constant of the gradient
    f_star = newton_optimum(X, y)

    w = np.zeros(X.shape[1])
    f_start = objective(w, X, y)
    errors = []
    steps_needed = None
    for step in range(MAX_STEPS + 1):
        relative_error = (objective(w, X, y) - f_star) / (f_start - f_star)
        errors.append(max(relative_error, 1e-16))
        if relative_error < TOLERANCE:
            steps_needed = step
            break
        w = w - gradient(w, X, y) / L
    info = {"lambda_max": eigenvalues[-1], "lambda_min": eigenvalues[0],
            "kappa_data": eigenvalues[-1] / max(eigenvalues[0], 1e-300),
            "kappa_bound": L / LAMBDA, "step_size": 1 / L}
    return np.array(errors), steps_needed, info


def main():
    print("=== Experiment 4: gradient-descent convergence ===")
    datasets = load_all_datasets()
    rows, curves = [], {}
    for dataset_name in ["breast_cancer", "synthetic"]:
        X, y, _ = datasets[dataset_name]
        for condition in ["clean", "5% outliers"]:
            if condition == "clean":
                X_used = X
            else:
                X_used, _ = add_outliers(X, 0.05, np.random.default_rng(SEED))
            for scaler_name in SCALER_NAMES:
                X_scaled = make_scaler(scaler_name).fit_transform(X_used)
                X_design = np.hstack([np.ones((len(X_scaled), 1)), X_scaled])   # add intercept column
                errors, steps, info = run_gradient_descent(X_design, y)
                curves[(dataset_name, condition, scaler_name)] = errors
                rows.append({"dataset": dataset_name, "condition": condition, "scaler": scaler_name,
                             "steps_to_1e-6": steps if steps is not None else ">%d" % MAX_STEPS,
                             "final_rel_error": errors[-1], **info})
                print("  %-14s %-12s %-8s steps: %s" % (dataset_name, condition, scaler_name,
                                                       rows[-1]["steps_to_1e-6"]))
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp4_convergence.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    axes = axes.flatten()
    panels = [(d, c) for d in ["breast_cancer", "synthetic"] for c in ["clean", "5% outliers"]]
    for ax, (dataset_name, condition) in zip(axes, panels):
        for scaler_name in SCALER_NAMES:
            errors = curves[(dataset_name, condition, scaler_name)]
            ax.semilogy(errors, color=SCALER_COLORS[scaler_name], label=SCALER_LABELS[scaler_name])
        ax.axhline(TOLERANCE, color="#191919", linewidth=0.8, linestyle=":")
        ax.set_title("%s, %s" % (dataset_name.replace("_", " "), condition))
        ax.set_xlabel("Gradient-descent iteration")
        ax.set_xlim(0, MAX_STEPS)
    axes[0].set_ylabel("Relative error  (F - F*) / (F0 - F*)")
    axes[2].set_ylabel("Relative error  (F - F*) / (F0 - F*)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    save_figure(fig, "exp4_convergence.png")


if __name__ == "__main__":
    main()
