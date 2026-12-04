"""
Helpers for cross-validation, scoring, confidence intervals and statistical tests.
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import N_FOLDS, N_REPEATS, SEED
from .scalers import SCALER_NAMES

# Unscaled data makes some models print many convergence/overflow warnings.
# We record the poor results instead of printing thousands of lines.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def get_folds(X, y):
    """List of (fold_number, train_rows, test_rows) for repeated stratified k-fold CV.
    'Stratified' keeps the class proportions the same in every fold."""
    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    return [(i, train, test) for i, (train, test) in enumerate(cv.split(X, y))]


def train_model(model, X_train, y_train):
    """Train a model and return the training time in seconds."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return time.perf_counter() - start


def score(model, X_test, y_test):
    """Accuracy and macro-averaged F1 score on a test set."""
    pred = model.predict(X_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")


# --------------------------------------------------------------------------------------
# Uncertainty: 95% confidence interval for a cross-validated mean
# --------------------------------------------------------------------------------------
def confidence_interval(scores, n_train, n_test):
    """Mean and 95% CI half-width of cross-validation scores.

    The CV folds share most of their training data, so the scores are not independent
    and the normal standard error is too small. We use the corrected variance of
    Nadeau & Bengio (2003):   var = (1/J + n_test/n_train) * s^2,  J = number of folds.
    """
    scores = np.asarray(scores, dtype=float)
    J = len(scores)
    corrected_var = (1.0 / J + n_test / n_train) * scores.var(ddof=1)
    half_width = stats.t.ppf(0.975, df=J - 1) * np.sqrt(corrected_var)
    return scores.mean(), half_width


def summary_table(df, group_cols, metric="f1_macro"):
    """Mean, CI half-width and std of `metric` for each group."""
    rows = []
    for keys, g in df.groupby(group_cols):
        mean, half = confidence_interval(g[metric], g["n_train"].mean(), g["n_test"].mean())
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        row.update(mean=mean, ci95=half, std=g[metric].std(), n_folds=len(g))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Statistical tests
# --------------------------------------------------------------------------------------
def holm_correction(p_values):
    """Holm-Bonferroni correction for testing several hypotheses at once."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running_max)
    return adjusted


def friedman_test(df, metric="f1_macro"):
    """Do the five scalers give different scores for a model?

    Friedman test (non-parametric repeated-measures ANOVA). Each 'block' is one
    (dataset, fold) pair, so all scalers are compared on exactly the same data split.
    Also returns the average rank of each scaler (1 = best).
    """
    results = []
    for model, g in df.groupby("model"):
        table = g.pivot_table(index=["dataset", "fold"], columns="scaler", values=metric)[SCALER_NAMES]
        avg_rank = table.rank(axis=1, ascending=False).mean()
        if np.allclose(table.values, table.values[:, [0]]):
            chi2, p = 0.0, 1.0            # all scalers gave exactly the same scores
        else:
            chi2, p = stats.friedmanchisquare(*[table[s] for s in SCALER_NAMES])
        row = {"model": model, "chi2": chi2, "p_value": p}
        for s in SCALER_NAMES:
            row["rank_" + s] = avg_rank[s]
        results.append(row)
    out = pd.DataFrame(results)
    out["p_holm"] = holm_correction(out["p_value"])
    return out


def wilcoxon_pairs(df, pairs, metric="f1_macro"):
    """Paired Wilcoxon signed-rank tests between pairs of scalers, for each model.
    p-values are Holm-corrected within each model."""
    results = []
    for model, g in df.groupby("model"):
        table = g.pivot_table(index=["dataset", "fold"], columns="scaler", values=metric)
        block = []
        for a, b in pairs:
            diff = table[a] - table[b]
            if np.allclose(diff, 0):
                p = 1.0
            else:
                p = stats.wilcoxon(table[a], table[b], zero_method="zsplit").pvalue
            block.append({"model": model, "scaler_a": a, "scaler_b": b,
                          "mean_diff": diff.mean(), "a_wins": int((diff > 0).sum()),
                          "b_wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                          "p_value": p})
        adjusted = holm_correction([r["p_value"] for r in block])
        for r, p_adj in zip(block, adjusted):
            r["p_holm"] = p_adj
        results.extend(block)
    return pd.DataFrame(results)
