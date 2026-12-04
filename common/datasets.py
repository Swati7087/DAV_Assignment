"""
Datasets, and the functions that add outliers or distribution shift to them.

Datasets used
-------------
1. breast_cancer  Wisconsin Diagnostic Breast Cancer (UCI repository, licence CC BY 4.0).
                  569 tumours, 30 numeric features, 2 classes (malignant / benign).
                  Ships with scikit-learn. Features range from about 0.001 to 4,000.
2. wine           UCI Wine Recognition (CC BY 4.0). 178 wines, 13 chemical
                  measurements, 3 grape cultivars. Ships with scikit-learn.
                  'proline' (up to ~1,700) is far larger than e.g. 'hue' (~1).
3. synthetic      Our own data: 1,000 rows, 10 features, 2 classes, made with
                  scikit-learn's make_classification and then given mixed units
                  (multiplied by 0.01 ... 1000) and three skewed (log-normal) features.
"""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, make_classification


def make_synthetic_data(seed=0):
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,      # 6 features carry real signal
        n_redundant=2,        # 2 are combinations of the informative ones
        class_sep=1.0,
        flip_y=0.02,          # 2% label noise, like real data
        random_state=seed,
    )
    # Make features 0, 3 and 7 skewed and positive (like income or concentration data).
    for j in [0, 3, 7]:
        X[:, j] = np.exp(X[:, j] / 1.5)

    # Give every feature a different unit: multiply by 10**power and add an offset.
    powers = [3, -2, 2, 1, 0, -1, 3, 2, -2, 1]
    offsets = [0, 5, 100, 0, -3, 0, 2000, 0, 1, 50]
    for j in range(10):
        X[:, j] = X[:, j] * 10.0 ** powers[j] + offsets[j]

    names = ["x%d (x1e%d)" % (j, powers[j]) for j in range(10)]
    return X, y, names


def load_all_datasets():
    """Return a dictionary: name -> (X, y, feature_names)."""
    cancer = load_breast_cancer()
    wine = load_wine()
    X_syn, y_syn, names_syn = make_synthetic_data(seed=0)
    return {
        "breast_cancer": (cancer.data, cancer.target, list(cancer.feature_names)),
        "wine": (wine.data, wine.target, list(wine.feature_names)),
        "synthetic": (X_syn, y_syn, names_syn),
    }


def add_outliers(X, rate, rng, feature_fraction=0.3):
    """Turn a fraction `rate` of the rows into outliers.

    In each chosen row, 30% of the features (picked at random) get a value that is
    10 to 30 interquartile ranges above the feature's median. This imitates typing or
    unit mistakes (e.g. a value entered in grams instead of kilograms).
    The class labels are NOT changed.

    Returns the new X and a True/False array marking which rows are outliers.
    """
    X = X.copy()
    n_rows, n_features = X.shape
    is_outlier = np.zeros(n_rows, dtype=bool)

    n_outliers = int(round(rate * n_rows))
    if n_outliers == 0:
        return X, is_outlier

    median = np.median(X, axis=0)
    iqr = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
    iqr[iqr == 0] = X.std(axis=0)[iqr == 0]          # safety: avoid a zero spread

    rows = rng.choice(n_rows, size=n_outliers, replace=False)
    n_cols = max(1, int(round(feature_fraction * n_features)))
    for r in rows:
        cols = rng.choice(n_features, size=n_cols, replace=False)
        X[r, cols] = median[cols] + rng.uniform(10, 30, size=n_cols) * iqr[cols]
        is_outlier[r] = True
    return X, is_outlier


def location_shift(X_test, delta, train_std, columns):
    """Add `delta` training standard deviations to the chosen columns (e.g. a sensor offset)."""
    X = X_test.copy()
    X[:, columns] = X[:, columns] + delta * train_std[columns]
    return X


def gain_shift(X_test, gain, columns):
    """Multiply the chosen columns by `gain` (e.g. a change of unit or sensor calibration)."""
    X = X_test.copy()
    X[:, columns] = X[:, columns] * gain
    return X


def prior_shift(X_test, y_test, keep_fraction, rng):
    """Change the class proportions of the test set.

    All rows of the most common class are kept, but only `keep_fraction` of the
    rows of every other class. Within each class the feature values do not change.
    """
    classes, counts = np.unique(y_test, return_counts=True)
    majority = classes[np.argmax(counts)]
    keep = (y_test == majority)
    for c in classes:
        if c == majority:
            continue
        rows_of_c = np.where(y_test == c)[0]
        n_keep = max(2, int(round(keep_fraction * len(rows_of_c))))
        chosen = rng.choice(rows_of_c, size=n_keep, replace=False)
        keep[chosen] = True
    return X_test[keep], y_test[keep]
