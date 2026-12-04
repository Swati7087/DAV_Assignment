"""
The four scaling methods we compare (plus "none" = leave the data as it is).

Each method changes every feature (column) j with the same simple formula

        x_new = (x - centre_j) / scale_j

and only the choice of centre and scale is different:

    Method     centre_j     scale_j
    --------   ----------   ------------------------------------------
    Min-max    minimum      maximum - minimum            -> values in [0, 1]
    Z-score    mean         standard deviation           -> mean 0, std 1
    Robust     median       interquartile range (Q3-Q1)  -> median 0, IQR 1
    Decimal    0            10**k  (smallest k with max|x| / 10**k < 1)

IMPORTANT: centre_j and scale_j are always learned from the TRAINING data only
(scaler.fit(X_train)) and then re-used on the test data (scaler.transform(X_test)).
Learning them from the test data as well would leak information (data leakage).

Min-max, z-score and robust scaling are built into scikit-learn.
Decimal scaling is not, so we write it ourselves below.
"""
import numpy as np
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler, StandardScaler


class DecimalScaler:
    """Decimal scaling: divide each feature by a power of ten.

    For each feature we pick the smallest whole number k such that every
    training value divided by 10**k lies strictly between -1 and 1.
    Example: if the largest absolute value is 2,501 then k = 4 and we divide by 10,000.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        largest = np.abs(X).max(axis=0)            # largest absolute value of each feature
        self.k = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            if largest[j] > 0:
                k = int(np.ceil(np.log10(largest[j])))
                if largest[j] / 10 ** k >= 1:      # e.g. largest = 1000 exactly gives 1000/10**3 = 1
                    k += 1
                self.k[j] = k
        self.scale = 10.0 ** self.k
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) / self.scale

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


# The order used in every table and figure.
SCALER_NAMES = ["none", "minmax", "zscore", "robust", "decimal"]

# Nicer names for tables and figures.
SCALER_LABELS = {
    "none": "No scaling",
    "minmax": "Min-max",
    "zscore": "Z-score",
    "robust": "Robust",
    "decimal": "Decimal",
}


def make_scaler(name):
    """Return a new, un-fitted scaler for the given name."""
    if name == "none":
        return FunctionTransformer()           # does nothing: output = input
    if name == "minmax":
        return MinMaxScaler()
    if name == "zscore":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()                  # uses median and the 25th-75th percentile range
    if name == "decimal":
        return DecimalScaler()
    raise ValueError("Unknown scaler: " + name)
