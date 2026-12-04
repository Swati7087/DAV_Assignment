"""
The six machine-learning models, two from each algorithm family.

Hyperparameters are fixed (scikit-learn defaults or common textbook values).
They are never tuned on the test data.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Which family each model belongs to.
MODEL_FAMILY = {
    "KNN": "Distance-based",            # k-nearest neighbours: uses Euclidean distance
    "SVM-RBF": "Distance-based",        # RBF kernel = exp(-gamma * distance^2)
    "LogReg-SGD": "Gradient-based",     # logistic regression trained by stochastic gradient descent
    "MLP": "Gradient-based",            # small neural network trained by Adam (a gradient method)
    "DecisionTree": "Tree-based",
    "RandomForest": "Tree-based",
}
MODEL_NAMES = list(MODEL_FAMILY.keys())


def make_model(name, seed):
    """Return a new, un-trained model."""
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "SVM-RBF":
        return SVC(C=1.0, kernel="rbf", gamma="scale")
    if name == "LogReg-SGD":
        return SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1000, tol=1e-3, random_state=seed)
    if name == "MLP":
        return MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=seed)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    raise ValueError("Unknown model: " + name)
