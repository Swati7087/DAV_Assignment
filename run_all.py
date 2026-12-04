"""
Run all six experiments one after another.

    python run_all.py           # full run (5 x 5-fold cross-validation)
    python run_all.py --quick   # fast test run (1 x 5-fold)

Each experiment can also be run on its own, e.g.  python exp2_outliers.py
"""
import json
import platform
import time

import matplotlib
import numpy
import pandas
import scipy
import sklearn

import exp1_clean_baseline
import exp2_outliers
import exp3_distribution_shift
import exp4_gradient_descent
import exp5_feature_dominance
import exp6_tree_invariance
from common.config import N_REPEATS, RESULTS_DIR

experiments = [
    ("exp1_clean_baseline", exp1_clean_baseline.main),
    ("exp2_outliers", exp2_outliers.main),
    ("exp3_distribution_shift", exp3_distribution_shift.main),
    ("exp4_gradient_descent", exp4_gradient_descent.main),
    ("exp5_feature_dominance", exp5_feature_dominance.main),
    ("exp6_tree_invariance", exp6_tree_invariance.main),
]

run_info = {
    "python": platform.python_version(), "platform": platform.platform(),
    "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
    "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
    "cv_repeats": N_REPEATS, "runtime_seconds": {},
}

for name, run in experiments:
    start = time.perf_counter()
    run()
    seconds = time.perf_counter() - start
    run_info["runtime_seconds"][name] = round(seconds, 1)
    print("%s finished in %.1f s\n" % (name, seconds))

(RESULTS_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2))
print(json.dumps(run_info, indent=2))
