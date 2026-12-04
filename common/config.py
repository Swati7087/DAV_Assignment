"""
Settings shared by every experiment. Change values here, not inside the experiment files.
"""
import sys
from pathlib import Path

# Folders where results (CSV tables) and figures (PNG images) are saved.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Cross-validation: 5 folds, repeated N_REPEATS times with different shuffles.
# Run any experiment with  --quick  to use a single repeat (much faster, for testing).
QUICK_MODE = "--quick" in sys.argv
N_FOLDS = 5
N_REPEATS = 1 if QUICK_MODE else 5

# Master random seed, so that every run gives the same numbers.
SEED = 42

# Experiment 2: fraction of TRAINING rows that are turned into outliers.
OUTLIER_RATES = [0.0, 0.01, 0.05, 0.10, 0.20]

# Experiment 3: severity of the distribution shift applied to the TEST data.
LOCATION_SHIFTS = [0.0, 0.25, 0.5, 1.0, 2.0]   # added offset, in training standard deviations
GAIN_SHIFTS = [1.0, 1.1, 1.25, 1.5, 2.0]       # multiplicative factor (unit / sensor change)
PRIOR_SHIFT_KEEP = 0.25                         # keep only 25% of the minority-class test rows
