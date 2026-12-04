# Feature scaling under outliers and distribution shift

**UCS024 Data Analytics & Visualization, Assignment Problem 60**

> Compare min-max normalization, z-score standardization, robust scaling and decimal scaling. Study their
> effect on distance-based, gradient-based and tree-based algorithms under outliers and distribution shift.

This repository has all the code, raw results, figures and the final report for the assignment.
Every number and figure in the report can be regenerated from scratch with one command.

## Key findings

| Question | Answer from the experiments |
|---|---|
| Does scaling matter on clean data? | Yes for KNN, SVM, logistic regression and the neural network: any scaler improves macro-F1 by **0.13-0.24** on average (p < 0.001). **No** for decision trees and random forests. |
| Which scaler is best on clean data? | Z-score, robust and min-max are close; z-score/robust slightly ahead for the MLP and for skewed data. **Decimal scaling is clearly the weakest.** |
| Are trees really unaffected? | Yes. Proved for any increasing affine scaler, and confirmed: **>99.9%** identical predictions (the rare differences come from scikit-learn's float32 rounding). |
| Training outliers? | **Robust scaling** protects best, most clearly for the MLP (-0.012 macro-F1 at 10% outliers vs -0.061 min-max and -0.189 decimal). Min-max and z-score squeeze the normal points to 1/5 and 1/3 of their spread. |
| Gradient descent? | Unscaled data never converged in 20,000 iterations; every scaler cut the condition-number bound by 4-7 orders of magnitude. |
| Distribution shift? | No train-fitted scaler is robust to every shift. Decimal scaling was the most robust to gain (unit) shift. Refitting the scaler on the test batch fixes covariate shift but **hurts under prior shift** (-0.13 to -0.17). |

## Project structure

```
dav-feature-scaling/
├── common/                      shared building blocks used by every experiment
│   ├── config.py                settings: folds, repeats, outlier rates, shift levels, seed
│   ├── scalers.py               the 4 scalers (+ our own DecimalScaler class)
│   ├── datasets.py              datasets + functions that add outliers / distribution shift
│   ├── models.py                the 6 models (2 distance-, 2 gradient-, 2 tree-based)
│   ├── evaluation.py            cross-validation, confidence intervals, statistical tests
│   └── plotting.py              shared colours and figure style
├── exp1_clean_baseline.py       Experiment 1: all scalers x all models on clean data
├── exp2_outliers.py             Experiment 2: 0-20% outliers in the training data
├── exp3_distribution_shift.py   Experiment 3: location, gain and prior shift at test time
├── exp4_gradient_descent.py     Experiment 4: gradient-descent convergence vs condition number
├── exp5_feature_dominance.py    Experiment 5: why distances change (feature dominance, compression)
├── exp6_tree_invariance.py      Experiment 6: are trees really unaffected by scaling?
├── run_all.py                   runs all six experiments in order
├── requirements.txt
├── results/                     CSV output of every experiment (created by the scripts)
├── figures/                     PNG figures (created by the scripts)
└── report/                      final report (.docx and .pdf)
```

Each experiment file starts with a comment block explaining **what question it answers, what it
does and which files it writes**, and can be run on its own.

## How to reproduce

1. Install Python 3.10 or newer.
2. Create a virtual environment and install the packages:

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

3. Run everything (about 25 minutes on a 4-core laptop):

```bash
python run_all.py
```

Or run one experiment at a time, for example:

```bash
python exp2_outliers.py
```

Add `--quick` to any command for a fast test run (1 repeat of 5-fold CV instead of 5).
Experiments 4 and 5 do no cross-validation and finish in seconds.

No downloads are needed: both real datasets ship with scikit-learn and the synthetic dataset is
generated from a fixed seed. All randomness is seeded (`SEED = 42` in `common/config.py`), so
re-running gives the same numbers up to tiny differences between library versions.

## Environment used for the reported results

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, on a 4-core Linux machine. Runtime of the full run: about 24 minutes (see `results/run_info.json`).

## Datasets

| Dataset | Source | Licence | Size | Notes |
|---|---|---|---|---|
| Breast Cancer Wisconsin (Diagnostic) | UCI ML Repository, via `sklearn.datasets.load_breast_cancer` | CC BY 4.0 | 569 x 30, 2 classes | features range ~0.001 to ~4,000 |
| Wine recognition | UCI ML Repository, via `sklearn.datasets.load_wine` | CC BY 4.0 | 178 x 13, 3 classes | `proline` is ~1000x larger than other features |
| Synthetic | `make_classification`, see `common/datasets.py` | generated | 1000 x 10, 2 classes | mixed units (x0.01 to x1000), 3 skewed features |

## Method in one paragraph

Repeated stratified 5-fold cross-validation (5 repeats = 25 splits per dataset). Each scaler is
fitted on the training fold only (no data leakage) and applied to the test fold. Metric: macro-F1,
with 95% confidence intervals from the Nadeau-Bengio corrected resampled t-test. Scalers are
compared with the Friedman test and Holm-corrected Wilcoxon signed-rank tests, using
(dataset, fold) pairs as blocks.
