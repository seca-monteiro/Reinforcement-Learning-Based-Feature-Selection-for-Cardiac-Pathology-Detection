"""Uncertainty of paired differences and stability of the selected subsets."""

import numpy as np
from scipy.stats import rankdata, t


def corrected_interval(differences, test_train_ratio, level=0.95):
    """Mean and corrected resampled t interval (Nadeau and Bengio, 2003)."""
    differences = np.asarray(differences, float)
    n = len(differences)
    error = np.sqrt((1 / n + test_train_ratio) * differences.var(ddof=1))
    half_width = t.ppf((1 + level) / 2, n - 1) * error
    mean = differences.mean()
    return mean, mean - half_width, mean + half_width


def selection_stability(subsets, candidates):
    """Stability estimator of Nogueira et al. (2018)."""
    Z = np.array([[name in subset for name in candidates] for subset in subsets], float)
    n_subsets, n_features = Z.shape
    frequency = Z.mean(axis=0)
    share = Z.sum(axis=1).mean() / n_features
    variance = n_subsets / (n_subsets - 1) * frequency * (1 - frequency)
    return 1 - variance.mean() / (share * (1 - share))


def mean_roc_auc(y, scores):
    """ROC-AUC averaged over runs; `scores` has one row per run."""
    ranks = rankdata(scores, axis=1)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    rank_sums = ranks[:, y == 1].sum(axis=1)
    return ((rank_sums - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).mean()


def bootstrap_roc_auc(y, scores_by_method, n_resamples=5000, seed=0):
    """Resample patients, using the same resamples for every method."""
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in scores_by_method}
    for _ in range(n_resamples):
        rows = rng.integers(0, len(y), len(y))
        if not 0 < y[rows].sum() < len(y):
            continue
        for name, scores in scores_by_method.items():
            samples[name].append(mean_roc_auc(y[rows], scores[:, rows]))
    return {name: np.array(values) for name, values in samples.items()}
