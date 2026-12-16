"""Conventional selection methods and references that require no selection."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression


def select_k_best(X, y, k):
    selector = SelectKBest(f_classif, k=k).fit(X, y)
    return list(X.columns[selector.get_support()])


def random_forest(X, y, k):
    forest = RandomForestClassifier(n_estimators=300, random_state=42).fit(X, y)
    ranking = sorted(
        zip(X.columns, forest.feature_importances_), key=lambda item: item[1], reverse=True
    )
    return [name for name, _ in ranking[:k]]


def l1_logistic(X, y, k, tolerance=1, max_iterations=30):
    """Search the penalty by bisection until k +/- tolerance features remain."""
    low, high = 1e-4, 10.0
    closest = None
    for _ in range(max_iterations):
        C = (low + high) / 2
        model = LogisticRegression(penalty="l1", solver="liblinear", C=C, random_state=42)
        selected = list(X.columns[model.fit(X, y).coef_[0] != 0])
        if closest is None or abs(len(selected) - k) < abs(len(closest) - k):
            closest = selected
        if abs(len(selected) - k) <= tolerance:
            break
        if len(selected) < k:
            low = C
        else:
            high = C
    return closest


def sequential_forward(features, quality, k):
    """Add, at each step, the feature that most improves the internal score."""
    mask = np.zeros(len(features), np.int8)
    for _ in range(k):
        best_score, best_feature = -1.0, None
        for j in np.flatnonzero(mask == 0):
            mask[j] = 1
            score = quality.cross_validated(mask)
            mask[j] = 0
            if score > best_score:
                best_score, best_feature = score, j
        mask[best_feature] = 1
    return [features[i] for i in np.flatnonzero(mask)]


def random_subset(features, k, rng):
    chosen = rng.choice(len(features), k, replace=False)
    return [features[i] for i in chosen]


def random_search(features, quality, k, n_subsets, rng):
    """Best of `n_subsets` random subsets according to the internal score."""
    best_score, best_mask = -1.0, None
    for _ in range(n_subsets):
        mask = np.zeros(len(features), np.int8)
        mask[rng.choice(len(features), k, replace=False)] = 1
        score = quality.cross_validated(mask)
        if score > best_score:
            best_score, best_mask = score, mask
    return [features[i] for i in np.flatnonzero(best_mask)]
