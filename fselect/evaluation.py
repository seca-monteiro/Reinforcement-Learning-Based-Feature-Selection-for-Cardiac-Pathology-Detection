"""Classifier tuning on the training data and evaluation on the test data."""

from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Ties in the grid search are resolved in favour of the first combination.
CLASSIFIERS = {
    "tree": (
        DecisionTreeClassifier,
        dict(random_state=42),
        dict(
            max_depth=[3, 5, 10, None],
            min_samples_split=[2, 5, 10],
            min_samples_leaf=[1, 2, 4],
            criterion=["gini", "entropy"],
        ),
    ),
    "logistic": (
        LogisticRegression,
        dict(max_iter=2000),
        dict(C=[0.001, 0.01, 0.1, 1, 10, 100]),
    ),
    "svm": (SVC, {}, dict(C=[0.1, 1, 10, 100], gamma=["scale", 0.001, 0.01, 0.1])),
}


def _combinations(grid):
    return [dict(zip(grid, values)) for values in product(*grid.values())]


def _tune(model_class, fixed, grid, folds, features):
    """Parameters with the highest mean balanced accuracy over the folds."""

    def cv_score(params):
        return np.mean([
            balanced_accuracy_score(
                y_val,
                model_class(**fixed, **params).fit(X_fit[features], y_fit).predict(X_val[features]),
            )
            for X_fit, y_fit, X_val, y_val in folds
        ])

    candidates = _combinations(grid)
    return candidates[int(np.argmax([cv_score(params) for params in candidates]))]


def evaluate(features, folds, data):
    """Tune each classifier on the training folds and score it on the test set."""
    results = {}
    for name, (model_class, fixed, grid) in CLASSIFIERS.items():
        params = _tune(model_class, fixed, grid, folds, features)
        model = model_class(**fixed, **params).fit(data.X_train[features], data.y_train)
        predicted = model.predict(data.X_test[features])
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(data.X_test[features])[:, 1]
        else:
            scores = model.decision_function(data.X_test[features])

        tn, fp, fn, tp = confusion_matrix(data.y_test, predicted, labels=[0, 1]).ravel()
        results[name] = {
            "roc_auc": float(roc_auc_score(data.y_test, scores)),
            "balanced_accuracy": float(balanced_accuracy_score(data.y_test, predicted)),
            "sensitivity": float(tp / (tp + fn)),
            "specificity": float(tn / (tn + fp)),
            "f1": float(f1_score(data.y_test, predicted)),
            "params": params,
            "predictions": predicted.tolist(),
            "scores": np.round(scores, 6).tolist(),
        }
    return results
