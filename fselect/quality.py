"""Internal quality of a feature subset, estimated within the training data."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from .data import internal_folds


class SubsetQuality:
    """Score subsets with a decision tree and cache the results.

    `cross_validated` is the three-fold estimate used as the terminal reward and
    by SFS and random search. `holdout` uses a single 80/20 split and is cheap
    enough for the intermediate rewards.
    """

    def __init__(self, X_raw, y, groups, metric):
        self.metric = metric
        self.n_features = X_raw.shape[1]
        self.n_fits = 0
        self._folds = self._to_arrays(internal_folds(X_raw, y, groups, 3))
        self._holdout = self._to_arrays(internal_folds(X_raw, y, groups, 5)[:1])
        self._cache = {}

    @staticmethod
    def _to_arrays(folds):
        return [
            (X_fit.to_numpy("float32"), y_fit, X_val.to_numpy("float32"), y_val)
            for X_fit, y_fit, X_val, y_val in folds
        ]

    def cross_validated(self, mask):
        return self._score("cv", self._folds, mask)

    def holdout(self, mask):
        return self._score("holdout", self._holdout, mask)

    def _score(self, name, folds, mask):
        key = (name, mask.tobytes())
        if key not in self._cache:
            columns = np.flatnonzero(mask)
            self._cache[key] = float(np.mean([
                self._fit_and_score(X_fit[:, columns], y_fit, X_val[:, columns], y_val)
                for X_fit, y_fit, X_val, y_val in folds
            ]))
            self.n_fits += len(folds)
        return self._cache[key]

    def _fit_and_score(self, X_fit, y_fit, X_val, y_val):
        tree = DecisionTreeClassifier(random_state=42).fit(X_fit, y_fit)
        if self.metric == "roc_auc":
            return roc_auc_score(y_val, tree.predict_proba(X_val)[:, 1])
        metric = f1_score if self.metric == "f1" else balanced_accuracy_score
        return metric(y_val, tree.predict(X_val))
